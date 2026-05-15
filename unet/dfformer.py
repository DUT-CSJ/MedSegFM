import math

import torch
import torch.nn as nn
from timm.models.layers import to_2tuple


class StarReLU(nn.Module):
    def __init__(self, scale_value=1.0, bias_value=0.0,
                 scale_learnable=True, bias_learnable=True,
                 mode=None, inplace=False):
        super().__init__()
        self.inplace = inplace
        self.relu = nn.ReLU(inplace=inplace)
        self.scale = nn.Parameter(
            scale_value * torch.ones(1),
            requires_grad=scale_learnable,
        )
        self.bias = nn.Parameter(
            bias_value * torch.ones(1),
            requires_grad=bias_learnable,
        )

    def forward(self, x):
        activated = self.relu(x)
        return self.scale * activated ** 2 + self.bias


class Mlp(nn.Module):
    def __init__(self, dim, mlp_ratio=4, out_features=None, act_layer=StarReLU, drop=0.,
                 bias=False, **kwargs):
        super().__init__()
        output_dim = out_features or dim
        hidden_dim = int(mlp_ratio * dim)
        dropout_pair = to_2tuple(drop)

        self.fc1 = nn.Linear(dim, hidden_dim, bias=bias)
        self.act = act_layer()
        self.drop1 = nn.Dropout(dropout_pair[0])
        self.fc2 = nn.Linear(hidden_dim, output_dim, bias=bias)
        self.drop2 = nn.Dropout(dropout_pair[1])

    def forward(self, x):
        hidden = self.fc1(x)
        hidden = self.act(hidden)
        hidden = self.drop1(hidden)
        x = self.fc2(hidden)
        x = self.drop2(x)
        return x


class DynamicFilter(nn.Module):
    def __init__(self, dim, expansion_ratio=2, reweight_expansion_ratio=.25,
                 act1_layer=StarReLU, act2_layer=nn.Identity,
                 bias=False, num_filters=5, size=14, weight_resize=False,
                 **kwargs):
        super().__init__()
        spatial_height, spatial_width = to_2tuple(size)
        self.size = spatial_height
        self.filter_size = spatial_width // 2 + 1
        self.num_filters = num_filters
        self.dim = dim
        self.med_channels = int(expansion_ratio * dim)
        self.weight_resize = weight_resize

        self.pwconv1 = nn.Linear(dim, self.med_channels, bias=bias)
        self.act1 = act1_layer()
        self.reweight = Mlp(dim, reweight_expansion_ratio, num_filters * self.med_channels)
        self.complex_weights = nn.Parameter(
            torch.randn(self.size, self.filter_size, num_filters, 2,
                        dtype=torch.float32) * 0.02)
        self.act2 = act2_layer()
        self.pwconv2 = nn.Linear(self.med_channels, dim, bias=bias)

        layer_scale_init_value = 1e-6
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones((dim)), requires_grad=True)

    def forward(self, x):
        batch_size, token_count, channels = x.shape
        spatial_size = int(math.sqrt(token_count))
        x = x.reshape(batch_size, spatial_size, spatial_size, channels)
        batch_size, feature_height, feature_width, _ = x.shape

        pooled_tokens = x.mean(dim=(1, 2))
        routing_logits = self.reweight(pooled_tokens)
        routing_weights = routing_logits.view(batch_size, self.num_filters, -1).softmax(dim=1)

        x = self.act1(self.pwconv1(x))
        x = x.to(torch.float32)
        freq_tokens = torch.fft.rfft2(x, dim=(1, 2), norm='ortho')

        if self.weight_resize:
            resized_weights = resize_complex_weight(
                self.complex_weights,
                freq_tokens.shape[1],
                freq_tokens.shape[2],
            )
            filter_bank = torch.view_as_complex(resized_weights.contiguous())
        else:
            filter_bank = torch.view_as_complex(self.complex_weights)

        routing_weights = routing_weights.to(torch.complex64)
        mixed_filter = torch.einsum('bfc,hwf->bhwc', routing_weights, filter_bank)

        if self.weight_resize:
            mixed_filter = mixed_filter.view(-1, freq_tokens.shape[1], freq_tokens.shape[2], self.med_channels)
        else:
            mixed_filter = mixed_filter.view(-1, self.size, self.filter_size, self.med_channels)
        filtered_tokens = freq_tokens * mixed_filter
        x = torch.fft.irfft2(filtered_tokens, s=(feature_height, feature_width), dim=(1, 2), norm='ortho')

        x = self.act2(x)
        x = self.pwconv2(x)
        x = x.reshape(batch_size, token_count, channels)
        return x * self.gamma


def resize_complex_weight(origin_weight, new_h, new_w):
    old_h, old_w, num_heads = origin_weight.shape[0:3]
    channel_first_weight = origin_weight.reshape(1, old_h, old_w, num_heads * 2)
    channel_first_weight = channel_first_weight.permute(0, 3, 1, 2)
    resized_weight = torch.nn.functional.interpolate(
        channel_first_weight,
        size=(new_h, new_w),
        mode='bicubic',
        align_corners=True
    ).permute(0, 2, 3, 1).reshape(new_h, new_w, num_heads, 2)
    return resized_weight
