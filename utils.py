import torch
import numpy as np
import math
from transformers import CLIPTextModel, CLIPTokenizer

class cal_hd95:
    """
    计算IoU（Intersection over Union）的类。
    IoU是用于评估两个二值图像之间重叠程度的度量，通常用于图像分割任务。
    """
    def __init__(self, smooth=1e-5):
        """
        初始化IoU类。
        
        :param smooth: 平滑因子，用于避免除零错误。
        """
        self.smooth = smooth
        self.hd95_scores = []

    def update(self, pred, target):
        """
        计算 HD95（Hausdorff Distance 95th percentile）。

        参数:
        pred (torch.Tensor): 预测结果，形状为 (B, C, H, W)。
        target (torch.Tensor): 真值，形状为 (B, C, H, W)。

        返回:
        torch.Tensor: 每个样本的 HD95 值，形状为 (B,)。
        """
        assert pred.shape == target.shape, "预测和真值的形状必须相同"
        B, C, H, W = pred.shape
        target = target.float()

        # 将预测和真值转换为点集
        pred_points = torch.nonzero(pred).float()  # 提取非零点，形状为 (N, 4)，其中 N 是非零点的数量
        target_points = torch.nonzero(target).float()  # 提取非零点，形状为 (M, 4)，其中 M 是非零点的数量

        # 如果预测或真值为空，返回一个很大的值（例如 H*W）
        if pred_points.shape[0] == 0 or target_points.shape[0] == 0:
            return torch.full((B,), H * W, dtype=torch.float32, device=pred.device)

        # 计算点集之间的距离矩阵
        dist_matrix = torch.cdist(pred_points[:, 2:], target_points[:, 2:], p=2)  # 计算欧几里得距离

        # 计算双向的最小距离
        min_dist_pred_to_target = dist_matrix.min(dim=1)[0]  # 预测到真值的最小距离
        min_dist_target_to_pred = dist_matrix.min(dim=0)[0]  # 真值到预测的最小距离

        # 合并距离
        all_distances = torch.cat([min_dist_pred_to_target, min_dist_target_to_pred])

        # 计算 95 百分位
        hd95 = torch.quantile(all_distances, 0.95)

        self.hd95_scores.extend(hd95.unsqueeze(0).cpu().numpy())

    def show(self):
        """
        计算整个数据集的平均IoU。
        
        :return: 平均IoU，标量值。
        """
        return torch.tensor(self.hd95_scores).mean().item()

class MultiClassIoU:
    """
    多类别IoU（Intersection over Union）计算类，忽略背景类（0）。
    """
    def __init__(self, num_classes=6, smooth=1e-5):
        self.num_classes = num_classes
        self.smooth = smooth
        self.intersections = [0] * (num_classes - 1)  # 不含背景
        self.unions = [0] * (num_classes - 1)

    def update(self, y_pred, y_true):
        """
        累加每个类别的交集与并集（忽略背景类0）。
        :param y_pred: (B, 1, H, W)或(B, H, W)
        :param y_true: (B, 1, H, W)或(B, H, W)
        """
        if y_pred.dim() == 4:
            y_pred = y_pred.squeeze(1)
        if y_true.dim() == 4:
            y_true = y_true.squeeze(1)
        for cls in range(1, self.num_classes):  # 跳过背景类0
            pred_cls = (y_pred == cls)
            true_cls = (y_true == cls)
            intersection = (pred_cls & true_cls).sum().item()
            union = pred_cls.sum().item() + true_cls.sum().item() - intersection
            self.intersections[cls - 1] += intersection
            self.unions[cls - 1] += union

    def show(self):
        """
        返回所有类别的平均IoU（忽略背景类0）
        """
        ious = []
        for inter, uni in zip(self.intersections, self.unions):
            iou = (inter + self.smooth) / (uni + self.smooth)
            ious.append(iou)
        return float(np.mean(ious))

class MultiClassDice:
    """
    多类别Dice系数计算类，忽略背景类（0）。
    """
    def __init__(self, num_classes=6, smooth=1e-6):
        """
        :param num_classes: 类别数（包含背景类0）
        :param smooth: 平滑因子
        """
        self.num_classes = num_classes
        self.smooth = smooth
        self.intersections = [0] * (num_classes - 1)  # 不含背景
        self.unions = [0] * (num_classes - 1)

    def update(self, y_pred, y_true):
        """
        累加每个类别的交集与并集（忽略背景类0）。
        :param y_pred: 预测标签，形状为(B, 1, H, W)或(B, H, W)
        :param y_true: 真实标签，形状为(B, 1, H, W)或(B, H, W)
        """
        if y_pred.dim() == 4:
            y_pred = y_pred.squeeze(1)
        if y_true.dim() == 4:
            y_true = y_true.squeeze(1)
        for cls in range(1, self.num_classes):  # 跳过背景类0
            pred_cls = (y_pred == cls)
            true_cls = (y_true == cls)
            intersection = (pred_cls & true_cls).sum().item()
            union = pred_cls.sum().item() + true_cls.sum().item()
            self.intersections[cls - 1] += intersection
            self.unions[cls - 1] += union

    def show(self):
        """
        返回所有类别的平均Dice系数（忽略背景类0）
        """
        dices = []
        for inter, uni in zip(self.intersections, self.unions):
            dice = (2 * inter + self.smooth) / (uni + self.smooth)
            dices.append(dice)
        return float(np.mean(dices))

class cal_iou:
    """
    计算IoU（Intersection over Union）的类。
    IoU是用于评估两个二值图像之间重叠程度的度量，通常用于图像分割任务。
    """
    def __init__(self, smooth=1e-5):
        """
        初始化IoU类。
        
        :param smooth: 平滑因子，用于避免除零错误。
        """
        self.smooth = smooth
        self.iou_scores = []
        self.iou_scores2 = []

    def update(self, y_pred, y_true):
        """
        计算单个batch的IoU，并将其存储在列表中。
        
        :param y_true: 真实标签，形状为(B, 1, H, W)的torch.Tensor。
        :param y_pred: 预测标签，形状为(B, 1, H, W)的torch.Tensor。
        """
        # 确保输入是二值图像
        # y_pred = torch.sigmoid(y_pred)
        # y_pred[y_pred < 0.5] = 0
        # y_pred[y_pred != 0] = 1
        # y_true[y_true != 0] = 1
        # y_true = y_true.bool()
        # y_pred = y_pred.bool()
        b_input = 1-y_pred
        b_target = 1 - y_true
        b_input = b_input > 0.5
        b_target = b_target > 0.5
        intersection = (b_input & b_target).sum()
        union = (b_input | b_target).sum()
        iou_b = (intersection + self.smooth) / (union + self.smooth)

        y_pred = y_pred > 0.5
        y_true = y_true > 0.5
        intersection = (y_pred & y_true).sum(dim=(1, 2, 3))
        union = (y_pred | y_true).sum(dim=(1, 2, 3))
        iou_f = (intersection + self.smooth) / (union + self.smooth)

        iou = (iou_f + iou_b) * 0.5
        # iou = iou_f

        # 计算交集和并集
        # intersection = (y_true * y_pred).sum(dim=(1, 2, 3))
        # union = y_true.sum(dim=(1, 2, 3)) + y_pred.sum(dim=(1, 2, 3)) - intersection

        # 计算IoU
        # iou = (intersection + self.smooth) / (union + self.smooth)#(intersection + self.smooth) / (union + self.smooth)
        # print('iou: ', torch.tensor(self.iou_scores).mean().item())
        self.iou_scores.extend(iou.cpu().numpy())
        self.iou_scores2.extend(iou_f.cpu().numpy())

    def compute(self, y_pred, y_true):
        """
        计算单个batch的IoU，并将其存储在列表中。
        
        :param y_true: 真实标签，形状为(B, 1, H, W)的torch.Tensor。
        :param y_pred: 预测标签，形状为(B, 1, H, W)的torch.Tensor。
        """
        # 确保输入是二值图像
        b_input = 1-y_pred
        b_target = 1 - y_true
        b_input = b_input > 0.5
        b_target = b_target > 0.5
        intersection = (b_input & b_target).sum()
        union = (b_input | b_target).sum()
        iou_b = (intersection + self.smooth) / (union + self.smooth)

        y_pred = y_pred > 0.5
        y_true = y_true > 0.5
        intersection = (y_pred & y_true).sum(dim=(1, 2, 3))
        union = (y_pred | y_true).sum(dim=(1, 2, 3))
        iou_f = (intersection + self.smooth) / (union + self.smooth)

        iou = (iou_f + iou_b) * 0.5
        return iou.cpu().numpy()

    def show(self):
        """
        计算整个数据集的平均IoU。
        
        :return: 平均IoU，标量值。
        """
        return torch.tensor(self.iou_scores2).mean().item()
    def show2(self):
        """
        计算整个数据集的平均IoU。
        
        :return: 平均IoU，标量值。
        """
        return torch.tensor(self.iou_scores).mean().item(), torch.tensor(self.iou_scores2).mean().item()


class cal_dice:
    """
    计算Dice系数的类。
    Dice系数是用于评估两个二值图像之间相似性的度量，通常用于图像分割任务。
    """
    def __init__(self, smooth=1e-6):
        """
        初始化DiceCoefficient类。
        
        :param smooth: 平滑因子，用于避免除零错误。
        """
        self.smooth = smooth
        self.dice_scores = []

    def update(self, y_pred, y_true):
        """
        计算单个batch的Dice系数，并将其存储在列表中。
        
        :param y_true: 真实标签，形状为(B, 1, H, W)的torch.Tensor。
        :param y_pred: 预测标签，形状为(B, 1, H, W)的torch.Tensor。
        """
        # 确保输入是二值图像
        # y_pred = torch.sigmoid(y_pred)
        y_pred[y_pred < 0.5] = 0
        y_pred[y_pred != 0] = 1
        y_true = y_true.bool()
        y_pred = y_pred.bool()

        # 计算交集和并集
        intersection = (y_true * y_pred).sum(dim=(1, 2, 3))
        union = y_true.sum(dim=(1, 2, 3)) + y_pred.sum(dim=(1, 2, 3))

        # 计算Dice系数
        dice = (2. * intersection + self.smooth) / (union + self.smooth)
        # print('dice: ', torch.tensor(self.dice_scores).mean().item())
        self.dice_scores.extend(dice.cpu().numpy())

    def compute(self, y_pred, y_true):
        """
        计算单个batch的Dice系数，并将其存储在列表中。
        
        :param y_true: 真实标签，形状为(B, 1, H, W)的torch.Tensor。
        :param y_pred: 预测标签，形状为(B, 1, H, W)的torch.Tensor。
        """
        # 确保输入是二值图像
        # y_pred = torch.sigmoid(y_pred)
        y_pred[y_pred < 0.5] = 0
        y_pred[y_pred != 0] = 1
        y_true = y_true.bool()
        y_pred = y_pred.bool()

        # 计算交集和并集
        intersection = (y_true * y_pred).sum(dim=(1, 2, 3))
        union = y_true.sum(dim=(1, 2, 3)) + y_pred.sum(dim=(1, 2, 3))

        # 计算Dice系数
        dice = (2. * intersection + self.smooth) / (union + self.smooth)
        return dice.cpu().numpy()

    def show(self):
        """
        计算整个数据集的平均Dice系数。
        
        :return: 平均Dice系数，标量值。
        """
        return torch.tensor(self.dice_scores).mean().item()
    

def log_params(model):
    backbone_param = 0
    learner_param = 0
    for k in model.state_dict().keys():
        n_param = model.state_dict()[k].view(-1).size(0)
        if 'vae' in k.split('.'):
            backbone_param += n_param
        else:
            learner_param += n_param
    print('Backbone # param.: %d' % backbone_param)
    print('Learnable # param.: %d' % learner_param)
    print('Total # param.: %d' % (backbone_param + learner_param))


def adjust_lr_cosine(optimizer, initial_lr, epoch, total_epochs):
    """
    余弦学习率调度器

    :param optimizer: 优化器对象
    :param initial_lr: 初始学习率
    :param epoch: 当前 epoch
    :param total_epochs: 总的 epoch 数
    """
    # 计算余弦调度器中的学习率
    lr = initial_lr * (1 + math.cos(math.pi * epoch / total_epochs)) / 2
    
    # 更新优化器中的学习率
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


def sd_null_condition(path):
    text = ""
    text_encoder = CLIPTextModel.from_pretrained(path, subfolder="text_encoder", revision=None)
    tokenizer = CLIPTokenizer.from_pretrained(path, subfolder="tokenizer", revision=None)
    with torch.no_grad():
        empty_inputs = tokenizer(text, max_length=tokenizer.model_max_length, padding="max_length", truncation=True, return_tensors="pt")
        emptyembed = text_encoder(empty_inputs.input_ids)[0]
    del text_encoder, tokenizer
    return emptyembed

import scipy.stats as stats

def exponential_pdf(x, a):
    C = a / (np.exp(a) - 1)
    return C * np.exp(a * x)

# Define a custom probability density function
class ExponentialPDF(stats.rv_continuous):
    def _pdf(self, x, a):
        return exponential_pdf(x, a)
def sample_t(exponential_pdf, num_samples, a):
    t = exponential_pdf.rvs(size=num_samples, a=a)
    t = torch.from_numpy(t).float()
    t = torch.cat([t, 1 - t], dim=0)
    t = t[torch.randperm(t.shape[0])]
    t = t[:num_samples]

    t_min = 1e-5
    t_max = 1-1e-5

    # Scale t to [t_min, t_max]
    t = t * (t_max - t_min) + t_min
    
    return t


if __name__ == '__main__':
    # pass
    exponential_distribution = ExponentialPDF(a=0, b=1, name='ExponentialPDF')

    num_samples = 10000
    a = 4
    samples = sample_t(exponential_distribution, num_samples, a).numpy()
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 6))
    plt.hist(samples, bins=50, density=True)
    plt.savefig('exponential_samples.png', dpi=300)