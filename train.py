import os
from tqdm import tqdm
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from lion_pytorch import Lion
from dataset import CustomDataset
from accelerate import Accelerator
from diffusers import AutoencoderKL
from unet import UNetModel

from utils import cal_dice, cal_iou
from diffusers.optimization import get_scheduler
from types import SimpleNamespace


DATASET_PATHS = {
    'BREAST': '.../datasets/cross_val/breast',
    'COVID': '.../datasets/cross_val/covid',
    'SKIN': '.../datasets/cross_val/skin',
    'POLYP': '.../datasets/cross_val/polyp',
}

args = {
    'datasets': 'BREAST',
    'epochs': 500,
    'image_size': 256,
    'batch_size': 8,
    'data_path': DATASET_PATHS['BREAST'],
    'output_dir': 'sd2_disloss_BREAST',
    'gradient_accumulation_steps': 1,
    'vae_path': 'runwayml/stable-diffusion-v1-5',
    'ckpt_path': '.../checkpoints/depthfm-v1.ckpt', # https://ommer-lab.com/files/depthfm/depthfm-v1.ckpt
    'fold': 0,

    'batch_size_val': 1,
    'data_path_val': DATASET_PATHS['BREAST'],
    'num_steps': 1,
}
args = SimpleNamespace(**args)


def load_data(args=args):
    transform_list = [transforms.Resize((args.image_size, args.image_size)), transforms.ToTensor(), ]
    transform_train = transforms.Compose(transform_list)
    dataset = CustomDataset(args.data_path, transform_train, size=args.image_size, fold=args.fold)

    training_generator = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True)

    return training_generator

def load_data_val(args=args):
    transform_list = [transforms.Resize((args.image_size, args.image_size)), transforms.ToTensor(), ]
    transform_train = transforms.Compose(transform_list)
    dataset = CustomDataset(args.data_path_val, transform_train, mode='Val', size=args.image_size, fold=args.fold)

    training_generator = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size_val,
        shuffle=False)

    return training_generator


def main(args=args):
    checkpoint_dir = os.path.join('saved_model_rebuttal', args.output_dir)
    os.makedirs(checkpoint_dir, exist_ok=True)

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision='no',
    )

    ckpt = torch.load(args.ckpt_path, map_location="cpu")
    empty_text_embed = ckpt['empty_text_embedding']
    vae = AutoencoderKL.from_pretrained(args.vae_path, subfolder="vae")
    vae.requires_grad_(False)
    ckpt['ldm_hparams']['in_channels'] = 4
    unet = UNetModel(**ckpt['ldm_hparams']).train()
    del ckpt

    data_loader = load_data(args)
    optimizer = Lion(
            unet.parameters(),
            lr=1e-5,
            betas=(0.9, 0.99),
            weight_decay=5e-2
        )
    lr_scheduler = get_scheduler(
        'cosine',
        optimizer=optimizer,
        num_warmup_steps=300,
        num_training_steps=args.epochs * len(data_loader),
    )
    vae, unet, optimizer, data_loader, lr_scheduler = accelerator.prepare(
        vae, unet, optimizer, data_loader, lr_scheduler
    )
    vae.eval()
    vae.requires_grad_(False)
    unet.train()

    ttlsteps = 1000.
    best_dice = 0.
    best_iou = 0.
    best_iou_detail = 0.
    best_epoch = 0.
    for epoch in range(args.epochs):
        running_loss = 0.0
        print('Epoch {}/{}'.format(epoch + 1, args.epochs), 'Lr: ', optimizer.param_groups[0]['lr'])
        for (img, mask) in tqdm(data_loader):
            with accelerator.accumulate(unet):
                img = img * 2. - 1.

                mask = mask * 2. - 1.
                mask = torch.cat((mask, mask, mask), dim=1)
                mask = mask * (torch.rand_like(mask) * 0.1 + 0.9)
                mask = torch.clamp(mask, -1, 1)
                bsz, dev = img.shape[0], img.device
                with torch.no_grad():
                    z1 = vae.encode(img).latent_dist.sample() * vae.config.scaling_factor
                    z0 = vae.encode(mask).latent_dist.sample() * vae.config.scaling_factor
                    
                t = torch.rand((bsz, ), device=dev)
                timesteps = t * ttlsteps
                t = t[:, None, None, None]
                zt = (1. - t) * z0 + t * z1

                prompt_embeds = torch.tensor(empty_text_embed).to(dev).repeat(bsz, 1, 1)
                v_pred, dis_loss = unet(x=zt, t=timesteps, context=None, context_ca=prompt_embeds)
                target = z1 - z0

                pred_fft = torch.fft.rfft2(v_pred, norm='ortho')
                target_fft = torch.fft.rfft2(target, norm='ortho')
                v_pred_real, v_pred_imag = pred_fft.real, pred_fft.imag
                target_real, target_imag = target_fft.real, target_fft.imag

                loss = F.mse_loss(v_pred, target) + (F.mse_loss(v_pred_real, target_real) + F.mse_loss(v_pred_imag, target_imag)) / 2. + dis_loss * 0.5
                running_loss += loss.item() * img.size(0)
                accelerator.backward(loss)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

        epoch_loss = running_loss / len(data_loader)
        print('Training Loss : {:.4f}'.format(epoch_loss))

        if epoch % 10 == 0 or epoch > 200:
            dice_computer = cal_dice()
            iou_computer = cal_iou()
            data_loader_val = load_data_val(args)

            with torch.no_grad():
                if accelerator.is_local_main_process:
                    for (imgs, masks, _fnames) in tqdm(data_loader_val):
                        imgs = imgs.to(dev)
                        masks = masks.to(dev)
                        imgs = imgs * 2. - 1.
                        z0 = vae.encode(imgs).latent_dist.sample() * vae.config.scaling_factor
                        bsz = z0.shape[0]
                        encoder_hidden_states = torch.tensor(empty_text_embed).to(dev).repeat(bsz, 1, 1)
                        timesteps = torch.arange(1, 1000, 1000 // args.num_steps).to(device=dev).long()
                        timesteps = timesteps.reshape(len(timesteps),-1).flip([0,1]).squeeze(1)
                        ttlsteps2 = len(timesteps)
                        timesteps = 1000 - timesteps.max() + timesteps
                        dt = 1.0 / ttlsteps2
                        for t in timesteps:
                            v_pred, _ = unet(x=z0, t=t.unsqueeze(0), context=None, context_ca=encoder_hidden_states)
                            z0 = z0 - dt * v_pred
                        z1 = z0 * (1. / vae.config.scaling_factor)
                        pred = vae.decode(z1).sample
                        pred = pred.mean(dim=1, keepdim=True)
                        pred = F.interpolate(pred, size=masks.size()[-2:], mode='bilinear')
                        pred = (pred > 0).float()

                        dice_computer.update(pred, masks)
                        iou_computer.update(pred, masks)
            if accelerator.is_local_main_process:
                if dice_computer.show() > best_dice:
                    best_dice = dice_computer.show()
                    best_iou, best_iou_detail = iou_computer.show2()
                    best_epoch = epoch + 1
                    torch.save({
                    'epoch': epoch+1,
                    'model_state_dict': unet.state_dict(),
                    'dice': best_dice,
                    'miou': best_iou,
                    'iou': best_iou_detail
                    }, os.path.join(checkpoint_dir, 'best_model_'+str(args.fold)+'.pt'))
                print('Epoch: ', epoch + 1, 'Dice: ', dice_computer.show(), 'mIoU: ', iou_computer.show())
                print('Best Epoch: ', best_epoch, 'Best Dice: ', best_dice, 'Best mIoU: ', best_iou, 'Best IoU: ', best_iou_detail)
        

if __name__ == '__main__':
    args.data_path = DATASET_PATHS[args.datasets]
    args.data_path_val = DATASET_PATHS[args.datasets]
    args.output_dir = 'sd2_disloss_' + args.datasets
    args.fold = 0
    main(args=args)
