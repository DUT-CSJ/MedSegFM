import os
import numpy as np
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
import torch
from torch.utils.data import Dataset
from PIL import Image
import pandas as pd
import random
import torchvision.transforms.functional as F
from glob import glob
import torchvision.transforms as transforms
from PIL import ImageEnhance
import h5py

def cv_random_flip(img, label):
    flip_flag = random.randint(0, 1)
    if flip_flag == 1:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
        label = label.transpose(Image.FLIP_LEFT_RIGHT)
    return img, label

def randomCrop(image, label):
    border = 30
    image_width = image.size[0]
    image_height = image.size[1]
    crop_win_width = np.random.randint(image_width - border, image_width)
    crop_win_height = np.random.randint(image_height - border, image_height)
    random_region = (
        (image_width - crop_win_width) >> 1, (image_height - crop_win_height) >> 1, (image_width + crop_win_width) >> 1,
        (image_height + crop_win_height) >> 1)
    return image.crop(random_region), label.crop(random_region)

def randomRotation(image, label):
    mode = Image.BICUBIC
    if random.random() > 0.8:
        random_angle = np.random.randint(-15, 15)
        image = image.rotate(random_angle, mode)
        label = label.rotate(random_angle, mode)
    return image, label


def colorEnhance(image):
    bright_intensity = random.randint(5, 15) / 10.0
    image = ImageEnhance.Brightness(image).enhance(bright_intensity)
    contrast_intensity = random.randint(5, 15) / 10.0
    image = ImageEnhance.Contrast(image).enhance(contrast_intensity)
    color_intensity = random.randint(0, 20) / 10.0
    image = ImageEnhance.Color(image).enhance(color_intensity)
    sharp_intensity = random.randint(0, 30) / 10.0
    image = ImageEnhance.Sharpness(image).enhance(sharp_intensity)
    return image


class CustomDataset(Dataset):
    def __init__(self, data_path , transform = None, mode = 'Training',size=512, fold=0, syn_path=None):
        random.seed(2025)
        print("loading data from the directory :",data_path)
        path=data_path
        # if 'COVID' in data_path or 'covid' in data_path:
        #     images = sorted(glob(os.path.join(path, "images/*.jpg")))
        #     masks = sorted(glob(os.path.join(path, "masks/*.png")))
        #     paired_data = list(zip(images, masks))
        #     random.shuffle(paired_data)
        #     images, masks = zip(*paired_data)
        # else:
        #     images = sorted(glob(os.path.join(path, "images/*.png")))
        #     masks = sorted(glob(os.path.join(path, "masks/*.png")))
        #     paired_data = list(zip(images, masks))
        #     random.shuffle(paired_data)
        #     images, masks = zip(*paired_data)
        
        # 修改为支持多种图片格式
        image_patterns = ["images/*.jpg", "images/*.jpeg", "images/*.png", "images/*.bmp", "images/*.tiff", "images/*.tif"]
        mask_patterns = ["masks/*.jpg", "masks/*.jpeg", "masks/*.png", "masks/*.bmp", "masks/*.tiff", "masks/*.tif"]
        
        images = []
        for pattern in image_patterns:
            images.extend(glob(os.path.join(data_path, pattern)))
        images = sorted(images)
        
        masks = []
        for pattern in mask_patterns:
            masks.extend(glob(os.path.join(data_path, pattern)))
        masks = sorted(masks)
        
        paired_data = list(zip(images, masks))
        random.shuffle(paired_data)
        images, masks = zip(*paired_data)

        fold_size = len(images) // 4
        if mode == 'Training':
            if fold != 3:
                val_image = images[fold*fold_size:(fold+1)*fold_size]
                val_label = masks[fold*fold_size:(fold+1)*fold_size]
            else:
                val_image = images[fold*fold_size:]
                val_label = masks[fold*fold_size:]
            self.name_list = list(filter(lambda x: x not in val_image, images))
            self.label_list = list(filter(lambda x: x not in val_label, masks))
        else:
            if fold != 3:
                self.name_list = images[fold*fold_size:(fold+1)*fold_size]
                self.label_list = masks[fold*fold_size:(fold+1)*fold_size]
            else:
                self.name_list = images[fold*fold_size:]
                self.label_list = masks[fold*fold_size:]
        if syn_path is not None and mode == 'Training':
            syn_images = sorted(glob(os.path.join(syn_path, "images/*.png")))
            syn_masks = sorted(glob(os.path.join(syn_path, "masks/*.png")))
            self.name_list = self.name_list + syn_images
            self.label_list = self.label_list + syn_masks
        # self.name_list = images
        # self.label_list = masks
        print(fold, mode, len(self.name_list), len(self.label_list))
        self.data_path = path
        self.mode = mode
        self.size = size

        self.transform = transform
        if mode != 'Training':
            transform_list = [transforms.ToTensor(), ]
            transform_mask = transforms.Compose(transform_list)
            self.transform_mask = transform_mask

    def __len__(self):
        return len(self.name_list)

    def __getitem__(self, index):
        """Get the images"""
        name = self.name_list[index]
        img_path = os.path.join(name)
        
        mask_name = self.label_list[index]
        msk_path = os.path.join(mask_name)

        img = Image.open(img_path).convert('RGB')
        if self.mode == 'Training':
            mask = Image.open(msk_path).convert('L')#.resize((self.size,self.size),resample=Image.Resampling.NEAREST)
            img, mask = cv_random_flip(img, mask)
            img, mask = randomCrop(img, mask)
            img, mask = randomRotation(img, mask)
            img = colorEnhance(img)
            mask = mask.resize((self.size, self.size),resample=Image.Resampling.NEAREST)
        else:
            mask = Image.open(msk_path)#.convert('L').resize((self.size,self.size),resample=Image.Resampling.NEAREST)

        # if self.mode == 'Training':
        #     label = 0 if self.label_list[index] == 'benign' else 1
        # else:
        #     label = int(self.label_list[index])

        if self.transform:
            # state = torch.get_rng_state()
            img = self.transform(img)
            # torch.set_rng_state(state)
            if self.mode == 'Training':
                mask = self.transform(mask)
            else:
                mask = self.transform_mask(mask)
                # mask = self.transform(mask)

        # return (img, mask, name)
        if self.mode == 'Training':
            return (img, mask)
        else:
            return (img, mask, name)
        
class CustomDatasetTest(CustomDataset):
    def __init__(self, data_path , transform = None, mode = 'Test',size = 256, fold=0):
        random.seed(2025)
        print("loading data from the directory :",data_path)
        # 修改为支持多种图片格式
        image_patterns = ["images/*.jpg", "images/*.jpeg", "images/*.png", "images/*.bmp", "images/*.tiff", "images/*.tif"]
        mask_patterns = ["masks/*.jpg", "masks/*.jpeg", "masks/*.png", "masks/*.bmp", "masks/*.tiff", "masks/*.tif"]
        
        images = []
        for pattern in image_patterns:
            images.extend(glob(os.path.join(data_path, pattern)))
        images = sorted(images)
        
        masks = []
        for pattern in mask_patterns:
            masks.extend(glob(os.path.join(data_path, pattern)))
        masks = sorted(masks)
        
        print(len(images), len(masks))
        paired_data = list(zip(images, masks))
        random.shuffle(paired_data)
        images, masks = zip(*paired_data)

        self.name_list = images
        self.label_list = masks

        print(fold, mode, len(self.name_list), len(self.label_list))
        self.data_path = data_path
        self.mode = mode
        self.size = size

        self.transform = transform
        if mode != 'Training':
            transform_list = [transforms.ToTensor(), ]
            transform_mask = transforms.Compose(transform_list)
            self.transform_mask = transform_mask
        else:
            transform_list = [transforms.Resize((256, 256)), transforms.ToTensor(), ]
            transform_mask = transforms.Compose(transform_list)
            self.transform_mask = transform_mask


class ISICDataset(Dataset):
    def __init__(self, data_path, csv_file, img_folder, transform=None, training=True, flip_p=0.5):
        df = pd.read_csv(os.path.join(data_path, csv_file), encoding='gbk')
        self.img_folder = img_folder
        self.name_list = df.iloc[:, 0].tolist()
        self.label_list = df.iloc[:, 1].tolist()
        self.data_path = data_path
        self.transform = transform
        self.training = training
        self.flip_p = flip_p

    def __len__(self):
        return len(self.name_list)

    def __getitem__(self, index):
        """Get the images"""
        name = self.name_list[index] + '.jpg'
        img_path = os.path.join(self.data_path, self.img_folder, name)

        mask_name = name.split('.')[0] + '_Segmentation.png'
        msk_path = os.path.join(self.data_path, self.img_folder, mask_name)

        img = Image.open(img_path).convert('RGB')
        mask = Image.open(msk_path).convert('L')

        if self.training:
            label = 0 if self.label_list[index] == 'benign' else 1
        else:
            label = int(self.label_list[index])

        if self.transform:
            # save random state so that if more elaborate transforms are used
            # the same transform will be applied to both the mask and the img
            state = torch.get_rng_state()
            img = self.transform(img)
            torch.set_rng_state(state)
            mask = self.transform(mask)
            if random.random() < self.flip_p:
                img = F.vflip(img)
                mask = F.vflip(mask)

        if self.training:
            return (img, mask)
        return (img, mask, label)


class GenericNpyDataset(torch.utils.data.Dataset):
    def __init__(self, directory: str, transform, test_flag: bool = True):
        '''
        Genereic dataset for loading npy files.
        The npy store 3D arrays with the first two dimensions being the image and the third dimension being the channels.
        channel 0 is the image and the other channel is the label.
        '''
        super().__init__()
        self.directory = os.path.expanduser(directory)
        self.transform = transform
        self.test_flag = test_flag
        self.filenames = [x for x in os.listdir(self.directory) if x.endswith('.npy')]

    def __getitem__(self, x: int):
        fname = self.filenames[x]
        npy_img = np.load(os.path.join(self.directory, fname))
        img = npy_img[:, :, :1]
        img = torch.from_numpy(img).permute(2, 0, 1)
        mask = npy_img[:, :, 1:]
        mask = np.where(mask > 0, 1, 0)
        image = img[:, ...]
        mask = torch.from_numpy(mask).permute(2, 0, 1).float()
        if self.transform:
            # save random state so that if more elaborate transforms are used
            # the same transform will be applied to both the mask and the img
            state = torch.get_rng_state()
            image = self.transform(image)
            torch.set_rng_state(state)
            mask = self.transform(mask)
        if self.test_flag:
            return image, mask, fname
        return image, mask

    def __len__(self) -> int:
        return len(self.filenames)

class BTCVDataset(Dataset):
    """
    BTCV数据集类，支持读取训练数据（npz格式）和验证数据（h5格式）
    - 训练数据：所有train_npz目录下的文件
    - 验证数据：所有test_vol_h5目录下的文件
    """
    def __init__(self, data_path, transform=None, mode='Training', size=512):
        """
        Args:
            data_path: 数据集根目录路径，例如 '/home/dut/desk7t/csj/miccai2025/datasets/BTCV'
            transform: 图像变换
            mode: 'Training' 使用train_npz目录，'Val'/'Test' 使用test_vol_h5目录
            size: 图像大小
        """
        random.seed(2025)
        self.data_path = os.path.expanduser(data_path)
        self.transform = transform
        self.mode = mode
        self.size = size
        
        # 根据模式选择数据目录
        if mode == 'Training':
            # 训练模式：使用train_npz目录（2D切片数据）
            data_dir = os.path.join(self.data_path, 'train_npz')
            self.data_type = 'npz'
            self.file_list = sorted([f for f in os.listdir(data_dir) if f.endswith('.npz')])
            self.data_dir = data_dir
        else:
            # 验证/测试模式：使用test_vol_h5目录（3D体积数据）
            data_dir = os.path.join(self.data_path, 'test_vol_h5')
            self.data_type = 'h5'
            self.file_list = sorted([f for f in os.listdir(data_dir) if f.endswith('.h5')])
            self.data_dir = data_dir
            # 对于h5文件，需要预先加载所有slice信息
            self.slices = []
            for fname in self.file_list:
                h5_path = os.path.join(data_dir, fname)
                with h5py.File(h5_path, 'r') as f:
                    num_slices = f['image'].shape[0]
                    for i in range(num_slices):
                        self.slices.append((fname, i))
        
        print(f"BTCV Dataset - Mode: {mode}, Data type: {self.data_type}, "
              f"Files: {len(self.file_list) if self.data_type == 'npz' else len(self.slices)}")
    
    def __len__(self):
        if self.data_type == 'h5':
            return len(self.slices)
        else:
            return len(self.file_list)
    
    def __getitem__(self, index):
        """
        返回图像和标签
        Returns:
            if mode == 'Training': (image, label)
            else: (image, label, filename)
        """
        if self.data_type == 'h5':
            # 从h5文件中读取3D体积的某个slice
            fname, slice_idx = self.slices[index]
            h5_path = os.path.join(self.data_dir, fname)
            with h5py.File(h5_path, 'r') as f:
                image = f['image'][slice_idx]  # (512, 512)
                label = f['label'][slice_idx]  # (512, 512)
            
            # 转换为numpy数组
            image = np.array(image, dtype=np.float32)
            label = np.array(label, dtype=np.int64)
            
            # 归一化图像到[0, 1]
            if image.max() > 1.0:
                image = image / 255.0
            
        else:
            # 从npz文件中读取2D切片
            fname = self.file_list[index]
            npz_path = os.path.join(self.data_dir, fname)
            data = np.load(npz_path)
            image = data['image'].astype(np.float32)
            label = data['label'].astype(np.int64)
            
            # 归一化图像到[0, 1]
            if image.max() > 1.0:
                image = image / 255.0
        
        # 转换为PIL Image以便使用transform
        # 图像转换为RGB格式（单通道复制为3通道）
        image_pil = Image.fromarray((image * 255).astype(np.uint8)).convert('RGB')
        # 标签保持为单通道
        label_pil = Image.fromarray(label.astype(np.uint8)).convert('L')
        
        # 数据增强（仅在训练模式下）
        if self.mode == 'Training':
            image_pil, label_pil = cv_random_flip(image_pil, label_pil)
            image_pil, label_pil = randomCrop(image_pil, label_pil)
            image_pil, label_pil = randomRotation(image_pil, label_pil)
            image_pil = colorEnhance(image_pil)
            # 调整大小
            image_pil = image_pil.resize((self.size, self.size), Image.BILINEAR)
            label_pil = label_pil.resize((self.size, self.size), Image.NEAREST)
        else:
            # 验证/测试模式，只调整大小
            image_pil = image_pil.resize((self.size, self.size), Image.BILINEAR)
            label_pil = label_pil.resize((self.size, self.size), Image.NEAREST)
        
        # 应用transform
        if self.transform:
            state = torch.get_rng_state()
            image_tensor = self.transform(image_pil)
            torch.set_rng_state(state)
            label_tensor = self.transform(label_pil)
        else:
            # 如果没有transform，手动转换为tensor
            image_tensor = transforms.ToTensor()(image_pil)
            label_tensor = transforms.ToTensor()(label_pil)
        
        # 标签需要转换为long类型
        if isinstance(label_tensor, torch.Tensor):
            label_tensor = label_tensor.squeeze(0).long()
        else:
            label_tensor = torch.from_numpy(np.array(label_pil)).long()
        
        if self.mode == 'Training':
            return image_tensor, label_tensor
        else:
            fname_display = fname if self.data_type == 'npz' else f"{fname}_slice{slice_idx}"
            return image_tensor, label_tensor, fname_display