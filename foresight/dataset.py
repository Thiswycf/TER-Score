# Copyright 2021 Samsung Electronics Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     ____://___.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# =============================================================================

from torch.utils.data import DataLoader
import torchvision.datasets as dset
from torchvision.datasets import MNIST, CIFAR10, CIFAR100, SVHN
from torchvision.transforms import Compose, ToTensor, Normalize
from torchvision import transforms

from .imagenet16 import *

import numpy as np
import torch
from torchvision import transforms

class Cutout(object):
    """在 tensor 图像上随机挖 n_holes 个 size x size 的"孔"""
    def __init__(self, n_holes=1, length=16):
        self.n_holes = n_holes
        self.length = length

    def __call__(self, img: torch.Tensor):
        """
        img: Tensor, shape (C, H, W), 取值范围 [0,1]
        """
        c, h, w = img.shape
        mask = np.ones((h, w), np.float32)

        for _ in range(self.n_holes):
            y = np.random.randint(h)
            x = np.random.randint(w)

            y1 = np.clip(y - self.length // 2, 0, h)
            y2 = np.clip(y + self.length // 2, 0, h)
            x1 = np.clip(x - self.length // 2, 0, w)
            x2 = np.clip(x + self.length // 2, 0, w)

            mask[y1: y2, x1: x2] = 0.

        mask = torch.from_numpy(mask).expand_as(img)
        img = img * mask

        return img

import os
import scipy.io
from torch.utils.data import Dataset, DataLoader
from PIL import Image

def load_imagenet_meta(meta_path):
    meta = scipy.io.loadmat(meta_path)
    synsets = meta['synsets'].squeeze()
    # 构造两个映射：wnid到idx，以及idx到name
    wnid_to_idx = {synsets[i][1][0]: i for i in range(1000)}
    idx_to_name = [synsets[i][2][0] for i in range(1000)]
    return wnid_to_idx, idx_to_name

class ImageNetTrainDataset(Dataset):
    def __init__(self, train_dir, wnid_to_idx, idx_to_name=None, transform=None, return_pair=True):
        """
        初始化ImageNet训练集数据集
        
        Args:
            train_dir: 训练集目录路径
            wnid_to_idx: synset ID到标签索引的映射字典
            idx_to_name: 标签索引到类别名称的映射列表（可选）
            transform: 图像转换操作
            return_pair: 是否只返回图像和标签对
        """
        self.train_dir = train_dir
        self.transform = transform
        self.wnid_to_idx = wnid_to_idx
        self.idx_to_name = idx_to_name
        self.return_pair = return_pair
        
        # 获取所有类别文件夹（每个文件夹名就是一个synset ID）
        self.classes = sorted(os.listdir(train_dir))
        
        # 构建图像路径和标签列表
        self.images = []
        self.labels = []
        
        for class_name in self.classes:
            class_dir = os.path.join(train_dir, class_name)
            if not os.path.isdir(class_dir):
                continue
                
            # 使用wnid_to_idx获取正确的标签索引
            label = self.wnid_to_idx[class_name]
            
            for img_name in os.listdir(class_dir):
                if img_name.endswith('.JPEG'):
                    self.images.append(os.path.join(class_dir, img_name))
                    self.labels.append(label)
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        image = Image.open(img_path).convert('RGB')
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
            
        # 返回：image, 整数标签, synset ID, （可选）类别名称
        if self.return_pair:
            return image, label
        elif self.idx_to_name is not None:
            return image, label, self.idx_to_name[label]
        else:
            return image, label

class ImageNetValDataset(Dataset):
    def __init__(self, val_dir, val_labels_txt, wnid_to_idx, idx_to_name=None, transform=None, return_pair=True):
        """
        初始化ImageNet验证集数据集
        
        Args:
            val_dir: 验证集目录路径
            val_labels_txt: 验证集标签文件路径
            wnid_to_idx: synset ID到标签索引的映射字典
            idx_to_name: 标签索引到类别名称的映射列表（可选）
            transform: 图像转换操作
            return_pair: 是否只返回图像和标签对
        """
        self.val_dir = val_dir
        self.transform = transform
        self.wnid_to_idx = wnid_to_idx
        self.idx_to_name = idx_to_name
        self.return_pair = return_pair

        # 读取所有验证集图像文件
        self.image_files = sorted(f for f in os.listdir(val_dir) if f.endswith('.JPEG'))
        
        # 读取验证集标签文件
        with open(val_labels_txt) as f:
            # 读取原始标签（1-1000）并转换为0-999
            self.labels = [int(line.strip()) - 1 for line in f]

        assert len(self.image_files) == len(self.labels), \
            f"图像数量 ({len(self.image_files)}) 与标签数量 ({len(self.labels)}) 不匹配！"

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = os.path.join(self.val_dir, self.image_files[idx])
        image = Image.open(img_path).convert('RGB')
        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)

        # 返回：image, 整数标签, synset ID, （可选）类别名称
        if self.return_pair:
            return image, label
        elif self.idx_to_name is not None:
            return image, label, self.idx_to_name[label]
        else:
            return image, label

def get_dataloaders(train_batch_size, test_batch_size, dataset, num_workers, resize=None, datadir='/home/usr_name/data'):

    if 'ImageNet16' in dataset:
        mean = [x / 255 for x in [122.68, 116.66, 104.01]]
        std  = [x / 255 for x in [63.22,  61.26 , 65.09]]
        size, pad = 16, 2
    elif 'cifar10' in dataset:
        mean = (0.4914, 0.4822, 0.4465)
        std = (0.2470, 0.2435, 0.2616)
        size, pad = 32, 4
    elif 'cifar100' in dataset:
        mean = (0.5071, 0.4867, 0.4408)
        std = (0.2675, 0.2565, 0.2761)
        size, pad = 32, 4
    elif 'svhn' in dataset:
        mean = (0.5, 0.5, 0.5)
        std = (0.5, 0.5, 0.5)
        size, pad = 32, 0
    elif dataset == 'ImageNet1k':
        from .h5py_dataset import H5Dataset
        size, pad = 224,2
        mean = (0.485, 0.456, 0.406)
        std  = (0.229, 0.224, 0.225)
        #resize = 256

    if resize is None:
        resize = size

    if dataset != 'ImageNet1k':
        train_transform = transforms.Compose([
            transforms.RandomCrop(size, padding=pad),
            transforms.Resize(resize),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            Cutout(n_holes=1, length=size//2),
            transforms.Normalize(mean,std),
        ])

        test_transform = transforms.Compose([
            transforms.Resize(resize),
            transforms.ToTensor(),
            transforms.Normalize(mean,std),
        ])
    else:
        train_transform = transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(
                brightness=0.4,
                contrast=0.4,
                saturation=0.4,
                hue=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean,std),
        ])

        test_transform = transforms.Compose([
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean,std),
        ])


    datadir += f'/{dataset}'
    if dataset == 'cifar10':
        train_dataset = CIFAR10(datadir, True, train_transform, download=True)
        test_dataset = CIFAR10(datadir, False, test_transform, download=True)
    elif dataset == 'cifar100':
        train_dataset = CIFAR100(datadir, True, train_transform, download=True)
        test_dataset = CIFAR100(datadir, False, test_transform, download=True)
    elif dataset == 'svhn':
        train_dataset = SVHN(datadir, split='train', transform=train_transform, download=True)
        test_dataset = SVHN(datadir, split='test', transform=test_transform, download=True)
    elif dataset == 'ImageNet16-120':
        train_dataset = ImageNet16(os.path.join(datadir, 'ImageNet16'), True , train_transform, 120)
        test_dataset  = ImageNet16(os.path.join(datadir, 'ImageNet16'), False, test_transform , 120)
    elif dataset == 'ImageNet1k':
        train_dataset = H5Dataset(os.path.join(datadir, 'train-256.h5'), transform=train_transform)
        test_dataset  = H5Dataset(os.path.join(datadir, 'val-256.h5'),   transform=test_transform)


        # size, pad = 224, 2
        # mean = (0.485, 0.456, 0.406)
        # std = (0.229, 0.224, 0.225)
        
        # # 加载ImageNet元数据
        # wnid_to_idx, idx_to_name = load_imagenet_meta(os.path.join(datadir, 'meta.mat'))
        
        # train_dataset = ImageNetTrainDataset(
        #     train_dir=os.path.join(datadir, 'train'),
        #     wnid_to_idx=wnid_to_idx,
        #     idx_to_name=idx_to_name,
        #     transform=train_transform,
        #     return_pair=True)
            
        # test_dataset = ImageNetValDataset(
        #     val_dir=os.path.join(datadir, 'org_val'),
        #     val_labels_txt=os.path.join(datadir, 'ILSVRC2012_validation_ground_truth.txt'),
        #     wnid_to_idx=wnid_to_idx,
        #     idx_to_name=idx_to_name,
        #     transform=test_transform,
        #     return_pair=True)
        


        # # 使用ImageFolder加载数据集
        # train_dataset = dset.ImageFolder(
        #     root=os.path.join(datadir, 'train'),
        #     transform=train_transform
        # )
        
        # test_dataset = dset.ImageFolder(
        #     root=os.path.join(datadir, 'val'),
        #     transform=test_transform
        # )
        
    else:
        raise ValueError('There are no more cifars or imagenets.')

    train_loader = DataLoader(
        train_dataset,
        train_batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True)
    test_loader = DataLoader(
        test_dataset,
        test_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True)

    return train_loader, test_loader


def get_mnist_dataloaders(train_batch_size, val_batch_size, num_workers):

    data_transform = Compose([transforms.ToTensor()])

    # Normalise? transforms.Normalize((0.1307,), (0.3081,))

    train_dataset = MNIST('/home/usr_name/data/', True, data_transform, download=True)
    test_dataset = MNIST('/home/usr_name/data/', False, data_transform, download=True)

    train_loader = DataLoader(
        train_dataset,
        train_batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True)
    test_loader = DataLoader(
        test_dataset,
        val_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True)

    return train_loader, test_loader

