# Dataset loading for ProGAN - handles progressive resolution switching

import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np


# Main dataset class for CelebA-HQ faces
# Can load from a single folder (resizes on the fly) or pre-resized folders like "64x64/"
class CelebAHQDataset(Dataset):

    def __init__(self, data_dir, resolution=4, transform=None):
        self.data_dir = data_dir
        self.resolution = resolution
        self.transform = transform

        # check for pre-resized folder first
        res_folder = os.path.join(data_dir, f"{resolution}x{resolution}")
        if os.path.exists(res_folder):
            self.image_dir = res_folder
            self.pre_resized = True
        else:
            self.image_dir = data_dir
            self.pre_resized = False

        # grab all image files
        self.image_files = []
        valid_extensions = {".jpg", ".jpeg", ".png", ".bmp"}

        for f in os.listdir(self.image_dir):
            ext = os.path.splitext(f)[1].lower()
            if ext in valid_extensions:
                self.image_files.append(f)

        self.image_files.sort()
        print(
            f"Found {len(self.image_files)} images at resolution {resolution}x{resolution}"
        )

    # switch to a different resolution when network grows
    def set_resolution(self, resolution):
        self.resolution = resolution

        res_folder = os.path.join(self.data_dir, f"{resolution}x{resolution}")
        if os.path.exists(res_folder):
            self.image_dir = res_folder
            self.pre_resized = True
        else:
            self.pre_resized = False

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.image_files[idx])
        image = Image.open(img_path).convert("RGB")

        # resize if not pre-resized
        if not self.pre_resized:
            image = image.resize((self.resolution, self.resolution), Image.LANCZOS)

        # convert to tensor and scale to [-1, 1] for GAN
        image = transforms.ToTensor()(image)  # [0, 1]
        image = image * 2 - 1  # [-1, 1]

        if self.transform:
            image = self.transform(image)

        return image


# Manages data loading as we grow the network
# Creates fresh DataLoaders when resolution changes, adjusts batch sizes for VRAM
class ProgressiveDataLoader:

    def __init__(self, data_dir, batch_sizes=None, num_workers=4, horizontal_flip=True):
        self.data_dir = data_dir
        self.num_workers = num_workers

        # default batch sizes - smaller for bigger images to fit in VRAM
        if batch_sizes is None:
            self.batch_sizes = {
                0: 128,  # 4x4
                1: 128,  # 8x8
                2: 128,  # 16x16
                3: 64,  # 32x32
                4: 32,  # 64x64
                5: 16,  # 128x128
                6: 8,  # 256x256
                7: 4,  # 512x512
                8: 2,  # 1024x1024
            }
        else:
            self.batch_sizes = batch_sizes

        # horizontal flip doubles data variety
        self.transform = None
        if horizontal_flip:
            self.transform = transforms.RandomHorizontalFlip(p=0.5)

        self.current_depth = None
        self.current_loader = None
        self.dataset = None

    # get DataLoader for current training stage
    def get_loader(self, depth):
        resolution = 4 * (2**depth)
        batch_size = self.batch_sizes.get(depth, 4)

        if self.current_depth != depth:
            # create new loader for this resolution
            self.dataset = CelebAHQDataset(
                self.data_dir, resolution=resolution, transform=self.transform
            )

            self.current_loader = DataLoader(
                self.dataset,
                batch_size=batch_size,
                shuffle=True,
                num_workers=self.num_workers,
                pin_memory=True,
                drop_last=True,  # drop incomplete batches
            )

            self.current_depth = depth
            print(
                f"Created DataLoader: depth={depth}, resolution={resolution}, "
                f"batch_size={batch_size}"
            )

        return self.current_loader

    def get_batch_size(self, depth):
        return self.batch_sizes.get(depth, 4)


if __name__ == "__main__":
    # quick test - run directly to check if data loads
    import sys

    if len(sys.argv) > 1:
        data_dir = sys.argv[1]

        for depth in range(7):
            res = 4 * (2**depth)
            dataset = CelebAHQDataset(data_dir, resolution=res)
            print(f"Depth {depth}: {len(dataset)} images at {res}x{res}")

            if len(dataset) > 0:
                img = dataset[0]
                print(
                    f"  Image shape: {img.shape}, range: [{img.min():.2f}, {img.max():.2f}]"
                )
    else:
        print("Usage: python dataset.py <data_dir>")
