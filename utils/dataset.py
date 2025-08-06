# utils/dataset.py
import os
import cv2
import torch
import pandas as pd
from torch.utils.data import Dataset
import numpy as np

class FetalHeadDataset(Dataset):
    def __init__(self, csv_path, images_dir, transform=None):
        self.data = pd.read_csv(csv_path)
        self.images_dir = images_dir
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        filename = row['filename']
        pixel_size = row['pixel_size(mm)']
        hc_gt = row['head_circumference(mm)']

        image_path = os.path.join(self.images_dir, filename)
        mask_path = os.path.join(self.images_dir, filename.replace('.png', '_Annotation.png'))

        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        # Resize both to the same shape (e.g., 512x512)
        target_size = (512, 512)
        image = cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, target_size, interpolation=cv2.INTER_NEAREST)

        image = image.astype(np.float32) / 255.0
        mask = (mask > 127).astype(np.float32)

        image = np.expand_dims(image, axis=0)
        mask = np.expand_dims(mask, axis=0)

        return {
            'image': torch.tensor(image, dtype=torch.float32),
            'mask': torch.tensor(mask, dtype=torch.float32),
            'pixel_size': pixel_size,
            'filename': filename,
            'hc_gt': hc_gt
        }
