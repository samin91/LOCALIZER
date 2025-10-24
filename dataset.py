import os
from PIL import Image
import torch
from torch.utils.data import Dataset

class LeafDataset(Dataset):
    def __init__(self, img_dir, transform=None):
        self.samples = []
        self.transform = transform
        self.classes = ['Rust', 'Healthy']

        for label, cls in enumerate(self.classes):
            cls_dir = os.path.join(img_dir, cls)
            for fname in os.listdir(cls_dir):
                if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.samples.append((os.path.join(cls_dir, fname), label))

    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")

        if self.transform:
            image = self.transform(image)
        return image, label