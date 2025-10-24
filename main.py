import os
import torch
import torchvision
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from dataset import LeafDataset
from torch.utils.data import DataLoader
import torch.optim as optim
from model.resnet import get_resnet_model
from train import train_model

def main():
    # Device
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Define path and transforms 
    Root = "/Users/samin91/Desktop/Projects/Localizer/Data"

    # Define image transformations
    transform = transforms.Compose([
        transforms.Resize((224, 224)),  # or any size your model expects
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225])
    ])

    # Datasets and dataloaders
    train_dataset = LeafDataset(os.join(Root,'Train'), transforms)
    val_dataset = LeafDataset(os.join(Root,'Validation'), transforms)
    test_dataset = LeafDataset(os.join(Root,'Test'), transforms)

   
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4)
    val_loader   = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=4)
    test_loader  = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=4)

    # Model
    model = get_resnet_model(arch="resnet34", pretrained=True, num_classes=2)

    # train
    epochs = 100
    for i in len(epochs):
        train_model()

if __name__ == "__main__":
    main()

