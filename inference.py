import torch
from utils.visualization import plot_segmentation

def run_inference(model, dataloader, clustering_fn, device):
    model.eval()
    with torch.no_grad():
        for imgs, _ in dataloader:
            imgs = imgs.to(device)
            features = model(imgs)
            masks = clustering_fn(features)
            plot_segmentation(imgs, masks)
