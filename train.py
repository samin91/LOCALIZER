import torch

def train_model(model, dataloader, optimizer, criterion, device):
    model.train()
    for imgs, _ in dataloader:
        imgs = imgs.to(device)
        feats = model(imgs)
        # Example: contrastive or autoencoder loss here
        loss = criterion(feats)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()