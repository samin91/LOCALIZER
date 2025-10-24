import torch
import torch.nn as nn
from torchvision import models

def get_resnet_model(arch="resnet34", pretrained=True, num_classes=2):
    """
    Load a pretrained ResNet, remove the original classifier,
    and replace it with one for binary classification.
    """
    # Load backbone
    backbone_fn = getattr(models, arch)
    weights = "DEFAULT" if pretrained else None
    model = backbone_fn(weights=weights)

    # Replace final fully-connected layer
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    return model

