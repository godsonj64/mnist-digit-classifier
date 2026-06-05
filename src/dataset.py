import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def _build_transforms(image_size, train):
    """Create the image preprocessing pipeline for either training or validation."""
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    if train:
        return transforms.Compose([
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize((image_size, image_size)),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def build_dataloaders(cfg):
    """Build training and validation DataLoaders from the config."""
    data_cfg = cfg["data"]
    image_size = data_cfg["image_size"]

    train_ds = datasets.ImageFolder(
        data_cfg["train_dir"], transform=_build_transforms(image_size, train=True)
    )
    val_ds = datasets.ImageFolder(
        data_cfg["val_dir"], transform=_build_transforms(image_size, train=False)
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=data_cfg["batch_size"],
        shuffle=True,
        num_workers=data_cfg["num_workers"],
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=data_cfg["batch_size"],
        shuffle=False,
        num_workers=data_cfg["num_workers"],
        pin_memory=True,
    )
    return train_loader, val_loader, train_ds.classes
