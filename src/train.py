import argparse

import torch
import torch.nn as nn

from src.dataset import build_dataloaders
from src.model import build_model
from src.utils import ensure_dir, get_device, load_config, set_seed


def _build_optimizer(cfg, model):
    """Create the optimizer from the config."""
    train_cfg = cfg["train"]
    if train_cfg["optimizer"] == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=train_cfg["lr"],
            weight_decay=train_cfg["weight_decay"],
        )
    return torch.optim.SGD(
        model.parameters(),
        lr=train_cfg["lr"],
        momentum=0.9,
        weight_decay=train_cfg["weight_decay"],
    )


def evaluate_accuracy(model, loader, device):
    """Compute classification accuracy over a data loader."""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct / total if total > 0 else 0.0


def train(config_path):
    """Full training routine: load data, train for N epochs, save the best model."""
    cfg = load_config(config_path)
    set_seed(cfg["seed"])
    device = get_device(cfg["device"])

    train_loader, val_loader, _ = build_dataloaders(cfg)
    model = build_model(cfg).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = _build_optimizer(cfg, model)

    epochs = cfg["train"]["epochs"]
    ckpt_path = cfg["checkpoint"]["path"]
    ensure_dir(ckpt_path)

    best_acc = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            n_batches += 1

        avg_loss = running_loss / n_batches if n_batches > 0 else 0.0
        val_acc = evaluate_accuracy(model, val_loader, device)

        print(f"epoch {epoch}/{epochs} loss={avg_loss:.4f} val_acc={val_acc:.4f}")

        if val_acc >= best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), ckpt_path)

    return best_acc


def main():
    parser = argparse.ArgumentParser(description="Train the MNIST digit classifier.")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    train(args.config)


if __name__ == "__main__":
    main()
