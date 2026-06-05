import argparse

import torch
from sklearn.metrics import accuracy_score, f1_score

from src.dataset import build_dataloaders
from src.model import build_model
from src.utils import get_device, load_config


def evaluate(config_path):
    """Load the best checkpoint and compute accuracy and macro F1 on validation data."""
    cfg = load_config(config_path)
    device = get_device(cfg["device"])

    _, val_loader, _ = build_dataloaders(cfg)
    model = build_model(cfg).to(device)
    state = torch.load(cfg["checkpoint"]["path"], map_location=device)
    model.load_state_dict(state)
    model.eval()

    all_preds = []
    all_labels = []
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.numpy().tolist())

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro")
    print(f"accuracy={acc:.4f} f1={f1:.4f}")
    return {"accuracy": acc, "f1": f1}


def main():
    parser = argparse.ArgumentParser(description="Evaluate the trained classifier.")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    evaluate(args.config)


if __name__ == "__main__":
    main()
