import argparse

import torch

from src.model import build_model
from src.utils import ensure_dir, get_device, load_config


def export(config_path):
    """Load the trained model and save it in ONNX and TorchScript formats."""
    cfg = load_config(config_path)
    device = get_device(cfg["device"])

    model = build_model(cfg).to(device)
    state = torch.load(cfg["checkpoint"]["path"], map_location=device)
    model.load_state_dict(state)
    model.eval()

    image_size = cfg["data"]["image_size"]
    dummy = torch.randn(1, 3, image_size, image_size, device=device)

    onnx_path = cfg["export"]["onnx_path"]
    ts_path = cfg["export"]["torchscript_path"]
    ensure_dir(onnx_path)
    ensure_dir(ts_path)

    torch.onnx.export(
        model,
        dummy,
        onnx_path,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=cfg["export"]["opset"],
    )
    print(f"Exported ONNX model to {onnx_path}")

    scripted = torch.jit.trace(model, dummy)
    scripted.save(ts_path)
    print(f"Exported TorchScript model to {ts_path}")


def main():
    parser = argparse.ArgumentParser(description="Export the trained model.")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    export(args.config)


if __name__ == "__main__":
    main()
