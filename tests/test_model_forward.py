import torch

from src.model import SmallCNN, build_efficientnet_b0, build_model


def test_small_cnn_forward():
    """The small CNN should output 10 class scores for a batch of 2 images."""
    model = SmallCNN(num_classes=10)
    model.eval()
    x = torch.randn(2, 3, 224, 224)
    out = model(x)
    assert out.shape == (2, 10)


def test_efficientnet_forward():
    """EfficientNet-B0 (no pretrained weights) should output 10 class scores."""
    model = build_efficientnet_b0(num_classes=10, pretrained=False)
    model.eval()
    x = torch.randn(2, 3, 224, 224)
    out = model(x)
    assert out.shape == (2, 10)


def test_build_model_from_cfg():
    """build_model should construct the baseline small CNN from a config dict."""
    cfg = {"model": {"name": "small_cnn", "num_classes": 10, "pretrained": False}}
    model = build_model(cfg)
    model.eval()
    x = torch.randn(1, 3, 224, 224)
    out = model(x)
    assert out.shape == (1, 10)
