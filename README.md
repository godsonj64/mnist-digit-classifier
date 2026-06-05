# MNIST Digit Classifier

A complete, runnable PyTorch project that trains an image classifier to recognize handwritten digits (0-9) from the classic MNIST-style problem.

## What it does

The model looks at small images of handwritten digits and predicts which digit (0 through 9) each one shows. You can train a transfer-learning **EfficientNet-B0** model (recommended) or a **small CNN from scratch** (baseline).

- **Task:** image classification (10 classes)
- **Dataset format:** image folder (one subfolder per class)
- **Metrics:** accuracy, F1 (macro)
- **Export formats:** ONNX, TorchScript
- **Epochs:** 20 (default)

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Prepare your data (see data/README.md)
#    Place images under data/train/<class>/ and data/val/<class>/

# 3. Train
bash scripts/run_train.sh

# 4. Evaluate
python -m src.evaluate --config configs/default.yaml

# 5. Export to ONNX and TorchScript
python -m src.export --config configs/default.yaml
```

## Configuration

All settings live in `configs/default.yaml`. Set `model.name` to either `efficientnet_b0` (transfer learning, recommended) or `small_cnn` (baseline from scratch).

## Training output

The training loop prints one line per epoch in exactly this format so an automated runner can parse it:

```
epoch 1/20 loss=0.4213 val_acc=0.9123
```

## Docker

```bash
docker build -t mnist-classifier .
docker run --gpus all -v $(pwd)/data:/app/data mnist-classifier
```

## Tests

```bash
pytest tests/
```
