# Data format

This project uses the **image folder** format. Organize your images into one subfolder per class, with separate `train` and `val` splits.

```
data/
  train/
    0/
      img001.png
      img002.png
    1/
      ...
    ...
    9/
  val/
    0/
    1/
    ...
    9/
```

- Each digit class (0-9) gets its own folder named after the class.
- Images can be PNG/JPG; they can be grayscale or RGB (the loader converts everything to 3-channel RGB).
- The folder names become the class labels, sorted alphabetically.

## Getting MNIST as image folders

If you have the standard MNIST dataset, you can export it to this layout using torchvision and Pillow. A short snippet:

```python
import os
from torchvision.datasets import MNIST

for split, train_flag in [("train", True), ("val", False)]:
    ds = MNIST(root="_raw", train=train_flag, download=True)
    for i, (img, label) in enumerate(ds):
        d = f"data/{split}/{label}"
        os.makedirs(d, exist_ok=True)
        img.save(f"{d}/{i}.png")
```
