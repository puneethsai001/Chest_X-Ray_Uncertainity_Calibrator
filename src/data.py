"""Shared data code: corrupted-data location and the image transform.

Set the env var MEDMNISTC_DIR to the folder holding the MedMNIST-C PneumoniaMNIST
.npz files (one per corruption type). Defaults to <repo>/data/medmnist_c.
"""
import os
from pathlib import Path

from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
CORRUPTED_DIR = Path(os.environ.get("MEDMNISTC_DIR", ROOT / "data" / "medmnist_c"))

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transform(img_size=224, train=False):
    """Resize if needed (299 for Inception v3), grayscale -> 3 channels, ImageNet normalization.

    train=True adds light augmentation (horizontal flip, rotation up to 10 degrees).
    Use train=False for validation, test and corrupted images.
    """
    steps = []
    if img_size != 224:
        steps.append(transforms.Resize((img_size, img_size)))
    if train:
        steps += [transforms.RandomHorizontalFlip(p=0.5), transforms.RandomRotation(degrees=10)]
    steps += [
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    return transforms.Compose(steps)
