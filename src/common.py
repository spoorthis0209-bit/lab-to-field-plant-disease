"""Shared building blocks: dataset, augmentations, models, evaluation."""
import json
import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from classmap import CLASSES, NUM_CLASSES

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------- utilities
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


# ------------------------------------------------------------------- dataset
class LeafDataset(Dataset):
    """Reads one of the split CSVs written by prepare_data.py."""

    def __init__(self, cache_dir, split, transform, df=None):
        self.root = cache_dir
        self.df = df if df is not None else pd.read_csv(os.path.join(cache_dir, "splits", f"{split}.csv"))
        self.df = self.df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(os.path.join(self.root, r["path"])).convert("RGB")
        return self.transform(img), int(r["label"])


# ------------------------------------------------------------- augmentation
def get_transforms(kind, size=224):
    """kind: 'basic' | 'strong' | 'eval'.

    basic  = what most PlantVillage papers use (random crop + flip).
    strong = tries to simulate field conditions: tighter crops (partial leaves),
             random lighting/colour, blur (out-of-focus phone photos), rotations
             and occlusion (RandomErasing ~ other leaves / fingers in the way).
    """
    norm = [T.ToTensor(), T.Normalize(MEAN, STD)]
    if kind == "eval":
        return T.Compose([T.Resize(round(size * 256 / 224)), T.CenterCrop(size), *norm])
    if kind == "basic":
        return T.Compose([T.RandomResizedCrop(size, scale=(0.8, 1.0)), T.RandomHorizontalFlip(), *norm])
    if kind == "strong":
        return T.Compose([
            T.RandomResizedCrop(size, scale=(0.3, 1.0)),
            T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
            T.TrivialAugmentWide(),                       # rotation, colour, contrast, sharpness, ...
            T.ColorJitter(0.4, 0.4, 0.4, 0.05),
            T.RandomApply([T.GaussianBlur(9, sigma=(0.1, 3.0))], p=0.3),
            *norm,
            T.RandomErasing(p=0.25, scale=(0.02, 0.2)),
        ])
    raise ValueError(kind)


def make_loader(ds, batch_size, shuffle, workers):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      pin_memory=DEVICE == "cuda", drop_last=False,
                      persistent_workers=workers > 0)


# -------------------------------------------------------------------- models
class SmallCNN(nn.Module):
    """A plain 4-block CNN trained from scratch (the 'no pretraining' baseline)."""

    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.MaxPool2d(2))

        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.head(self.features(x))


class UndergradCNN(nn.Module):
    """PyTorch re-implementation of Spoorthi's undergrad Keras model
    (github.com/sakshyapoovamma/Plant-Disease-Detection, 2023).

    Same layers in the same order as the original Keras Sequential model:
    100x100 input, Conv-ReLU-BN blocks, Dense(1024), dropout.
    Fixes from the original: softmax cross-entropy instead of
    binary_crossentropy, and consistent input normalisation.
    """

    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()

        def crb(cin, cout):  # Keras order: Conv -> ReLU -> BatchNorm
            return [nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(inplace=True), nn.BatchNorm2d(cout)]

        self.features = nn.Sequential(
            *crb(3, 32), nn.MaxPool2d(3), nn.Dropout(0.25),                       # 100 -> 33
            *crb(32, 64), *crb(64, 64), *crb(64, 64), nn.MaxPool2d(2), nn.Dropout(0.25),  # 33 -> 16
            *crb(64, 128), *crb(128, 128),
        )
        self.pool = nn.Sequential(nn.MaxPool2d(2), nn.Dropout(0.25))           # 16 -> 8
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * 8 * 8, 1024), nn.ReLU(inplace=True),
            nn.BatchNorm1d(1024), nn.Dropout(0.5), nn.Linear(1024, num_classes))

    def forward(self, x):
        return self.head(self.pool(self.features(x)))


TIMM_NAMES = {
    "resnet50": "resnet50.a1_in1k",
    "vit": "vit_small_patch16_224.augreg_in21k_ft_in1k",       # ViT-S/16, fits T4 time budget
    "vit_base": "vit_base_patch16_224.augreg2_in21k_ft_in1k",  # optional, ~3x slower
}

# sensible defaults per model (can be overridden on the command line)
DEFAULTS = {
    "undergrad_cnn": dict(lr=1e-3, epochs=15, batch_size=32),
    "cnn":      dict(lr=1e-3, epochs=15, batch_size=64),
    "resnet50": dict(lr=3e-4, epochs=6,  batch_size=64),
    "vit":      dict(lr=1e-4, epochs=6,  batch_size=64),
    "vit_base": dict(lr=5e-5, epochs=6,  batch_size=32),
}


IMG_SIZE = {"undergrad_cnn": 100}   # everything else uses 224


def img_size(name):
    return IMG_SIZE.get(name, 224)


def build_model(name, pretrained=True, num_classes=NUM_CLASSES):
    if name == "undergrad_cnn":
        return UndergradCNN(num_classes)
    if name == "cnn":
        return SmallCNN(num_classes)
    import timm
    return timm.create_model(TIMM_NAMES[name], pretrained=pretrained, num_classes=num_classes)


def model_name_of(run_dir):
    """Architecture name of a finished run (read from its metrics.json)."""
    p = os.path.join(run_dir, "metrics.json")
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)["model"]
    base = os.path.basename(os.path.normpath(run_dir))
    return "vit_base" if base.startswith("vit_base") else base.split("_")[0]


def gradcam_target(model, name):
    """Layer + reshape function used by Grad-CAM for each architecture."""
    if name == "undergrad_cnn":
        return [model.features[-1]], None                # last conv block (BN output, before pooling)
    if name == "cnn":
        return [model.features[-1][-2]], None            # last ReLU before the final pooling
    if name == "resnet50":
        return [model.layer4[-1]], None
    if name.startswith("vit"):
        def reshape(t, h=14, w=14):                       # drop CLS token, tokens -> 2D map
            t = t[:, 1:, :].reshape(t.size(0), h, w, t.size(2))
            return t.permute(0, 3, 1, 2)
        return [model.blocks[-1].norm1], reshape
    raise ValueError(name)


# ---------------------------------------------------------------- evaluation
@torch.no_grad()
def predict(model, loader):
    model.eval()
    ys, ps, probs = [], [], []
    for x, y in loader:
        with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
            out = model(x.to(DEVICE, non_blocking=True))
        pr = out.float().softmax(1).cpu()
        ys.append(y)
        ps.append(pr.argmax(1))
        probs.append(pr.max(1).values)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy(), torch.cat(probs).numpy()


def metrics(y, p):
    present = sorted(set(y.tolist()))  # macro-F1 over classes that appear in this set
    per_f1 = f1_score(y, p, labels=present, average=None, zero_division=0)
    return {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, labels=present, average="macro", zero_division=0)),
        "per_class_f1": {CLASSES[c]: float(f) for c, f in zip(present, per_f1)},
        "confusion": confusion_matrix(y, p, labels=list(range(NUM_CLASSES))).tolist(),
    }


def evaluate_sets(model, cache_dir, sets, batch_size, workers, out_dir=None, size=224):
    """Evaluate on several splits; optionally save per-image predictions."""
    tf = get_transforms("eval", size)
    res = {}
    for s in sets:
        ds = LeafDataset(cache_dir, s, tf)
        y, p, conf = predict(model, make_loader(ds, batch_size, False, workers))
        res[s] = metrics(y, p)
        if out_dir:
            df = ds.df.copy()
            df["pred"] = p
            df["pred_name"] = [CLASSES[i] for i in p]
            df["confidence"] = conf
            df.to_csv(os.path.join(out_dir, f"preds_{s}.csv"), index=False)
    return res
