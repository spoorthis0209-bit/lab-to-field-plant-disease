"""Step 4: Grad-CAM heatmaps - what does each model look at?

Picks the same set of lab and field images for every model and draws a grid:
  rows    = images (half PlantVillage, half PlantDoc)
  columns = original image, then one heatmap per model
Each heatmap title shows the predicted class; green = correct, red = wrong.

Usage
  python src/gradcam.py --runs cnn_strong_s0 resnet50_strong_s0 vit_strong_s0 --n 6
Writes figures/gradcam_lab.png and figures/gradcam_field.png
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

from classmap import CLASSES
from common import DEVICE, build_model, get_transforms, gradcam_target, img_size, model_name_of

PRETTY = lambda c: c.replace("_", " ")


def load(run, results):
    name = model_name_of(os.path.join(results, run))
    m = build_model(name, pretrained=False).to(DEVICE).eval()
    m.load_state_dict(torch.load(os.path.join(results, run, "model.pt"), map_location=DEVICE))
    layers, reshape = gradcam_target(m, name)
    return m, GradCAM(model=m, target_layers=layers, reshape_transform=reshape), img_size(name)


def pick(df, n, seed):
    """Spread picks over different classes."""
    df = df.sample(frac=1, random_state=seed).drop_duplicates("label")
    return df.head(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--results", default="results")
    ap.add_argument("--figures", default="figures")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    os.makedirs(args.figures, exist_ok=True)

    models = {r: load(r, args.results) for r in args.runs}
    show_tf = get_transforms("eval").transforms[:2]  # resize + center crop at 224, no normalisation

    for split, tag in [("pv_test", "lab"), ("field_test", "field")]:
        df = pick(pd.read_csv(os.path.join(args.cache, "splits", f"{split}.csv")), args.n, args.seed)
        cols = 1 + len(models)
        fig, axes = plt.subplots(len(df), cols, figsize=(2.6 * cols, 2.8 * len(df)))
        axes = np.atleast_2d(axes)
        for i, (_, r) in enumerate(df.iterrows()):
            img = Image.open(os.path.join(args.cache, r["path"])).convert("RGB")
            for t in show_tf:
                img = t(img)
            rgb = np.asarray(img, dtype=np.float32) / 255.0
            src_img = Image.open(os.path.join(args.cache, r["path"])).convert("RGB")
            axes[i, 0].imshow(rgb)
            axes[i, 0].set_title(f"TRUE: {PRETTY(r['class_name'])}", fontsize=8)
            for j, (run, (m, cam, size)) in enumerate(models.items(), start=1):
                x = get_transforms("eval", size)(src_img).unsqueeze(0).to(DEVICE)
                with torch.no_grad():
                    pred = int(m(x).argmax(1))
                heat = cam(input_tensor=x, targets=None)[0]   # explains the predicted class
                if heat.shape != rgb.shape[:2]:               # 100px model -> upscale map to the 224px display
                    heat = np.asarray(Image.fromarray(np.uint8(heat * 255)).resize(rgb.shape[1::-1], Image.BILINEAR)) / 255.0
                axes[i, j].imshow(show_cam_on_image(rgb, heat, use_rgb=True))
                ok = pred == int(r["label"])
                axes[i, j].set_title(f"{model_name_of(os.path.join(args.results, run))}: {PRETTY(CLASSES[pred])}", fontsize=8,
                                     color="green" if ok else "red")
        for a in axes.ravel():
            a.axis("off")
        fig.suptitle(f"Grad-CAM on {'PlantVillage (lab)' if tag == 'lab' else 'PlantDoc (field)'} images",
                     fontsize=12)
        fig.tight_layout()
        path = os.path.join(args.figures, f"gradcam_{tag}.png")
        fig.savefig(path, dpi=130)
        plt.close(fig)
        print("saved", path)


if __name__ == "__main__":
    main()
