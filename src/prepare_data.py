"""Step 1: build the dataset splits and a resized image cache.

What it does
  1. Keeps only the 27 classes shared by PlantVillage and PlantDoc (classmap.py).
  2. Splits PlantVillage per class into train / val / test (70/15/15, fixed seed).
     Optional caps keep training fast on a free Colab GPU - PlantVillage is
     very redundant, so 400 images per class is plenty to reach ~98-99%.
  3. Uses PlantDoc's own train/test folders. PlantDoc is NEVER used to train the
     main models; its train folder is only used by the few-shot fine-tuning
     experiment (finetune_field.py).
  4. Resizes every image so its shorter side is 256 px and saves it as JPEG.
     Decoding small JPEGs is ~5x faster, which matters on Colab's 2 CPU cores.

Output (in --out):
  images/...                 resized images
  splits/pv_train.csv, pv_val.csv, pv_test.csv
  splits/field_train.csv, field_test.csv, field_all.csv
  each CSV has columns: path,label,class_name,source (path is relative to --out)

Usage
  python src/prepare_data.py --plantvillage data/pv/raw/color \
      --plantdoc data/plantdoc --out cache
"""
import argparse
import csv
import hashlib
import os
import random
from concurrent.futures import ThreadPoolExecutor

from PIL import Image, ImageFile

from classmap import CLASS_MAP, CLASS_TO_IDX

ImageFile.LOAD_TRUNCATED_IMAGES = True
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def list_images(folder):
    if not os.path.isdir(folder):
        return []
    return sorted(os.path.join(folder, f) for f in os.listdir(folder)
                  if f.lower().endswith(IMG_EXT))


def resize_save(src, dst, short=256):
    if os.path.exists(dst):
        return True
    try:
        im = Image.open(src).convert("RGB")
        w, h = im.size
        s = short / min(w, h)
        if s < 1:
            im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        im.save(dst, "JPEG", quality=92)
        return True
    except Exception as e:  # corrupt / unreadable file -> skip it
        print(f"  skip {src}: {e}")
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plantvillage", required=True, help="PlantVillage raw/color folder")
    ap.add_argument("--plantdoc", required=True, help="PlantDoc folder with train/ and test/")
    ap.add_argument("--out", default="cache")
    ap.add_argument("--pv-train-cap", type=int, default=400, help="max PV train images per class (0 = all)")
    ap.add_argument("--pv-val-cap", type=int, default=100)
    ap.add_argument("--pv-test-cap", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    rows = {k: [] for k in ["pv_train", "pv_val", "pv_test", "field_train", "field_test"]}

    for cname, (pv_dir, pd_dir) in CLASS_MAP.items():
        label = CLASS_TO_IDX[cname]
        # --- PlantVillage: per-class 70/15/15 split ---
        files = list_images(os.path.join(args.plantvillage, pv_dir))
        rng.shuffle(files)
        n = len(files)
        n_tr, n_va = int(0.70 * n), int(0.15 * n)
        parts = {"pv_train": files[:n_tr], "pv_val": files[n_tr:n_tr + n_va], "pv_test": files[n_tr + n_va:]}
        caps = {"pv_train": args.pv_train_cap, "pv_val": args.pv_val_cap, "pv_test": args.pv_test_cap}
        for split, fl in parts.items():
            if caps[split] > 0:
                fl = fl[:caps[split]]
            for f in fl:
                rows[split].append((f, label, cname, "plantvillage"))
        # --- PlantDoc: keep official train/test ---
        for split in ["train", "test"]:
            for f in list_images(os.path.join(args.plantdoc, split, pd_dir)):
                rows[f"field_{split}"].append((f, label, cname, "plantdoc"))

    # resize + cache all images
    jobs = []
    for split, rs in rows.items():
        new = []
        for src, label, cname, source in rs:
            base = os.path.splitext(os.path.basename(src))[0]
            uid = hashlib.md5(src.encode()).hexdigest()[:8]   # same file name can appear twice in PlantDoc
            dst = os.path.join(args.out, "images", source, cname, f"{base[:60]}_{uid}.jpg")
            new.append([os.path.relpath(dst, args.out), label, cname, source])
            jobs.append((src, dst))
        rows[split] = new
    print(f"Resizing {len(jobs)} images -> {args.out}/images ...")
    with ThreadPoolExecutor(args.workers) as ex:
        ok = list(ex.map(lambda j: resize_save(*j), jobs))
    good = {os.path.relpath(dst, args.out) for (src, dst), k in zip(jobs, ok) if k}

    os.makedirs(os.path.join(args.out, "splits"), exist_ok=True)
    rows["field_all"] = rows["field_train"] + rows["field_test"]
    for split, rs in rows.items():
        rs = [r for r in rs if r[0] in good]
        with open(os.path.join(args.out, "splits", f"{split}.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["path", "label", "class_name", "source"])
            w.writerows(rs)
        print(f"  {split:12s} {len(rs):6d} images, {len({r[1] for r in rs})} classes")


if __name__ == "__main__":
    main()
