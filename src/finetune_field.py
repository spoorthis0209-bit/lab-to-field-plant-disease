"""Advancement 1: close the lab-to-field gap with a few field photos.

Takes a model already trained on PlantVillage (from train.py) and fine-tunes it
on k PlantDoc *train* images per class, then tests on PlantDoc *test* (never
seen) and on PlantVillage test (to check it did not forget the lab data).

To limit forgetting, each fine-tuning batch mixes the k field shots with an
equal number of PlantVillage training images.

Usage
  python src/finetune_field.py --run resnet50_strong_s0 --shots 5 10 25 0
  (shots 0 = use ALL PlantDoc train images)
Writes results/fewshot/<run>_k<k>/metrics.json
"""
import argparse
import os

import pandas as pd
import torch
from torch.utils.data import ConcatDataset

from common import DEVICE, LeafDataset, build_model, evaluate_sets, get_transforms, img_size, model_name_of, save_json, set_seed
from train import train_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="e.g. resnet50_strong_s0")
    ap.add_argument("--shots", type=int, nargs="+", default=[5, 10, 25, 0])
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--results", default="results")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    model_name = model_name_of(os.path.join(args.results, args.run))
    ckpt = os.path.join(args.results, args.run, "model.pt")
    field_train = pd.read_csv(os.path.join(args.cache, "splits", "field_train.csv"))
    pv_train = pd.read_csv(os.path.join(args.cache, "splits", "pv_train.csv"))

    for k in args.shots:
        name = f"{args.run}_k{k if k else 'all'}"
        out = os.path.join(args.results, "fewshot", name)
        if os.path.exists(os.path.join(out, "metrics.json")):
            print(f"[skip] {name}")
            continue
        os.makedirs(out, exist_ok=True)
        set_seed(args.seed)
        shots = field_train if k == 0 else (
            field_train.sample(frac=1, random_state=args.seed).groupby("label").head(k))
        replay = pv_train.sample(min(len(shots), len(pv_train)), random_state=args.seed)
        size = img_size(model_name)
        tf = get_transforms("strong", size)
        train_ds = ConcatDataset([LeafDataset(args.cache, None, tf, df=shots),
                                  LeafDataset(args.cache, None, tf, df=replay)])
        val_ds = LeafDataset(args.cache, "pv_val", get_transforms("eval", size))
        print(f"=== {name}: {len(shots)} field shots + {len(replay)} lab replay images")

        model = build_model(model_name, pretrained=False).to(DEVICE)
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
        # val set is PlantVillage only, so keep the LAST epoch (picking by lab val would favour forgetting less, not field skill)
        train_model(model, train_ds, val_ds, args.epochs, args.lr, args.batch_size, args.workers, keep="last")

        res = evaluate_sets(model, args.cache, ["pv_test", "field_test"], args.batch_size * 2, args.workers, size=size)
        summary = {"run": name, "base_run": args.run, "model": model_name, "shots": k or "all",
                   "n_field_train": len(shots),
                   "lab_acc": res["pv_test"]["accuracy"], "lab_f1": res["pv_test"]["macro_f1"],
                   "field_acc": res["field_test"]["accuracy"], "field_f1": res["field_test"]["macro_f1"],
                   "sets": res}
        save_json(summary, os.path.join(out, "metrics.json"))
        print(f"  k={k or 'all'}: LAB {summary['lab_acc']:.3f}  FIELD {summary['field_acc']:.3f} (F1 {summary['field_f1']:.3f})")


if __name__ == "__main__":
    main()
