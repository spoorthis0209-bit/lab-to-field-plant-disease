"""Step 2: train ONE model on PlantVillage and test it on lab + field images.

The model is chosen using PlantVillage validation accuracy only - PlantDoc is
never looked at during training or model selection, so the field score is an
honest "trained in the lab, used on a farm" number.

Writes to results/<model>_<aug>_s<seed>/:
  metrics.json      lab + field accuracy, macro-F1, generalization gap, history
  model.pt          trained weights
  preds_*.csv       per-image predictions (used for error analysis)

Usage
  python src/train.py --model resnet50 --aug strong --seed 0
  python src/train.py --model cnn --aug basic --seed 1 --epochs 20
  python src/train.py --model undergrad_cnn --aug basic --seed 0     # the 2023 undergrad model
Skips automatically if metrics.json already exists (safe to re-run after a
Colab disconnect).
"""
import argparse
import math
import os
import time

import torch
import torch.nn as nn

from common import (DEFAULTS, DEVICE, LeafDataset, build_model, evaluate_sets, get_transforms, img_size,
                    make_loader, predict, save_json, set_seed)

EVAL_SETS = ["pv_test", "field_test", "field_all"]


def train_model(model, train_ds, val_ds, epochs, lr, batch_size, workers, wd=0.05, log=print, keep="best"):
    """keep='best' restores the epoch with the highest val accuracy; 'last' keeps the final weights."""
    tl = make_loader(train_ds, batch_size, True, workers)
    vl = make_loader(val_ds, batch_size * 2, False, workers)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    total = epochs * len(tl)
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler(enabled=DEVICE == "cuda")
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    best, best_state, hist = -1.0, None, []
    for ep in range(epochs):
        model.train()
        t0, run, seen = time.time(), 0.0, 0
        for x, y in tl:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run += loss.item() * len(y)
            seen += len(y)
        yv, pv, _ = predict(model, vl)
        val_acc = float((yv == pv).mean())
        hist.append({"epoch": ep + 1, "train_loss": run / seen, "val_acc": val_acc, "sec": time.time() - t0})
        log(f"  epoch {ep + 1}/{epochs}  loss {run / seen:.4f}  val_acc {val_acc:.4f}  ({time.time() - t0:.0f}s)")
        if val_acc > best:
            best = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if keep == "best":
        model.load_state_dict(best_state)
    return best, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(DEFAULTS), required=True)
    ap.add_argument("--aug", choices=["basic", "strong"], default="basic")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--results", default="results")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-pretrained", action="store_true", help="(for offline smoke tests)")
    ap.add_argument("--limit", type=int, default=0, help="debug: use only N train/val images")
    args = ap.parse_args()

    cfg = dict(DEFAULTS[args.model])
    for k in ["epochs", "lr", "batch_size"]:
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)

    run = f"{args.model}_{args.aug}_s{args.seed}"
    out = os.path.join(args.results, run)
    if os.path.exists(os.path.join(out, "metrics.json")):
        print(f"[skip] {run} already done")
        return
    os.makedirs(out, exist_ok=True)
    print(f"=== {run}  {cfg}  device={DEVICE}")

    set_seed(args.seed)
    size = img_size(args.model)
    train_ds = LeafDataset(args.cache, "pv_train", get_transforms(args.aug, size))
    val_ds = LeafDataset(args.cache, "pv_val", get_transforms("eval", size))
    if args.limit:
        train_ds.df = train_ds.df.sample(min(args.limit, len(train_ds.df)), random_state=0).reset_index(drop=True)
        val_ds.df = val_ds.df.sample(min(args.limit // 4 + 1, len(val_ds.df)), random_state=0).reset_index(drop=True)

    model = build_model(args.model, pretrained=not args.no_pretrained).to(DEVICE)
    t0 = time.time()
    best_val, hist = train_model(model, train_ds, val_ds, cfg["epochs"], cfg["lr"], cfg["batch_size"], args.workers)
    train_min = (time.time() - t0) / 60

    res = evaluate_sets(model, args.cache, EVAL_SETS, cfg["batch_size"] * 2, args.workers, out_dir=out, size=size)
    lab, field = res["pv_test"], res["field_test"]
    summary = {
        "run": run, "model": args.model, "aug": args.aug, "seed": args.seed, "config": cfg,
        "best_val_acc": best_val, "train_minutes": train_min, "history": hist,
        "lab_acc": lab["accuracy"], "lab_f1": lab["macro_f1"],
        "field_acc": field["accuracy"], "field_f1": field["macro_f1"],
        "field_all_acc": res["field_all"]["accuracy"], "field_all_f1": res["field_all"]["macro_f1"],
        "gap_acc": lab["accuracy"] - field["accuracy"],
        "gap_f1": lab["macro_f1"] - field["macro_f1"],
        "sets": res,
    }
    torch.save(model.state_dict(), os.path.join(out, "model.pt"))
    save_json(summary, os.path.join(out, "metrics.json"))
    print(f"  LAB acc {lab['accuracy']:.3f} F1 {lab['macro_f1']:.3f} | "
          f"FIELD acc {field['accuracy']:.3f} F1 {field['macro_f1']:.3f} | "
          f"FIELD(all) acc {res['field_all']['accuracy']:.3f} | gap {summary['gap_acc'] * 100:.1f} pts")


if __name__ == "__main__":
    main()
