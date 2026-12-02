#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch.optim import Adam
from torch.utils.data import DataLoader

from datasets.processed_datasets import CTCProcessedDataset
from model_factory import build_model
from training.baseline_common import ensure_dir, eval_one_epoch_seg, save_summary, train_one_epoch_seg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default=str(PROJECT_ROOT / "data/processed/segmentation/bbbc039_v1"))
    parser.add_argument("--split_json", type=str, default=str(PROJECT_ROOT / "data/splits/round6/segmentation/five_role_seed6.json"))
    parser.add_argument("--metadata_csv", type=str, default=str(PROJECT_ROOT / "data/metadata/segmentation/bbbc039_v1/five_role_manifest_seed0.csv"))
    parser.add_argument("--out_dir", type=str, default=str(PROJECT_ROOT / "round6结果/training/segmentation"))
    parser.add_argument("--model_name", type=str, default="unet", choices=["unet", "nnunet", "swin_unet", "cellsam",
                                                                           "ud_mamba", "cellpose", "cellpose_sam", "instanseg",
                                                                           ])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--patch_size", type=int, default=256)
    parser.add_argument("--base_channels", type=int, default=32)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    train_ds = CTCProcessedDataset(
        data_root=args.data_root,
        split_json=args.split_json,
        metadata_csv=args.metadata_csv,
        split="train",
        patch_size=args.patch_size,
        training=True,
        seed=args.seed,
    )
    val_ds = CTCProcessedDataset(
        data_root=args.data_root,
        split_json=args.split_json,
        metadata_csv=args.metadata_csv,
        split="val",
        patch_size=args.patch_size,
        training=False,
        seed=args.seed,
        eval_tiling=True,
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = build_model(
        args.model_name,
        in_channels=1,
        out_channels=1,
        base_channels=args.base_channels,
        depth=args.depth,
        img_size=args.patch_size,
    ).to(device)
    optimizer = Adam(model.parameters(), lr=args.lr)

    out_dir = Path(args.out_dir) / f"{args.model_name}_seed{args.seed}_lr{args.lr:g}_bc{args.base_channels}_d{args.depth}"
    ensure_dir(out_dir)

    best_val = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        train_metrics = train_one_epoch_seg(model, train_loader, optimizer, device)
        val_metrics = eval_one_epoch_seg(model, val_loader, device)

        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})
        print(f"[Epoch {epoch}] train_loss={train_metrics['loss']:.4f} train_dice={train_metrics['dice']:.4f} "
              f"val_loss={val_metrics['loss']:.4f} val_dice={val_metrics['dice']:.4f}")

        if val_metrics["dice"] > best_val:
            best_val = val_metrics["dice"]
            torch.save(model.state_dict(), out_dir / "best_model.pt")

    summary = {
        "task": "segmentation",
        "model_name": args.model_name,
        "seed": args.seed,
        "epochs": args.epochs,
        "split_json": args.split_json,
        "data_root": args.data_root,
        "train_images": len(train_ds),
        "validation_tiles": len(val_ds),
        "validation_mode": "full-FOV tile coverage",
        "best_val_dice": best_val,
        "history": history,
    }
    save_summary(out_dir, summary)
    print(f"[DONE] Saved to {out_dir}")


if __name__ == "__main__":
    main()
