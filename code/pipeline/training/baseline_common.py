#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import torch
from torch import nn


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def dice_score_from_logits(logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5, eps: float = 1e-6) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    preds = (probs >= threshold).float()
    targets = targets.float()
    intersection = (preds * targets).sum(dim=(-2, -1))
    union = preds.sum(dim=(-2, -1)) + targets.sum(dim=(-2, -1))
    dice = (2 * intersection + eps) / (union + eps)
    return dice.mean()


def mse_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    preds = torch.sigmoid(logits)
    return nn.functional.mse_loss(preds, targets)


def l1_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    preds = torch.sigmoid(logits)
    return nn.functional.l1_loss(preds, targets)


def psnr_from_logits(logits: torch.Tensor, targets: torch.Tensor, max_val: float = 1.0) -> torch.Tensor:
    mse = mse_from_logits(logits, targets).clamp_min(1e-10)
    return 10.0 * torch.log10(torch.tensor(max_val ** 2, device=logits.device) / mse)

# debug
# print("DEBUG baseline_common file:", __file__)

def train_one_epoch_seg(model, loader, optimizer, device) -> Dict[str, float]:
    model.train()
    loss_sum = 0.0
    dice_sum = 0.0
    n = 0

    for batch in loader:
        x = batch["inputs"]["image"].to(device)
        y = batch["targets"]["mask"].float().unsqueeze(1).to(device)

        out = model(x)
        logits = out["logits"]

        bce = nn.functional.binary_cross_entropy_with_logits(logits, y)
        loss = bce

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        bs = x.size(0)
        loss_sum += float(loss.item()) * bs
        dice_sum += float(dice_score_from_logits(logits.detach(), y).item()) * bs
        n += bs

        # debug
        # print("DEBUG bce:", bce.item())
        # print("DEBUG logits min/max:", logits.min().item(), logits.max().item())
        # print("DEBUG y min/max:", y.min().item(), y.max().item())

    return {"loss": loss_sum / max(n, 1), "dice": dice_sum / max(n, 1)}


@torch.no_grad()
def eval_one_epoch_seg(model, loader, device) -> Dict[str, float]:
    model.eval()
    loss_sum = 0.0
    dice_sum = 0.0
    n = 0

    for batch in loader:
        x = batch["inputs"]["image"].to(device)
        y = batch["targets"]["mask"].float().unsqueeze(1).to(device)

        logits = model(x)["logits"]
        loss = nn.functional.binary_cross_entropy_with_logits(logits, y)

        bs = x.size(0)
        loss_sum += float(loss.item()) * bs
        dice_sum += float(dice_score_from_logits(logits, y).item()) * bs
        n += bs

    return {"loss": loss_sum / max(n, 1), "dice": dice_sum / max(n, 1)}


def train_one_epoch_image(model, loader, optimizer, device) -> Dict[str, float]:
    model.train()
    loss_sum = 0.0
    l1_sum = 0.0
    mse_sum = 0.0
    psnr_sum = 0.0
    n = 0

    for batch in loader:
        x = batch["inputs"]["image"].to(device)
        y = batch["targets"]["image"].to(device)

        logits = model(x)["logits"]
        l1 = l1_from_logits(logits, y)
        mse = mse_from_logits(logits, y)
        loss = l1 + 0.5 * mse

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        bs = x.size(0)
        loss_sum += float(loss.item()) * bs
        l1_sum += float(l1.item()) * bs
        mse_sum += float(mse.item()) * bs
        psnr_sum += float(psnr_from_logits(logits.detach(), y).item()) * bs
        n += bs

    return {
        "loss": loss_sum / max(n, 1),
        "l1": l1_sum / max(n, 1),
        "mse": mse_sum / max(n, 1),
        "psnr": psnr_sum / max(n, 1),
    }


@torch.no_grad()
def eval_one_epoch_image(model, loader, device) -> Dict[str, float]:
    model.eval()
    loss_sum = 0.0
    l1_sum = 0.0
    mse_sum = 0.0
    psnr_sum = 0.0
    n = 0

    for batch in loader:
        x = batch["inputs"]["image"].to(device)
        y = batch["targets"]["image"].to(device)

        logits = model(x)["logits"]
        l1 = l1_from_logits(logits, y)
        mse = mse_from_logits(logits, y)
        loss = l1 + 0.5 * mse

        bs = x.size(0)
        loss_sum += float(loss.item()) * bs
        l1_sum += float(l1.item()) * bs
        mse_sum += float(mse.item()) * bs
        psnr_sum += float(psnr_from_logits(logits, y).item()) * bs
        n += bs

    return {
        "loss": loss_sum / max(n, 1),
        "l1": l1_sum / max(n, 1),
        "mse": mse_sum / max(n, 1),
        "psnr": psnr_sum / max(n, 1),
    }


def save_summary(out_dir: Path, summary: Dict) -> None:
    ensure_dir(out_dir)
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
