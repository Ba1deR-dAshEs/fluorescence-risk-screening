#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Segmentation risk definitions for uncertainty -> risk aggregation.

Includes:
- uncertainty sources:
    - entropy
    - prob_var
- risk aggregations:
    - naive_mean
    - foreground_mean
    - topk_mean
    - boundary_mean
    - foreground_topk
    - boundary_topk
    - mixed_topk_boundary
    - boosted_boundary_topk
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt


def segmentation_uncertainty_from_prob(prob: np.ndarray, mode: str) -> np.ndarray:
    prob = prob.astype(np.float32)

    if mode == "prob_var":
        return 4.0 * prob * (1.0 - prob)

    if mode == "entropy":
        p = np.clip(prob, 1e-6, 1.0 - 1e-6)
        return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p)).astype(np.float32)

    raise ValueError(f"Unsupported uncertainty mode: {mode}")


def risk_naive_mean(unc_map: np.ndarray) -> float:
    return float(unc_map.mean())


def risk_foreground_mean(unc_map: np.ndarray, pred_mask: np.ndarray) -> float:
    fg = pred_mask > 0
    if fg.sum() == 0:
        return float(unc_map.mean())
    return float(unc_map[fg].mean())


def _topk_mean_from_values(values: np.ndarray, topk_ratio: float = 0.1) -> float:
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    if values.size == 0:
        return float("nan")
    k = max(1, int(round(values.size * topk_ratio)))
    idx = np.argpartition(values, -k)[-k:]
    return float(values[idx].mean())


def risk_topk_mean(unc_map: np.ndarray, topk_ratio: float = 0.1) -> float:
    return _topk_mean_from_values(unc_map, topk_ratio=topk_ratio)


def make_boundary_band(mask: np.ndarray, width: int = 3) -> np.ndarray:
    mask = mask > 0
    dil = binary_dilation(mask, iterations=width)
    ero = binary_erosion(mask, iterations=width)
    band = np.logical_xor(dil, ero)
    return band


def risk_boundary_mean(unc_map: np.ndarray, pred_mask: np.ndarray, width: int = 3) -> float:
    band = make_boundary_band(pred_mask, width=width)
    if band.sum() == 0:
        return float(unc_map.mean())
    return float(unc_map[band].mean())


def risk_foreground_topk(unc_map: np.ndarray, pred_mask: np.ndarray, topk_ratio: float = 0.1) -> float:
    fg = pred_mask > 0
    if fg.sum() == 0:
        return float(unc_map.mean())
    return _topk_mean_from_values(unc_map[fg], topk_ratio=topk_ratio)


def risk_boundary_topk(
    unc_map: np.ndarray,
    pred_mask: np.ndarray,
    topk_ratio: float = 0.1,
    width: int = 3,
) -> float:
    band = make_boundary_band(pred_mask, width=width)
    if band.sum() == 0:
        return float(unc_map.mean())
    return _topk_mean_from_values(unc_map[band], topk_ratio=topk_ratio)


def risk_mixed_topk_boundary(
    unc_map: np.ndarray,
    pred_mask: np.ndarray,
    topk_ratio: float = 0.1,
    width: int = 3,
    alpha: float = 0.7,
) -> float:
    topk_score = risk_topk_mean(unc_map, topk_ratio=topk_ratio)
    boundary_score = risk_boundary_topk(
        unc_map,
        pred_mask=pred_mask,
        topk_ratio=topk_ratio,
        width=width,
    )
    return float(alpha * topk_score + (1.0 - alpha) * boundary_score)

def risk_mixed_pixel_topk_boundary(
    unc_map: np.ndarray,
    pred_mask: np.ndarray,
    topk_ratio: float = 0.1,
    width: int = 3,
    alpha: float = 0.7,
) -> float:
    band = make_boundary_band(pred_mask, width=width).astype(np.float32)
    mixed_unc = alpha * unc_map + (1.0 - alpha) * (unc_map * band)
    return risk_topk_mean(mixed_unc, topk_ratio=topk_ratio)

def risk_boosted_boundary_topk(
    unc_map: np.ndarray,
    pred_mask: np.ndarray,
    topk_ratio: float = 0.1,
    width: int = 3,
    beta: float = 1.0,
) -> float:
    band = make_boundary_band(pred_mask, width=width).astype(np.float32)
    boosted_unc = unc_map * (1.0 + beta * band)
    return risk_topk_mean(boosted_unc, topk_ratio=topk_ratio)

def risk_global_boundary_quota_topk(
    unc_map: np.ndarray,
    pred_mask: np.ndarray,
    topk_ratio: float = 0.1,
    width: int = 3,
    boundary_quota: float = 0.3,
) -> float:
    band = make_boundary_band(pred_mask, width=width)
    flat_unc = np.asarray(unc_map, dtype=np.float32).reshape(-1)
    band_unc = np.asarray(unc_map[band], dtype=np.float32).reshape(-1)

    total_k = max(1, int(round(flat_unc.size * topk_ratio)))
    boundary_k = int(round(total_k * boundary_quota))
    boundary_k = min(boundary_k, band_unc.size)
    global_k = max(1, total_k - boundary_k)

    global_idx = np.argpartition(flat_unc, -global_k)[-global_k:]
    global_vals = flat_unc[global_idx]

    if boundary_k > 0 and band_unc.size > 0:
        boundary_idx = np.argpartition(band_unc, -boundary_k)[-boundary_k:]
        boundary_vals = band_unc[boundary_idx]
        vals = np.concatenate([global_vals, boundary_vals], axis=0)
    else:
        vals = global_vals

    return float(np.mean(vals))


def make_touching_region(mask: np.ndarray, max_dist: float = 2.0) -> np.ndarray:
    mask = mask > 0
    if mask.sum() == 0:
        return np.zeros_like(mask, dtype=bool)

    dist = distance_transform_edt(mask)
    # 只保留前景内部、且离边界较近的窄区域
    touching = np.logical_and(mask, dist <= max_dist)
    return touching

def risk_touching_topk(
    unc_map: np.ndarray,
    pred_mask: np.ndarray,
    topk_ratio: float = 0.1,
    max_dist: float = 2.0,
) -> float:
    touching = make_touching_region(pred_mask, max_dist=max_dist)
    if touching.sum() == 0:
        return float(unc_map.mean())
    return _topk_mean_from_values(unc_map[touching], topk_ratio=topk_ratio)



def compute_segmentation_risk(
    prob: np.ndarray,
    pred_mask: np.ndarray,
    uncertainty_mode: str,
    risk_mode: str,
    topk_ratio: float = 0.1,
    boundary_width: int = 3,
    alpha: float = 0.7,
    beta: float = 1.0,
    boundary_quota: float = 0.3,
    touching_dist: float = 2.0,
):
    """
    Parameters
    ----------
    prob : np.ndarray
        Foreground probability map, shape [H, W].
    pred_mask : np.ndarray
        Binary predicted mask, shape [H, W].
    uncertainty_mode : str
        One of: 'entropy', 'prob_var'
    risk_mode : str
        One of:
            - 'naive_mean'
            - 'foreground_mean'
            - 'topk_mean'
            - 'boundary_mean'
            - 'foreground_topk'
            - 'boundary_topk'
            - 'mixed_topk_boundary'
    topk_ratio : float
        Used when risk_mode includes top-k aggregation.
    boundary_width : int
        Used when risk_mode includes boundary aggregation.
    alpha : float
        Mixing coefficient for mixed_topk_boundary.

    Returns
    -------
    unc_map : np.ndarray
        Pixel-level uncertainty map.
    risk_score : float
        Sample-level raw risk score.
    """
    unc_map = segmentation_uncertainty_from_prob(prob, uncertainty_mode)

    if risk_mode == "naive_mean":
        risk_score = risk_naive_mean(unc_map)

    elif risk_mode == "foreground_mean":
        risk_score = risk_foreground_mean(unc_map, pred_mask)

    elif risk_mode == "topk_mean":
        risk_score = risk_topk_mean(unc_map, topk_ratio=topk_ratio)

    elif risk_mode == "boundary_mean":
        risk_score = risk_boundary_mean(unc_map, pred_mask, width=boundary_width)

    elif risk_mode == "foreground_topk":
        risk_score = risk_foreground_topk(unc_map, pred_mask, topk_ratio=topk_ratio)

    elif risk_mode == "boundary_topk":
        risk_score = risk_boundary_topk(
            unc_map,
            pred_mask,
            topk_ratio=topk_ratio,
            width=boundary_width,
        )

    elif risk_mode == "mixed_topk_boundary":
        risk_score = risk_mixed_topk_boundary(
            unc_map,
            pred_mask=pred_mask,
            topk_ratio=topk_ratio,
            width=boundary_width,
            alpha=alpha,
        )

    elif risk_mode == "mixed_pixel_topk_boundary":
        risk_score = risk_mixed_pixel_topk_boundary(
            unc_map,
            pred_mask=pred_mask,
            topk_ratio=topk_ratio,
            width=boundary_width,
            alpha=alpha,
        )

    elif risk_mode == "boosted_boundary_topk":
        risk_score = risk_boosted_boundary_topk(
            unc_map,
            pred_mask=pred_mask,
            topk_ratio=topk_ratio,
            width=boundary_width,
            beta=beta,
        )

    elif risk_mode == "global_boundary_quota_topk":
        risk_score = risk_global_boundary_quota_topk(
            unc_map,
            pred_mask=pred_mask,
            topk_ratio=topk_ratio,
            width=boundary_width,
            boundary_quota=boundary_quota,
        )

    elif risk_mode == "touching_topk":
        risk_score = risk_touching_topk(
            unc_map,
            pred_mask=pred_mask,
            topk_ratio=topk_ratio,
            max_dist=touching_dist,
        )

    else:
        raise ValueError(f"Unsupported risk_mode: {risk_mode}")

    return unc_map, float(risk_score)