#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Segmentation uncertainty-to-risk definitions, version 2.

This module deliberately keeps the same two-stage structure used by the
denoising and super-resolution branches:

    pixel/object uncertainty map -> fixed spatial aggregation -> scalar risk

It defines three uncertainty sources and six risk aggregations, yielding a
pre-specified 3 x 6 grid of 18 candidate pairings.  Ground-truth masks and
segmentation errors are not inputs to any definition in this file.  They may
only be used outside this module to select one pairing on validation data.

All repeated TTA probability maps must be inverse-aligned to the canonical
image coordinates before they are passed to this module.
"""

from __future__ import annotations

from itertools import product

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, label


UNCERTAINTY_MODES = (
    "prob_var",
    "tta_consistency",
    "tta_object_instability",
)

RISK_MODES = (
    "global_mean",
    "global_topk",
    "foreground_topk",
    "boundary_topk",
    "object_region_max_topk",
    "object_boundary_max_topk",
)

CANDIDATE_PAIRINGS = tuple(product(UNCERTAINTY_MODES, RISK_MODES))


def _to_2d(arr: np.ndarray, *, name: str) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float32)
    if out.ndim == 2:
        return out
    if out.ndim == 3 and out.shape[0] == 1:
        return out[0]
    raise ValueError(f"{name} must have shape [H,W] or [1,H,W]; got {out.shape}.")


def _samples_to_thw(samples: np.ndarray) -> np.ndarray:
    out = np.asarray(samples, dtype=np.float32)
    if out.ndim == 3:
        pass
    elif out.ndim == 4 and out.shape[1] == 1:
        out = out[:, 0]
    else:
        raise ValueError(
            "pred_samples_tta must have shape [T,H,W] or [T,1,H,W]; "
            f"got {out.shape}."
        )
    if out.shape[0] < 2:
        raise ValueError("TTA uncertainty requires at least two repeated predictions.")
    return out


def _validate_probability(arr: np.ndarray, *, name: str) -> np.ndarray:
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values.")
    if float(arr.min()) < -1e-6 or float(arr.max()) > 1.0 + 1e-6:
        raise ValueError(f"{name} must contain probabilities in [0,1].")
    return np.clip(arr, 0.0, 1.0).astype(np.float32, copy=False)


def _validate_topk_ratio(topk_ratio: float) -> float:
    ratio = float(topk_ratio)
    if not 0.0 < ratio <= 1.0:
        raise ValueError(f"topk_ratio must be in (0,1]; got {topk_ratio}.")
    return ratio


def probability_variance_map(prob: np.ndarray) -> np.ndarray:
    """Bernoulli variance rescaled to [0,1]: 4 p (1-p)."""
    p = _validate_probability(_to_2d(prob, name="prob"), name="prob")
    return (4.0 * p * (1.0 - p)).astype(np.float32)


def tta_consistency_map(pred_samples_tta: np.ndarray) -> np.ndarray:
    """Mean absolute deviation of aligned TTA probability predictions."""
    samples = _validate_probability(
        _samples_to_thw(pred_samples_tta),
        name="pred_samples_tta",
    )
    mean_prob = np.mean(samples, axis=0, dtype=np.float32)
    return np.mean(
        np.abs(samples - mean_prob[None, ...]),
        axis=0,
        dtype=np.float32,
    ).astype(np.float32)


def tta_object_instability_map(
    pred_mask: np.ndarray,
    pred_samples_tta: np.ndarray,
    *,
    threshold: float = 0.5,
    object_presence_fraction: float = 0.25,
) -> np.ndarray:
    """Map instability of candidate objects across aligned TTA predictions.

    Candidate objects are connected components of the union of the canonical
    prediction and all thresholded TTA predictions.  For each candidate object,
    a repeat is considered to contain that object when it covers at least
    ``object_presence_fraction`` of the union component.  Bernoulli occurrence
    variance measures whole-object appearance/disappearance.  Pixelwise mask
    disagreement measures unstable boundaries inside the same component.  The
    larger of the two is projected back to each component.

    This source can expose intermittent object misses.  Like any disagreement
    method, it cannot expose an object that is missed identically by every
    repeated prediction.
    """
    if not 0.0 < float(threshold) < 1.0:
        raise ValueError(f"threshold must be in (0,1); got {threshold}.")
    if not 0.0 < float(object_presence_fraction) <= 1.0:
        raise ValueError(
            "object_presence_fraction must be in (0,1]; "
            f"got {object_presence_fraction}."
        )

    canonical = _to_2d(pred_mask, name="pred_mask") > 0
    samples = _validate_probability(
        _samples_to_thw(pred_samples_tta),
        name="pred_samples_tta",
    )
    if samples.shape[1:] != canonical.shape:
        raise ValueError(
            "pred_mask and pred_samples_tta spatial shapes differ: "
            f"{canonical.shape} versus {samples.shape[1:]}."
        )

    repeated_masks = samples >= float(threshold)
    candidate_union = np.logical_or(canonical, np.any(repeated_masks, axis=0))
    components, n_components = label(
        candidate_union,
        structure=np.ones((3, 3), dtype=np.uint8),
    )

    occurrence = np.mean(repeated_masks, axis=0, dtype=np.float32)
    pixel_instability = (4.0 * occurrence * (1.0 - occurrence)).astype(np.float32)
    uncertainty = np.zeros_like(occurrence, dtype=np.float32)

    for component_id in range(1, int(n_components) + 1):
        component = components == component_id
        component_size = int(component.sum())
        if component_size == 0:
            continue

        coverage = repeated_masks[:, component].mean(axis=1)
        present = coverage >= float(object_presence_fraction)
        presence_rate = float(present.mean())
        existence_instability = 4.0 * presence_rate * (1.0 - presence_rate)
        uncertainty[component] = np.maximum(
            pixel_instability[component],
            np.float32(existence_instability),
        )

    return uncertainty


def segmentation_uncertainty_v2(
    prob: np.ndarray,
    pred_mask: np.ndarray,
    mode: str,
    *,
    pred_samples_tta: np.ndarray | None = None,
    threshold: float = 0.5,
    object_presence_fraction: float = 0.25,
) -> np.ndarray:
    """Compute one of the three pre-specified segmentation uncertainty maps."""
    if mode == "prob_var":
        return probability_variance_map(prob)

    if mode == "tta_consistency":
        if pred_samples_tta is None:
            raise ValueError("tta_consistency requires pred_samples_tta.")
        return tta_consistency_map(pred_samples_tta)

    if mode == "tta_object_instability":
        if pred_samples_tta is None:
            raise ValueError("tta_object_instability requires pred_samples_tta.")
        return tta_object_instability_map(
            pred_mask,
            pred_samples_tta,
            threshold=threshold,
            object_presence_fraction=object_presence_fraction,
        )

    raise ValueError(
        f"Unsupported uncertainty mode: {mode}. Expected one of {UNCERTAINTY_MODES}."
    )


def _topk_mean_from_values(values: np.ndarray, topk_ratio: float = 0.1) -> float:
    ratio = _validate_topk_ratio(topk_ratio)
    vals = np.asarray(values, dtype=np.float32).reshape(-1)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        raise ValueError("Cannot aggregate an empty or entirely non-finite region.")
    k = max(1, int(round(vals.size * ratio)))
    indices = np.argpartition(vals, -k)[-k:]
    return float(vals[indices].mean())


def make_boundary_band(mask: np.ndarray, width: int = 3) -> np.ndarray:
    """Return an inner-plus-outer boundary band around a binary mask."""
    if int(width) < 1:
        raise ValueError(f"width must be at least 1; got {width}.")
    binary = _to_2d(mask, name="mask") > 0
    dilated = binary_dilation(binary, iterations=int(width))
    eroded = binary_erosion(binary, iterations=int(width))
    return np.logical_xor(dilated, eroded)


def risk_global_mean(unc_map: np.ndarray) -> float:
    return float(_to_2d(unc_map, name="unc_map").mean())


def risk_global_topk(unc_map: np.ndarray, topk_ratio: float = 0.1) -> float:
    return _topk_mean_from_values(unc_map, topk_ratio=topk_ratio)


def risk_foreground_topk(
    unc_map: np.ndarray,
    pred_mask: np.ndarray,
    topk_ratio: float = 0.1,
) -> float:
    unc = _to_2d(unc_map, name="unc_map")
    foreground = _to_2d(pred_mask, name="pred_mask") > 0
    if not np.any(foreground):
        return risk_global_topk(unc, topk_ratio=topk_ratio)
    return _topk_mean_from_values(unc[foreground], topk_ratio=topk_ratio)


def risk_boundary_topk(
    unc_map: np.ndarray,
    pred_mask: np.ndarray,
    topk_ratio: float = 0.1,
    boundary_width: int = 3,
) -> float:
    unc = _to_2d(unc_map, name="unc_map")
    boundary = make_boundary_band(pred_mask, width=boundary_width)
    if not np.any(boundary):
        return risk_global_topk(unc, topk_ratio=topk_ratio)
    return _topk_mean_from_values(unc[boundary], topk_ratio=topk_ratio)


def _connected_components(pred_mask: np.ndarray) -> tuple[np.ndarray, int]:
    binary = _to_2d(pred_mask, name="pred_mask") > 0
    return label(binary, structure=np.ones((3, 3), dtype=np.uint8))


def risk_object_region_max_topk(
    unc_map: np.ndarray,
    pred_mask: np.ndarray,
    topk_ratio: float = 0.1,
) -> float:
    """Return the largest within-object top-k uncertainty across components."""
    unc = _to_2d(unc_map, name="unc_map")
    components, n_components = _connected_components(pred_mask)
    if n_components == 0:
        return risk_global_topk(unc, topk_ratio=topk_ratio)

    scores = [
        _topk_mean_from_values(
            unc[components == component_id],
            topk_ratio=topk_ratio,
        )
        for component_id in range(1, int(n_components) + 1)
    ]
    return float(max(scores))


def risk_object_boundary_max_topk(
    unc_map: np.ndarray,
    pred_mask: np.ndarray,
    topk_ratio: float = 0.1,
    boundary_width: int = 3,
) -> float:
    """Return the largest boundary top-k uncertainty across components."""
    unc = _to_2d(unc_map, name="unc_map")
    components, n_components = _connected_components(pred_mask)
    if n_components == 0:
        return risk_global_topk(unc, topk_ratio=topk_ratio)

    scores: list[float] = []
    for component_id in range(1, int(n_components) + 1):
        component = components == component_id
        boundary = make_boundary_band(component, width=boundary_width)
        if np.any(boundary):
            scores.append(
                _topk_mean_from_values(
                    unc[boundary],
                    topk_ratio=topk_ratio,
                )
            )

    if not scores:
        return risk_global_topk(unc, topk_ratio=topk_ratio)
    return float(max(scores))


def aggregate_segmentation_risk_v2(
    unc_map: np.ndarray,
    pred_mask: np.ndarray,
    risk_mode: str,
    *,
    topk_ratio: float = 0.1,
    boundary_width: int = 3,
) -> float:
    """Aggregate an already-computed V2 uncertainty map into scalar risk."""
    unc_2d = _to_2d(unc_map, name="unc_map")
    mask_2d = _to_2d(pred_mask, name="pred_mask")
    if unc_2d.shape != mask_2d.shape:
        raise ValueError(
            "unc_map and pred_mask shapes differ: "
            f"{unc_2d.shape} versus {mask_2d.shape}."
        )

    if risk_mode == "global_mean":
        risk_score = risk_global_mean(unc_2d)
    elif risk_mode == "global_topk":
        risk_score = risk_global_topk(unc_2d, topk_ratio=topk_ratio)
    elif risk_mode == "foreground_topk":
        risk_score = risk_foreground_topk(
            unc_2d,
            mask_2d,
            topk_ratio=topk_ratio,
        )
    elif risk_mode == "boundary_topk":
        risk_score = risk_boundary_topk(
            unc_2d,
            mask_2d,
            topk_ratio=topk_ratio,
            boundary_width=boundary_width,
        )
    elif risk_mode == "object_region_max_topk":
        risk_score = risk_object_region_max_topk(
            unc_2d,
            mask_2d,
            topk_ratio=topk_ratio,
        )
    elif risk_mode == "object_boundary_max_topk":
        risk_score = risk_object_boundary_max_topk(
            unc_2d,
            mask_2d,
            topk_ratio=topk_ratio,
            boundary_width=boundary_width,
        )
    else:
        raise ValueError(f"Unsupported risk mode: {risk_mode}. Expected one of {RISK_MODES}.")

    return float(risk_score)


def compute_segmentation_risk_v2(
    prob: np.ndarray,
    pred_mask: np.ndarray,
    uncertainty_mode: str,
    risk_mode: str,
    *,
    pred_samples_tta: np.ndarray | None = None,
    topk_ratio: float = 0.1,
    boundary_width: int = 3,
    threshold: float = 0.5,
    object_presence_fraction: float = 0.25,
) -> tuple[np.ndarray, float]:
    """Compute a V2 uncertainty map and its sample-level segmentation risk."""
    prob_2d = _to_2d(prob, name="prob")
    mask_2d = _to_2d(pred_mask, name="pred_mask")
    if prob_2d.shape != mask_2d.shape:
        raise ValueError(
            f"prob and pred_mask shapes differ: {prob_2d.shape} versus {mask_2d.shape}."
        )

    unc_map = segmentation_uncertainty_v2(
        prob_2d,
        mask_2d,
        uncertainty_mode,
        pred_samples_tta=pred_samples_tta,
        threshold=threshold,
        object_presence_fraction=object_presence_fraction,
    )
    if unc_map.shape != prob_2d.shape:
        raise ValueError(
            "Uncertainty map and canonical probability map shapes differ: "
            f"{unc_map.shape} versus {prob_2d.shape}."
        )

    risk_score = aggregate_segmentation_risk_v2(
        unc_map,
        mask_2d,
        risk_mode,
        topk_ratio=topk_ratio,
        boundary_width=boundary_width,
    )

    return unc_map.astype(np.float32, copy=False), float(risk_score)
