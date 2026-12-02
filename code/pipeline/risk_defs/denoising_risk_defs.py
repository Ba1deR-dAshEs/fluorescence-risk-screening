#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

# Development candidate library; MC dropout remains readable for legacy results.
UNCERTAINTY_MODES = ('tta_variance', 'tta_consistency_l1',
                     'tta_lowfreq_consistency_l1', 'tta_gradient_consistency_l1',
                     'noise_perturbation_response')
RISK_MODES = ('naive_mean', 'topk_mean', 'gradient_mean', 'gradient_topk',
              'signal_support_mean', 'strong_threshold_weighted_mean')
LOWFREQ_SIGMA = 2.0  # pixels on the normalized full-FOV grid
NOISE_STD = 0.01  # fixed Gaussian sensitivity probe, NOT a fitted FMD noise model
NOISE_SAMPLES = 8
SIGNAL_THRESHOLD = 0.1
STRONG_THRESHOLD = 0.5
THRESHOLD_BANDWIDTH = 0.05


def _to_2d(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3:
        return arr[0]
    raise ValueError(f"Unsupported array shape: {arr.shape}")


def _samples_to_hw(samples: np.ndarray) -> np.ndarray:
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim == 3:
        return samples
    if samples.ndim == 4:
        return samples[:, 0]
    raise ValueError(f"Unsupported pred_samples shape: {samples.shape}")

def tta_consistency_l1_map(pred_samples_tta: np.ndarray) -> np.ndarray:
    samples = _samples_to_hw(pred_samples_tta)   # [N,H,W]
    mean_pred = np.mean(samples, axis=0, dtype=np.float32)   # [H,W]
    return np.mean(np.abs(samples - mean_pred[None, ...]), axis=0).astype(np.float32)

def denoising_uncertainty_from_prediction(
    mode: str,
    pred_samples_tta: np.ndarray | None = None,
    pred_samples_mcdo: np.ndarray | None = None,
    pred_samples_perturbed: np.ndarray | None = None,
    pred: np.ndarray | None = None,
) -> np.ndarray:
    if mode in ('tta_lowfreq_consistency_l1', 'tta_gradient_consistency_l1'):
        if pred_samples_tta is None:
            raise ValueError(f'{mode} requires aligned TTA predictions.')
        samples = _samples_to_hw(pred_samples_tta)
        if mode == 'tta_lowfreq_consistency_l1':
            transformed = gaussian_filter(samples, sigma=(0, LOWFREQ_SIGMA, LOWFREQ_SIGMA), mode='reflect')
            return tta_consistency_l1_map(transformed)
        # Compare gradient vectors, retaining orientation, rather than magnitudes.
        gy, gx = np.gradient(samples, axis=(1, 2))
        dy, dx = gy-gy.mean(axis=0), gx-gx.mean(axis=0)
        return np.mean(np.sqrt(dx*dx+dy*dy), axis=0).astype(np.float32)

    if mode == 'noise_perturbation_response':
        if pred_samples_perturbed is None or pred is None:
            raise ValueError('noise_perturbation_response requires perturbed predictions and canonical pred.')
        samples = _samples_to_hw(pred_samples_perturbed)
        baseline = _to_2d(pred)
        if samples.shape[1:] != baseline.shape:
            raise ValueError('Perturbed and canonical predictions must share a grid.')
        return np.mean(np.abs(samples-baseline[None]), axis=0).astype(np.float32)
    if mode == "tta_variance":
        if pred_samples_tta is None:
            raise ValueError("tta_variance requires pred_samples_tta.")
        samples = _samples_to_hw(pred_samples_tta)
        return np.var(samples, axis=0).astype(np.float32)

    if mode == "tta_consistency_l1":
        if pred_samples_tta is None:
            raise ValueError("tta_consistency_l1 requires pred_samples_tta.")
        return tta_consistency_l1_map(pred_samples_tta)

    if mode == "mc_dropout_variance":
        if pred_samples_mcdo is None:
            raise ValueError("mc_dropout_variance requires pred_samples_mcdo.")
        samples = _samples_to_hw(pred_samples_mcdo)
        return np.var(samples, axis=0).astype(np.float32)

    raise ValueError(f"Unsupported uncertainty mode: {mode}")


def risk_naive_mean(unc_map: np.ndarray) -> float:
    return float(np.asarray(unc_map, dtype=np.float32).mean())


def _topk_mean_from_values(values: np.ndarray, topk_ratio: float = 0.1) -> float:
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    if values.size == 0:
        return float("nan")
    k = max(1, int(round(values.size * topk_ratio)))
    idx = np.argpartition(values, -k)[-k:]
    return float(values[idx].mean())


def risk_topk_mean(unc_map: np.ndarray, topk_ratio: float = 0.1) -> float:
    return _topk_mean_from_values(unc_map, topk_ratio=topk_ratio)


def gradient_magnitude_map(image: np.ndarray) -> np.ndarray:
    img = _to_2d(image)
    gy, gx = np.gradient(img.astype(np.float32))
    return np.sqrt(gx * gx + gy * gy).astype(np.float32)


def gradient_region_mask(image: np.ndarray, grad_percentile: float = 75.0) -> np.ndarray:
    grad = gradient_magnitude_map(image)
    thresh = np.percentile(grad, grad_percentile)
    return grad >= thresh


def risk_gradient_mean(
    unc_map: np.ndarray,
    reference_image: np.ndarray,
    grad_percentile: float = 75.0,
) -> float:
    mask = gradient_region_mask(reference_image, grad_percentile=grad_percentile)
    if mask.sum() == 0:
        return float(np.asarray(unc_map, dtype=np.float32).mean())
    return float(np.asarray(unc_map, dtype=np.float32)[mask].mean())


def risk_gradient_topk(
    unc_map: np.ndarray,
    reference_image: np.ndarray,
    topk_ratio: float = 0.1,
    grad_percentile: float = 75.0,
) -> float:
    mask = gradient_region_mask(reference_image, grad_percentile=grad_percentile)
    if mask.sum() == 0:
        return float(np.asarray(unc_map, dtype=np.float32).mean())
    return _topk_mean_from_values(np.asarray(unc_map, dtype=np.float32)[mask], topk_ratio=topk_ratio)


def risk_signal_support_mean(unc_map: np.ndarray, reference_image: np.ndarray) -> float:
    mask = _to_2d(reference_image) >= SIGNAL_THRESHOLD
    # Explicit empty-support fallback; never consult reference/GT signal masks.
    return float(np.asarray(unc_map)[mask].mean()) if mask.any() else risk_naive_mean(unc_map)


def risk_strong_threshold_weighted_mean(unc_map: np.ndarray, reference_image: np.ndarray) -> float:
    distance = np.abs(_to_2d(reference_image).astype(np.float64)-STRONG_THRESHOLD)
    log_weights = -0.5*(distance/THRESHOLD_BANDWIDTH)**2
    weights = np.exp(log_weights-log_weights.max())
    return float(np.sum(weights*np.asarray(unc_map))/weights.sum())


def compute_denoising_risk(
    pred: np.ndarray,
    uncertainty_mode: str,
    risk_mode: str,
    topk_ratio: float = 0.1,
    grad_percentile: float = 75.0,
    pred_samples_tta: np.ndarray | None = None,
    pred_samples_mcdo: np.ndarray | None = None,
    pred_samples_perturbed: np.ndarray | None = None,
):
    unc_map = denoising_uncertainty_from_prediction(
        mode=uncertainty_mode,
        pred_samples_tta=pred_samples_tta,
        pred_samples_mcdo=pred_samples_mcdo,
        pred_samples_perturbed=pred_samples_perturbed,
        pred=pred,
    )

    if risk_mode == "naive_mean":
        risk_score = risk_naive_mean(unc_map)
    elif risk_mode == "topk_mean":
        risk_score = risk_topk_mean(unc_map, topk_ratio=topk_ratio)
    elif risk_mode == "gradient_mean":
        risk_score = risk_gradient_mean(
            unc_map,
            reference_image=pred,
            grad_percentile=grad_percentile,
        )
    elif risk_mode == "gradient_topk":
        risk_score = risk_gradient_topk(
            unc_map,
            reference_image=pred,
            topk_ratio=topk_ratio,
            grad_percentile=grad_percentile,
        )
    elif risk_mode == 'signal_support_mean':
        risk_score = risk_signal_support_mean(unc_map, pred)
    elif risk_mode == 'strong_threshold_weighted_mean':
        risk_score = risk_strong_threshold_weighted_mean(unc_map, pred)
    else:
        raise ValueError(f"Unsupported risk_mode: {risk_mode}")

    return unc_map, float(risk_score)
