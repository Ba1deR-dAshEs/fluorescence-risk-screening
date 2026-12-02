#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import numpy as np

def make_edge_mask_from_image(
    image: np.ndarray,
    grad_percentile: float = 75.0,
) -> np.ndarray:
    img = _to_2d(image).astype(np.float32)
    gy, gx = np.gradient(img)
    grad = np.sqrt(gx * gx + gy * gy)

    thresh = np.percentile(grad, grad_percentile)
    mask = grad >= thresh

    if mask.sum() == 0:
        return np.ones_like(img, dtype=bool)

    return mask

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
    samples = _samples_to_hw(pred_samples_tta)   # [N,H,W] or [N,C,H,W]->[N,H,W]
    mean_pred = np.mean(samples, axis=0, dtype=np.float32)
    return np.mean(np.abs(samples - mean_pred[None, ...]), axis=0).astype(np.float32)

def super_resolution_uncertainty_from_prediction(
    mode: str,
    pred_samples_tta: np.ndarray | None = None,
    pred_samples_mcdo: np.ndarray | None = None,
    reference_image: np.ndarray | None = None,
    grad_percentile: float = 75.0,
    pred: np.ndarray | None = None,
    input_lr: np.ndarray | None = None,
    alpha: float = 0.7
) -> np.ndarray:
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
    
    if mode == "tta_hf_consistency_l1":
        if pred_samples_tta is None:
            raise ValueError("tta_hf_consistency_l1 requires pred_samples_tta.")
        if reference_image is None:
            raise ValueError("tta_hf_consistency_l1 requires reference_image.")
        return tta_hf_consistency_l1_map(
            pred_samples_tta,
            reference_image=reference_image,
            grad_percentile=grad_percentile,
        )
    
    if mode == "lr_reconstruction_consistency":
        if pred is None:
            raise ValueError("lr_reconstruction_consistency requires pred.")
        if input_lr is None:
            raise ValueError("lr_reconstruction_consistency requires input_lr.")
        return lr_reconstruction_consistency_map(
            pred=pred,
            input_lr=input_lr,
        )
    
    if mode == "sr_hybrid_consistency_lr":
        if pred is None:
            raise ValueError("sr_hybrid_consistency_lr requires pred.")
        if input_lr is None:
            raise ValueError("sr_hybrid_consistency_lr requires input_lr.")
        if pred_samples_tta is None:
            raise ValueError("sr_hybrid_consistency_lr requires pred_samples_tta.")
        return sr_hybrid_consistency_lr_map(
            pred=pred,
            input_lr=input_lr,
            pred_samples_tta=pred_samples_tta,
            alpha=alpha,
        )
    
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


def high_frequency_weight_map(image: np.ndarray, grad_percentile: float = 75.0) -> np.ndarray:
    img = _to_2d(image).astype(np.float32)
    gy, gx = np.gradient(img)
    grad = np.sqrt(gx * gx + gy * gy)
    thresh = np.percentile(grad, grad_percentile)
    mask = (grad >= thresh).astype(np.float32)
    return mask


def tta_hf_consistency_l1_map(
    pred_samples_tta: np.ndarray,
    reference_image: np.ndarray,
    grad_percentile: float = 75.0,
) -> np.ndarray:
    samples = _samples_to_hw(pred_samples_tta)   # [N,H,W]
    mean_pred = np.mean(samples, axis=0, dtype=np.float32)
    consistency = np.mean(np.abs(samples - mean_pred[None, ...]), axis=0).astype(np.float32)
    hf_weight = high_frequency_weight_map(reference_image, grad_percentile=grad_percentile)
    return (consistency * hf_weight).astype(np.float32)


def resize_nearest(img: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    h, w = img.shape
    yy = (np.arange(out_h) * h / out_h).astype(np.int64)
    xx = (np.arange(out_w) * w / out_w).astype(np.int64)
    yy = np.clip(yy, 0, h - 1)
    xx = np.clip(xx, 0, w - 1)
    return img[yy[:, None], xx[None, :]]


def resize_area_downsample(img: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    h, w = img.shape
    if h == out_h and w == out_w:
        return img.astype(np.float32)

    scale_y = h // out_h
    scale_x = w // out_w

    if h % out_h == 0 and w % out_w == 0:
        return img.reshape(out_h, scale_y, out_w, scale_x).mean(axis=(1, 3)).astype(np.float32)

    # fallback
    yy = (np.arange(out_h) * h / out_h).astype(np.int64)
    xx = (np.arange(out_w) * w / out_w).astype(np.int64)
    yy = np.clip(yy, 0, h - 1)
    xx = np.clip(xx, 0, w - 1)
    return img[yy[:, None], xx[None, :]].astype(np.float32)


def lr_reconstruction_consistency_map(
    pred: np.ndarray,
    input_lr: np.ndarray,
) -> np.ndarray:
    pred_hr = _to_2d(pred).astype(np.float32)
    lr = _to_2d(input_lr).astype(np.float32)

    hr_h, hr_w = pred_hr.shape
    lr_h, lr_w = lr.shape

    pred_lr = resize_area_downsample(pred_hr, lr_h, lr_w)
    lr_error = np.abs(pred_lr - lr).astype(np.float32)

    unc_hr = resize_nearest(lr_error, hr_h, hr_w)
    return unc_hr.astype(np.float32)


def normalize_unc_map(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    vmin = float(np.min(x))
    vmax = float(np.max(x))
    if vmax - vmin < 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - vmin) / (vmax - vmin + 1e-8)).astype(np.float32)


def sr_hybrid_consistency_lr_map(
    pred: np.ndarray,
    input_lr: np.ndarray,
    pred_samples_tta: np.ndarray,
    alpha: float = 0.7,
) -> np.ndarray:
    u_cons = tta_consistency_l1_map(pred_samples_tta)
    u_lr = lr_reconstruction_consistency_map(pred=pred, input_lr=input_lr)

    u_cons = normalize_unc_map(u_cons)
    u_lr = normalize_unc_map(u_lr)

    return (alpha * u_cons + (1.0 - alpha) * u_lr).astype(np.float32)

def risk_edge_mean(
    unc_map: np.ndarray,
    reference_image: np.ndarray,
    grad_percentile: float = 75.0,
) -> float:
    edge_mask = make_edge_mask_from_image(
        reference_image,
        grad_percentile=grad_percentile,
    )
    return float(unc_map[edge_mask].mean())


def risk_edge_topk(
    unc_map: np.ndarray,
    reference_image: np.ndarray,
    topk_ratio: float = 0.1,
    grad_percentile: float = 75.0,
) -> float:
    edge_mask = make_edge_mask_from_image(
        reference_image,
        grad_percentile=grad_percentile,
    )
    vals = unc_map[edge_mask]
    return _topk_mean_from_values(vals, topk_ratio=topk_ratio)


def compute_super_resolution_risk(
    pred: np.ndarray,
    uncertainty_mode: str,
    risk_mode: str,
    topk_ratio: float = 0.1,
    grad_percentile: float = 75.0,
    pred_samples_tta: np.ndarray | None = None,
    pred_samples_mcdo: np.ndarray | None = None,
    input_lr: np.ndarray | None = None,
    alpha: float = 0.7
):
    unc_map = super_resolution_uncertainty_from_prediction(
        mode=uncertainty_mode,
        reference_image=pred,
        pred=pred,
        input_lr=input_lr,
        pred_samples_tta=pred_samples_tta,
        pred_samples_mcdo=pred_samples_mcdo,
        grad_percentile=grad_percentile,
        alpha=alpha,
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
    elif risk_mode == "edge_mean":
        risk_score = risk_edge_mean(
            unc_map,
            reference_image=pred,
            grad_percentile=grad_percentile,
        )
    elif risk_mode == "edge_topk":
        risk_score = risk_edge_topk(
            unc_map,
            reference_image=pred,
            topk_ratio=topk_ratio,
            grad_percentile=grad_percentile,
        )
    else:
        raise ValueError(f"Unsupported risk_mode: {risk_mode}")

    return unc_map, float(risk_score)
