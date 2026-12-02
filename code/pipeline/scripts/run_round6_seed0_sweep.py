#!/usr/bin/env python3
"""Sequential round-6 seed-0 model training with durable status and logs.

Only each task's train/val roles are read by the underlying scripts. The
task-risk checkpoint, endpoint calibration and locked-test roles stay unused.
The three already completed representative runs are verified and skipped.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "round6结果"
EPOCHS = 50
SEED = 0
JOBS = [
    # Segmentation: original model family, with fixed first-pass settings.
    ("segmentation", "unet", 0.001),
    ("segmentation", "nnunet", 0.001),
    ("segmentation", "swin_unet", 0.0005),
    ("segmentation", "cellsam", 0.0005),
    ("segmentation", "ud_mamba", 0.0005),
    ("segmentation", "cellpose", 0.001),
    ("segmentation", "cellpose_sam", 0.001),
    ("segmentation", "instanseg", 0.0003),
    # Denoising.
    ("denoising", "unet", 0.001),
    ("denoising", "nnunet", 0.001),
    ("denoising", "swin_unet", 0.0005),
    ("denoising", "srdtrans", 0.001),
    ("denoising", "cycle_uq", 0.001),
    ("denoising", "diffusion_denoiser", 0.001),
    ("denoising", "restormer", 0.001),
    ("denoising", "nafnet", 0.001),
    # Super-resolution.
    ("super_resolution", "unet", 0.001),
    ("super_resolution", "nnunet", 0.001),
    ("super_resolution", "swin_unet", 0.0005),
    ("super_resolution", "reference_free_axial_sr", 0.001),
    ("super_resolution", "dfcan", 0.001),
    ("super_resolution", "swinir", 0.001),
    ("super_resolution", "diffusion_sr", 0.001),
    ("super_resolution", "rdn", 0.001),
]
SCRIPTS = {
    "segmentation": ROOT / "scripts/train_baseline_segmentation_models.py",
    "denoising": ROOT / "scripts/train_baseline_denoising_models.py",
    "super_resolution": ROOT / "scripts/train_baseline_super_resolution_models.py",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def job_name(task: str, model: str, lr: float) -> str:
    extra = "_raw" if task == "denoising" else ""
    return f"{model}{extra}_seed{SEED}_lr{lr:g}_bc32_d4"


def completed(summary_path: Path) -> bool:
    if not summary_path.is_file() or not (summary_path.parent / "best_model.pt").is_file():
        return False
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    return len(summary.get("history", [])) == EPOCHS and summary.get("seed") == SEED


def save_status(status: dict) -> None:
    path = OUT / "training_sweep_seed0_status.json"
    path.write_text(json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(exist_ok=True)
    plan_path = OUT / "training_sweep_seed0_plan.json"
    plan = {
        "round": 6,
        "seed": SEED,
        "epochs": EPOCHS,
        "job_count": len(JOBS),
        "jobs": [{"task": task, "model": model, "lr": lr} for task, model, lr in JOBS],
        "split_sha256": {task: sha256(ROOT / f"data/splits/round6/{task}/five_role_seed6.json")
                         for task in SCRIPTS},
        "script_sha256": {task: sha256(path) for task, path in SCRIPTS.items()},
        "scope": "training and model validation only; no task-risk, endpoint-calibration, or locked-test evaluation",
    }
    plan_text = json.dumps(plan, indent=2, ensure_ascii=False)
    if plan_path.exists() and plan_path.read_text(encoding="utf-8") != plan_text:
        raise RuntimeError("Frozen round-6 training plan differs from existing plan")
    if not plan_path.exists():
        plan_path.write_text(plan_text, encoding="utf-8")

    status = {"plan": str(plan_path.relative_to(ROOT)), "jobs": {}}
    save_status(status)
    for task, model, lr in JOBS:
        name = job_name(task, model, lr)
        key = f"{task}/{name}"
        result_dir = OUT / "training" / task / name
        summary = result_dir / "summary.json"
        if completed(summary):
            status["jobs"][key] = {"status": "completed", "source": "existing verified run"}
            save_status(status)
            print(f"[SKIP completed] {key}", flush=True)
            continue
        if result_dir.exists() and any(result_dir.iterdir()):
            raise RuntimeError(f"Incomplete existing run needs review, will not overwrite: {result_dir}")

        command = [sys.executable, "-u", str(SCRIPTS[task]),
                   "--model_name", model, "--epochs", str(EPOCHS),
                   "--batch_size", "2", "--lr", str(lr), "--seed", str(SEED)]
        log_path = OUT / "logs" / f"{task}__{name}.log"
        if log_path.exists():
            raise RuntimeError(f"Log exists without completed model: {log_path}")
        status["jobs"][key] = {"status": "running", "log": str(log_path.relative_to(ROOT)),
                                "started_unix": time.time()}
        save_status(status)
        print(f"[START] {key}", flush=True)
        with log_path.open("w", encoding="utf-8") as log:
            result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                    check=False)
        ok = result.returncode == 0 and completed(summary)
        status["jobs"][key] = {
            "status": "completed" if ok else "failed",
            "returncode": result.returncode,
            "log": str(log_path.relative_to(ROOT)),
            "finished_unix": time.time(),
        }
        save_status(status)
        print(f"[{'DONE' if ok else 'FAILED'}] {key}", flush=True)
        # A failed architecture is documented; other architectures continue.
    print("[SWEEP FINISHED]", flush=True)


if __name__ == "__main__":
    main()
