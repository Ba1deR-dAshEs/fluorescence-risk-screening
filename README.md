# Risk-Based Screening in Quantitative Fluorescence Microscopy

Official code, locked-test data (including prediction, reference, and uncertainty arrays), derived summary tables, and experimental protocols for:

> **Risk-Based Screening Preserves Quantitative Measurements in Fluorescence Microscopy Only Under Observable Failure Modes**  
> Xi Zeng, Edmund Y. Lam, Yanmin Zhu 
> *Advanced Imaging* (Special Issue: *Artificial Intelligence for Advanced Imaging*)

## Repository Structure

- `code/pipeline/`: Core Round 6 training, model architectures (`InstanSeg`, `Restormer`, `nnU-Net`, `U-Net`), pixelwise uncertainty and aggregation risk definitions (`4p(1-p)` / `touching_topk`, 8-transform TTA L1 / `topk_mean`), 560-candidate validation sweep, checkpoint audit, and endpoint measurement scripts up to the 2 October 2026 locked evaluation.
- `data/fig2/`: Locked-test CSV tables and per-group summary metrics for Figure 2 and Table 1.
- **Full Intermediate & Prediction Arrays (~4.8 GB, under [GitHub Releases](../../releases))**: Because GitHub limits single-push sizes on the main branch, the complete frozen NPZ/NPY prediction, reference, and uncertainty arrays are provided as downloadable `.zip` archives in **GitHub Releases** (`data_fig1_calibration.zip`, `data_fig1_splits_val_check.zip`, `data_fig3.zip`, `data_fig4.zip`, `data_fig5.zip`). Extract them into `data/` if you wish to inspect raw pixel arrays.
- `figures/src/`: Statistical analysis and figure-generation scripts (`build_fig2_data.py`, `build_fig345_data.py`, `make_figure1.py`–`make_figure5.py`, `style.py`).
- `figures/data/`: Derived locked-test CSV tables, rank-correlation summaries, and numerical verification logs for Table 1 and Figures 2–5 (`fig2_source/`).
- `figures/assets/`: Microscopy thumbnails and gallery crops used to render Figures 1, 3, 4, and 5.
- `materials/protocols/`: Frozen Round 6 experimental, measurement, calibration, and locked-test protocol documents (2026-09-28 through 2026-10-02), plus the curated AI prompt archive (`有效任务prompts_起始至2026-10-02.md`).
- `reproduce_all.py`: One-command end-to-end verification script.

## Public Benchmark Datasets

Raw fluorescence microscopy images originate from three public benchmarks:
1. **BBBC039** (U2OS nuclei segmentation): Broad Bioimage Benchmark Collection (Caicedo et al., *Cytometry Part A* 2019; Ljosa et al., *Nat. Methods* 2012).
2. **FMD** (Fluorescence Microscopy Denoising): Zhang et al., *CVPR* 2019.
3. **BioSR** (Biological Super-Resolution, F-actin and microtubules): Qiao et al., *Nat. Methods* 2021.

## Reproducibility

Install Python 3.11+ and dependencies:

```bash
pip install -r requirements.txt
python3 reproduce_all.py
```

This verifies `code/pipeline/` syntax, rebuilds all Table 1 and Figures 2–5 statistical tables from `figures/data/fig2_source/`, and regenerates `Figure1.pdf`–`Figure5.pdf` into `repro_check_out/`.
