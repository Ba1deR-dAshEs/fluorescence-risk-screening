# Code, Data, and Materials Package (2026-10-02 Locked Evaluation)

This directory accompanies the manuscript *"Risk-Based Screening Preserves Quantitative Measurements in Fluorescence Microscopy Only Under Observable Failure Modes"* submitted to the *Artificial Intelligence for Advanced Imaging* special issue of *Advanced Imaging*.

## Directory Layout

- `code/pipeline/`: Core Round 6 training, model definitions (`InstanSeg`, `Restormer`, `nnU-Net`, `U-Net`), pixelwise uncertainty and aggregation risk definitions (`4p(1-p)` / `touching_topk`, 8-transform TTA L1 / `topk_mean`), 560-candidate validation sweep, checkpoint audit, and endpoint measurement scripts up to the 2026-10-02 locked evaluation boundary.
- `code/reproduce/`: Complete statistical analysis and publication figure scripts (`build_fig2_data.py`, `build_fig345_data.py`, `make_figure1.py`–`make_figure5.py`, `style.py`).
- `code/reproduce_all.py`: One-command end-to-end verification script that validates `data/`, syntax-checks `code/pipeline/`, recomputes all Table 1 and Figures 2–5 statistics from the locked-test CSVs, and regenerates Figures 1–5.
- `data/`: Frozen CSV tables, JSON protocol snapshots, and NPZ/NPY prediction/reference/uncertainty arrays organized by figure (`fig1/`–`fig5/`) for the 2026-10-02 locked test cohorts (BBBC039: 50 FOVs; FMD: 100 images in 30 FOVs; BioSR: 54 images in 27 cell groups).
- `materials/protocols/`: Frozen Round 6 experimental, measurement, calibration, and locked-test protocol documents (2026-09-28 through 2026-10-02).
- `有效任务prompts_起始至2026-10-02.md`: Curated archive of effective AI prompts used during experimental design, analysis, figure generation, and manuscript preparation.

## Public Benchmark Datasets

All raw microscopy images originate from three public benchmarks:
1. **BBBC039** (nuclei instance segmentation, U2OS Hoechst): Broad Bioimage Benchmark Collection (Caicedo et al., *Cytometry Part A* 2019; Ljosa et al., *Nat. Methods* 2012).
2. **FMD** (fluorescence microscopy denoising): Zhang et al., *CVPR* 2019.
3. **BioSR** (biological super-resolution, F-actin and microtubules): Qiao et al., *Nat. Methods* 2021.

## Reproduction

Install dependencies (`pip install -r requirements.txt`) and run:

```bash
python3 code/reproduce_all.py
```
