# What Transfers from Synthetic Soundscapes? Infant Cry and Snoring Detection on ICSD

Code, results and figures for the paper:

> [Author 1], [Author 2]. *What Transfers from Synthetic Soundscapes? Infant Cry and Snoring Detection on ICSD and the Limits of Label-Free Adaptation.* Submitted to EURASIP Journal on Audio, Speech, and Music Processing, 2026.

The study trains a small detection head on frozen Dasheng features to measure how well infant cry and snoring detection
transfers from ICSD's synthetic soundscapes to real recordings, how many real labels close the gap, and why seven
label-free adaptation configurations did not help. Everything runs on free Google Colab resources.

## Repository layout

```
notebooks/
  01_data_prep.ipynb               audit the audio against the metadata, build manifest.csv / events.csv
  02_extract_features.ipynb        encode every clip once (Dasheng, CLAP, AST, MFCC-170), cache to Drive
  03_label_free_experiments.ipynb  main experiments: synthetic-only, adaptation, few-shot, real-only, all labels
  04_label_shift_analysis.ipynb    label-shift diagnostics, three further label-free variants, paired tests, snoring errors
  05_paper_tables_figures.ipynb    regenerates every paper table and figure; robustness check without clips 262 / 283
src/
  icsd_common.py                   data staging and audio loading (written into notebooks 01-02)
  icsd_exp.py                      model, training, pseudo-labels, metrics, bootstrap (written into notebooks 03-04)
configs/experiment.yaml            every fixed setting used in the paper (for reference; notebooks hold the same values)
results/
  results_03.csv, results_04.csv   per-run metrics (mean of 3 seeds, 95% bootstrap CIs) on all evaluation sets
  paired_tests_04.csv              paired bootstrap tests with Holm correction
  snoring_errors_04.csv            per-clip snoring error analysis
  paper_tables/                    the paper's tables as CSV (written by notebook 05)
  metadata/manifest.csv, events.csv  derived ICSD file list and strong labels (see docs/DATA_AND_LICENSES.md)
  predictions/                     per-run frame predictions (*.npz) from notebooks 03-04 -- see its README
figures/                           paper figures (PNG 300 dpi and PDF), written by notebook 05 (figure 5 by notebook 04)
docs/REPRODUCE.md                  which notebook and file produce each table and figure
docs/DATA_AND_LICENSES.md          what is and is not redistributed here, and why
```

Notebooks 01-04 are included **with the outputs of the runs reported in the paper**, so every number can be checked
without re-running anything.

## Quick start: check the paper's numbers (CPU, about 1 minute)

```bash
git clone <this repository> && cd icsd-synthetic-transfer
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute notebooks/05_paper_tables_figures.ipynb --output 05_executed.ipynb
```

The notebook finds the repository root by itself. Parts A and B rebuild Tables 1, 2, 5,
6, 7 and 10 and Figures 1-4 from the CSV files. Part C (robustness check) also needs the prediction files described in
`results/predictions/README.md`.

## Full reproduction from audio (Google Colab)

| Step | Notebook | Runtime | Time | Needs |
|---|---|---|---|---|
| 1 | 01_data_prep | CPU | ~10 min | ICSD audio zips + metadata on Google Drive |
| 2 | 02_extract_features | T4 GPU | ~2 h (all four encoders) | step 1 |
| 3 | 03_label_free_experiments | T4 GPU | ~40 min (Dasheng, 3 seeds) | step 2 |
| 4 | 04_label_shift_analysis | T4 GPU | ~35 min | step 3 |
| 5 | 05_paper_tables_figures | CPU | ~5 min | steps 3-4 |

1. **Get ICSD** from its authors ([Hugging Face](https://huggingface.co/datasets/QingyuLiu1/ICSD), access on request).
2. **Upload to Google Drive** as `MyDrive/ICSD/zips/train.zip`, `validation.zip`, `test.zip` (each the split folder,
   zipped with "store" compression) and the metadata folder as `MyDrive/ICSD/metadata/`.
3. **Run notebooks 01 to 05 in order** (Runtime -> Run all). Each saves its outputs to `MyDrive/ICSD/work/`; long
   notebooks are resumable and skip finished work after a disconnect. On a CPU-only runtime notebooks 03-04 also work
   but take about 11 minutes per trained run instead of about 40 s.
4. **Compare** `MyDrive/ICSD/work/results_04.csv` with `results/results_04.csv`.

### Expected differences on re-runs

Seeds are fixed (0, 1, 2) for model initialisation, batch sampling and few-shot subsets, but GPU kernels (cuDNN GRU,
mixed precision) are not bit-deterministic. Re-runs therefore give the same conclusions with metric differences of the
order of the seed standard deviations reported in `results_04.csv` (typically below 0.01 F1).

## Pretrained models

| Model | Source | Used for |
|---|---|---|
| Dasheng-base | `pip install dasheng`; weights downloaded by `dasheng_base()` on first use | main encoder |
| CLAP (LAION, HTSAT unfused) | Hugging Face `laion/clap-htsat-unfused` | zero-shot baseline |
| AST (AudioSet fine-tuned) | Hugging Face `MIT/ast-finetuned-audioset-10-10-0.4593` | cached only (not used in reported results) |

## Software

Tested with the package versions in `requirements.txt`; notebook 05 writes the versions it actually ran with to
`results/environment_notebook05.txt`. The code supports both transformers 4.x and 5.x.

## Licence

Code (`src/`, `notebooks/`): MIT licence, see `LICENSE`. Results, tables and figures: CC BY 4.0. ICSD audio and its
derived features are **not** included; see `docs/DATA_AND_LICENSES.md`.

## Citation

See `CITATION.cff`. Please also cite ICSD:
Q. Liu, L. Song, D. Xu and Y. Long, "ICSD: An open-source dataset for infant cry and snoring detection,"
Journal of the Audio Engineering Society, 2026 (preprint arXiv:2408.10561).
