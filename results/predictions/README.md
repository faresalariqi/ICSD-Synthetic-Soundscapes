# Per-run prediction files

Notebooks 03 and 04 save one file per trained run and seed to `MyDrive/ICSD/work/results/`:

```
dasheng/<run>_s<seed>.npz   e.g. dasheng/synth_only_s0.npz, dasheng/fs25_synth_real_s2.npz
clap/clap_zeroshot_s0.npz
```

Each file holds `pred_idx` (row numbers in `results/metadata/manifest.csv`) and `P`, the median-filtered frame
probabilities (clips x 50 frames x 2 classes, float16) for the synthetic validation, real validation, real test and
synthetic test clips. Teacher runs also hold `U_idx` / `U_P`, the predictions on the unlabelled real pool used as
pseudo-labels.

**To include them in the repository**, copy the two folders here so that this directory contains `dasheng/` and
`clap/`. In total they take roughly 50-100 MB. If the repository host limits size, deposit them on Zenodo instead and
put the DOI here. With these files present, notebook 05 Part C (robustness check) runs without any audio or GPU.
