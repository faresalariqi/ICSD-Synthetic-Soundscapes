# Where each result in the paper comes from

| Paper item | Produced by | Source data | Output file |
|---|---|---|---|
| Table 1 (subsets, data-use protocol) | notebook 05, Part A | `results/metadata/manifest.csv`, `events.csv` | `results/paper_tables/table1_subsets.csv` |
| Figure 1 (event density) | notebook 05, Parts A-B (also notebook 04, section 1) | same | `figures/fig1_event_density.*`, `paper_tables/figure1_event_density.csv` |
| Table 2 (clip-length shortcut) | notebook 05, Part A | `manifest.csv` | `paper_tables/table2_clip_length_shortcut.csv` |
| Figure 2 (pipeline) | notebook 05, Part B | - | `figures/fig2_pipeline.*` |
| Table 3 (cached representations) | notebook 02 | ICSD audio | feature shards on Drive |
| Table 4 (training regimes) | notebooks 03-04 (definitions) | - | - |
| Table 5 (main results) | notebook 03 -> 04 (evaluation) -> 05 | predictions `*.npz` | `results_04.csv`, `paper_tables/table5_main_results.csv` |
| Table 6 (ICSD comparison) | notebook 05, Part A | `results_04.csv` + ICSD paper, Tables 8 and 10 | `paper_tables/table6_icsd_comparison.csv` |
| Figure 3 (label efficiency) | notebook 05, Part B | `results_04.csv` | `figures/fig3_label_efficiency.*` |
| Table 7 (label-free variants) | notebook 04 -> 05 | `results_04.csv` | `paper_tables/table7_label_free_variants.csv` |
| Figure 4 and paired tests | notebook 04, section 3 -> 05 | predictions `*.npz` | `paired_tests_04.csv`, `figures/fig4_paired_tests.*` |
| Table 8 (feature distances) | notebook 04, section 1 (printed output) | Dasheng features | notebook output |
| Table 9 (EM prior estimates) | notebook 04, section 2 (printed output) | Dasheng features | notebook output |
| Table 10 (snoring errors) | notebook 04, section 4 -> 05 | predictions | `snoring_errors_04.csv`, `paper_tables/table10_snoring_errors.csv` |
| Figure 5 (worst snoring clips) | notebook 04, section 4 | predictions | `figures/fig5_snoring_worst_clips.png` |
| Robustness without clips 262 / 283 | notebook 05, Part C | predictions `*.npz` | `paper_tables/robustness_excluding_262_283.csv`, `paired_tests_excluding_262_283.csv` |
| Metric verification against `sed_scores_eval` | described in Section 5 | - | checked during development on six prediction sets |

All thresholds are tuned on the 999 synthetic validation clips; real validation and test clips are used only for
evaluation and diagnostics (Table 1, last column).
