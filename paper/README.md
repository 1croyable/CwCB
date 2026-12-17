# Paper Experiments

Each experiment of the paper is reproduced with one command from the repository root:

```bash
pip install -e .
pip install datasets transformers
python paper/run.py 2
```

The number selects an experiment from the table below. Data are downloaded and prepared on first use, and checkpoints needed from other experiments are trained when missing.

Outputs are written to `outputs/`. Experiment 1 needs a CUDA GPU for the speed benchmark, and all scripts use PyTorch only.

`results/` holds the results reported. In these files, `gdn_circ` is GDN-CwCB, `retnet_ucirc` is RetNet-uCwCB, `gdn_circ_static` has fixed combination coefficients, `gdn_wide` and `gdn_circ_wide` use FFN 288, and the PG-19 folders `A` and `B` are GDN-CwCB and GDN-CwCB (parameter-matched).

| # | Experiment | Paper | Reference results |
| --- | --- | --- | --- |
| 1 | Zero-initialization check, CUDA speed | App. B.2, Table 7 | `01_operator_and_checks/` |
| 2 | GDN and RetNet with and without CwCB | Sec. 4.2, Table 1, Fig. 3, Table 14 | `02_small_models_main/gdn_main_stats.json`, `retnet_main_stats.json` |
| 3 | Single-association recall | Sec. 4.2, Table 14 (G6) | `02_small_models_main/zoology_mqar_summary.json` |
| 4 | Associations recalled per position | App. C.2, Tables 10, 11 | `02_small_models_main/mqar_slots_analysis.json` |
| 5 | Write rank after training | Table 23 | `02_small_models_main/lm_write_rank_summary.json` |
| 6 | Multi-head GDN | Sec. 4.3, Table 2, Fig. 4 | `03_write_rank_comparisons/multihead_analysis.json` |
| 7 | Two writes per step | Sec. 4.3, Tables 2, 12, 15 | `03_write_rank_comparisons/multiwrite_kda_analysis.json` |
| 8 | Per-key gating | Sec. 4.3, Tables 13, 15 | `03_write_rank_comparisons/multiwrite_kda_analysis.json` |
| 9 | Wider FFN | Table 2, Table 14 (G3, G5) | `02_small_models_main/wt103_per_seed/` |
| 10 | Fixed combination coefficients | Sec. 4.4, Table 9, Table 14 (G4, R3) | `04_gain_sources/retnet_fixed_control_stats.json` |
| 11 | Shared kernel basis | Sec. 4.4, Table 3, Fig. 5 | `04_gain_sources/factorial_v2_stats.json`, `shared_r48_analysis.json` |
| 12 | One-sided binding | Sec. 4.4, Table 3, Fig. 5 | `04_gain_sources/one_sided_analysis.json` |
| 13 | Shared kernel basis on Patched MQAR | Table 21 | `04_gain_sources/factorial_v2_stats.json` |
| 14 | Combination coefficients with $r=32$ | Sec. 4.4, Table 22 | `04_gain_sources/r32_confirm_*`, `r_selection_seeds40_49_report.json` |
| 15 | 300M models on PG-19 | Sec. 4.5, Table 4 | `05_pg19_300m_and_insertion/pg19_300m/` |
| 16 | Insertion into trained models | Sec. 4.5, Table 24 | `05_pg19_300m_and_insertion/insertion_*` |
| 17 | Cost at copy positions | Sec. 5.1, Table 5, Table 16, Fig. 8 | `06_copying_cost/copy_rule_robustness_overview.json`, `copy_rule_all_81.csv` |
| 18 | Larger loss weight at copy positions | Table 17 | `06_copying_cost/loss_weight_objective_report.json` |
| 19 | Consistent read and write addresses | App. D.2.3 | `06_copying_cost/consistent_variant*_report.json` |
| 20 | Alignment in the 300M models | App. D.2.3 | `06_copying_cost/alignment_300m_readout.json` |
| 21 | Readout decomposition | Sec. 5.2, Fig. 6, App. D.2.4 | `06_copying_cost/decomposition_300m_energy.json` |
| 22 | Interventions on copy heads | Sec. 5.3, Fig. 7, Table 18 | `06_copying_cost/intervention_copy_heads.json`, `intervention_controls.json` |
| 23 | Channel-mean readout | Sec. 5.3, Fig. 7, Tables 19, 20 | `06_copying_cost/channel_mean_300w_results.json` |
| 24 | Triadic linear attention | App. D.4 | `07_other_and_stats/triadic_stats.json` |
| 25 | Statistical tests from the saved results | App. D.1, Tables 14, 15 | `07_other_and_stats/` |

The code has been reorganized from the original experiment code. Data, data order, settings, seeds, parameter counts, and evaluation are the same as in the paper, and the training scripts check the WT103 and PG-19 data order against `common/`.

The same seed gives different initial values than in the original code, so single seeds can differ slightly from the paper.

