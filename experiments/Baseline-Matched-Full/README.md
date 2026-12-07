# Baseline-Matched-Full — matched control for the ablations

Standard Informer (Zhou et al.) on ETTh1, run exactly like the ablations but with no Label, Order or Distance component.

## Configuration
Same as the logged `Namespace(...)` of the Phase-2 ablations (e.g. `exp6_lod_post`, `Formula-A-pos` notebooks):

`--attn full`, seq_len 96, label_len 48, d_ff 2048, embed timeF, d_model 512, n_heads 8, e_layers 2, d_layers 1, factor 5, dropout 0.05, gelu, distil True, mix True, lr 1e-4 (type1 halving), batch 32, 6 epochs, patience 3, itr 1, features M.

Prediction lengths 48 / 96 / 192 / 336 × run labels 2021 / 2022 / 2023, for 12 runs in total.

## Model files
`models/` is byte-identical to github.com/zhouhaoyi/Informer2020 (and to this repo's first commit, `00073ab`), with one exception. In `model.py`, `Informer.__init__` and `InformerStack.__init__` take `**kwargs`. The shared `Informer2020-original/exp/exp_informer.py` always passes `pe_mode=` and `decay_a=`, and pure upstream raises `TypeError` on them. The kwargs are ignored and model behaviour does not change.

## How to run (Colab)
Run this after mounting Drive and placing `ETTh1.csv` in `Informer2020-original/data/ETT/`, as for the other experiments:
```
!bash /content/drive/MyDrive/Dist-Abl-PRL-All-Exs-ETTH1/experiments/Baseline-Matched-Full/baseline_matched_full.sh smoke
!bash /content/drive/MyDrive/Dist-Abl-PRL-All-Exs-ETTH1/experiments/Baseline-Matched-Full/baseline_matched_full.sh
```
- `smoke` makes 1 run (pred 96, 1 epoch) and logs it to `logs/baseline_matched_full_SMOKE/`. It only checks the pipeline; its numbers are not results.
- Without an argument the script makes all 12 runs. It can be resumed: runs whose log already has `mse:` are skipped.
- The script backs up the shared `Informer2020-original/models/` folder before copying in the baseline files, and restores it on exit.

## Outputs
- `logs/baseline_matched_full/<RUN_ID>.log`: the full training log, including the printed config.
- `logs/baseline_matched_full/master_run.log`: the run log and the summary table.
- `results/baseline_matched_full/baseline_matched_full_runs.csv`: per-run MSE and MAE.
- `results/baseline_matched_full/baseline_matched_full_summary.csv`: mean and **sample** std (ddof = 1) for each pred_len.
- `results/baseline_matched_full/<setting>/`: `metrics.npy`, `pred.npy` and `true.npy` from `exp.test()`.

## Limitations and deviations
- **Not seeded.** 2021/2022/2023 are run labels, not seeds. No seed is set anywhere, which matches every historical ablation. Results are not exactly reproducible.
- The historical ablations ran through earlier copies of the shared runner, some of which are not in the repo. This baseline uses the current runner. Its training and evaluation code (`exp_informer.py`, `data_loader.py`, `utils/`) differs from upstream only in the `pe_mode`/`decay_a` pass-through and `np.Inf` → `np.inf`.
- Historical results in `experiments/Baseline/` and `colab_mse_results.xlsx` are left untouched.
