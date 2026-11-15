# Shared execution environment (`Informer2020-original/` runner + experiment shell scripts)

Scope: the code every non-Baseline experiment runs through, how experiment files are injected into it, what is (and is not) seeded, and the provenance problems a future reader must handle. The Baseline is covered in `knowledge_transfer/dossiers/Baseline.md` (it ran in a different, unrepoed folder).

**Files read in full for this document:** `Informer2020-original/main_informer.py`, `exp/exp_basic.py`, `exp/exp_informer.py`, `data/data_loader.py`, `utils/masking.py`, `utils/metrics.py`, `utils/timefeatures.py`, `utils/tools.py`, `models/model.py`, `models/attn.py`, `models/encoder.py`, `models/decoder.py`; `models/embed.py` lines 1-172 (all). All 27 `.sh` files in the 13 non-Baseline experiment folders were read for every non-`echo` line (copy commands, loops, variables, the full `python main_informer.py` argument blocks, cleanup). Import lines and `Informer.__init__` signatures of every experiment `models/*.py` were read via `grep`/`sed`; full experiment model code was **not** read (that is the per-experiment dossiers' job). All 15 notebooks were parsed with `python3 -I` for: commands run, `Namespace(...)` lines, `>>>>>>>testing :` lines, `mse:` lines, errors, timestamps, `ls -la` outputs. Git history of `Informer2020-original/` and of the scripts was inspected with `git log`/`git show`/`git diff`.

Citations are `path:line`. "Current" = the file on disk at HEAD (`a138b0c`); `git status` shows `Informer2020-original/` is clean (only `.DS_Store` modified), so on-disk = HEAD.

---

## 1. Execution pipeline (all 13 non-Baseline experiments)

1. Colab notebook mounts Drive and `os.chdir('/content/drive/MyDrive/Dist-Abl-PRL-All-Exs-ETTH1')` (e.g. `experiments/exp1_distance_pre_softmax_decay/exp1_phase1_pre.ipynb` cells 1-2).
2. Notebook downloads `ETTh1.csv` to `Informer2020-original/data/ETT/ETTh1.csv` if missing, via `wget -q "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv"` (e.g. `exp1_phase1_pre.ipynb` cell 4).
3. Notebook rewrites `Informer2020-original/utils/tools.py`, replacing every `np.Inf` with `np.inf` (e.g. `exp1_phase1_pre.ipynb` cell 5, comment "removed in NumPy 2.0"). See §16.
4. Notebook runs `!bash experiments/<folder>/<script>.sh`.
5. The script copies the experiment's `models/*.py` into `Informer2020-original/models/` (and for some experiments also to `Informer2020-original/` root), optionally `sed`-patches a copied file, `cd`s into `Informer2020-original/`, and runs `python -u main_informer.py <args>` once per (pred_len, seed[, alpha]) combination (§12).
6. Some scripts then restore `models/` with `git checkout ./models/` and delete root-level copies (§12).

Therefore the executed program = **experiment-copied model files + the shared, never-copied files** `main_informer.py`, `exp/`, `data/`, `utils/` **as they existed on Drive at run time**. Section 5 shows those shared files changed over time and differed between experiments.

---

## 2. `main_informer.py` — argparse (current file)

| Line | Arg | Type / action | Default | Notes |
|---|---|---|---|---|
| 9 | `--model` | str, **required** | 'informer' | `informer` or `informerstack` used in `_build_model` |
| 11 | `--data` | str, **required** | 'ETTh1' | key into `data_parser` (:79-92) and `data_dict` (`exp_informer.py:65-75`) |
| 12 | `--root_path` | str | './data/ETT/' | |
| 13 | `--data_path` | str | 'ETTh1.csv' | **overwritten** by `data_parser` (:90) |
| 14 | `--features` | str | 'M' | M / S / MS |
| 15 | `--target` | str | 'OT' | **overwritten** by `data_parser` (:91) |
| 16 | `--freq` | str | 'h' | reduced to last char (:96); original kept in `detail_freq` (:95) |
| 17 | `--checkpoints` | str | './checkpoints/' | |
| 19 | `--seq_len` | int | 96 | |
| 20 | `--label_len` | int | 48 | |
| 21 | `--pred_len` | int | **24** | |
| 24-26 | `--enc_in/--dec_in/--c_out` | int | 7/7/7 | **overwritten** by `data_parser[...][features]` (:92) → 7/7/7 for ETTh1 M |
| 27 | `--d_model` | int | 512 | |
| 28 | `--n_heads` | int | 8 | |
| 29 | `--e_layers` | int | 2 | |
| 30 | `--d_layers` | int | 1 | |
| 31 | `--s_layers` | str | '3,2,1' | parsed to list (:94); only used by `informerstack` |
| 32 | `--d_ff` | int | 2048 | |
| 33 | `--factor` | int | 5 | ProbSparse factor; also passed to FullAttention (unused there in vanilla attn) |
| 34 | `--padding` | int | 0 | decoder placeholder zeros (0) or ones (1) (`exp_informer.py:269-272`) |
| 35 | `--distil` | **store_false** | True | **passing `--distil` sets it to False** |
| 36 | `--dropout` | float | 0.05 | |
| 37 | `--attn` | str | 'prob' | |
| 38 | `--embed` | str | 'timeF' | also decides `timeenc` (`exp_informer.py:76`) |
| 39 | `--activation` | str | 'gelu' | |
| 40 | `--output_attention` | store_true | False | |
| **41** | **`--decay_a`** | float | **1.0** | **non-vanilla** (help: "decay alpha for distance-based attention: 1/(1+\|i-j\|^a)") |
| 42 | `--do_predict` | store_true | False | |
| 43 | `--mix` | **store_false** | True | **passing `--mix` sets it to False** |
| 44 | `--cols` | str, nargs='+' | None | |
| 45 | `--num_workers` | int | 0 | |
| 46 | `--itr` | int | **2** | every script passes `--itr 1` |
| 47 | `--train_epochs` | int | 6 | |
| 48 | `--batch_size` | int | 32 | |
| 49 | `--patience` | int | 3 | |
| 50 | `--learning_rate` | float | 0.0001 | |
| 51 | `--des` | str | 'test' | free-text tag; scripts put pred/seed/alpha here |
| 52 | `--loss` | str | 'mse' | **parsed but unused**: `_select_criterion` always returns `nn.MSELoss()` (`exp_informer.py:111-113`) |
| 53 | `--lradj` | str | 'type1' | |
| 54 | `--use_amp` | store_true | False | no script passes it |
| 55 | `--inverse` | store_true | False | no script passes it |
| 57 | `--use_gpu` | `type=bool` | True | gotcha: any non-empty string parses True; final value = `cuda.is_available() and use_gpu` (:71) |
| 58 | `--gpu` | int | 0 | |
| 59 | `--use_multi_gpu` | store_true | False | |
| 60 | `--devices` | str | '0,1,2,3' | |
| **66-67** | **`--pe_mode`** | str (no `choices`) | **'vanilla'** | **non-vanilla**; comment (:62-65) lists `vanilla | ordering_sem | ordering_pos`; any string is accepted by argparse |

There is **no `--seed` argument** (and no seeding anywhere; §6).

**Which args are non-vanilla.** Upstream vanilla Informer is not in the repository, so "vanilla" cannot be checked directly. Repo evidence: the earliest committed version (`git show 00073ab:Informer2020-original/main_informer.py`) differs from the current file only by the `--pe_mode` block (`diff -w`: lines 62-68 added), i.e. `00073ab` already had `--decay_a`. The Baseline's printed Namespace (Drive `Informer2020/`) has neither `decay_a` nor `pe_mode`. So `--decay_a` and `--pe_mode` are the two additions; no other non-upstream args are evidenced.

**Where they are consumed.** Only in `exp/exp_informer.py:54-55` (`pe_mode=getattr(self.args, 'pe_mode', 'vanilla')`, `decay_a=getattr(self.args, 'decay_a', 1.0)`) as keyword args to the model constructor. They are not referenced in `data/`, `utils/` or elsewhere in `exp/`. Whether a model honours them depends entirely on the copied `models/model.py` (§4).

**Post-parse processing:** `:71` GPU availability; `:73-77` multi-GPU ids; `:79-92` dataset table overrides `data_path`, `target`, `enc_in/dec_in/c_out`; `:94` `s_layers` list; `:95-96` `detail_freq = freq`, `freq = freq[-1:]`; `:98-99` prints `Args in experiment:` and the Namespace (this is the line used as run-time evidence throughout).

---

## 3. The `itr` loop and run-name (setting) format

`main_informer.py:103-121`:

```python
for ii in range(args.itr):
    setting = '{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_at{}_fc{}_eb{}_dt{}_mx{}_{}_{}'.format(
        args.model, args.data, args.features, args.seq_len, args.label_len, args.pred_len,
        args.d_model, args.n_heads, args.e_layers, args.d_layers, args.d_ff, args.attn, args.factor,
        args.embed, args.distil, args.mix, args.des, ii)
    exp = Exp(args)                       # new model each ii
    print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting)); exp.train(setting)
    print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting)); exp.test(setting)
    if args.do_predict: ...
    torch.cuda.empty_cache()
```

Decoding `informer_ETTh1_ftM_sl96_ll48_pl96_dm512_nh8_el2_dl1_df2048_atfull_fc5_ebtimeF_dtTrue_mxTrue_<des>_0`: model, data, features, seq_len, label_len, pred_len, d_model, n_heads, e_layers, d_layers, d_ff, attn, factor, embed, **distil**, **mix**, des, itr index. The run name does **not** encode `decay_a`, `pe_mode`, `dropout`, `lr`, `batch_size`, `epochs`, `patience`, or seed — those appear only if the script embedded them in `--des`. With `--itr 1` the suffix is always `_0`. The checkpoint path and results path are keyed on this string (§11), so two runs that differ only in a non-encoded parameter and share `des` would overwrite each other.

---

## 4. Model construction and argument flow

`exp/exp_basic.py:6-9` (`Exp_Basic.__init__`): stores args, `_acquire_device()` (:15-23; sets `CUDA_VISIBLE_DEVICES`, returns `cuda:<gpu>` or cpu), then `self._build_model().to(device)`.

`exp/exp_informer.py:25-60` (`Exp_Informer._build_model`), current version:

```python
model = model_dict[self.args.model](
    self.args.enc_in, self.args.dec_in, self.args.c_out, self.args.seq_len, self.args.label_len,
    self.args.pred_len, self.args.factor, self.args.d_model, self.args.n_heads,
    e_layers, self.args.d_layers, self.args.d_ff, self.args.dropout, self.args.attn,
    self.args.embed, self.args.freq, self.args.activation, self.args.output_attention,
    self.args.distil, self.args.mix, self.device,
    pe_mode=getattr(self.args, 'pe_mode', 'vanilla'),
    decay_a=getattr(self.args, 'decay_a', 1.0),
).float()
```

21 positional args map onto `Informer(enc_in, dec_in, c_out, seq_len, label_len, out_len, factor, d_model, n_heads, e_layers, d_layers, d_ff, dropout, attn, embed, freq, activation, output_attention, distil, mix, device, ...)` (e.g. current `models/model.py:13-18`). `pred_len → out_len`. `e_layers = args.e_layers` for `informer`, `args.s_layers` for `informerstack` (:31). `.float()` casts parameters. DataParallel only if multi-GPU (:58-59).

### 4.1 Historical versions of `_build_model` (git) and interface compatibility

| Version | Commit (date, +0530) | Extra args passed after `device` |
|---|---|---|
| E0 | `00073ab` (2026-04-21) and `12dddbf` (2026-05-16) | none (21 positional only) |
| E1 | `849ad99` (2026-07-27) | `self.args.pe_mode` as **22nd positional** arg |
| E2 (current) | `b2b73f5` (2026-08-16 13:14 +0530 = 07:44 UTC) | `pe_mode=` and `decay_a=` **keyword** args |

`Informer.__init__` signature of each experiment's `models/model.py` (read lines 12-19):

| Experiment model.py | Params after `device` | Works with E0 | E1 | E2 (current) |
|---|---|---|---|---|
| exp1_pre, exp1_post (`model.py:16`) | `decay_a=1.0` | yes (decay_a stays **1.0**) | constructs, but `decay_a` receives the string `'vanilla'` (positional slot after `device`); for exp1_pre this would fail at `dist_matrix ** self.decay_a` (`exp1_distance_pre_softmax_decay/models/attn.py:32`); exp1_post behaviour not checked here | **TypeError** (unexpected `pe_mode`) |
| exp2, exp3, exp3b, exp5, exp5b (`model.py:16`) | none | yes | **TypeError** (too many positional) | **TypeError** |
| exp6_post, exp6_pre (`model.py:16`) | `decay_a=1.0, **kwargs` | yes (decay_a 1.0, CLI value ignored) | `decay_a` receives the string `'vanilla'` | **yes** (decay_a from CLI, pe_mode swallowed by `**kwargs`) |
| Formula-A-pos, formula-A-sem, Formula-B-pos, Formula-B-sem (`model.py:18`) | `pe_mode='vanilla'` | yes (pe_mode stays 'vanilla' → experiment branch never selected) | **yes** (pe_mode from CLI) | **TypeError** (unexpected `decay_a`) |
| on-disk `Informer2020-original/models/model.py:18` | `pe_mode='vanilla'` | yes | yes | **TypeError** |

Consequences (implementation facts, not run-time facts):
- With the **current** `exp_informer.py`, only exp6_pre/exp6_post models can be constructed. The current on-disk tree as a whole (its own `models/model.py`) cannot run at all.
- For exp1_pre/exp1_post, **no committed `exp_informer.py` passes `decay_a` in a form their `model.py` accepts** (E0 omits it → 1.0; E1 passes a string; E2 also passes `pe_mode` → TypeError). How α≠1 reached those models at run time is NOT ESTABLISHED FROM CODEBASE (see §12.3 for the `sed` mechanism used by exp1_post, which is itself overridden by `model.py`).

---

## 5. Which shared-runner version each notebook actually ran (evidence from printed Namespaces)

The set of keys in the printed `Namespace(...)` identifies the `main_informer.py` argparse in use:

| Key set | Has `decay_a`? | Has `pe_mode`? | Matches | Notebooks (run dates from printed `Start:` lines, UTC) |
|---|---|---|---|---|
| V0 | no | no | **no committed version** (00073ab already has `decay_a`) | Baseline (May 16, separate folder); exp1_pre (Apr 5); exp1_post `exp1_post.ipynb` (Apr 5); exp2 (Apr 5); exp3 (Apr 5); exp3b (Apr 5); exp5 (Apr 5); exp5b (Apr 5) |
| V1 | yes (`decay_a=1.0`) | no | `00073ab`/`12dddbf` | exp1_post `Exp1_post_alpha0_5.ipynb` (May 16) |
| V2 | yes | yes | current (`849ad99`+) | Formula-A-pos, formula-A-sem, Formula-B-pos, Formula-B-sem (Aug 5–11); exp6_pre, exp6_post (Aug 16) |

Interpretation:
- All Apr-5 runs predate the first commit (Apr 21). The `main_informer.py`, `exp_informer.py`, `data_loader.py`, `utils/*` they used are **NOT ESTABLISHED FROM CODEBASE**; their argparse lacked `--decay_a`, so any script passing `--decay_a` at that time would have been rejected by argparse ("unrecognized arguments").
- Formula runs (Aug 5) are consistent with E1 (`849ad99`, Jul 27): V2 argparse + positional `pe_mode`, which their `model.py` accepts.
- exp6 runs (Aug 16, from 08:08 UTC) are consistent with E2 (`b2b73f5`, committed 07:44 UTC the same day).
- Every printed Namespace in every notebook shows the same values for: `features='M'`, `d_model=512`, `n_heads=8`, `e_layers=2`, `d_layers=1`, `d_ff=2048`, `factor=5`, `dropout=0.05`, `embed='timeF'`, `freq='h'`, `activation='gelu'`, `batch_size=32`, `learning_rate=0.0001`, `train_epochs=6`, `patience=3`, `itr=1`, `lradj='type1'`, `loss='mse'`, `use_amp=False`, `inverse=False`, `padding=0`, `distil=True`, `mix=True`, `num_workers=0`, `output_attention=False`.

---

## 6. Seed handling

- No `--seed` argument (§2). No call to `torch.manual_seed`, `torch.cuda.manual_seed`, `np.random.seed`, `random.seed`, `torch.backends.cudnn.deterministic/benchmark`, or `PYTHONHASHSEED` anywhere in `Informer2020-original/` or any non-archived experiment `.py`/`.sh` (repo-wide `grep`), and none in any notebook cell source.
- The only documentation of this is a comment in the Formula phase-2 scripts: "NOTE: main_informer.py does not accept a --seed flag. Each run uses a distinct --des identifier so results are logged separately per seed." (`experiments/formula-A-sem/formula-A-sem-ph2.sh:34-35`; same in `Formula-A-pos-ph2.sh:41`, `formula-B-pos-ph2.sh:43`, `formula-B-sem-ph2.sh:40`).
- **Therefore "seed 2021/2022/2023" is a label in `--des` only.** Runs labelled with different seeds differ by unseeded randomness; runs with the same seed label are not reproducible and are not paired across experiments.
- Unseeded random sources in the shared code path: parameter init; `DataLoader(shuffle=True)` for train/val (`exp_informer.py:84`, `:98-103`); dropout; and in `ProbAttention._prob_QK` `torch.randint` key sampling (`models/attn.py:54`, also present in every experiment's `attn.py` that keeps ProbAttention) — relevant only when `--attn prob` (only the Baseline uses it); in the on-disk `models/model.py` the encoder and decoder self-attention both use `Attn = ProbAttention if attn == 'prob' else FullAttention` (`:36`, `:42`, `:61`), so with `--attn full` no `randint` sampling occurs there (each experiment's own `model.py` must be checked by its dossier).

---

## 7. Data pipeline (`data/data_loader.py`, `Dataset_ETT_hour`, `:15-99`)

- Used for `--data ETTh1` (`exp_informer.py:66`).
- CSV columns: `date,HUFL,HULL,MUFL,MULL,LUFL,LULL,OT`; 17,420 data rows (`wc -l` = 17421 incl. header) in `Informer2020-original/data/ETT/ETTh1.csv` (committed in `12dddbf`).
- **Split boundaries** (`:50-51`), hours: train `[0, 8640)`; val `[8640 − seq_len, 11520)`; test `[11520 − seq_len, 14400)` (12/4/4 months of 30 days). Rows 14400–17419 are never used.
- **Features** (`:55-59`): M/MS → all 7 columns after `date`; S → `[target]`.
- **Scaling** (`:61-64`): `utils.tools.StandardScaler` (`tools.py:56-76`) **fit on the train slice only** (`df_data[0:8640]`), per-column mean and **population std** (`numpy .std(0)`, ddof=0), applied to the whole series. `scale=True` is hard default (`:18`); no CLI exposes it.
- **Time features** (`:68-70`, `utils/timefeatures.py`): `timeenc = 1 if embed=='timeF' else 0` (`exp_informer.py:76`). With timeF and freq 'h': `time_features_from_frequency_str('h')` → `[HourOfDay, DayOfWeek, DayOfMonth, DayOfYear]` each scaled to [−0.5, 0.5] (`timefeatures.py:28-46`, `:74`, `:149-151`) → 4 columns. (timeenc 0 would give integer `[month, day, weekday, hour]`, `:136-148`.)
- **Windows** (`:79-93`, `__getitem__`): for index `s`: `seq_x = x[s : s+seq_len]`; `r_begin = s+seq_len−label_len`; `seq_y = y[r_begin : r_begin+label_len+pred_len]`; marks sliced identically. `__len__ = len(split) − seq_len − pred_len + 1` (`:96`). Example sl96/pl96: train 8449, val 2785, test 2785 (matches printed `train 8449 / val 2785 / test 2785`).
- `inverse` (`:73-76`, `:86-87`) is False in all runs, so targets are in standardized space.
- `cols` is accepted but ignored by `Dataset_ETT_hour` (only `Dataset_Custom`/`Dataset_Pred` use it).

Loader settings (`exp_informer.py:78-103`): train/val `shuffle=True, drop_last=True`; test `shuffle=False, drop_last=True` (so the last partial test batch is **dropped**: 2785 → 87×32 = 2784 windows evaluated, matching printed `test shape: (87, 32, 96, 7)` and `(2784, 96, 7)`); `num_workers=args.num_workers` (0).

---

## 8. Training / validation / test (`exp/exp_informer.py`)

- **Batch processing** (`_process_one_batch`, `:261-291`): `dec_inp = cat(batch_y[:, :label_len, :], zeros(B, pred_len, C))` (padding 0, `:269-273`); model called as `model(batch_x, batch_x_mark, dec_inp, batch_y_mark)` (`:285`); optional AMP autocast (`:275-280`); optional inverse transform of outputs (`:286-287`); target `batch_y[:, -pred_len:, f_dim:]` with `f_dim = -1` for MS else 0 (`:288-289`).
- **Optimizer**: `optim.Adam(model.parameters(), lr=args.learning_rate)` (`:107-109`), default Adam betas/eps, no weight decay.
- **Loss**: `nn.MSELoss()` (`:111-113`) regardless of `--loss`.
- **Epoch loop** (`train`, `:127-195`): `train_epochs` epochs (6); per step `zero_grad → loss → backward → step` (`:156-176`; GradScaler path if `use_amp`, `:144-145`, `:170-173`). After each epoch: `vali` on val **and on test** (`:180-181`; `vali` = average of per-batch MSE in eval mode, `:115-125`) and print `Epoch: N, Steps: S | Train Loss … Vali Loss … Test Loss …` (`:183-184`).
- **Early stopping** (`utils/tools.py:19-48`, `EarlyStopping`, created with `patience=args.patience, verbose=True`, `delta=0` at `exp_informer.py:139`): saves `checkpoint.pth` when val loss strictly improves (`score < best_score + delta` → counts as no improvement, `:34`); stops when counter ≥ patience (3) (`:37-38`). Checked **before** the LR update (`exp_informer.py:185-190`).
- **LR schedule** (`adjust_learning_rate`, `tools.py:4-17`, called with `epoch+1` after each epoch at `exp_informer.py:190`): `type1`: `lr = lr0 · 0.5^((epoch−1)//1)`. After epoch 1 → lr0 (unchanged), after epoch 2 → lr0/2, … So epochs 1 and 2 train at 1e-4, epoch 3 at 5e-5, epoch 4 at 2.5e-5, epoch 5 at 1.25e-5, epoch 6 at 6.25e-6. (`type2` is a fixed table, `:8-12`; unused.)
- **Checkpoint used for test**: at the end of `train`, `self.model.load_state_dict(torch.load(path + '/checkpoint.pth'))` (`:192-193`), i.e. the **best-validation** checkpoint. `test()` then uses that in-memory model (`:197-230`).
- **use_amp**: default False (`main_informer.py:54`); no script passes `--use_amp`; all printed Namespaces show `use_amp=False`.

---

## 9. Test metrics (`utils/metrics.py`)

`test()` concatenates predictions to `preds, trues ∈ R^{N × pred_len × C}` (`exp_informer.py:211-216`) and calls `metric(preds, trues)` (`:223`, `metrics.py:26-33`):

- `MAE = mean(|pred − true|)` (`metrics.py:11-12`), `MSE = mean((pred − true)²)` (`:14-15`) — **means over all elements** (windows × horizon × 7 channels), in **standardized** units (no inverse transform). Also RMSE, MAPE, MSPE (`:17-24`; MAPE/MSPE divide by `true`, which can be ~0 after standardization — not printed).
- Printed as `print('mse:{}, mae:{}'.format(mse, mae))` (`exp_informer.py:224`) — full float32 precision as Python repr. This is the only metric line scripts grep for.
- Saved: `./results/<setting>/metrics.npy` (`[mae, mse, rmse, mape, mspe]`), `pred.npy`, `true.npy` (`:219-228`), relative to cwd = `Informer2020-original/`. **None of these files are in the repository** (`Informer2020-original/results/` does not exist). The scripts' `mkdir -p "$RESULTS_DIR/${RUN_ID}"` creates a different, empty directory under the project root (`results/` at repo root contains only two empty Baseline dirs).

---

## 10. Masks (`utils/masking.py`)

- `TriangularCausalMask(B, L)` (`:3-11`): `[B,1,L,L]` bool, `triu(diagonal=1)` → True above the diagonal = masked future. Built inside `FullAttention.forward` when `mask_flag` and `attn_mask is None` (`models/attn.py:24-28`).
- `ProbMask` (`:13-24`): same upper-triangular mask gathered at the selected top-u query indices for ProbSparse.
- The model's `forward` passes `enc_self_mask=dec_self_mask=dec_enc_mask=None` (`models/model.py:79-85`), so masks come only from the `mask_flag` of each attention object (decoder self-attention is constructed with `mask_flag=True`, `model.py:61`; encoder and cross-attention with `False`, `:42`, `:64`).

---

## 11. Output locations

| Artifact | Path (relative to `Informer2020-original/`) | Code |
|---|---|---|
| checkpoint | `./checkpoints/<setting>/checkpoint.pth` | `exp_informer.py:132-134`, `tools.py:47` |
| metrics/preds | `./results/<setting>/{metrics,pred,true}.npy` | `exp_informer.py:219-228` |
| logs | `$PROJECT_ROOT/logs/<...>/<RUN_ID>.log` via `tee` | each script |

Only two empty checkpoint dirs exist in the repo: `Informer2020-original/checkpoints/informer_ETTh1_ftM_sl96_ll48_pl{96,192}_..._atprob_..._baseline_ph1_ETTh1_pred{96,192}_seed2021_0/` (from a local Baseline attempt; see Baseline dossier §G.2). No logs directory exists in the repo. **The notebooks' printed outputs are the only surviving results.**

---

## 12. Model-file copy mechanism — every script in the 13 non-Baseline folders

All paths: `INFORMER_DIR=$PROJECT_ROOT/Informer2020-original`, `EXP_DIR=$PROJECT_ROOT/experiments/<folder>`.

### 12.1 What each script copies, patches and cleans up

| Script | Copy commands (lines) | Files copied into `Informer2020-original/models/` | Also copied to `Informer2020-original/` root | Source patch | Cleanup |
|---|---|---|---|---|---|
| `exp1_distance_pre_softmax_decay/exp1_pre_distance.sh` | :53-58 | `__init__, attn, embed, encoder, decoder, model` | — | — | none |
| `exp1_distance_pre_softmax_decay/exp1_pre_dist_phase2.sh` | :56-61 | same 6 | — | — | none |
| `exp1_distance_post_softmax/exp1_alpha_0.5.sh` | :25 `cp -r ../experiments/exp1_distance_post_softmax/models/* ./models/` | **all**: `__init__, attn, decoder, embed, encoder, model, test_attn` | — | :33 `sed -i … "s/decay_a=[0-9.]*/decay_a=0.5/g" ./models/attn.py` | :106 `git checkout ./models/` |
| `exp1_distance_post_softmax/exp1_post_phase2_alpha0.5.sh` | byte-identical to the above (`diff` rc=0) | same | — | :33 same | :106 |
| `exp1_distance_post_softmax/exp1_remaining_ball.sh` | :25 `cp -r` | all 7 | — | :32 same sed (α=0.5) | none |
| `exp2_full_paper/exp2_phase1.sh` | :55 `cp -r "$EXP_DIR/models/"* ./models/` | **all**: `__init__, attn, decoder, distance_operator, embed, encoder, legendre_embedding, model` | — | :70 per-α `sed … ./models/embed.py` (α ∈ 0.5,1.0,2.0) | :146 `git checkout ./models/` |
| `exp2_full_paper/exp2_phase2_alpha0.5.sh` | :25 `cp -r` | all 8 | — | :33 sed embed.py α=0.5 | :106 |
| `exp3_label_only/exp3_phase1.sh` | :64-70 | `__init__, attn, embed, encoder, decoder, model, legendre_embedding` | — | — | :163 `git checkout ./models/` |
| `E-96-3b-Label-Temporal-Controlled/exp3b_phase1.sh` | :68-73, :77-78 | same 7 | `legendre_embedding.py` (:78) | — | :174 `git checkout -- ./models/`; :176 `rm -f $INFORMER_DIR/legendre_embedding.py` |
| `E-96-3b-Label-Temporal-Controlled/exp3b_phase2.sh` | :64-69, :73-74 | same 7 | `legendre_embedding.py` (:74) | — | :169, :171 |
| `exp5_label_order/exp5_label_order_ph1.sh` | :64-71 | `__init__, attn, embed, encoder, decoder, model, legendre_embedding, ordering_operator` | — | — | none |
| `exp5_label_order/exp5_label_order_ph2.sh` | :46-53 | same 8 | — | — | none |
| `exp5b_label_order_clean_delta_MV/e5b_lab_ord_clean_delta_mv_ph1.sh` | :64-69, :74 | `__init__, attn, embed, encoder, decoder, model, legendre_embedding` | — | — | none |
| `exp6_lod_post/exp6_lod_post_phase1.sh` | :86-91, :95-96 | same 7 | `legendre_embedding.py` (:96) | — | :186 `git checkout ./models/`; :188 `rm -f` |
| `exp6_lod_post/exp6_lod_post_ph2.sh` | :72-77, :81-82 | same 7 | `legendre_embedding.py` (:82) | — | :170, :172 |
| `exp6_lod_post/exp6_lod_post_phase2_a0.5.sh` | identical to `_ph2.sh` except a trailing newline (`diff`: line 261 only) | same | same | — | same |
| `exp6_lod_pre/exp6_lod_pre_phase1.sh` | :76-81, :85-86 | same 7 | `legendre_embedding.py` (:86) | — | :176, :178 |
| `exp6_lod_pre/exp6_lod_pre_phase2_a0.5.sh` | :74-79, :83-84 | same 7 | `legendre_embedding.py` (:84) | — | :172, :174 |
| `exp6_lod_pre/exp6_lod_pre_phase2_a2.0.sh` | :74-79, :83-84 | same 7 | `legendre_embedding.py` (:84) | — | :172, :174 |
| `Formula-A-pos/formula-A-pos-ph1.sh` | :73-78, :82 | `__init__, attn, embed, encoder, decoder, model, legendre_embedding` | — | — | none |
| `Formula-A-pos/Formula-A-pos-ph2.sh` | :76-81, :85 | same 7 | — | — | none |
| `formula-A-sem/formula-A-sem-ph1.sh` | :67-72 | `__init__, attn, embed, encoder, decoder, model` | — | — | none |
| `formula-A-sem/formula-A-sem-ph2.sh` | :70-75 | same 6 | — | — | none |
| `Formula-B-pos/formula-B-pos-ph1.sh` | :75-80, :84 | same 7 as Formula-A-pos | — | — | none |
| `Formula-B-pos/formula-B-pos-ph2.sh` | :78-83, :87 | same 7 | — | — | none |
| `Formula-B-sem/formula-B-sem-ph1.sh` | :72-77 | 6 (no legendre) | — | — | none |
| `Formula-B-sem/formula-B-sem-ph2.sh` | :75-80 | 6 | — | — | none |

`exp3b_*.sh` additionally prefix the run with `PYTHONPATH="$INFORMER_DIR/models:$INFORMER_DIR:$PYTHONPATH"` (`exp3b_phase1.sh:119`, `exp3b_phase2.sh:113`). No other script sets `PYTHONPATH`.

### 12.2 CLI args passed to `main_informer.py` by each script

All scripts pass `--model informer --data ETTh1 --root_path ./data/ETT/ --data_path ETTh1.csv --features M --seq_len 96 --label_len 48 --e_layers 2 --d_layers 1 --factor 5 --enc_in 7 --dec_in 7 --c_out 7 --d_model 512 --n_heads 8 --d_ff 2048 --dropout 0.05 --embed timeF --activation gelu --train_epochs 6 --patience 3 --learning_rate 0.0001 --batch_size 32 --itr 1 --attn full --des "$RUN_ID"`, plus `--pred_len` from a loop. Per-script extras and line ranges of the full argument block are in `knowledge_transfer/config_matrix.md` §2. Script-specific extras:

| Script(s) | Extra args beyond the common set |
|---|---|
| exp1_pre (both) | `--target OT --freq h --checkpoints ./checkpoints/ --s_layers "3,2,1" --padding 0 --decay_a "$alpha"/"$ALPHA" --loss mse --lradj type1 --num_workers 0` |
| exp1_post (3 scripts), exp2 (2), exp5 (2), exp5b | `--freq h` only |
| exp3_phase1.sh | `--target OT --freq h --checkpoints ./checkpoints/ --s_layers "3,2,1" --padding 0` **`--distil`** **`--mix`** `--loss mse --lradj type1 --num_workers 0` |
| exp3b (both) | `--target OT --freq h --padding 0` **`--distil`** **`--mix`** `--lradj type1 --num_workers 0` |
| exp6_post (3), exp6_pre (3) | `--freq h --decay_a <0.5 / 1.0 / 2.0 or "$DECAY_A">` |
| Formula-A-pos (2) | `--freq h --pe_mode ordering_pos` |
| formula-A-sem (2) | `--freq h --pe_mode delta_pos` |
| Formula-B-pos (2) | `--freq h --pe_mode formula_b_pos` |
| Formula-B-sem (2) | `--freq h --pe_mode formula_b_sem` |

**Flag hazards:**
- `--distil` and `--mix` are `store_false` (`main_informer.py:35`, `:43`). As written, `exp3_phase1.sh:128,133`, `exp3b_phase1.sh:143,146`, `exp3b_phase2.sh:137,140` would run with **distil=False, mix=False** (run names `…_dtFalse_mxFalse_…`). The exp3 and exp3b notebooks print `distil=True, mix=True` and `dtTrue_mxTrue` → those runs were **not** produced by the scripts as they now exist (§14).
- `--decay_a` passed on the CLI by exp1_pre scripts (`exp1_pre_distance.sh:122`, `exp1_pre_dist_phase2.sh:127`) is incompatible with the V0 argparse its notebook printed (no `decay_a` key) → those scripts are not what ran (§14).
- `--pe_mode delta_pos` (formula-A-sem) is not in the `main_informer.py` help list but is accepted (no `choices`) and is what `formula-A-sem/models/model.py:28` checks for.
- `--loss mse` is a no-op (§8).

### 12.3 `sed`-based α injection (exp1_post, exp2)

- exp1_post: `sed "s/decay_a=[0-9.]*/decay_a=${ALPHA}/g" ./models/attn.py` (`exp1_alpha_0.5.sh:33`). In `exp1_distance_post_softmax/models/attn.py` the only match is the constructor default at `:11` (`…, output_attention=False, decay_a=1.0)`). But `exp1_distance_post_softmax/models/model.py:31`, `:50`, `:52` construct the attention with an **explicit** `decay_a=decay_a`, where `decay_a` is `Informer.__init__`'s own parameter (default 1.0, `model.py:16`) and no committed `exp_informer.py` supplies a usable value (§4.1). **Per the repository code, the sed-patched default would be overridden by the explicit 1.0**, so the "alpha0.5" runs would execute α=1.0. Whether the executed `model.py` matched the repo copy is not established; the exp1_post dossier must verify this.
- exp2: `sed … ./models/embed.py` (`exp2_phase1.sh:70`, `exp2_phase2_alpha0.5.sh:33`) matches the literal `decay_a=1.0,` at `exp2_full_paper/models/embed.py:122` inside the embedding constructor; whether anything downstream overrides it must be checked in the exp2 dossier.
- `--decay_a` on the CLI is **not** used by exp1_post or exp2 scripts; their printed Namespace shows `decay_a` absent (exp2, `exp1_post.ipynb`) or `decay_a=1.0` (`Exp1_post_alpha0_5.ipynb`).

### 12.4 Cleanup semantics

`git checkout ./models/` restores only **git-tracked** files of `Informer2020-original/models/` to the Drive repo's index/HEAD at run time (if the Drive project root was a git working copy — NOT ESTABLISHED; the Baseline notebook shows a `.git` only inside the separate `Informer2020/`). Untracked files copied by `cp -r` (e.g. `distance_operator.py`, `ordering_operator.py`, `test_attn.py`) are **not removed**. Scripts with no cleanup (exp1_pre, exp1_post `remaining_ball`, exp5, exp5b, all Formula scripts) leave their files in `models/` for whatever runs next. `rm -f $INFORMER_DIR/legendre_embedding.py` runs only after the loop finishes; an interrupted run leaves the root-level copy.

---

## 13. Stale-file / import analysis (scripts as written in the repo)

Imports of each experiment's `models/*.py` (non-stdlib/torch) versus files its scripts copy:

| Experiment | Imports found (file:line) | All imported model modules copied? | Imports resolved from |
|---|---|---|---|
| exp1_pre | `model.py:5-9` → `utils.masking`, `models.encoder`, `models.decoder`, `models.attn`, `models.embed`; `attn.py:8` → `utils.masking` | yes | copied `models/`; `utils/` shared |
| exp1_post | same as exp1_pre (`model.py:5-9`, `attn.py:8`) | yes (`cp -r`) | same |
| exp2 | `model.py:5-9`; `embed.py:107-111` → `sys.path.insert(0, dirname(__file__))`, `legendre_embedding`, `distance_operator`; `legendre_embedding.py:4` → `scipy.special` | yes (`cp -r`) | `models/` dir (inserted first on `sys.path`) |
| exp3 | `model.py:5-9`; `embed.py:106-109` → `sys.path.insert`, `legendre_embedding` | yes | `models/` |
| exp3b | `model.py:5-9`; `embed.py:5` → top-level `from legendre_embedding import …` | yes (models/ and root) | `PYTHONPATH` puts `models/` first (`exp3b_phase1.sh:119`) |
| exp5 | `model.py:5-9`; `embed.py:104-117` → `sys.path.insert`, `legendre_embedding`, `ordering_operator` | yes | `models/` |
| exp5b | `model.py:5-9`, `:25` (`from models.embed import DataEmbeddingDecoder`); `embed.py:105-108`, `:174-177` → `sys.path.insert`, `legendre_embedding` | yes | `models/` |
| exp6_post | `model.py:5-9` → `utils.tools.dotdict`, `models.embed/attn/encoder/decoder`; `embed.py:4` → top-level `from legendre_embedding import …` | yes | no `PYTHONPATH`; `sys.path[0]` = `Informer2020-original/` (script dir of `main_informer.py`) → **root copy** (copied by script) |
| exp6_pre | same pattern (`model.py:5-9`, `embed.py:4`) | yes | root copy |
| Formula-A-pos | `model.py:5-9` (`DataEmbedding, DataEmbedding_ordering_pos`); `embed.py:157-159` → `sys.path.insert`, `legendre_embedding` | yes | `models/` |
| formula-A-sem | `model.py:5-9` (`DataEmbedding, DataEmbedding_delta_pos`) | yes (no legendre needed) | — |
| Formula-B-pos | `model.py:5-9` (`DataEmbedding_formula_b_pos`); `embed.py:181-183` → `sys.path.insert`, `legendre_embedding` | yes | `models/` |
| Formula-B-sem | `model.py:5-9` (`DataEmbedding_formula_b_sem`) | yes | — |

**Result: for every script as written, every model module imported by the experiment is copied by that script. No missing-module stale risk exists at the `models/` level.**

Remaining stale-file risks:
1. **Shared runner (biggest risk).** `main_informer.py`, `exp/exp_informer.py`, `data/data_loader.py`, `utils/*.py` are never copied; their run-time versions varied (§5) and for all Apr-5 runs are NOT ESTABLISHED FROM CODEBASE. `exp_informer.py` version also determines whether `decay_a`/`pe_mode` reach the model at all (§4.1).
2. **Scripts on disk ≠ scripts executed** for exp1_pre, exp1_post phase 1/2 (Apr), exp2, exp3, exp3b (§14). For these the executed copy list is NOT ESTABLISHED FROM CODEBASE.
3. **Root-level `legendre_embedding.py` precedence.** exp6's `embed.py:4` resolves `legendre_embedding` from `Informer2020-original/legendre_embedding.py` (sys.path[0]) — the scripts copy it fresh, but if a stale root copy from another experiment (exp3b copies a different version, md5 a7f59f00) survived and a script failed to copy, the wrong version would load. The exp6 scripts do copy it, so this is only a failure-mode risk.
4. **Leftover untracked modules** in `models/` (`distance_operator.py`, `ordering_operator.py`, `test_attn.py`) from earlier experiments are harmless unless imported; no other experiment imports them.
5. **Utils dependency:** exp6 `model.py:5` imports `utils.tools.dotdict` (present, `tools.py:50-54`).

---

## 14. Script ↔ notebook provenance (which script actually ran)

Evidence: command in the notebook, `ls -la` size of the script at run time, run-name `des` strings, Namespace keys, and git add-dates.

| Experiment | Notebook runs | Script name in notebook | Exists in repo? | Size at run (ls) vs repo | Consistency of printed runs with repo script |
|---|---|---|---|---|---|
| exp1_pre | `exp1_phase1_pre.ipynb` cells 6, 9 | `exp1_pre_distance.sh`, `exp1_pre_dist_phase2.sh` | yes (both added `663f97e`, 2026-08-16 "missing scripts corrected") | 6344 B vs 7214 B (ph1) | des format matches; **Namespace lacks `decay_a` but repo script passes `--decay_a`** → repo scripts are not what ran |
| exp1_post | `exp1_post.ipynb` cells 6, 11 | `exp1_post_phase1.sh`, `exp1_post_phase2.sh` | **no** | 7463 B vs — | ph1 α∈{0.5,1.0,2.0} × {96,192}; ph2 α=1.0 × {48,96,192,336} × 3 seeds; no repo script produces these |
| exp1_post | `Exp1_post_alpha0_5.ipynb` cell 6 | `exp1_alpha0.5.sh` | **no** (repo has `exp1_alpha_0.5.sh`) | cell output: "No such file or directory" | failed |
| exp1_post | `Exp1_post_alpha0_5.ipynb` cell 7 | `exp1_remaining_ball.sh` | yes | — | 2 runs (pred 192, 336; seed 2023; α=0.5 label) match script loop (`:28-29`, `:37`) |
| exp1_post | `Exp1_post_alpha0_5.ipynb` cell 2 | `experiments/exp1_distance_post_softmax/setup_dataset.sh` | **no** | ran successfully | — |
| exp2 | `exp2.ipynb` cells 5, 10 | `exp2_phase1.sh`, `exp2_phase2.sh` | ph1 yes (added `663f97e` Aug 16); ph2 **no** | 7821 B vs 7859 B (ph1) | printed des `exp2_lod_ph1_ETTh1_pred{96,192}_seed2021` and `exp2_ph2_ETTh1_lod_pred{48,96,192}_seed{2021,2022,2023}`; repo scripts would print `exp2_ph1_ETTh1_alpha{α}_…` (6 runs) and `exp2_ph2_ETTh1_alpha0.5_pred{192,336}_…` → mismatch |
| exp3 | `exp3.ipynb` cell 5 | `exp3_label_only.sh` | **no** (repo: `exp3_phase1.sh`, added Aug 16) | 8665 B vs 9543 B | des matches repo RUN_ID format, but printed `dtTrue_mxTrue` contradicts repo script's `--distil --mix` |
| exp3b | `exp3b.ipynb` cells 6, 9 | `exp3b.sh`, `exp3b_phase2.sh` | ph1 **no** (repo: `exp3b_phase1.sh`); ph2 yes (both added `095579f`, Aug 16 "script for exp3b gen") | 9272 B vs 8413 B (ph1) | des matches; printed `dtTrue_mxTrue` contradicts `--distil --mix` in both repo scripts |
| exp5 | `Exp5_label_order.ipynb` cells 6, 9 | `exp5_label_order_ph1.sh`, `exp5_label_order_ph2.sh` | yes | 9601 B = 9601 B (ph1) | consistent |
| exp5b | `exp5b_…ipynb` cell 7 | `e5b_lab_ord_clean_delta_mv_ph1.sh` | yes | 8993 B = 8993 B | consistent |
| exp6_post | `EXP_6_LOD_POST.ipynb` cells 4, 6 | `exp6_lod_post_phase1.sh`, `exp6_lod_post_ph2.sh` | yes | — | consistent (decay_a 0.5/1.0/2.0 in ph1, 0.5 in ph2) |
| exp6_pre | `Exp6_LOD_PRE.ipynb` cells 5, 8, 10 | `exp6_lod_pre_phase1.sh`, `…_phase2_a2.0.sh`, `…_phase2_a0.5.sh` | yes | — | consistent |
| Formula-A-pos | `Ordering_Formula_A_Pos.ipynb` cells 5, 6 | `formula-A-pos-ph1.sh`, `formula-A-pos-ph2.sh` | ph1 yes; ph2 present only as **`Formula-A-pos-ph2.sh`** (capital F; Colab/Linux is case-sensitive, so the executed file had a different name) | 7555 B = 7555 B (ph1) | consistent (`pe_mode='ordering_pos'`) |
| formula-A-sem | `Order_Formula_A_sem.ipynb` cells 5, 6 | `formula-A-sem-ph1.sh`, `…-ph2.sh` | yes | 6849 B = 6849 B | consistent (`pe_mode='delta_pos'`) |
| Formula-B-pos | `Order_formula_b_pos (1).ipynb` cells 5, 6 | `formula-B-pos-ph1.sh`, `…-ph2.sh` | yes | 7763 B = 7763 B | consistent (`pe_mode='formula_b_pos'`) |
| Formula-B-sem | `Order_Forumla_B_sem.ipynb` cells 5, 6 | `formula-B-sem-ph1.sh`, `…-ph2.sh` | yes | 7252 B = 7252 B | consistent (`pe_mode='formula_b_sem'`) |

---

## 15. Current on-disk `Informer2020-original/models/` versus experiments

md5 (first 8 hex, from `_manifest.md` §5, re-verified with `md5 -q`): `__init__ d41d8cd9` (empty), `attn 9705590c`, `decoder 1b3e3c99`, `embed 07362b06`, `encoder 6dfa9298`, `legendre_embedding 1edee49d`, `model 55b6df41`.

| On-disk file | Identical to experiment copies in |
|---|---|
| `attn.py` 9705590c | exp2, exp3, exp3b, exp5, Formula-A-pos (and `00073ab`'s attn.py) |
| `decoder.py` 1b3e3c99 | Formula-A-pos only (differs from e2173c2e only by a trailing newline, `git diff 00073ab HEAD`) |
| `encoder.py` 6dfa9298 | Formula-A-pos only (differs from a90d3931 only by 4 removed comment lines, `git diff 00073ab HEAD`) |
| `legendre_embedding.py` 1edee49d | exp3, Formula-A-pos, Formula-B-pos |
| `embed.py` 07362b06 | **none** |
| `model.py` 55b6df41 | **none** |

Implications:
- The on-disk `models/` is **not any single experiment's file set** and **not vanilla**: `model.py:9` imports `DataEmbedding_ordering_sem` and `model.py:25-33` dispatches `pe_mode` ∈ {`vanilla`, `ordering_sem`} (no experiment in scope passes `ordering_sem`); `embed.py:117-172` defines `DataEmbedding_ordering_sem`; a `legendre_embedding.py` is present but not imported by the on-disk `model.py`/`embed.py`. Closest match: Formula-A-pos (4 of 6 non-empty files identical; `embed.py` and `model.py` differ).
- It equals git HEAD, last changed by `849ad99` (2026-07-27, "ordering in positional and sem space latest"). Because many scripts end with `git checkout ./models/`, this is the state those scripts reset to — i.e. it is a "reset baseline" of the Drive repo, not a post-run snapshot of any experiment.
- The vanilla `DataEmbedding` in the on-disk `embed.py:100-114` ("Zhou's original DataEmbedding — unchanged", sinusoidal `PositionalEmbedding` `:7-23` + `TokenEmbedding` `:26-38` + `TimeFeatureEmbedding` `:88-97`) is the reference sinusoidal-PE path, but it is reachable only via `pe_mode='vanilla'`, and the on-disk `model.py` cannot be constructed by the current `exp_informer.py` (no `decay_a` parameter → TypeError, §4.1).
- The closest-to-vanilla committed tree is `00073ab` (2026-04-21): `model.py` md5 28546fe6 (= exp2/exp3/exp3b/exp5 `model.py`), `attn.py` 9705590c, `encoder.py` a90d3931, `decoder.py` e2173c2e, `embed.py` f5fccf8a (matches no experiment; plain `DataEmbedding` with sinusoidal PE). Whether that equals upstream vanilla Informer: NOT ESTABLISHED FROM CODEBASE.

---

## 16. Notebook-level patches and dataset download

- **`np.Inf → np.inf`**: every non-Baseline notebook except `Exp1_post_alpha0_5.ipynb` contains a cell that reads `Informer2020-original/utils/tools.py`, `content.replace('np.Inf', 'np.inf')`, and writes it back (`exp1_phase1_pre.ipynb` cell 5; `exp1_post.ipynb` 5; `exp2.ipynb` 4; `exp3.ipynb` 4; `exp3b.ipynb` 5; `Exp5_label_order.ipynb` 5; `exp5b_label_order_clean_delta_MV.ipynb` 5; `EXP_6_LOD_POST.ipynb` 3; `Exp6_LOD_PRE.ipynb` 3; `Ordering_Formula_A_Pos.ipynb` 4; `Order_Formula_A_sem.ipynb` 4; `Order_formula_b_pos (1).ipynb` 4; `Order_Forumla_B_sem.ipynb` 4). The Baseline notebook documents doing it by hand (markdown cell 2). The committed `tools.py:26` already has `np.inf` (changed in `12dddbf`, 2026-05-16). The only `np.Inf` use was `EarlyStopping.val_loss_min` (affects only the first "Validation loss decreased (inf --> …)" print). Motivation (documented in the cell comment): NumPy 2.0 removed `np.Inf`.
- **Dataset**: notebooks download `https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv` to `Informer2020-original/data/ETT/ETTh1.csv` only if absent (e.g. `exp1_phase1_pre.ipynb` cell 4). `Exp1_post_alpha0_5.ipynb` cell 2 additionally ran a `setup_dataset.sh` from the exp1_post folder (not in repo) which printed `Length: 2589657`, `Lines: 17421`. The committed CSV has 17421 lines; whether byte-identical to the downloaded file: NOT ESTABLISHED FROM CODEBASE (no checksum recorded).
- `Informer2020-original/requirements.txt` pins `torch==1.8.0, numpy==1.19.4, pandas==0.25.1, scikit_learn==0.21.3, matplotlib==3.1.1`; no notebook installs these; the need for the `np.Inf` patch implies NumPy ≥ 2.0 was used (inference). Actual versions: NOT ESTABLISHED FROM CODEBASE.

---

## 17. Shell-level behaviours common to the scripts

- `if python … 2>&1 | tee "$RUN_LOG"; then` (most scripts) evaluates `tee`'s exit status; Python failures are detected only by a later `grep -q "^mse:"`. exp3b and exp6 scripts use `PYTHON_EXIT=${PIPESTATUS[0]}` instead (e.g. `exp3b_phase1.sh:156`, `exp6_lod_post_ph2.sh:151`).
- Resume logic skips a run whose log already contains `^mse:` or `STATUS: COMPLETED` (e.g. `exp1_pre_distance.sh:86`, `exp5_label_order_ph1.sh:92`). A stale log from a previous code version would therefore silently suppress a re-run. `exp1_remaining_ball.sh:44-46` instead renames an existing log to `.old_<timestamp>`.
- Summary extraction uses `grep -oP` (GNU-only) in several scripts.
- Interpreter is `python` in some scripts and `python3` in others (e.g. `exp3_phase1.sh:105` `python3`; `exp1_pre_distance.sh:95` `python`); on Colab both resolve to the same interpreter (not verifiable from the repo).

---

## 18. Open questions (NOT ESTABLISHED FROM CODEBASE)

1. The `main_informer.py`, `exp_informer.py`, `data_loader.py`, `utils/*` used by every Apr-5 run (exp1_pre, exp1_post phases 1-2, exp2, exp3, exp3b, exp5, exp5b).
2. The exact `exp_informer.py` used by the May-16 `Exp1_post_alpha0_5.ipynb` runs and by the Aug-5 Formula runs (inferred E0 and E1 respectively from dates and Namespace keys; not proven).
3. The executed versions of the scripts that are missing or differ from the repo (exp1_pre ×2, exp1_post phase 1/2, exp2 ×2, exp3, exp3b phase 1, `setup_dataset.sh` in exp1_post, `formula-A-pos-ph2.sh`).
4. How α values other than 1.0 reached the exp1_pre and exp1_post models (CLI not accepted by the V0 argparse; `sed` default overridden by `model.py` per repo code).
5. Whether the Drive project root was a git working copy (needed for `git checkout ./models/` to do anything) and what its HEAD was at each run.
6. Contents of `Informer2020-original/models/` immediately before each run (depends on the previous run's cleanup).
7. Library versions; whether runs were on GPU for all notebooks (Namespace shows `use_gpu=True`, consistent with GPU availability, but device model is only in Baseline metadata: T4).
8. Byte identity of the downloaded ETTh1.csv with the committed one.
