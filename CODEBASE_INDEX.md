# CODEBASE_INDEX — where to look before you change anything

**Purpose.** This is a navigation index for the ETTh1 positional-encoding ablation repository (Informer-based). It is a supporting document of the knowledge-transfer handover; the main narrative is in [`KNOWLEDGE_TRANSFER.md`](KNOWLEDGE_TRANSFER.md). This file only tells you **which file, class, function and line** implements each piece of behaviour, how the pieces are wired together at run time, and what you must check before you edit anything. It does not explain results or rationale.

**The repository is authoritative.** Every line number here was taken from the files on disk at git HEAD `a138b0c` (AST listing with `python3 -I` + `ast`, `grep -n`, `md5`). Supporting facts came from `knowledge_transfer/_manifest.md`, `knowledge_transfer/shared_environment.md`, `knowledge_transfer/config_matrix.md`, sections A and H of the 14 files in `knowledge_transfer/dossiers/`, and the two verification logs (`_verification_log_set1.md`, `_verification_log_set2.md`; their corrections supersede earlier text). If this index and the code disagree, the code wins. Anything that cannot be proven from the repository is marked **NOT ESTABLISHED FROM CODEBASE**.

**Conventions.**
- All paths are relative to the repository root `Dist-Abl-PRL-All-Exs-ETTH1/`.
- `INF/` = `Informer2020-original/`. `EXP/<folder>/` = `experiments/<folder>/`.
- `file:N` = line N; `file:N-M` = inclusive range. `Class.method:N` = the `def` line.
- md5 values are the first 8 hex characters.
- Experiments are named by their **folder name** and **paper-facing name** only (never "Exp 1/2/4/5" numbers). Folder names must never be renamed.

| Folder (`experiments/<folder>`) | Paper-facing name |
|---|---|
| `Baseline` | Baseline |
| `exp1_distance_pre_softmax_decay` | Distance Decay - Pre Softmax |
| `exp1_distance_post_softmax` | Distance Decay - Post Softmax |
| `exp2_full_paper` | Label, Order, and Distance |
| `exp3_label_only` | Label only (excluding Temporal Embedding) |
| `E-96-3b-Label-Temporal-Controlled` | Label with Temporal Embedding |
| `exp5_label_order` | Label + Order - Pre Attention |
| `exp5b_label_order_clean_delta_MV` | Label + Order (Decoupled Value Delta) |
| `exp6_lod_post` | Full LOD (Distance Post-Softmax) |
| `exp6_lod_pre` | Full LOD (Distance Pre-Softmax) |
| `Formula-A-pos` | Delta Ordering in Positional (Legendre) Space |
| `formula-A-sem` | Delta Ordering Semantic Space |
| `Formula-B-pos` | Normalized Delta Ordering in Positional (Legendre) Space |
| `Formula-B-sem` | Normalized Delta Ordering in Semantic Space |

---

## Contents

1. Repository map
2. THE EXECUTION MODEL (read this first)
3. Shared runner reference (`Informer2020-original/`)
4. Per-experiment sections (14)
5. Cross-reference index: "where is X implemented"
6. Dependency graphs
7. "Before you change anything" checklist
8. Discrepancies found while building this index

---

## 1. Repository map

```
Dist-Abl-PRL-All-Exs-ETTH1/
├── Informer2020-original/        SHARED RUNNER. Every non-Baseline experiment runs here (after its models/*.py are copied in). See §2, §3.
│   ├── main_informer.py          CLI entry point: argparse, dataset table, itr loop, setting string. Never copied over.
│   ├── exp/exp_basic.py          Exp_Basic: device selection, calls _build_model().
│   ├── exp/exp_informer.py       Exp_Informer: model construction (passes pe_mode/decay_a), data loaders, train/vali/test, metrics print.
│   ├── data/data_loader.py       Dataset_ETT_hour (used for ETTh1), split borders, scaler, windowing. Other Dataset_* unused.
│   ├── data/ETT/ETTh1.csv        Dataset (17,421 lines incl. header).
│   ├── utils/masking.py          TriangularCausalMask, ProbMask.
│   ├── utils/metrics.py          MAE/MSE/RMSE/MAPE/MSPE, metric().
│   ├── utils/timefeatures.py     timeF features (HourOfDay, DayOfWeek, DayOfMonth, DayOfYear for freq 'h').
│   ├── utils/tools.py            adjust_learning_rate, EarlyStopping (checkpoint save), dotdict, StandardScaler.
│   ├── models/                   OVERWRITE TARGET. Contents = git HEAD reset state, NOT vanilla Informer and NOT any single experiment (§2.2).
│   ├── checkpoints/              Two EMPTY dirs from a local Baseline attempt (May 16). No results.
│   ├── scripts/ETTh1.sh, ETTh2.sh, ETTm1.sh, WTH.sh   Generic Informer scripts; no notebook or experiment script calls them.
│   ├── README.md, LICENSE, Dockerfile, Makefile, environment.yml, requirements.txt, img/   Informer project files; not on any execution path (requirements.txt pins torch 1.8.0 / numpy 1.19.4, which the notebooks did not use — see shared_environment.md §16).
├── experiments/                  The 14 in-scope experiment folders (exactly 14 subfolders; nothing else).
│   └── <folder>/                 notebook(s) (*.ipynb, Colab), run scripts (*.sh), README/theory notes, models/*.py (except Baseline).
├── knowledge_transfer/           Handover docs: _manifest.md, shared_environment.md, config_matrix.md, dossiers/ (14), comparisons/ (9), verification logs.
├── KNOWLEDGE_TRANSFER.md         Main handover document (separate writer).
├── CODEBASE_INDEX.md             This file.
├── Archived_experiments/         OUT OF SCOPE. Five older ordering experiments (exp4_* folders). Located at the REPO ROOT, not under experiments/ (§8).
├── Audit/                        OUT OF SCOPE. Earlier audit notes (EXPERIMENT_*_AUDIT.md etc.). Not evidence.
├── results/                      OUT OF SCOPE. Two EMPTY dirs `baseline_ph1_ETTh1_pred{96,192}_seed2021/` (created by `mkdir -p` in a script). No metrics files.
├── md.md                         OUT OF SCOPE.
├── colab_mse_results.xlsx        OUT OF SCOPE. Spreadsheet of results; not evidence (results evidence = notebook cell outputs only).
├── ~$colab_mse_results.xlsx      Office lock file (ignore).
├── .bob/plugins, .claude/        Tool configuration directories; not code. (Several exp6 files end with the comment "# Made with Bob".)
└── .git/                         HEAD a138b0c. Relevant runner commits: 00073ab (2026-04-21), 12dddbf (2026-05-16), 849ad99 (2026-07-27), b2b73f5 (2026-08-16).
```

Results that exist anywhere in the repository are **only** the printed `mse:..., mae:...` lines in notebook cell outputs. No `metrics.npy`, `pred.npy`, logs or checkpoints survive (`shared_environment.md` §9, §11).

---

## 2. THE EXECUTION MODEL (read this first)

### 2.1 The chain

```
Colab notebook  experiments/<folder>/<name>.ipynb
  │  mounts Drive, os.chdir('/content/drive/MyDrive/Dist-Abl-PRL-All-Exs-ETTH1')
  │  downloads ETTh1.csv into Informer2020-original/data/ETT/ if missing
  │  rewrites Informer2020-original/utils/tools.py: np.Inf -> np.inf
  ▼
!bash experiments/<folder>/<script>.sh
  │  INFORMER_DIR="$PROJECT_ROOT/Informer2020-original"
  │  cp experiments/<folder>/models/*.py  ->  Informer2020-original/models/      ← OVERWRITES the shared models
  │  (some scripts) also cp legendre_embedding.py -> Informer2020-original/ (root); optional sed patch
  │  cd Informer2020-original ; python -u main_informer.py <args>   (one call per pred_len × seed-label [× alpha])
  │  (some scripts) git checkout ./models/ ; rm -f Informer2020-original/legendre_embedding.py
  ▼
Informer2020-original/main_informer.py
  │  :7-67 argparse → :69 parse_args → :79-92 dataset table → :98-99 print Namespace
  │  :103-121 itr loop: :105-108 setting string → :110 Exp_Informer(args) → :112 exp.train → :115 exp.test
  ▼
Informer2020-original/exp/exp_basic.py  Exp_Basic.__init__:6 → :8 _acquire_device → :9 self._build_model().to(device)
  ▼
Informer2020-original/exp/exp_informer.py  Exp_Informer._build_model:25
  │  :32-56 model_dict[args.model](21 positional args ..., pe_mode=getattr(...):54, decay_a=getattr(...):55)
  ▼
Informer2020-original/models/model.py   ← at run time this is the EXPERIMENT's copied model.py
  │  Informer.__init__  → embedding class (models/embed.py) → attention classes (models/attn.py)
  │  → Encoder/EncoderLayer/ConvLayer (models/encoder.py) → Decoder/DecoderLayer (models/decoder.py)
  │  → extra modules imported by embed.py (legendre_embedding.py, distance_operator.py, ordering_operator.py)
  ▼
exp_informer.py train:127 (loop :147-190) → vali:115 → EarlyStopping (utils/tools.py:19-48) → best checkpoint reload :192-193
  → test:197 → metric (utils/metrics.py:26-33) → print 'mse:{}, mae:{}' :224
```

Evidence for the copy step: e.g. `experiments/exp1_distance_pre_softmax_decay/exp1_pre_distance.sh:31` (`INFORMER_DIR`), `:53-58` (`cp`), `:95` (`python -u main_informer.py`). The full per-script copy/patch/cleanup table is `knowledge_transfer/shared_environment.md` §12.1 and is reproduced per experiment in §4 below.

**Therefore: executed program = the experiment's copied `models/*.py` + the never-copied shared files `main_informer.py`, `exp/`, `data/`, `utils/` as they were on Google Drive at run time.**

### 2.2 Consequences you must internalise

1. **`INF/models/` on disk is not vanilla Informer and not any single experiment.** It equals git HEAD (last changed by `849ad99`, 2026-07-27). Its `model.py:9` imports `DataEmbedding_ordering_sem`, `model.py:24-33` dispatches `pe_mode ∈ {'vanilla','ordering_sem'}` (no in-scope experiment passes `ordering_sem`), and `INF/models/legendre_embedding.py` exists although nothing on disk imports it. Byte-identity: `attn.py 9705590c`, `decoder.py 1b3e3c99`, `encoder.py 6dfa9298`, `legendre_embedding.py 1edee49d` match `Formula-A-pos`; `embed.py 07362b06` and `model.py 55b6df41` match no experiment. The closest-to-vanilla committed tree is `git show 00073ab:Informer2020-original/models/*` (model 28546fe6, attn 9705590c, encoder a90d3931, decoder e2173c2e, embed f5fccf8a). Whether 00073ab equals upstream zhouhaoyi/Informer2020: NOT ESTABLISHED FROM CODEBASE.
2. **Baseline did not run from this repository's runner.** `experiments/Baseline/baseline_phase1.sh:9` and `baseline_phase2.sh:8` set `INFORMER_DIR="$PROJECT_ROOT/Informer2020"`, a Drive folder that is not in the repo and not in git history; the notebook ran the scripts from inside that folder (`BaseLine_Model (1).ipynb` cells 4, 5). Baseline scripts copy no model files. The Baseline's executed model code: NOT ESTABLISHED FROM CODEBASE.
3. **The current shared runner cannot construct most experiments' models unchanged.** `INF/exp/exp_informer.py:54-55` passes `pe_mode=` and `decay_a=` as keyword arguments. `Informer.__init__` signatures:
   - `exp1_distance_pre_softmax_decay`, `exp1_distance_post_softmax` (`model.py:16`: `device=..., decay_a=1.0`) → TypeError on `pe_mode`.
   - `exp2_full_paper`, `exp3_label_only`, `E-96-3b-Label-Temporal-Controlled`, `exp5_label_order`, `exp5b_label_order_clean_delta_MV` (`model.py:16`: ends at `device=...`) → TypeError.
   - `Formula-A-pos`, `formula-A-sem`, `Formula-B-pos`, `Formula-B-sem` (`model.py:17-18`: `device=..., pe_mode='vanilla'`) → TypeError on `decay_a`.
   - on-disk `INF/models/model.py:17-18` (`pe_mode='vanilla'`) → TypeError on `decay_a`.
   - Only `exp6_lod_pre` and `exp6_lod_post` (`model.py:16`: `decay_a=1.0, **kwargs`) are constructible today.
   Runner history (`git log -- Informer2020-original/exp/exp_informer.py`): `00073ab` (21 positional args, no extras) → `849ad99` (`pe_mode` as 22nd positional) → `b2b73f5` (keyword `pe_mode=`, `decay_a=`). All Apr-5 runs predate the first commit; their runner is NOT ESTABLISHED FROM CODEBASE (`shared_environment.md` §4.1, §5).
4. **Scripts on disk are not always the scripts that ran.** Several notebooks call scripts that are missing from the repo, or whose repo version is a later reconstruction (§4 per experiment; `shared_environment.md` §14).
5. **Git cleanup inside scripts mutates `INF/models/`.** Scripts ending with `git checkout ./models/` (or `git checkout -- ./models/`) reset tracked files of `INF/models/` to the index; untracked files copied by `cp -r` (e.g. `distance_operator.py`, `ordering_operator.py`, `test_attn.py`) are NOT removed. Scripts without cleanup leave their files in place for whatever runs next. Some scripts also `rm -f Informer2020-original/legendre_embedding.py`. `experiments/exp1_distance_post_softmax/exp1_remaining_ball.sh:103` is a comment stating the directory "isn't a git repo" (documented motivation only). Whether the Drive project root was a git working copy at run time: NOT ESTABLISHED FROM CODEBASE.
6. **No RNG seeding anywhere.** No `--seed` argument in `INF/main_informer.py:7-67`; no `manual_seed`, `random.seed`, `np.random.seed`, `cudnn.deterministic/benchmark` in any `.py` or `.sh` under `INF/` or `experiments/` (re-checked by grep for this index). "seed2021/2022/2023" exist only inside `--des` / run names.
7. **Import resolution depends on how the module is imported.** `sys.path.insert(0, os.path.dirname(__file__))` + `from legendre_embedding import ...` resolves to `INF/models/` (the copied file). A bare module-level `from legendre_embedding import ...` (E-96-3b `embed.py:5`, exp6 `embed.py:4`) resolves via `PYTHONPATH` (E-96-3b scripts put `INF/models` first) or via `sys.path[0]` = `INF/` (exp6 → the root copy `INF/legendre_embedding.py` made by the script).

---

## 3. Shared runner reference (`Informer2020-original/`)

md5 / line counts (current): `main_informer.py 33591f6d (121)`, `exp/exp_basic.py 800d783d (35)`, `exp/exp_informer.py 9e38830e (291)`, `data/data_loader.py bc7019e7 (379)`, `utils/masking.py e2d2346d (23)`, `utils/metrics.py 6bab9d0b (32)`, `utils/timefeatures.py 70fa9c23 (151)`, `utils/tools.py 99ebbccc (75)`; `exp/__init__.py`, `utils/__init__.py` empty; `data/__init__.py` 1 byte.

### 3.1 `INF/main_informer.py` (module script; no classes or functions)

| Lines | What |
|---|---|
| 5 | `from exp.exp_informer import Exp_Informer` |
| 7-67 | **argparse block**. Notable: `--model` :9 (required), `--data` :11, `--seq_len` :19, `--label_len` :20, `--pred_len` :21, `--factor` :33, `--padding` :34, `--distil` :35 (**store_false**), `--attn` :37 (default 'prob'), `--embed` :38, `--decay_a` **:41** (float, 1.0; non-vanilla), `--mix` :43 (**store_false**), `--itr` :46 (default 2), `--train_epochs` :47, `--batch_size` :48, `--patience` :49, `--learning_rate` :50, `--des` :51, `--loss` :52 (parsed, unused), `--lradj` :53, `--use_amp` :54, `--use_gpu` :57 (`type=bool` gotcha), comment :62-65, `--pe_mode` **:66-67** (str, 'vanilla', no `choices`). Full table: `shared_environment.md` §2. |
| — | **No `--seed` argument; no seeding call.** |
| 69 | `args = parser.parse_args()` |
| 71-77 | GPU / multi-GPU handling |
| 79-92 | `data_parser` table; overrides `data_path` :90, `target` :91, `enc_in/dec_in/c_out` :92 |
| 94-96 | `s_layers` list; `detail_freq`; `freq = freq[-1:]` |
| 98-99 | prints `Args in experiment:` and the Namespace (the run-time evidence line in notebooks) |
| 101 | `Exp = Exp_Informer` |
| 103-121 | itr loop |
| **105-108** | **setting-string format** `'{model}_{data}_ft{features}_sl{seq_len}_ll{label_len}_pl{pred_len}_dm{d_model}_nh{n_heads}_el{e_layers}_dl{d_layers}_df{d_ff}_at{attn}_fc{factor}_eb{embed}_dt{distil}_mx{mix}_{des}_{ii}'`. Does NOT encode decay_a, pe_mode, dropout, lr, batch, epochs, patience, seed. |
| 110 | `exp = Exp(args)` (new model per itr) |
| 111-112 | `>>>>>>>start training :` print; `exp.train(setting)` |
| 114-115 | `>>>>>>>testing :` print; `exp.test(setting)` |
| 117-119 | optional `exp.predict` |
| 121 | `torch.cuda.empty_cache()` |

### 3.2 `INF/exp/exp_basic.py`

`class Exp_Basic:5-35` — `__init__:6` (stores args :7, `_acquire_device()` :8, `self._build_model().to(device)` :9), `_build_model:11` (raises NotImplementedError), `_acquire_device:15` (sets `CUDA_VISIBLE_DEVICES` :17), `_get_data:25`, `vali:28`, `train:31`, `test:34` (stubs).

### 3.3 `INF/exp/exp_informer.py`

Imports: `:1` data loaders, `:2` Exp_Basic, **`:3 from models.model import Informer, InformerStack`** (this is what picks up the experiment's copied `model.py`), `:5` EarlyStopping/adjust_learning_rate, `:6` metric, `:19` `warnings.filterwarnings('ignore')`.

`class Exp_Informer:21-291`

| Method (def line) | Key lines |
|---|---|
| `__init__:22` | — |
| `_build_model:25` | `model_dict` :26-29; `e_layers` (informer vs informerstack) :31; **model build :32-56** (21 positional args :33-53; **`pe_mode=` :54; `decay_a=` :55**; `.float()` :56); DataParallel :58-59 |
| `_get_data:62` | `data_dict` :65-74 (`ETTh1 → Dataset_ETT_hour` :66); `timeenc` :76; test loader `shuffle=False, drop_last=True` :79; train/val `shuffle=True, drop_last=True` :84; Dataset construction :85-96; `print(flag, len)` :97; DataLoader :98-103 |
| `_select_optimizer:107` | Adam, lr = `learning_rate` :108 |
| `_select_criterion:111` | always `nn.MSELoss()` :112 (`--loss` ignored) |
| `vali:115` | `model.eval()` :116; per-batch MSE averaged :118-123; `model.train()` :124 |
| `train:127` | loaders :128-130; checkpoint dir `checkpoints/<setting>` :132-134; **EarlyStopping(patience) :139**; optimizer/criterion :141-142; AMP scaler :144-145; **epoch loop :147-190** (step :156-176); val & test loss :180-181; epoch print :183-184; **early-stopping call :185-188**; LR adjust :190; **best checkpoint reload :192-193** |
| `test:197` | `model.eval()` :200; collect preds :205-209; shape prints :213, :216; results dir :219-221; **metric :223; print `mse:{}, mae:{}` :224**; `np.save` :226-228 |
| `predict:232` | unused by all experiments (`--do_predict` never passed) |
| `_process_one_batch:261` | decoder input: zeros (padding 0) :269-270 / ones :271-272, concatenated with label part :273; forward call :285; inverse :286-287; target slice `[:, -pred_len:, f_dim:]` :288-289 |

### 3.4 `INF/data/data_loader.py`

| Class | Lines | Methods |
|---|---|---|
| `Dataset_ETT_hour` (**used for ETTh1**) | 15-99 | `__init__:16`, `__read_data__:45`, `__getitem__:79`, `__len__:95`, `inverse_transform:98` |
| `Dataset_ETT_minute` | 101-185 | unused |
| `Dataset_Custom` | 188-285 | unused |
| `Dataset_Pred` | 287-379 | unused (predict path only) |

Key lines in `Dataset_ETT_hour`: `scale=True` default :18; **split borders :50-51** (train [0, 8640), val [8640−seq_len, 11520), test [11520−seq_len, 14400)); feature selection :55-59; **scaler fit on train slice only :61-64** (uses `utils.tools.StandardScaler`); time features :68-70; window slicing :80-91 (`r_begin = s_end − label_len` :82); length :96.

### 3.5 `INF/utils/`

| File | Symbols (line) |
|---|---|
| `masking.py` | `class TriangularCausalMask:3-11` [`__init__:4`, `mask:10`] (triu diagonal=1); `class ProbMask:13-24` [`__init__:14`, `mask:23`] |
| `metrics.py` | `RSE:3`, `CORR:6`, `MAE:11`, `MSE:14`, `RMSE:17`, `MAPE:20`, `MSPE:23`, **`metric:26-33`** (returns mae, mse, rmse, mape, mspe) |
| `timefeatures.py` | `TimeFeature:8`, `SecondOfMinute:18`, `MinuteOfHour:23`, `HourOfDay:28`, `DayOfWeek:33`, `DayOfMonth:38`, `DayOfYear:43`, `MonthOfYear:48`, `WeekOfYear:53`, `time_features_from_frequency_str:58-112` ('h' at :74), `time_features:114-151` |
| `tools.py` | `adjust_learning_rate:4-17` (type1 :6-7, type2 :8-12); **`class EarlyStopping:19-48`** [`__init__:20` (`val_loss_min = np.inf` :26), `__call__:29` (no-improve test :34, stop :37-38), `save_checkpoint:44` (`torch.save` :47)]; `class dotdict:50-54` (imported by exp6 `model.py:5`); **`class StandardScaler:56-76`** [`__init__:57`, `fit:61` (population std :63), `transform:65`, `inverse_transform:70`] |

Notebook patch: every non-Baseline notebook except `Exp1_post_alpha0_5.ipynb` rewrites `np.Inf → np.inf` in `tools.py`; the committed file already has `np.inf` at :26.

### 3.6 `INF/models/` (current on-disk state = git HEAD; see §2.2.1)

| File (md5, lines) | Classes [methods:line] |
|---|---|
| `__init__.py` (d41d8cd9, 0) | — |
| `attn.py` (9705590c, 163) | `FullAttention:10-36` [`__init__:11`, `forward:18`]; `ProbAttention:38-125` [`__init__:39`, `_prob_QK:47` (`torch.randint` sampling :54), `_get_initial_context:70`, `_update_context:81`, `forward:100`]; `AttentionLayer:128-163` [`__init__:129`, `forward:144`] |
| `decoder.py` (1b3e3c99, 51) | `DecoderLayer:5-36` [`__init__:6`, `forward:20`]; `Decoder:38-51` [`__init__:39`, `forward:44`] |
| `embed.py` (07362b06, 172) | `PositionalEmbedding:7-23`; `TokenEmbedding:26-38`; `FixedEmbedding:41-58`; `TemporalEmbedding:61-85`; `TimeFeatureEmbedding:88-97`; `DataEmbedding:100-114` [`__init__:102`, `forward:112`] (sinusoidal PE + value + temporal); `DataEmbedding_ordering_sem:117-172` [`__init__:146`, `forward:155`] (unused by any in-scope experiment) |
| `encoder.py` (6dfa9298, 94) | `ConvLayer:5-24`; `EncoderLayer:26-50`; `Encoder:52-77`; `EncoderStack:79-94` |
| `legendre_embedding.py` (1edee49d, 91) | `LegendrePositionEmbedding:8-91` [`__init__:25`, `_generate_legendre_embeddings:37`, `forward:70`] — not imported by any on-disk file |
| `model.py` (55b6df41, 174) | `Informer:12-91` [`__init__:13` (`pe_mode` :18; dispatch :24-33; `Attn` :36; enc attn :42; dec self :61; cross FullAttention :64; projection :77), `forward:79`]; `InformerStack:94-174` [`__init__:95`, `forward:162`] |

---

## 4. Per-experiment sections

Common to all 13 non-Baseline experiments (unless stated): attention CLI is `--attn full`, so `Attn = FullAttention` at the `model.py` dispatch line, and `ProbAttention` is dead code; `--embed timeF`, so `TimeFeatureEmbedding` is the temporal module and `FixedEmbedding`/`TemporalEmbedding` are dead; `--model informer`, so `InformerStack` and `EncoderStack` are dead. Decoder cross-attention is always constructed as `FullAttention(False, ...)` explicitly. The execution path from notebook to `exp_informer.py:32-56` is §2.1; each section lists what happens after that.

md5 cluster legend for files that repeat across experiments:
- `attn 9705590c` = INF/models, exp2_full_paper, exp3_label_only, E-96-3b-Label-Temporal-Controlled, exp5_label_order, Formula-A-pos (and git 00073ab).
- `attn dc8d2156` = formula-A-sem, Formula-B-sem.
- `decoder e2173c2e` = exp1_distance_pre_softmax_decay, exp1_distance_post_softmax, exp2_full_paper, exp3_label_only, E-96-3b-Label-Temporal-Controlled, exp5_label_order, exp5b_label_order_clean_delta_MV (and git 00073ab).
- `decoder 1b3e3c99` = INF/models, Formula-A-pos. `decoder 9603e6ff` = formula-A-sem, Formula-B-sem.
- `encoder a90d3931` = exp1_distance_pre_softmax_decay, exp1_distance_post_softmax, exp2_full_paper, exp3_label_only, E-96-3b-Label-Temporal-Controlled, exp5_label_order (and git 00073ab).
- `encoder 6dfa9298` = INF/models, Formula-A-pos. `encoder fe92dbaf` = exp6_lod_pre, exp6_lod_post. `encoder 94d2fe5d` = formula-A-sem, Formula-B-sem.
- `embed 08c40203` = exp1_distance_pre_softmax_decay, exp1_distance_post_softmax (every other embed.py is unique).
- `model 9a7ce13d` = exp1_distance_pre_softmax_decay, exp1_distance_post_softmax. `model 28546fe6` = exp2_full_paper, exp3_label_only, E-96-3b-Label-Temporal-Controlled, exp5_label_order (and git 00073ab).
- `legendre_embedding 1edee49d` = INF/models, exp3_label_only, Formula-A-pos, Formula-B-pos. `ffad6f01` = exp2_full_paper, exp5_label_order.
- `__init__ d41d8cd9` (empty) everywhere except exp6_lod_pre/exp6_lod_post (`a2d644f8`: a blank line + "# Made with Bob").
- "Byte-different" does not imply "semantically different"; e.g. the Formula-B-pos/formula-A-sem/Formula-B-sem attn/encoder/decoder are AST-identical to INF/models (verification set 2, claim f).

---

### 4.1 `Baseline` — Baseline

**Entry points.**
- Notebook `experiments/Baseline/BaseLine_Model (1).ipynb`: cell 1 lists Drive `Informer2020/` (has `.git`; `main_informer.py` 7204 B); **cell 4 → `!bash /content/drive/MyDrive/Dist-Abl-PRL-All-Exs-ETTH1/Informer2020/baseline_phase1.sh`**; **cell 5 → `.../Informer2020/baseline_phase2.sh`** (interrupted in pl720/seed2022).
- Repo scripts: `baseline_phase1.sh` (INFORMER_DIR :9 → Drive `Informer2020`; cd :26; `python -u main_informer.py` :55; `--attn prob` :61; seq/label 96/48 :62-63), `baseline_phase2.sh` (:8, :25, python :69, attn :75, seq/label schedule :56-66 → :76-77), `run_phase1_baseline.sh` (local macOS absolute path to `Informer2020-original` :7-8; python3 :49; attn :55; no notebook ran it), `setup_dataset.sh` (wget :15), `COLAB_INSTRUCTIONS.md`.
- Missing from repo: the Drive folder `Informer2020/` itself (not in tree, not in git history).

**Files copied:** none. **models/*.py:** none in folder.

**Model actually executed:** NOT ESTABLISHED FROM CODEBASE (Drive `Informer2020/`). Printed Namespaces have no `decay_a` and no `pe_mode` and show `attn='prob'`. Candidate reference only: `git show 00073ab:Informer2020-original/models/model.py` (md5 28546fe6; `Attn` dispatch at :26 → encoder ProbAttention :31, decoder self ProbAttention :50, cross FullAttention :52) and 00073ab `embed.py` `DataEmbedding` lines 96-107.

**Execution path (as run):** notebook cell 4/5 → Drive `Informer2020/baseline_phase{1,2}.sh` → `cd $PROJECT_ROOT/Informer2020` → Drive `main_informer.py` → NOT ESTABLISHED FROM CODEBASE.

**If re-run today:** `run_phase1_baseline.sh` targets on-disk `INF/` → `INF/models/model.py:13-18` lacks `decay_a` vs `exp_informer.py:55` → TypeError (the two empty `INF/checkpoints/...baseline_ph1...` dirs are from such an attempt; Baseline dossier §G2).

---

### 4.2 `exp1_distance_pre_softmax_decay` — Distance Decay - Pre Softmax

**Entry points.** Notebook `exp1_phase1_pre.ipynb`: cell 3 `ls` (script 6344 B at run vs 7214 B in repo), cell 4 dataset, cell 5 `np.Inf` patch, **cell 6 → `exp1_pre_distance.sh`**, **cell 9 → `exp1_pre_dist_phase2.sh`**. Both scripts exist but were committed 2026-08-16 (`663f97e`), four months after the run; the repo scripts pass `--decay_a` (`exp1_pre_distance.sh:122`, `exp1_pre_dist_phase2.sh:127`) while the printed Namespace has no `decay_a` key → **repo scripts are not what ran**; executed script content and how α was applied: NOT ESTABLISHED FROM CODEBASE.

**Copied (repo scripts):** `__init__, attn, embed, encoder, decoder, model` — `exp1_pre_distance.sh:53-58`; `exp1_pre_dist_phase2.sh:56-61`. Run line `:95` / `:100`. No cleanup.

**models/*.py**

| File | md5 (lines) | Cluster | Classes [methods:line] |
|---|---|---|---|
| `__init__.py` | d41d8cd9 (0) | empty | — |
| `attn.py` | c1c8bf8a (177) | unique | `FullAttention:10-50` [`__init__:11` (`decay_a=1.0`; stored :17), `forward:19`]; `ProbAttention:52-139` [`__init__:53` (no `decay_a`), `_prob_QK:61`, `_get_initial_context:84`, `_update_context:95`, `forward:114`]; `AttentionLayer:142-177` [`__init__:143`, `forward:158`] |
| `decoder.py` | e2173c2e (50) | = exp1_post, exp2, exp3, exp3b, exp5, exp5b | `DecoderLayer:5-36` [`__init__:6`, `forward:20`]; `Decoder:38-51` [`__init__:39`, `forward:44`] |
| `embed.py` | 08c40203 (111) | = exp1_post | `PositionalEmbedding:7-24`; `TokenEmbedding:26-38`; `FixedEmbedding:40-57`; `TemporalEmbedding:59-83`; `TimeFeatureEmbedding:85-94`; `DataEmbedding:96-112` [`__init__:97`, `forward:106`] |
| `encoder.py` | a90d3931 (98) | = exp1_post, exp2, exp3, exp3b, exp5 | `ConvLayer:5-24`; `EncoderLayer:26-54`; `Encoder:56-81`; `EncoderStack:83-98` |
| `model.py` | 9a7ce13d (158) | = exp1_post | `Informer:11-81` [`__init__:12` (`decay_a=1.0` :16), `forward:67`]; `InformerStack:84-158` [`__init__:85`, `forward:144`] |

**Instantiated:** `model.py:23-24` `DataEmbedding` (enc, dec); `model.py:26` `Attn = ProbAttention if attn=='prob' else FullAttention` → `FullAttention` at encoder `:31`, decoder self `:50`, cross `:52`, each with `decay_a=decay_a`. Distance decay: `attn.py:28-35` (|i−j| :30, α :32, α×raw scores :35), mask after decay :38-42, softmax+dropout :44.

**Dead/unused:** `ProbAttention` (and with `--attn prob` the `decay_a=` kwarg at `model.py:31` would raise TypeError, `attn.py:53`); `PositionalEmbedding` instantiated `embed.py:101` but not added (`forward` sums value+temporal at :109); `FixedEmbedding`, `TemporalEmbedding`; `InformerStack`; `EncoderStack`.

**Execution path:** `exp_informer.py:32-56` → `models/model.py:12` `Informer.__init__` → `:23-24` `embed.py:96` DataEmbedding → `:31/:50/:52` `attn.py:10` FullAttention(decay_a) wrapped in `attn.py:142` AttentionLayer → `encoder.py:56` Encoder (+ `ConvLayer:5`) / `decoder.py:38` Decoder → `model.py:65` projection → `model.py:79/:81` slice → `exp_informer.py:223-224`.

---

### 4.3 `exp1_distance_post_softmax` — Distance Decay - Post Softmax

**Entry points.**
- `exp1_post.ipynb` (Apr 5): cell 3 `ls` (7463 B), **cell 6 → `exp1_post_phase1.sh` — MISSING from repo and git history**; **cell 11 → `exp1_post_phase2.sh` — MISSING**.
- `Exp1_post_alpha0_5.ipynb` (May 16): **cell 2 → `experiments/exp1_distance_post_softmax/setup_dataset.sh` — MISSING from this folder** (a file of that name exists only in `experiments/Baseline/`); cell 4 is markdown (pasted, non-executed log); **cell 6 → `exp1_alpha0.5.sh` — MISSING** (output "No such file or directory"; repo has `exp1_alpha_0.5.sh`); **cell 7 → `exp1_remaining_ball.sh`** (exists; 2 runs).
- Repo scripts never invoked by a notebook: `exp1_alpha_0.5.sh` and `exp1_post_phase2_alpha0.5.sh` (byte-identical, md5 3ef9c8b1).

**Copied (repo scripts):** after `cd "$INFORMER_DIR"` (:22), `cp -r ../experiments/exp1_distance_post_softmax/models/* ./models/` (:25) → all 7 files incl. `test_attn.py`. `sed -i ... "s/decay_a=[0-9.]*/decay_a=${ALPHA}/g" ./models/attn.py` (`exp1_alpha_0.5.sh:33`, `exp1_remaining_ball.sh:32`) only matches `attn.py:11` and is overridden by the explicit `decay_a=decay_a` in `model.py:31,50,52` (default 1.0 at `model.py:16`; Namespaces show `decay_a=1.0`). Cleanup: `git checkout ./models/` at `exp1_alpha_0.5.sh:106`; none in `exp1_remaining_ball.sh` (comment :103). What the missing April scripts copied: NOT ESTABLISHED FROM CODEBASE.

**models/*.py**

| File | md5 (lines) | Cluster | Classes [methods:line] |
|---|---|---|---|
| `__init__.py` | d41d8cd9 (0) | empty | — |
| `attn.py` | f1353481 (177) | unique (differs from exp1_pre only here) | `FullAttention:10-50` [`__init__:11` (`decay_a=1.0`, stored :17), `forward:19`]; `ProbAttention:52-139` [`__init__:53` (no `decay_a`), `_prob_QK:61`, `_get_initial_context:84`, `_update_context:95`, `forward:114`]; `AttentionLayer:142-177` [`__init__:143`, `forward:158`] |
| `decoder.py` | e2173c2e (50) | see legend | as exp1_pre |
| `embed.py` | 08c40203 (111) | = exp1_pre | as exp1_pre (PE built :101, not added :109) |
| `encoder.py` | a90d3931 (98) | see legend | as exp1_pre |
| `model.py` | 9a7ce13d (158) | = exp1_pre | as exp1_pre (`decay_a` :16; passed :31, :50, :52; InformerStack :107, :127, :129) |
| `test_attn.py` | 957bdf9f (2) | unique | top-level `def __init__:1-2` (fragment; imported nowhere) |

**Instantiated:** identical dispatch to exp1_pre (`model.py:23-24`, `:26`, `:31/:50/:52`). Post-softmax decay: mask before softmax `attn.py:26-30`, softmax+dropout :34, |i−j| :36-38, α :40, A×α (no renormalisation) :43, `einsum` :45, return :47-48.

**Dead/unused:** `test_attn.py`; `ProbAttention`; `PositionalEmbedding` (unused); `FixedEmbedding`, `TemporalEmbedding`; `InformerStack`; `EncoderStack`.

**Execution path:** as exp1_pre with this folder's `attn.py`.

---

### 4.4 `exp2_full_paper` — Label, Order, and Distance

**Entry points.** `exp2.ipynb`: cell 2 `ls` (7821 B at run vs 7859 B repo), **cell 5 → `exp2_phase1.sh`** (exists, committed `663f97e` 2026-08-16; content does not match the executed one: repo file is an α-sweep with 6 runs, the notebook printed 2 runs `exp2_lod_ph1_ETTh1_pred{96,192}_seed2021`), **cell 10 → `exp2_phase2.sh` — MISSING from repo and git history**. `exp2_phase2_alpha0.5.sh` (added `12dddbf`) was never invoked.

**Copied (repo scripts):** `cp -r "$EXP_DIR/models/"* ./models/` (`exp2_phase1.sh:55`; `exp2_phase2_alpha0.5.sh:25`) → all 8 files. `sed` on `./models/embed.py` (`exp2_phase1.sh:70` per α; `exp2_phase2_alpha0.5.sh:33`) matches only `embed.py:122` (`decay_a=1.0,`). Cleanup `git checkout ./models/` (:146 / :106). Executed scripts' copy list: NOT ESTABLISHED FROM CODEBASE.

**models/*.py**

| File | md5 (lines) | Cluster | Classes [methods:line] |
|---|---|---|---|
| `__init__.py` | d41d8cd9 (0) | empty | — |
| `attn.py` | 9705590c (163) | see legend (= INF) | as §3.6 |
| `decoder.py` | e2173c2e (50) | see legend | `DecoderLayer:5-36`; `Decoder:38-51` |
| `distance_operator.py` | 583cf34a (77) | unique | `DistancePositionOperator:6-77` [`__init__:25` (no parameters; `decay_a` :27, `distance_type` :28), `forward:30`] |
| `embed.py` | 1ca9330a (161) | unique | `PositionalEmbedding:7-24`; `TokenEmbedding:26-38`; `FixedEmbedding:40-57`; `TemporalEmbedding:59-83`; `TimeFeatureEmbedding:85-94`; `DataEmbedding:96-162` [`__init__:97`, `forward:132`] |
| `encoder.py` | a90d3931 (98) | see legend | as exp1_pre |
| `legendre_embedding.py` | ffad6f01 (161) | = exp5 | `LegendrePositionEmbedding:8-130` [`__init__:23`, `_generate_legendre_embeddings:36`, `forward:74`, `verify_orthogonality:99`]; `if __name__ == "__main__":133-162` |
| `model.py` | 28546fe6 (158) | = exp3, exp3b, exp5, git 00073ab | `Informer:11-81` [`__init__:12` (ends `device=...` :16), `forward:67`]; `InformerStack:84-158` [`__init__:85`, `forward:144`] |

**Instantiated:** `model.py:23-24` DataEmbedding; `model.py:26` Attn → FullAttention at `:31`, `:50`; cross `:52`. Inside `DataEmbedding.__init__`: `sys.path.insert` :109; imports `legendre_embedding` :110 and `distance_operator` :111; `LegendrePositionEmbedding(d_model, max_len=5000, scaling=True)` :114-118; `DistancePositionOperator(decay_a=1.0, distance_type='l1')` :121-124; `distance_scale = 1/√d_model` :127. `forward`: value :142, temporal :145, Legendre :148, operator on Legendre :155, scaled :156, sum :159, dropout :162.

**Dead/unused:** `PositionalEmbedding` instantiated :102 but not added; `verify_orthogonality` and `__main__` block in `legendre_embedding.py`; `ProbAttention`; `FixedEmbedding`, `TemporalEmbedding`; `InformerStack`; `EncoderStack`. Version caveat: on-disk `distance_operator.py` (cdist/bmm) was rewritten in `12dddbf` (2026-05-16), after the Apr-5 runs; the 00073ab version builds `[B,L,L,D]`. Equivalent for `l1` per dossier §C4; which one ran: NOT ESTABLISHED FROM CODEBASE.

**Execution path:** `exp_informer.py:32-56` → `model.py:12` → `:23-24` → `embed.py:97` → `legendre_embedding.py:23/:74` + `distance_operator.py:25/:30` → `attn.py:10` FullAttention (`AttentionLayer:128`) → `encoder.py:56` / `decoder.py:38` → `model.py:65` projection → `exp_informer.py:223-224`.

---

### 4.5 `exp3_label_only` — Label only (excluding Temporal Embedding)

**Entry points.** `exp3.ipynb`: cell 2 `ls` (8665 B), **cell 5 → `exp3_label_only.sh` — MISSING from repo and git history**. Repo has `exp3_phase1.sh` (9543 B, committed `663f97e` 2026-08-16; reconstruction, never run). `exp3_phase1.sh` passes `--distil` (:128) and `--mix` (:133), which are store_false, yet printed runs show `dtTrue_mxTrue` → the repo script is not what ran.

**Copied (repo script):** `exp3_phase1.sh:64-70` → `__init__, attn, embed, encoder, decoder, model, legendre_embedding` into `./models/` (after `cd` :62). Run `python3 -u main_informer.py` :105. Cleanup `git checkout ./models/` :163.

**models/*.py**

| File | md5 (lines) | Cluster | Classes [methods:line] |
|---|---|---|---|
| `__init__.py` | d41d8cd9 (0) | empty | — |
| `attn.py` | 9705590c (163) | see legend | as §3.6 |
| `decoder.py` | e2173c2e (50) | see legend | as exp1_pre |
| `embed.py` | 3dddca9b (137) | unique | `PositionalEmbedding:6-22`; `TokenEmbedding:24-36`; `FixedEmbedding:38-55`; `TemporalEmbedding:57-81`; `TimeFeatureEmbedding:83-92`; `DataEmbedding:94-137` [`__init__:95`, `forward:120`] |
| `encoder.py` | a90d3931 (98) | see legend | as exp1_pre |
| `legendre_embedding.py` | 1edee49d (91) | = INF, Formula-A-pos, Formula-B-pos | `LegendrePositionEmbedding:8-91` [`__init__:25`, `_generate_legendre_embeddings:37`, `forward:70`] |
| `model.py` | 28546fe6 (158) | see legend | as exp2 |

**Instantiated:** `model.py:23-24` DataEmbedding; `:26` Attn → FullAttention `:31`, `:50`, cross `:52`. `DataEmbedding.__init__`: `sys.path.insert` :108; import :109; `LegendrePositionEmbedding(d_model, max_len=5000, scaling=True)` :111-115. `forward`: value :130, Legendre :131, sum value+Legendre only :134, dropout :137.

**Dead/unused:** `PositionalEmbedding` (:101) and `TimeFeatureEmbedding` (:102) are **instantiated but not used** in `forward` (2,560 unused temporal parameters per dossier G6); `ProbAttention`; `FixedEmbedding`, `TemporalEmbedding`; `InformerStack`; `EncoderStack`.

**Execution path:** `exp_informer.py:32-56` → `model.py:12` → `:23-24` → `embed.py:95` → `legendre_embedding.py:25/:70` → FullAttention → `encoder.py:56` / `decoder.py:38` → projection `model.py:65` → `exp_informer.py:223-224`.

---

### 4.6 `E-96-3b-Label-Temporal-Controlled` — Label with Temporal Embedding

**Entry points.** `exp3b.ipynb`: cell 3 `ls` (9272 B), **cell 6 → `exp3b.sh` — MISSING from repo and git history**; **cell 9 → `exp3b_phase2.sh`** (exists; committed `095579f` 2026-08-16, after the run; byte-identity with the executed file NOT ESTABLISHED FROM CODEBASE). `exp3b_phase1.sh` (8413 B) was never run. Both repo scripts pass `--distil`/`--mix` (`phase1:143,146`; `phase2:137,140`) but printed runs show `dtTrue_mxTrue`.

**Copied (repo scripts):** `exp3b_phase1.sh:68-73` (6 files) + `:77` `legendre_embedding.py` → `INF/models/` + **`:78` → `INF/legendre_embedding.py` (root)**; `exp3b_phase2.sh:64-69`, `:73`, `:74`. Run with `PYTHONPATH="$INFORMER_DIR/models:$INFORMER_DIR:$PYTHONPATH"` (`phase1:119`, `phase2:113`) then `python -u main_informer.py` (:120 / :114). Cleanup `git checkout -- ./models/` (:174 / :169) and `rm -f $INFORMER_DIR/legendre_embedding.py` (:176 / :171).

**models/*.py**

| File | md5 (lines) | Cluster | Classes [methods:line] |
|---|---|---|---|
| `__init__.py` | d41d8cd9 (0) | empty | — |
| `attn.py` | 9705590c (163) | see legend | as §3.6 |
| `decoder.py` | e2173c2e (50) | see legend | as exp1_pre |
| `embed.py` | 06e97f3e (144) | unique | (module-level `from legendre_embedding import LegendrePositionEmbedding` **:5**); `PositionalEmbedding:8-24`; `TokenEmbedding:27-39`; `FixedEmbedding:42-59`; `TemporalEmbedding:62-86`; `TimeFeatureEmbedding:89-98`; `DataEmbedding:101-142` [`__init__:102`, `forward:124`] |
| `encoder.py` | a90d3931 (98) | see legend | as exp1_pre |
| `legendre_embedding.py` | a7f59f00 (93) | unique (= 1edee49d + 2 trailing lines :92-93, cosmetic) | `LegendrePositionEmbedding:8-91` [`__init__:25`, `_generate_legendre_embeddings:37`, `forward:70`] |
| `model.py` | 28546fe6 (158) | see legend | as exp2 |

**Instantiated:** `model.py:23-24` DataEmbedding; `:26` → FullAttention `:31`, `:50`, `:52`. `DataEmbedding.__init__`: temporal :108; Legendre :112-116; sinusoidal PE NOT instantiated (comment :119-120). `forward`: value :134, temporal :135, Legendre :136, sum :139, dropout :142.

**Dead/unused:** `PositionalEmbedding` class (defined, never instantiated); `ProbAttention`; `FixedEmbedding`, `TemporalEmbedding`; `InformerStack`; `EncoderStack`.

**Import resolution:** bare import `embed.py:5` → first match on `sys.path`; `sys.path[0]` is the script dir of `main_informer.py` (`INF/`, which holds the root copy), then `PYTHONPATH` entries. Both copies come from the same source file.

**Execution path:** `exp_informer.py:32-56` → `model.py:12` → `:23-24` → `embed.py:102` → `legendre_embedding.py` → FullAttention → encoder/decoder → `model.py:65` → `exp_informer.py:223-224`.

---

### 4.7 `exp5_label_order` — Label + Order - Pre Attention

**Entry points.** `Exp5_label_order.ipynb`: cell 3 `ls` (9601 B = repo), **cell 6 → `exp5_label_order_ph1.sh`**, **cell 9 → `exp5_label_order_ph2.sh`**. Both exist and are consistent with the printed runs.

**Copied:** `exp5_label_order_ph1.sh:64-71`; `exp5_label_order_ph2.sh:46-53` → 8 files incl. `legendre_embedding.py` and `ordering_operator.py`. Run :99 / :81. No cleanup.

**models/*.py**

| File | md5 (lines) | Cluster | Classes [methods:line] |
|---|---|---|---|
| `__init__.py` | d41d8cd9 (0) | empty | — |
| `attn.py` | 9705590c (163) | see legend | as §3.6 |
| `decoder.py` | e2173c2e (50) | see legend | as exp1_pre |
| `embed.py` | b7cf66ea (154) | unique (only file differing from git 00073ab) | `PositionalEmbedding:6-22`; `TokenEmbedding:24-36`; `FixedEmbedding:38-55`; `TemporalEmbedding:57-81`; `TimeFeatureEmbedding:83-92`; `DataEmbedding:94-154` [`__init__:95`, `forward:123`] |
| `encoder.py` | a90d3931 (98) | see legend | as exp1_pre |
| `legendre_embedding.py` | ffad6f01 (161) | = exp2 | as exp2 |
| `model.py` | 28546fe6 (158) | see legend | as exp2 |
| `ordering_operator.py` | fc52f80f (79) | unique | `OrderingOperator:5-52` [`__init__:22`, `forward:25`]; `if __name__ == "__main__":55-79` |

**Instantiated:** `model.py:23-24` DataEmbedding; `:26` → FullAttention `:31`, `:50`, `:52`. `DataEmbedding.__init__`: `sys.path.insert` :106; Legendre import :109 and instance :110-114; `OrderingOperator` import :117, instance :118. `forward`: value :135, temporal :136, Legendre :139, ordering on Legendre :145, `/ √d_model` :148, sum :151, dropout :154. `OrderingOperator.forward`: `[B,L,L,D]` differences :39-41, diagonal mask :44-46, `/(L−1)` :50.

**Dead/unused:** `PositionalEmbedding` instantiated :99, not added; `__main__` blocks; `verify_orthogonality`; `ProbAttention`; `FixedEmbedding`, `TemporalEmbedding`; `InformerStack`; `EncoderStack`.

**Execution path:** `exp_informer.py:32-56` → `model.py:12` → `:23-24` → `embed.py:95` → `legendre_embedding.py:23/:74` → `ordering_operator.py:25` → FullAttention → encoder/decoder → `model.py:65` → `exp_informer.py:223-224`.

---

### 4.8 `exp5b_label_order_clean_delta_MV` — Label + Order (Decoupled Value Delta)

**Entry points.** `exp5b_label_order_clean_delta_MV.ipynb`: cell 3 `ls` (8993 B = repo), cell 6 `rm`s old logs, **cell 7 → `e5b_lab_ord_clean_delta_mv_ph1.sh`**. Only script; no phase 2 exists.

**Copied:** `e5b_lab_ord_clean_delta_mv_ph1.sh:64-69` (6 files) + `:74` `legendre_embedding.py` into `INF/models/`. Run :113. No cleanup.

**models/*.py**

| File | md5 (lines) | Cluster | Classes [methods:line] |
|---|---|---|---|
| `__init__.py` | d41d8cd9 (0) | empty | — |
| `attn.py` | 286eeb24 (246) | unique | `FullAttention:10-71` [`__init__:27`, `forward:34`] (softmax :62); `ProbAttention:73-176` [`__init__:81`, `_prob_QK:89`, `_get_initial_context:112`, `_update_context:123`, `forward:142`]; `AttentionLayer:179-244` [`__init__:187`, `forward:202` (signature with `delta_queries, delta_keys, delta_values`; V from `delta_values` :229-230; fallback :231-232)] |
| `decoder.py` | e2173c2e (50) | see legend (standard; no delta) | as exp1_pre |
| `embed.py` | 060a4683 (200) | unique | `PositionalEmbedding:6-23`; `TokenEmbedding:25-37`; `FixedEmbedding:39-56`; `TemporalEmbedding:58-82`; `TimeFeatureEmbedding:84-93`; `DataEmbedding:95-159` [`__init__:96`, `forward:119`]; `DataEmbeddingDecoder:162-198` [`__init__:166`, `forward:187`] |
| `encoder.py` | 0970dd8b (115) | unique | `ConvLayer:5-24`; `EncoderLayer:26-61` [`__init__:27`, `forward:38` (passes `delta_queries/keys/values=delta_x` :51-53)]; `Encoder:63-98` [`__init__:64`, `forward:70`]; `EncoderStack:100-115` (no delta) |
| `legendre_embedding.py` | d93fab8e (171) | unique (class body AST-equal to ffad6f01) | `LegendrePositionEmbedding:8-137` [`__init__:29`, `_generate_legendre_embeddings:41`, `forward:81`, `verify_orthogonality:106`]; `if __name__ == "__main__":140-169` |
| `model.py` | 0a477989 (169) | unique | `Informer:11-92` [`__init__:12` (ends `device=...` :16), `forward:69`]; `InformerStack:95-169` [`__init__:96`, `forward:155`] |

**Instantiated:** encoder embedding `model.py:23` `DataEmbedding`; decoder embedding via in-function import `model.py:25` → `DataEmbeddingDecoder` `:26`; `model.py:28` Attn → FullAttention at `:33` (enc), `:52` (dec self), cross `:54`. `forward`: tuple unpack `:78`, `delta_x` to encoder `:80`, decoder embedding `:83`. `DataEmbedding.forward`: value :138, δ = v − roll(v,1) :142, δ₀ = 0 :144, temporal :147, Legendre :150, combined :153, dropout on combined only :156, return `(combined, delta_x)` :159.

**Dead/unused:** `PositionalEmbedding` instantiated (:100, :170) but unused; `delta_queries`/`delta_keys` arguments of `AttentionLayer.forward` (ignored); `InformerStack` (uses `DataEmbedding` at :107-108 without unpacking the tuple — would break if used); `EncoderStack`; `verify_orthogonality`, `__main__`; `ProbAttention`; `FixedEmbedding`, `TemporalEmbedding`. `ordering_operator.py` left in `INF/models/` by exp5 is not imported.

**Execution path:** `exp_informer.py:32-56` → `model.py:12` → `:23` `embed.py:96` / `:25-26` `embed.py:166` → `legendre_embedding.py` → `model.py:69` forward → `encoder.py:70` (δ through `ConvLayer` :85-86) → `encoder.py:38` → `attn.py:202` (V from δ) → `attn.py:34` → `decoder.py:44` (no δ) → `model.py:67` projection → `exp_informer.py:223-224`.

---

### 4.9 `exp6_lod_post` — Full LOD (Distance Post-Softmax)

**Entry points.** `EXP_6_LOD_POST.ipynb`: cells 0-3 setup, **cell 4 → `exp6_lod_post_phase1.sh`**, **cell 6 → `exp6_lod_post_ph2.sh`**. `exp6_lod_post_phase2_a0.5.sh` (identical to `_ph2.sh` except a trailing newline) is never invoked.

**Copied:** `exp6_lod_post_phase1.sh:86-91` (6 files) + `:95` legendre → `INF/models/` + **`:96` → `INF/legendre_embedding.py` (root)**; `exp6_lod_post_ph2.sh:72-77`, `:81`, `:82`. Run :136 / :120. Cleanup `git checkout ./models/` (:186 / :170) and `rm -f $INFORMER_DIR/legendre_embedding.py` (:188 / :172). CLI `--decay_a` passed (Phase 1 sweep 0.5/1.0/2.0; Phase 2 0.5).

**models/*.py**

| File | md5 (lines) | Cluster | Classes [methods:line] |
|---|---|---|---|
| `__init__.py` | a2d644f8 (2) | = exp6_pre | (blank + "# Made with Bob") |
| `attn.py` | 41840104 (188) | unique | `FullAttention:10-54` [`__init__:11` (`decay_a=1.0`, stored :17), `forward:19`]; `ProbAttention:56-143` [`__init__:57` (no `decay_a`), `_prob_QK:65`, `_get_initial_context:88`, `_update_context:99`, `forward:118`]; `AttentionLayer:146-186` [`__init__:147`, `forward:162` (`delta_values=None` arg; V from δ :171-172)] |
| `decoder.py` | fd4d4870 (55) | unique (differs from exp6_pre only in comment whitespace :24, :31) | `DecoderLayer:5-38` [`__init__:6`, `forward:20` (self-attn `delta_values=delta_x` :24; cross `delta_values=None` :31)]; `Decoder:40-53` [`__init__:41`, `forward:46`] |
| `embed.py` | 6e18155d (129) | unique | (bare `from legendre_embedding import ...` **:4**); `PositionalEmbedding:8-25`; `TokenEmbedding:27-39`; `FixedEmbedding:41-58`; `TemporalEmbedding:60-84`; `TimeFeatureEmbedding:86-95`; `DataEmbedding:97-127` [`__init__:98`, `forward:106`] |
| `encoder.py` | fe92dbaf (107) | = exp6_pre | `ConvLayer:5-24`; `EncoderLayer:26-54` [`forward:38`, δ as V :46]; `Encoder:56-87` [`forward:63`, δ through ConvLayer :73-74]; `EncoderStack:89-105` [`forward:95`, δ slice :100-101] |
| `legendre_embedding.py` | 4ff24932 (34) | unique (torch; differs from exp6_pre in comments and `** 0.5` vs `math.sqrt`) | `LegendrePositionEmbedding:4-32` [`__init__:5`, `forward:10`] |
| `model.py` | 12331fd9 (172) | unique (differs from exp6_pre only in a comment, :79) | `Informer:11-89` [`__init__:12` (`decay_a=1.0, **kwargs` :16; stored :21), `forward:70`]; `InformerStack:92-170` [`__init__:93`, `forward:154`] |

**Instantiated:** `model.py:24-25` DataEmbedding (enc, dec); `model.py:27` Attn → FullAttention encoder `:32-33` (with `decay_a`), decoder self `:52` (**no `decay_a` → default 1.0**), cross `:54-55` (with `decay_a`). `forward`: enc tuple `:73`, encoder with δ `:77`, dec tuple `:80`, decoder with δ `:81`. `DataEmbedding.forward`: δ :112-113, combined :122, return `dropout(combined), delta_x` (δ undropped) :127. Post-softmax decay `attn.py:34-46` (softmax+dropout :34, |i−j| :40, α :43, A×α :46).

**Dead/unused:** `PositionalEmbedding` (not instantiated); `ProbAttention` (with `--attn prob`, `decay_a=` at `model.py:33` would TypeError); `FixedEmbedding`, `TemporalEmbedding`; `InformerStack`; `EncoderStack`; `max_len` argument of `LegendrePositionEmbedding`; `dotdict` import (`model.py:5`).

**Execution path:** `exp_informer.py:32-56` (`decay_a` from CLI; `pe_mode` swallowed by `**kwargs`) → `model.py:12` → `:24-25` `embed.py:98` → root `INF/legendre_embedding.py` (copy of this folder's file) → `model.py:70` → `encoder.py:63` → `attn.py:162` → `attn.py:19` → `decoder.py:46` → `model.py:68` projection → `exp_informer.py:223-224`.

---

### 4.10 `exp6_lod_pre` — Full LOD (Distance Pre-Softmax)

**Entry points.** `Exp6_LOD_PRE.ipynb`: cells 0-3 setup, cell 4 `rm -rf` old logs, **cell 5 → `exp6_lod_pre_phase1.sh`**, **cell 8 → `exp6_lod_pre_phase2_a2.0.sh`**, **cell 10 → `exp6_lod_pre_phase2_a0.5.sh`**. All exist.

**Copied:** `exp6_lod_pre_phase1.sh:76-81` + `:85` legendre + **`:86` root copy**; `exp6_lod_pre_phase2_a0.5.sh:74-79`, `:83`, `:84` (same lines in `_a2.0.sh`). Run :126 / :122. Cleanup `git checkout ./models/` (:176 / :172) and `rm -f` (:178 / :174).

**models/*.py**

| File | md5 (lines) | Cluster | Classes [methods:line] |
|---|---|---|---|
| `__init__.py` | a2d644f8 (2) | = exp6_post | — |
| `attn.py` | a361ea19 (188) | unique | `FullAttention:10-54` [`__init__:11` (`decay_a`, :17), `forward:19`]; `ProbAttention:56-143` [`__init__:57` (no `decay_a`), `_prob_QK:65`, `_get_initial_context:88`, `_update_context:99`, `forward:118`]; `AttentionLayer:146-186` [`__init__:147`, `forward:162` (V from δ :171-172)] |
| `decoder.py` | 1a13e3c0 (55) | unique (whitespace vs exp6_post) | `DecoderLayer:5-38` [`forward:20`; δ in self-attn :24; none in cross :31]; `Decoder:40-53` [`forward:46`] |
| `embed.py` | 48a6e3e3 (130) | unique | (bare import **:4**); `PositionalEmbedding:8-25`; `TokenEmbedding:27-39`; `FixedEmbedding:41-58`; `TemporalEmbedding:60-84`; `TimeFeatureEmbedding:86-95`; `DataEmbedding:97-128` [`__init__:98`, `forward:106`] |
| `encoder.py` | fe92dbaf (107) | = exp6_post | as exp6_post |
| `legendre_embedding.py` | 4a500989 (33) | unique | `LegendrePositionEmbedding:5-31` [`__init__:6`, `forward:11`] |
| `model.py` | a3cd030c (172) | unique | `Informer:11-89` [`__init__:12` (`decay_a=1.0, **kwargs` :16), `forward:70`]; `InformerStack:92-170` [`__init__:93`, `forward:154`] |

**Instantiated:** same dispatch as exp6_post (`model.py:24-25`, `:27`, enc `:32-33`, dec self `:52` without `decay_a`, cross `:54-55`). `DataEmbedding.forward`: δ :112-113, combined :122, return `dropout(combined), dropout(delta_x)` :128 (**δ dropped out, unlike exp6_post**). Pre-softmax decay `attn.py:29-37` (|i−j| :31, α :34, scores×α :37), mask after, softmax+dropout :46.

**Dead/unused:** as exp6_post.

**Execution path:** as exp6_post with this folder's files.

---

### 4.11 `Formula-A-pos` — Delta Ordering in Positional (Legendre) Space

**Entry points.** `Ordering_Formula_A_Pos.ipynb`: cell 2 `ls` (7555 B = repo), **cell 5 → `formula-A-pos-ph1.sh`**, **cell 6 → `formula-A-pos-ph2.sh` (lower-case f) — the repo file is `Formula-A-pos-ph2.sh` (capital F)**; on case-sensitive Colab/Drive the executed file had the lower-case name, so the executed file is not in the repo under that name; byte-identity NOT ESTABLISHED FROM CODEBASE (printed banner matches `Formula-A-pos-ph2.sh:56-70`).

**Copied:** `formula-A-pos-ph1.sh:73-78` + `:82` legendre; `Formula-A-pos-ph2.sh:76-81` + `:85`. Run :115 / :119. `--pe_mode ordering_pos` (ph1 :143, ph2 :147). No cleanup.

**models/*.py**

| File | md5 (lines) | Cluster | Classes [methods:line] |
|---|---|---|---|
| `__init__.py` | d41d8cd9 (0) | empty | — |
| `attn.py` | 9705590c (163) | = INF | as §3.6 |
| `decoder.py` | 1b3e3c99 (51) | = INF | as §3.6 |
| `embed.py` | 2c50ff5a (183) | unique (lines 1-114 identical to INF embed.py) | `PositionalEmbedding:7-23`; `TokenEmbedding:26-38`; `FixedEmbedding:41-58`; `TemporalEmbedding:61-85`; `TimeFeatureEmbedding:88-97`; `DataEmbedding:100-114` [`__init__:102`, `forward:112`]; `DataEmbedding_ordering_pos:117-183` [`__init__:148` (`max_len=5000` :149), `forward:163`] |
| `encoder.py` | 6dfa9298 (94) | = INF | as §3.6 |
| `legendre_embedding.py` | 1edee49d (91) | = INF, exp3, Formula-B-pos | as exp3 |
| `model.py` | 615a3bf6 (174) | unique (differs from INF only in class name, mode string, message) | `Informer:12-91` [`__init__:13` (`pe_mode='vanilla'` :18), `forward:79`]; `InformerStack:94-174` [`__init__:95`, `forward:162`] |

**Instantiated:** `model.py:28-30` (`pe_mode == 'ordering_pos'`) → `DataEmbedding_ordering_pos` for encoder and decoder; unknown → `ValueError` :31-33; `model.py:36` Attn → FullAttention enc `:42`, dec self `:61`, cross `:64`. `DataEmbedding_ordering_pos`: Legendre import via `sys.path` :157-159, instance :160; `forward`: val/temp/leg :165-167, δ₀ = 0 :172, δⱼ = Pⱼ − Pⱼ₋₁ :173, p̄ :179, ordering = δ/(p̄+1e-8) :181, return dropout(val+temp+leg+ordering) :183.

**Dead/unused:** `DataEmbedding` and `PositionalEmbedding` (reachable only with `pe_mode='vanilla'`); `ProbAttention`; `FixedEmbedding`, `TemporalEmbedding`; `InformerStack`; `EncoderStack`. `--decay_a` parsed but not consumed.

**Execution path (as run, inferred runner `849ad99`, positional `pe_mode`):** `exp_informer.py` `_build_model` → `model.py:13` → `:28-30` → `embed.py:148` → `legendre_embedding.py:25/:70` → FullAttention → encoder/decoder → `model.py:77` projection → `exp_informer.py:223-224`. With today's runner: TypeError (`decay_a`).

---

### 4.12 `formula-A-sem` — Delta Ordering Semantic Space

**Entry points.** `Order_Formula_A_sem.ipynb`: cell 2 `ls` (6849 B = repo), **cell 5 → `formula-A-sem-ph1.sh`**, **cell 6 → `formula-A-sem-ph2.sh`**. Both exist.

**Copied:** `formula-A-sem-ph1.sh:67-72`; `formula-A-sem-ph2.sh:70-75` (6 files; no Legendre). Run :105 / :109. `--pe_mode delta_pos` (ph1 :133, ph2 :137). No cleanup.

**models/*.py**

| File | md5 (lines) | Cluster | Classes [methods:line] |
|---|---|---|---|
| `__init__.py` | d41d8cd9 (0) | empty | — |
| `attn.py` | dc8d2156 (160) | = Formula-B-sem (AST-equal to INF) | `FullAttention:11-38` [`__init__:13`, `forward:21`]; `ProbAttention:41-125` [`__init__:43`, `_prob_QK:52`, `_get_initial_context:71`, `_update_context:81`, `forward:102`]; `AttentionLayer:128-160` [`__init__:130`, `forward:145`] |
| `decoder.py` | 9603e6ff (49) | = Formula-B-sem | `DecoderLayer:6-32` [`__init__:8`, `forward:22`]; `Decoder:35-49` [`__init__:37`, `forward:42`] |
| `embed.py` | f28e6086 (267) | unique | `PositionalEmbedding:7-27`; `TokenEmbedding:30-47`; `FixedEmbedding:50-69`; `TemporalEmbedding:72-100`; `TimeFeatureEmbedding:103-113`; `DataEmbedding:120-147` [`__init__:131`, `forward:143`]; `DataEmbedding_delta_pos:154-267` [`__init__:212`, `forward:230`] |
| `encoder.py` | 94d2fe5d (97) | = Formula-B-sem | `ConvLayer:6-26`; `EncoderLayer:29-50`; `Encoder:53-78`; `EncoderStack:81-97` |
| `model.py` | eca6183d (173) | unique | `Informer:12-90` [`__init__:13` (`pe_mode` :18), `forward:77`]; `InformerStack:93-173` [`__init__:94`, `forward:160`] |

**Instantiated:** `model.py:28-30` (`pe_mode == 'delta_pos'`) → `DataEmbedding_delta_pos` for encoder and decoder; `ValueError` :31-35; `model.py:38` Attn → FullAttention enc `:44`, dec self `:60`, cross `:63`. `DataEmbedding_delta_pos.forward`: Δ₀ = X₀ :249, Δⱼ = Xⱼ − Xⱼ₋₁ :250, diagnostics `[DELTA_POS ...]` :252-264, return dropout(val+delta+temp) :267. Imports: `embed.py:1-4` torch/math only.

**Dead/unused:** `DataEmbedding`, `PositionalEmbedding` (vanilla path only); `ProbAttention`; `FixedEmbedding`, `TemporalEmbedding`; `InformerStack`; `EncoderStack`. Any `INF/models/legendre_embedding.py` present is never imported. Note the class name ends in `_pos` but the delta is taken on the value embedding (semantic space); `--pe_mode delta_pos` is absent from the `main_informer.py:67` help text but accepted (no `choices`).

**Execution path:** `exp_informer.py` `_build_model` → `model.py:13` → `:28-30` → `embed.py:212` → FullAttention → encoder/decoder → `model.py:75` projection → `exp_informer.py:223-224`. Today's runner: TypeError (`decay_a`).

---

### 4.13 `Formula-B-pos` — Normalized Delta Ordering in Positional (Legendre) Space

**Entry points.** `Order_formula_b_pos (1).ipynb`: cell 2 `ls` (7763 B = repo), **cell 5 → `formula-B-pos-ph1.sh`** (execution count None), **cell 6 → `formula-B-pos-ph2.sh`**, cell 7 empty. Both exist.

**Copied:** `formula-B-pos-ph1.sh:75-80` + `:84` legendre; `formula-B-pos-ph2.sh:78-83` + `:87`. Run :117 / :121. `--pe_mode formula_b_pos` (ph1 :145, ph2 :149). No cleanup.

**models/*.py**

| File | md5 (lines) | Cluster | Classes [methods:line] |
|---|---|---|---|
| `__init__.py` | d41d8cd9 (0) | empty | — |
| `attn.py` | 000e3823 (153) | unique bytes (AST-equal to INF) | `FullAttention:11-36` [`__init__:12`, `forward:19`]; `ProbAttention:39-119` [`__init__:40`, `_prob_QK:48`, `_get_initial_context:67`, `_update_context:77`, `forward:96`]; `AttentionLayer:122-153` [`__init__:123`, `forward:138`] |
| `decoder.py` | 2c152e8c (47) | unique bytes (AST-equal to INF) | `DecoderLayer:6-31` [`__init__:7`, `forward:21`]; `Decoder:34-47` [`__init__:35`, `forward:40`] |
| `embed.py` | da90536a (239) | unique | `PositionalEmbedding:7-23`; `TokenEmbedding:26-39`; `FixedEmbedding:42-59`; `TemporalEmbedding:62-86`; `TimeFeatureEmbedding:89-98`; `DataEmbedding:101-115` [`__init__:103`, `forward:113`]; `DataEmbedding_formula_b_pos:122-239` [`__init__:173`, `forward:190`] |
| `encoder.py` | cbc427c7 (92) | unique bytes (AST-equal to INF) | `ConvLayer:6-25`; `EncoderLayer:28-48`; `Encoder:51-75`; `EncoderStack:78-92` |
| `legendre_embedding.py` | 1edee49d (91) | = INF, exp3, Formula-A-pos | as exp3 |
| `model.py` | 97a6aced (174) | unique | `Informer:12-91` [`__init__:13` (`pe_mode` :18), `forward:79`]; `InformerStack:94-174` [`__init__:95`, `forward:162`] |

**Instantiated:** `model.py:28-30` (`pe_mode == 'formula_b_pos'`) → `DataEmbedding_formula_b_pos` enc+dec; `ValueError` :31-33; `model.py:36` → FullAttention enc `:42`, dec self `:61`, cross `:64`. `DataEmbedding_formula_b_pos`: Legendre via `sys.path` :182-183, instance :184; `forward`: leg :202, μ_P (includes self) :209, δ = μ_P − P :212, p̄ :218, ordering :220, diagnostics `[FORMULA_B_POS ...]` :223-236, return dropout(val+temp+leg+ordering) :239.

**Dead/unused:** `DataEmbedding`, `PositionalEmbedding`; `ProbAttention`; `FixedEmbedding`, `TemporalEmbedding`; `InformerStack`; `EncoderStack`.

**Execution path:** as Formula-A-pos with `embed.py:173`. Today's runner: TypeError (`decay_a`).

---

### 4.14 `Formula-B-sem` — Normalized Delta Ordering in Semantic Space

**Entry points.** `Order_Forumla_B_sem.ipynb`: cell 2 `ls` (7252 B = repo), **cell 5 → `formula-B-sem-ph1.sh`**, **cell 6 → `formula-B-sem-ph2.sh`**. Both exist.

**Copied:** `formula-B-sem-ph1.sh:72-77`; `formula-B-sem-ph2.sh:75-80` (6 files; no Legendre). Run :110 / :114. `--pe_mode formula_b_sem` (ph1 :138, ph2 :142). No cleanup.

**models/*.py**

| File | md5 (lines) | Cluster | Classes [methods:line] |
|---|---|---|---|
| `__init__.py` | d41d8cd9 (0) | empty | — |
| `attn.py` | dc8d2156 (160) | = formula-A-sem | as formula-A-sem |
| `decoder.py` | 9603e6ff (49) | = formula-A-sem | as formula-A-sem |
| `embed.py` | acef7437 (288) | unique | `PositionalEmbedding:7-27`; `TokenEmbedding:30-47`; `FixedEmbedding:50-69`; `TemporalEmbedding:72-100`; `TimeFeatureEmbedding:103-113`; `DataEmbedding:120-147` [`__init__:131`, `forward:143`]; `DataEmbedding_formula_b_sem:154-288` [`__init__:225`, `forward:243`] |
| `encoder.py` | 94d2fe5d (97) | = formula-A-sem | as formula-A-sem |
| `model.py` | 1dd14714 (173) | unique | `Informer:12-90` [`__init__:13` (`pe_mode` :18), `forward:77`]; `InformerStack:93-173` [`__init__:94`, `forward:160`] |

**Instantiated:** `model.py:28-30` (`pe_mode == 'formula_b_sem'`) → `DataEmbedding_formula_b_sem` enc+dec; `ValueError` :31-35; `model.py:38` → FullAttention enc `:44`, dec self `:60`, cross `:63`. `forward`: μ (includes self) :260, Δ = μ − V :263, x̄ :266, ordering :269, diagnostics `[FORMULA_B_SEM ...]` :272-285, return dropout(val+temp+ordering) :288. Imports torch/math only (`embed.py:1-4`).

**Dead/unused:** `DataEmbedding`, `PositionalEmbedding`; `ProbAttention`; `FixedEmbedding`, `TemporalEmbedding`; `InformerStack`; `EncoderStack`. Docstring claim of order-sensitivity at `embed.py:204-205` is flagged false by the dossier (the operator alone is permutation-equivariant).

**Execution path:** as formula-A-sem with `embed.py:225`. Today's runner: TypeError (`decay_a`).

---

## 5. Cross-reference index: "where is X implemented"

### 5.1 Legendre position table (the "Label" component)

| Variant | md5 (lines) | Used by | Construction | Key lines |
|---|---|---|---|---|
| scipy, 5000-row buffer, sliced (A) | 1edee49d (91) | `INF/models` (not imported), exp3_label_only, Formula-A-pos, Formula-B-pos | `scipy.special.legendre` (:4); table built once over `max_len` (:32), registered buffer (:35); grid 2n/(N−1)−1 (:48-51); `L_k = legendre(k)` (:58); `/√d_model` (:65-66); `forward:70` slices `[:seq_len]` (:88) and expands over batch (:91) | class `:8-91` |
| (A) + 2 trailing lines | a7f59f00 (93) | E-96-3b-Label-Temporal-Controlled | identical numerics (:32-35, :48-66, :80-91); extra :92-93 | class `:8-91` |
| scipy, sliced (B) + verify + main | ffad6f01 (161) | exp2_full_paper, exp5_label_order | max_len :31, buffer :34, grid :50-52, `legendre(k)` :60, scaling :69-70, slice :94, expand :97; `verify_orthogonality:99`; `__main__:133-162` | class `:8-130` |
| scipy, sliced (C) | d93fab8e (171) | exp5b_label_order_clean_delta_MV | grid :36/:59, buffer :39, `legendre(k)` :67, scaling :77, slice :101, expand :104; `verify_orthogonality:106`; `__main__:140-169` (class body AST-equal to B) | class `:8-137` |
| torch, per-L grid, Bonnet recurrence | 4a500989 (33) | exp6_lod_pre | no buffer; `max_len` unused (:6-9); grid 2k/(L−1)−1 over [−1,1] recomputed every forward (:15-18); recurrence (:20-26); `/ math.sqrt(d_model)` (:28-29); expand :31 | class `:5-31` |
| torch, per-L grid (post) | 4ff24932 (34) | exp6_lod_post | same as above; grid :15-18, recurrence :21-27, `/ d_model ** 0.5` :29-30 | class `:4-32` |

Callers (where the table is instantiated): exp2 `embed.py:114-118`; exp3 `embed.py:111-115`; E-96-3b `embed.py:112-116`; exp5 `embed.py:110-114`; exp5b `embed.py:110-114` (encoder) and `:179-183` (decoder); exp6_pre/post `embed.py:103`; Formula-A-pos `embed.py:160`; Formula-B-pos `embed.py:184`. Not used by exp1_*, formula-A-sem, Formula-B-sem.

Numerical consequence (dossier claim f / set-2 note c): the scipy variants evaluate only the first L of 5000 grid points (x ∈ [−1, −0.961992] for L=96); the exp6 variant spans the full [−1, 1] for each L.

### 5.2 Ordering ("Order") operator variants

| Variant | Experiment | Operand | Formula (as coded) | Location |
|---|---|---|---|---|
| Pairwise mean signed difference | exp5_label_order | Legendre P | O_i = Σ_{j≠i}(P_i−P_j)/(L−1), then /√d_model, added to embedding | `ordering_operator.py:25-52` (`[B,L,L,D]` :39-41, diag mask :44-46, /(L−1) :50); applied `embed.py:145`, scaled :148, summed :151 |
| Value first-difference as attention V (encoder only) | exp5b_label_order_clean_delta_MV | value embedding v | δ = v − roll(v,1), δ₀ = 0, no dropout | `embed.py:142,144,159` → §5.4 |
| Value first-difference as attention V (enc + dec self) | exp6_lod_pre | v | as above, **with dropout** | `embed.py:112-113, 128` → §5.4 |
| same | exp6_lod_post | v | as above, **no dropout** | `embed.py:112-113, 127` → §5.4 |
| Formula A, positional | Formula-A-pos | P | δ₀ = 0, δⱼ = Pⱼ−Pⱼ₋₁, ÷(mean‖P‖+1e-8), added with P | `embed.py:171-183` (`DataEmbedding_ordering_pos`) |
| Formula A, semantic | formula-A-sem | value X | Δ₀ = X₀, Δⱼ = Xⱼ−Xⱼ₋₁, no normalisation | `embed.py:248-250, 267` (`DataEmbedding_delta_pos`) |
| Formula B, positional | Formula-B-pos | P | (μ_P − P)/(mean‖P‖+1e-8), μ includes self, added with P | `embed.py:209-220, 239` (`DataEmbedding_formula_b_pos`) |
| Formula B, semantic | Formula-B-sem | V | (μ − V)/(mean‖V‖+1e-8), μ includes self | `embed.py:260-269, 288` (`DataEmbedding_formula_b_sem`) |
| Normalised consecutive delta, semantic (UNUSED) | none in scope (on-disk `INF/models` only) | X | δ₀ = 0, δⱼ = Xⱼ−Xⱼ₋₁, ÷(x̄+1e-8) | `INF/models/embed.py:155-172` (`DataEmbedding_ordering_sem`); dispatched by `pe_mode='ordering_sem'` at `INF/models/model.py:28-30` |
| Distance-weighted signed difference ("Order"+"Distance" in embedding) | exp2_full_paper | Legendre P | see §5.3 | `distance_operator.py:30-77` |

### 5.3 Distance decay α(i,j) = 1/(1+|i−j|^a)

| Placement | Experiment | Location |
|---|---|---|
| Pre-softmax, on raw attention scores (mask after) | exp1_distance_pre_softmax_decay | `models/attn.py:28-35` in `FullAttention.forward:19`; softmax :44 |
| Pre-softmax | exp6_lod_pre | `models/attn.py:29-37` in `FullAttention.forward:19`; softmax :46 |
| Post-softmax, on probabilities after dropout, no renormalisation | exp1_distance_post_softmax | `models/attn.py:34-43` in `FullAttention.forward:19` |
| Post-softmax | exp6_lod_post | `models/attn.py:34-46` in `FullAttention.forward:19` |
| Embedding-side operator (index decay × feature-space L1 weight, diag masked, O = X·ΣW − WX), scaled 1/√d | exp2_full_paper | `models/distance_operator.py:44-47` (α), `:51-56` (cdist), `:59` (w), `:62-66` (W, mask), `:71-75` (O); instantiated `embed.py:121-124`, applied `:155-156`. Older `[B,L,L,D]` version: `git show 00073ab:experiments/exp2_full_paper/models/distance_operator.py` |

Which attentions get the decay: exp1_* — encoder self, decoder self, cross (`model.py:31, 50, 52`). exp6_* — encoder self and cross (`model.py:32-33, 54-55`); **decoder self-attention `model.py:52` gets no `decay_a` → α with a = 1.0 (default `attn.py:11`)**. `ProbAttention` never carries a decay (exp1 `attn.py:53`, exp6 `attn.py:57`).

### 5.4 Value-delta threading (δ used as attention V)

| Step | exp5b_label_order_clean_delta_MV | exp6_lod_pre / exp6_lod_post |
|---|---|---|
| δ computed | `embed.py:142, 144` | `embed.py:112-113` |
| returned | `embed.py:159` (tuple, δ undropped) | pre `:128` (dropout), post `:127` (no dropout) |
| model unpacks | `model.py:78` → encoder `:80`; decoder embedding has no δ (`DataEmbeddingDecoder`, `:83`) | `model.py:73` → encoder `:77`; decoder `:80-81` (δ passed) |
| Encoder.forward | `encoder.py:70`; per layer :82, :88, :92; δ downsampled by the **same** ConvLayer instance :85-86 | `encoder.py:63`; :71, :73-74, :76, :81 |
| EncoderLayer.forward | `encoder.py:38`; `delta_queries/keys/values=delta_x` :51-53 | `encoder.py:38`; `delta_values=delta_x` :46 |
| EncoderStack | `encoder.py:100-115` — no δ | `encoder.py:95-101` — δ sliced |
| AttentionLayer.forward | `attn.py:202`; V = W_v·δ :229-230; fallback to values :231-232; Q/K from combined | `attn.py:162`; V from δ :171-172 |
| Decoder | standard `decoder.py` (e2173c2e), no δ | `decoder.py:20`: self-attn `delta_values=delta_x` :24; cross `delta_values=None` :31; `Decoder.forward:46-48` |

### 5.5 `pe_mode` dispatch

`INF/main_informer.py:62-67` (parse; help lists only vanilla/ordering_sem/ordering_pos; no `choices`) → `INF/exp/exp_informer.py:54` (`pe_mode=getattr(self.args,'pe_mode','vanilla')`) → `Informer.__init__`:

| model.py | Parameter | Accepted values (line) | Unknown value |
|---|---|---|---|
| `INF/models/model.py` | :18 | 'vanilla' :25, 'ordering_sem' :28 | ValueError :31-33 |
| `Formula-A-pos` | :18 | 'vanilla' :25, 'ordering_pos' :28 | ValueError :31-33 |
| `formula-A-sem` | :18 | 'vanilla' :25, 'delta_pos' :28 | ValueError :31-35 |
| `Formula-B-pos` | :18 | 'vanilla' :25, 'formula_b_pos' :28 | ValueError :31-33 |
| `Formula-B-sem` | :18 | 'vanilla' :25, 'formula_b_sem' :28 | ValueError :31-35 |
| `exp6_lod_pre`, `exp6_lod_post` | swallowed by `**kwargs` :16 | — | ignored |
| exp1_*, exp2, exp3, E-96-3b, exp5, exp5b | none | — | TypeError (unexpected kwarg) |

`InformerStack` duplicates the dispatch (e.g. `INF/models/model.py:100, 106-115`). Scripts set `--pe_mode` only in the Formula folders (§4.11-4.14). Historical positional passing: `git show 849ad99:Informer2020-original/exp/exp_informer.py`.

### 5.6 `decay_a` plumbing

| Hop | Location |
|---|---|
| CLI | `INF/main_informer.py:41` (`--decay_a`, float, 1.0) |
| Runner → model | `INF/exp/exp_informer.py:55` (keyword; added in `b2b73f5`; absent from `00073ab` and `849ad99`) |
| Scripts passing `--decay_a` | `exp1_pre_distance.sh:122`, `exp1_pre_dist_phase2.sh:127` (not what ran, §4.2); exp6_lod_post `phase1.sh:164`, `ph2.sh:148`; exp6_lod_pre `phase1.sh:154`, `phase2_*.sh:150` (config_matrix §1) |
| model.py accepts | exp1_* `:16` (`decay_a=1.0`; passed `:31, :50, :52`); exp6_* `:16` (`decay_a=1.0, **kwargs`; stored `:21`; passed `:33`, `:55`, NOT `:52`) |
| attention stores/uses | exp1_pre `attn.py:11, 17, 32`; exp1_post `attn.py:11, 17, 40`; exp6_pre `attn.py:11, 17, 34`; exp6_post `attn.py:11, 17, 43` |
| sed injection (attn default) | exp1_post `exp1_alpha_0.5.sh:33`, `exp1_post_phase2_alpha0.5.sh:33`, `exp1_remaining_ball.sh:32` → matches `attn.py:11` only; overridden by `model.py:31,50,52` |
| sed injection (embedding operator) | exp2 `exp2_phase1.sh:70`, `exp2_phase2_alpha0.5.sh:33` → `embed.py:122` (`DistancePositionOperator(decay_a=1.0, ...)`) → `distance_operator.py:27, 47` |
| Parsed but unconsumed | every Formula experiment and exp2/exp3/E-96-3b/exp5/exp5b (no `decay_a` in their `Informer.__init__`) |

### 5.7 Other frequently needed locations

| Thing | Location |
|---|---|
| Sinusoidal PE removed / kept | kept & added: `INF/models/embed.py:100-114` (vanilla); constructed-not-added: exp1_* `embed.py:101`, exp2 `:102`, exp3 `:101`, exp5 `:99`, exp5b `:100, :170`; not constructed: E-96-3b (`:119-120`), exp6_*; Formula: only in vanilla `DataEmbedding` |
| Temporal embedding removed | exp3_label_only `embed.py:134` (value + Legendre only; temporal constructed :102) |
| Causal mask | `INF/utils/masking.py:3-11`; built in `FullAttention.forward` when `mask_flag` (`INF/models/attn.py:24-28`) |
| Decoder input (label + zeros) | `INF/exp/exp_informer.py:269-273` |
| Data split / scaler | `INF/data/data_loader.py:50-51` / `:61-64` + `INF/utils/tools.py:56-76` |
| Early stopping / checkpoint reload | `INF/utils/tools.py:19-48`; `INF/exp/exp_informer.py:139, 185-188, 192-193` |
| Metric printed | `INF/exp/exp_informer.py:223-224`; `INF/utils/metrics.py:26-33` |
| Setting string (run name) | `INF/main_informer.py:105-108` |
| store_false flags | `INF/main_informer.py:35` (`--distil`), `:43` (`--mix`) |

---

## 6. Dependency graphs

### 6.1 Shared runner (all experiments that use `Informer2020-original/`)

```mermaid
graph TD
  NB[notebook .ipynb] --> SH[experiments/folder/*.sh]
  SH -- cp models/*.py --> MODELS[Informer2020-original/models/]
  SH --> MAIN[main_informer.py]
  MAIN --> EXPI[exp/exp_informer.py]
  EXPI --> EXPB[exp/exp_basic.py]
  EXPI --> DL[data/data_loader.py]
  EXPI --> MODEL[models/model.py]
  EXPI --> TOOLS[utils/tools.py: EarlyStopping, adjust_learning_rate]
  EXPI --> METRICS[utils/metrics.py]
  DL --> TOOLS2[utils/tools.py: StandardScaler]
  DL --> TF[utils/timefeatures.py]
```

### 6.2 Model-package imports per family (inside `INF/models/` after the copy)

All `model.py` import `models.encoder`, `models.decoder`, `models.attn`, `models.embed`; every `attn.py` imports `utils.masking` (`:8`). Differences:

```
Distance family (exp1_distance_pre_softmax_decay, exp1_distance_post_softmax)
  model.py:5-9 → utils.masking, models.{encoder,decoder,attn,embed}
  attn.py:8   → utils.masking
  embed.py    → torch/math only
  (test_attn.py in exp1_distance_post_softmax: imported by nothing)

Label + embedding-operator family
  exp2_full_paper:   embed.py:107-111 (sys.path.insert) → legendre_embedding (→ scipy.special :4), distance_operator
  exp3_label_only:   embed.py:106-109 (sys.path.insert) → legendre_embedding (→ scipy.special)
  E-96-3b-Label-Temporal-Controlled: embed.py:5 bare import → legendre_embedding (PYTHONPATH / sys.path[0]) (→ scipy.special)
  exp5_label_order:  embed.py:104-117 (sys.path.insert) → legendre_embedding (→ scipy.special), ordering_operator

Value-delta family
  exp5b_label_order_clean_delta_MV: model.py:5-9 + :25 (in-function) → models.embed.DataEmbeddingDecoder
                                    embed.py:105-108, 174-177 (sys.path.insert) → legendre_embedding (→ scipy.special)
  exp6_lod_pre, exp6_lod_post:      model.py:5 → utils.tools.dotdict; :6-9 → models.{embed,attn,encoder,decoder}
                                    embed.py:4 bare import → legendre_embedding (root copy INF/legendre_embedding.py; torch+math only, no scipy)

Formula family
  Formula-A-pos:  model.py:9 → models.embed.{DataEmbedding, DataEmbedding_ordering_pos}; embed.py:157-159 (sys.path) → legendre_embedding (scipy)
  Formula-B-pos:  model.py:9 → models.embed.{DataEmbedding, DataEmbedding_formula_b_pos}; embed.py:181-183 (sys.path) → legendre_embedding (scipy)
  formula-A-sem:  model.py:9 → models.embed.{DataEmbedding, DataEmbedding_delta_pos}; embed.py:1-4 torch/math only
  Formula-B-sem:  model.py:9 → models.embed.{DataEmbedding, DataEmbedding_formula_b_sem}; embed.py:1-4 torch/math only

On-disk INF/models (not an experiment): model.py:9 → models.embed.{DataEmbedding, DataEmbedding_ordering_sem}; legendre_embedding.py present but unimported

Baseline: Drive Informer2020/ — NOT ESTABLISHED FROM CODEBASE
```

For every script as written, every imported model module is copied by that script (`shared_environment.md` §13). Remaining stale risks are the shared runner (never copied), leftover untracked modules, and the root-level `legendre_embedding.py`.

---

## 7. "Before you change anything" checklist

1. **Decide which experiment you are touching, by folder name.** Edit `experiments/<folder>/models/*.py`, never `Informer2020-original/models/*.py` — the latter is overwritten by the next script run and reset by `git checkout ./models/` in others. Never rename folders or files (scripts, notebooks and the paper reference them).
2. **Check md5 clusters (§4 legend) before editing a shared-looking file.** Editing `exp1_distance_pre_softmax_decay/models/model.py` does not change `exp1_distance_post_softmax/models/model.py` even though they are byte-identical today; if you intend the change for both, edit both and re-hash.
3. **Check the runner/model signature contract** (`INF/exp/exp_informer.py:32-56` vs the target `Informer.__init__`). Today only exp6_* are constructible. Changing `exp_informer.py` changes behaviour for every experiment at once; adding `**kwargs` to one `model.py` changes only that experiment. Record which you did.
4. **Check that every flag you pass is actually consumed.** `--decay_a` is consumed only by exp1_* and exp6_* models; `--pe_mode` only by the Formula models (exp6 swallows it); `--loss` is ignored (`exp_informer.py:112`); `--distil`/`--mix` are store_false (passing them turns the feature OFF); `--itr` defaults to 2.
5. **Check `pe_mode` strings.** There are no argparse `choices`; a typo is caught only by the model's `ValueError`, and only in models that dispatch on `pe_mode`.
6. **Check import resolution for Legendre.** If you add or rename a module, verify it is copied by every script of that experiment and resolves from `INF/models/` (sys.path insert) or from `INF/` root (bare import in exp6, E-96-3b). Remember `git checkout` does not delete untracked files.
7. **Do not assume a script in the repo is the one that produced a result.** Missing/reconstructed scripts: `exp1_post_phase1.sh`, `exp1_post_phase2.sh`, `exp1_alpha0.5.sh`, exp1_post `setup_dataset.sh`, `exp2_phase2.sh`, `exp3_label_only.sh`, `exp3b.sh`, lower-case `formula-A-pos-ph2.sh`; reconstructions that differ from what ran: `exp1_pre_distance.sh`, `exp1_pre_dist_phase2.sh`, `exp2_phase1.sh`, `exp3_phase1.sh`, `exp3b_phase1.sh` (and `exp3b_phase2.sh` unverified). The printed `Namespace(...)` in the notebook is the run-time evidence.
8. **Seeds are labels only.** There is no seeding; if you need reproducibility you must add it (and it will make new runs non-comparable with the old ones in a different way). Results across "seed2021" runs of different experiments are not paired.
9. **Run names do not encode decay_a, pe_mode, dropout, lr, seed.** Two runs differing only in those and sharing `--des` overwrite each other's `checkpoints/<setting>` and `results/<setting>`. Put the varying parameter in `--des`.
10. **Script resume logic can silently skip runs.** Scripts skip a run whose log already contains `^mse:` or `STATUS: COMPLETED`; most scripts test `tee`'s exit status, not Python's (exp3b/exp6 use `PIPESTATUS`). Clear old logs before re-running a changed model.
11. **The decoder self-attention in exp6_* uses α with a = 1.0 regardless of `--decay_a`** (`model.py:52`). Changing `attn.py` defaults affects it; changing `--decay_a` does not.
12. **`ProbAttention` is dead in every ablation but still importable.** If you switch an ablation to `--attn prob`, exp1_*/exp6_* will TypeError (no `decay_a` in `ProbAttention.__init__`) and all ablation logic placed in `FullAttention` (distance decay) will be bypassed.
13. **`InformerStack` is not maintained** (e.g. exp5b `model.py:107-108` does not unpack the tuple embedding). Do not use `--model informerstack` without auditing it.
14. **Data and metrics are shared.** Any change to `INF/data/data_loader.py` (borders :50-51, scaler :61-64) or `INF/utils/metrics.py` invalidates comparison with every result printed in the notebooks.
15. **Notebook-side patches exist.** Notebooks rewrite `INF/utils/tools.py` (`np.Inf → np.inf`) and download the CSV; do not rely on those cells to apply other edits.
16. **After editing, re-derive the line numbers in this index** (`python3 -I` + `ast`, or `grep -n "^class \|^def \|^    def "`) and update the relevant dossier; do not leave stale citations.

---

## 8. Discrepancies found while building this index

1. **`Archived_experiments/` is at the repository root**, not at `experiments/Archived_experiments/` as originally written in `knowledge_transfer/_manifest.md` §1 and the handover brief (the manifest has since been corrected). `experiments/` contains exactly the 14 in-scope folders. (`git ls-files Archived_experiments` lists tracked files; `git ls-files experiments/Archived_experiments` lists none.)
2. Minor citation ranges: the exp6_lod_post dossier §A originally gave the Phase-1 copy block as `exp6_lod_post_phase1.sh:86-95`; the actual `cp` lines are `:86-91` and `:95-96` (the latter is the root copy), as `shared_environment.md` §12.1 states. The dossier has since been corrected.
3. `experiments/exp1_distance_post_softmax/models/test_attn.py` defines a **top-level function** named `__init__` (lines 1-2), not a class method; the dossier's "top-level `__init__`" description is consistent with this.
4. No other contradiction with the dossiers, `shared_environment.md`, `config_matrix.md` or the verification logs was found in the lines checked for this index (class/function line numbers, md5 values, copy/cleanup lines, dispatch lines, notebook script calls, and the absence of seeding were all re-checked against the files on disk).
