# Baseline-Matched-Full (`experiments/Baseline-Matched-Full`)

Paper-facing name: TBD (folder `Baseline-Matched-Full`)

Scope note: the repository is the only authority. README text, script headers and code comments are cited only as *documented motivation*. No paper draft or prior results table was used. "NOT ESTABLISHED FROM CODEBASE." marks claims the repo cannot settle. Nothing was executed; inspection was read-only (`cat`, `diff`, `md5`, `git show`, `python3 -I` parsing of the notebook JSON, logs, CSVs and `.npy` headers).

Dossier written 2026-12-12 against HEAD `8d1db0f` (commit that added this folder, 2026-12-07).

Files read in full for this dossier:
- `experiments/Baseline-Matched-Full/README.md`, `baseline_matched_full.sh`, `models/{__init__,attn,decoder,embed,encoder,model}.py`.
- `experiments/Baseline-Matched-Full/Baseline_revised.ipynb`: every cell's source and outputs (cells 0–9, 0-based).
- `logs/baseline_matched_full/master_run.log` and all 12 `logs/baseline_matched_full/baseline_matched_full_ETTh1_pred*_seed*.log`.
- `results/baseline_matched_full/baseline_matched_full_runs.csv`, `baseline_matched_full_summary.csv`, the 12 `results/baseline_matched_full/informer_…_0/metrics.npy` files (header + 5 float32 values, parsed with `struct`), the `pred.npy` headers (shapes), and `results/baseline_matched_full/smoke/*`.
- Shared runner: `Informer2020-original/main_informer.py`, `exp/exp_informer.py`, `utils/tools.py`, `utils/metrics.py`, `utils/masking.py`, `data/data_loader.py` lines 15–99.
- `git show 00073ab:Informer2020-original/models/<f>.py` for all six model files and `git show 00073ab:Informer2020-original/{main_informer.py,exp/exp_informer.py,exp/exp_basic.py,data/data_loader.py,utils/*.py}` for the runner diff.

Notation: `nb cell N` = cell N (0-based) of `experiments/Baseline-Matched-Full/Baseline_revised.ipynb`. `script:N` = `experiments/Baseline-Matched-Full/baseline_matched_full.sh` line N. `m/` = `experiments/Baseline-Matched-Full/models/`.

---

## A. Identity

| Item | Value |
|---|---|
| Folder | `experiments/Baseline-Matched-Full` |
| Paper-facing name | TBD (folder `Baseline-Matched-Full`) |
| Role in research design | Configuration-matched control for the 13 PE ablations: unmodified Informer (sinusoidal PE + TokenEmbedding + TimeFeatureEmbedding, full attention) run through the shared `Informer2020-original/` runner with the ablations' printed configuration. Documented motivation: `README.md:1-3`, `script:7-16`. The historical `experiments/Baseline` (ProbSparse, phase-2 context 168/168 and 336/336, code not in repo; `dossiers/Baseline.md`) is left untouched (`README.md:35`). |
| Added | git commit `8d1db0f` (2026-12-07 10:22 +0530). Runs executed 2026-12-07 03:41:29–04:21:02 UTC (`logs/baseline_matched_full/master_run.log:3`, `:23`, `:102`). |
| Entry-point script | `baseline_matched_full.sh` with optional mode argument `smoke` or `full` (default `full`, `script:38`, `:46-54`). |
| Notebook | `Baseline_revised.ipynb` (Colab, GPU T4 per notebook metadata and the `nvidia-smi` output in nb cell 1). nb cell 6 runs `!bash experiments/Baseline-Matched-Full/baseline_matched_full.sh smoke`; nb cell 7 runs `!bash experiments/Baseline-Matched-Full/baseline_matched_full.sh` (mode `full`). |
| Files copied over `Informer2020-original/models/` | `__init__.py attn.py embed.py encoder.py decoder.py model.py` (`script:87-89`), i.e. every file in `m/`. Stale `__pycache__` directories under `Informer2020-original/models/` are deleted after the copy (`script:91`). |
| Not overwritten | `main_informer.py`, `exp/`, `data/`, `utils/`, and any extra file already in `Informer2020-original/models/` (on disk in the repo: `legendre_embedding.py`, `_manifest.md` §3). |
| Backup / restore of shared `models/` | Before copying, the whole `Informer2020-original/models/` directory is copied to `/content/models_backup_$$` (Colab VM local disk, not Drive) (`script:76-77`). `restore_models()` deletes `Informer2020-original/models/` and copies the backup back, then deletes the backup (`script:78-82`); it is registered with `trap restore_models EXIT` (`script:83`), so it runs on normal exit and on every `exit 1` path. Evidence it ran: `Restored original …/Informer2020-original/models/` (`master_run.log:133`; also the last line of nb cells 6 and 7). |
| md5 of copied files (printed at run time) | `__init__ d41d8cd9…`, `attn 9705590c…`, `embed f5fccf8a…`, `encoder a90d3931…`, `decoder e2173c2e…`, `model 2eddb097…` (`master_run.log:13-19`, printed by `script:93-94`; same list in nb cells 6 and 7). These are byte-for-byte the md5s of the files in `m/` on disk (`md5 -q`), so **the model files executed are exactly the committed files**. |
| md5 relationships to other folders | `attn 9705590c` = `Informer2020-original/models/attn.py` = exp2/exp3/exp3b/exp5/Formula-A-pos attn (`_manifest.md` §5). `decoder e2173c2e` = the exp1_pre/exp1_post/exp2/exp3/exp3b/exp5/exp5b cluster. `encoder a90d3931` = the exp1_pre/exp1_post/exp2/exp3/exp3b/exp5 cluster. `embed f5fccf8a` = `00073ab:Informer2020-original/models/embed.py` and no other folder's `embed.py`. `model 2eddb097` is new; it differs from `00073ab` `model.py` (md5 28546fe6, which is also the exp2/exp3/exp3b/exp5 `model.py`) only as shown in §D. |

**Import check (stale-file risk).** `m/model.py:5-9` imports `utils.masking` (shared; byte-identical to `00073ab`, `diff` empty) and `models.{encoder,decoder,attn,embed}`, all copied. `m/attn.py:8` imports `utils.masking`. `m/embed.py`, `m/encoder.py`, `m/decoder.py` import only `torch`/`math`. No file imports `legendre_embedding`, `distance_operator` or `ordering_operator`. **No stale-file risk.**

**Flag check (every flag passed at `script:120-148` against `Informer2020-original/main_informer.py`):** `--model` (:9), `--data` (:11), `--root_path` (:12), `--data_path` (:13), `--features` (:14), `--attn` (:37), `--seq_len` (:19), `--label_len` (:20), `--pred_len` (:21), `--e_layers` (:29), `--d_layers` (:30), `--factor` (:33), `--enc_in`/`--dec_in`/`--c_out` (:24-26; then overwritten from `data_parser` at :88-92 to 7/7/7), `--d_model` (:27), `--n_heads` (:28), `--d_ff` (:32), `--dropout` (:36), `--embed` (:38), `--freq` (:16), `--activation` (:39), `--train_epochs` (:47), `--patience` (:49), `--learning_rate` (:50), `--batch_size` (:48), `--itr` (:46), `--des` (:51). Every flag is parsed; none is silently ignored. All of them reach the model or training loop through `exp/exp_informer.py:32-56` (`_build_model`), `:62-105` (`_get_data`), `:108` (lr), `:139` (patience), `:147` (epochs). Not passed (defaults apply, all confirmed in the printed Namespace): `distil=True` (:35), `mix=True` (:43), `padding=0` (:34), `lradj='type1'` (:53), `loss='mse'` (:52; unused — `nn.MSELoss` hard-coded at `exp_informer.py:112`), `use_amp=False` (:54), `inverse=False` (:55), `output_attention=False` (:40), `num_workers=0` (:45), `decay_a=1.0` (:41), `pe_mode='vanilla'` (:66).

**`pe_mode` / `decay_a` flow.** `exp_informer.py:54-55` always passes `pe_mode=getattr(self.args,'pe_mode','vanilla')` and `decay_a=getattr(self.args,'decay_a',1.0)` as keywords. `m/model.py:16` (`Informer.__init__`) and `m/model.py:89` (`InformerStack.__init__`) end with `**kwargs`; `kwargs` is referenced nowhere else in `m/model.py`, so both values are absorbed and unused. Printed values `decay_a=1.0`, `pe_mode='vanilla'` are therefore inert for this model.

**Seed.** No `--seed` flag exists in `main_informer.py` (`:9-67`). A grep for `seed|manual_seed|cudnn` over `Informer2020-original/main_informer.py`, `exp/`, `data/*.py`, `utils/*.py` and `m/*.py` returns nothing; in `baseline_matched_full.sh` the label appears only in `RUN_ID` (`script:105`, `:180`), the `--des` string (`script:148`) and echo text (`script:69`, `:215`). No notebook cell source seeds anything (nb cells 0–9). **"2021/2022/2023" are run labels only**, as documented at `script:24-27` and `README.md:33`, and as for every historical ablation (`shared_environment.md` §6).

---

## B. Architectural reconstruction

Executed model = the committed `m/*.py` (md5-proven, §A) + the shared `utils/masking.py`. With the printed Namespace (`attn='full'`, `distil=True`, `mix=True`, `embed='timeF'`, `freq='h'`, `e_layers=2`, `d_layers=1`, `d_model=512`, `n_heads=8`, `d_ff=2048`, `dropout=0.05`, `activation='gelu'`, `output_attention=False`):

1. **Inputs** (`Informer2020-original/exp/exp_informer.py:261-291`, `_process_one_batch`): `x_enc ∈ R^{B×96×7}`, `x_mark_enc ∈ R^{B×96×4}`; decoder input `x_dec = concat(y[:, :48], zeros(B, pred_len, 7))` (`:269-273`, `padding=0`), `x_mark_dec ∈ R^{B×(48+pred_len)×4}`.
2. **Embedding** (`m/embed.py:96-109`, `DataEmbedding`; built at `m/model.py:23-24` for encoder and decoder separately): `TokenEmbedding` (Conv1d 7→512, k=3, circular padding, Kaiming init; `m/embed.py:26-38`) **+ sinusoidal `PositionalEmbedding`** (fixed buffer, `m/embed.py:7-24`) **+ `TimeFeatureEmbedding`** (Linear 4→512 for freq 'h', `m/embed.py:85-94`; selected because `embed_type=='timeF'`, `m/embed.py:102`), then dropout 0.05 (`:104`, `:109`).
3. **Encoder** (`m/model.py:28-45`): 2 × `EncoderLayer` (`m/encoder.py:26-54`) each with `AttentionLayer(FullAttention(mask_flag=False), mix=False)` (`m/model.py:26`, `:31-32`; `Attn = FullAttention` because `attn != 'prob'`), conv FFN 512→2048→512 (k=1) with GELU, two LayerNorms. One distilling `ConvLayer` between them (`m/model.py:39-43`; `m/encoder.py:5-24`: Conv1d k=3 circular + BatchNorm + ELU + MaxPool(k=3, stride 2, pad 1)) halves the length 96 → 48. Final `LayerNorm` (`m/model.py:44`; `m/encoder.py:77-78`).
4. **Decoder** (`m/model.py:47-62`): 1 × `DecoderLayer` (`m/decoder.py:5-36`): masked self-attention `AttentionLayer(FullAttention(mask_flag=True), mix=True)` (`m/model.py:50-51`), cross-attention `AttentionLayer(FullAttention(mask_flag=False), mix=False)` over the 48 encoder outputs (`m/model.py:52-53`), conv FFN, three LayerNorms; final `LayerNorm` (`m/model.py:61`).
5. **Output** (`m/model.py:65`, `:74`, `:81`): `Linear(512→7)` on all `48+pred_len` decoder positions, keep the last `pred_len`.
6. **No Label / Order / Distance component** anywhere in `m/`. `ProbAttention` is defined (`m/attn.py:38-125`) but not instantiated with `attn='full'`.

---

## C. Mathematical reconstruction

- **Embedding:** `X⁰_t = Conv1d_k3,circ(x)_t + PE_t + W_time·mark_t + b_time`, with `PE_{t,2k} = sin(t·10000^{−2k/512})`, `PE_{t,2k+1} = cos(t·10000^{−2k/512})` (`m/embed.py:14-18`). Shapes `[B, L, 512]`. PE is a non-trainable buffer (`register_buffer`, `m/embed.py:21`).
- **Full attention** (`m/attn.py:18-36`, `FullAttention.forward`), per head (H=8, E=D=64): `A = softmax(QKᵀ/√E)` (`:21`, `:23`, `:30`), dropout 0.05 on A, output `A V` (`:31`). In decoder self-attention, `mask_flag=True` and `attn_mask=None` → `TriangularCausalMask` (`m/attn.py:24-28`; `utils/masking.py:3-11`) sets future logits to −∞ before softmax.
- **Head merge** (`m/attn.py:144-163`, `AttentionLayer.forward`): `out` is `[B, L, H, D]`; with `mix=True` (decoder self-attention only) it is transposed to `[B, H, L, D]` and then reshaped to `[B, L, H·D]` (`:158-161`), i.e. the upstream Informer "mix" reshaping. Encoder and cross-attention use `mix=False`.
- **Loss / metric:** training loss `nn.MSELoss` (`exp_informer.py:112`). Test metrics `MSE = mean((pred−true)²)`, `MAE = mean(|pred−true|)` over all test windows × pred_len × 7 channels (`utils/metrics.py:11-15`, `:26-33`), on the standardized scale (`inverse=False`; scaler fit on the training split only, `data/data_loader.py:62-64`).
- **Randomness:** no `torch.randint` key sampling (ProbAttention unused). Unseeded sources: parameter init, `DataLoader(shuffle=True)` for train and val (`exp_informer.py:84`, `:98-103`), dropout.

---

## D. Exact differences from baseline

### D.1 Versus the repository's first commit `00073ab` (the closest in-repo reference for "vanilla Informer")

`git show --stat 00073ab` lists `Informer2020-original/models/{__init__,attn,decoder,embed,encoder,model}.py`. Each was extracted and compared with `diff` and `md5`:

| File | md5 `m/` | md5 `00073ab` | Result |
|---|---|---|---|
| `__init__.py` | d41d8cd9 | d41d8cd9 | identical (empty) |
| `attn.py` | 9705590c | 9705590c | identical |
| `decoder.py` | e2173c2e | e2173c2e | identical |
| `embed.py` | f5fccf8a | f5fccf8a | identical |
| `encoder.py` | a90d3931 | a90d3931 | identical |
| `model.py` | 2eddb097 | 28546fe6 | **2 lines differ** (both files CRLF) |

The complete `model.py` diff:

```
16c16
<                 device=torch.device('cuda:0')):
---
>                 device=torch.device('cuda:0'), **kwargs):  # **kwargs absorbs pe_mode/decay_a passed by the shared exp_informer.py; unused
89c89
<                 device=torch.device('cuda:0')):
---
>                 device=torch.device('cuda:0'), **kwargs):  # **kwargs absorbs pe_mode/decay_a passed by the shared exp_informer.py; unused
```

**Semantic effect:** none on the forward pass. The change only allows construction under the current `exp_informer.py:54-55`, which passes `pe_mode=` and `decay_a=` keywords; without it, `Informer.__init__` would raise `TypeError` (the same failure noted for the on-disk `Informer2020-original/models/model.py` in `dossiers/Baseline.md` §G.2). This confirms `README.md:13` and `script:18-22` **with respect to `00073ab`**. Their further claim that the files are byte-identical to `github.com/zhouhaoyi/Informer2020`: upstream is not in the repository — NOT ESTABLISHED FROM CODEBASE.

### D.2 Shared runner it ran through, versus `00073ab`

`diff` of the current `Informer2020-original/` runner files against `00073ab` (CR stripped):
- `main_informer.py`: adds `--pe_mode` (default `'vanilla'`) at `:62-67`. Nothing else. (`--decay_a`, `:41`, is already present in `00073ab`.)
- `exp/exp_informer.py`: adds `pe_mode=`/`decay_a=` keywords at `:54-55`; lines 34-45 differ only by removed trailing spaces (cosmetic).
- `utils/tools.py:26`: `np.Inf` → `np.inf` (cosmetic for NumPy < 2; required for NumPy ≥ 2).
- `exp/exp_basic.py`, `data/data_loader.py`, `utils/metrics.py`, `utils/masking.py`, `utils/timefeatures.py`: identical.

So `README.md:34` ("differs from upstream only in the `pe_mode`/`decay_a` pass-through and `np.Inf` → `np.inf`") is accurate **relative to `00073ab`**, except that it lists only `exp_informer.py`, `data_loader.py`, `utils/` while `main_informer.py` also differs (`--pe_mode`). Whether upstream itself has the `--decay_a` argparse line that `00073ab` already contains: NOT ESTABLISHED FROM CODEBASE (if it does not, the README omits that line; it is inert for this model either way).

The committed runner files have not changed since `b2b73f5` (2026-08-16) (`git diff --stat b2b73f5 HEAD` over these paths is empty) — the commit `shared_environment.md` §5 associates with the exp6 runs. Whether the Drive copy of `Informer2020-original/` (outside `models/`) was byte-identical to the committed files on 2026-12-07: NOT ESTABLISHED FROM CODEBASE. Consistent evidence: the printed Namespace has exactly the current argparse key set and order (`decay_a` after `output_attention`, `pe_mode` last before `detail_freq`), i.e. key set V2 of `shared_environment.md` §5; nb cell 5 additionally runs `sed -i 's/np\.Inf/np.inf/g'` on the Drive `utils/tools.py`, so `np.inf` was in effect regardless.

### D.3 Versus the historical `experiments/Baseline`

| What | `Baseline` (historical) | `Baseline-Matched-Full` |
|---|---|---|
| Attention | `prob` (`Baseline/baseline_phase1.sh:61`, `baseline_phase2.sh:75`) | `full` (`script:126`; Namespace `attn='full'`) |
| seq_len / label_len | ph1 96/48; ph2 96/48 (pl 24, 48), 168/168 (pl 96, 192), 336/336 (pl 336, 720) (`baseline_phase2.sh:56-66`) | 96/48 at every horizon (`script:127-128`) |
| pred_len × labels | ph1 {96, 192}×{2021}; ph2 {24, 48, 96, 192, 336, 720}×{2021, 2022, 2023} (720 incomplete) | {48, 96, 192, 336} × {2021, 2022, 2023} (`script:51`) |
| Code tree | Drive `Informer2020/`, not in repo (`dossiers/Baseline.md` §A) | committed `m/*.py` copied into `Informer2020-original/`, md5-proven |
| Runner key set | V0 (no `decay_a`, no `pe_mode`) | V2 (both present, inert) |

---

## E. Experimental rationale

1. **Documented motivation:** "Matched control for the 13 ablations. Identical to the ablations' logged configuration (notebook Namespace output) except that the model is Zhou's unmodified Informer" (`script:7-10`); the three listed differences from the historical Baseline (`script:12-16`); "Same as the logged `Namespace(...)` of the Phase-2 ablations (e.g. `exp6_lod_post`, `Formula-A-pos` notebooks)" (`README.md:6`); "run exactly like the ablations but with no Label, Order or Distance component" (`README.md:3`). Smoke mode is "a pipeline check only — its numbers are NOT results" (`script:33-34`, `README.md:21`).
2. **Inferred from implementation:** the folder fixes the two confounders that made the historical Baseline non-comparable (attention type and phase-2 context length) and replaces an unreproducible code tree with committed, md5-logged model files.
3. **Unknown:** why the historical folder was not rerun in place; nothing else is undocumented.

---

## F. What it isolates

**Printed-configuration match (verified key by key).** The Namespace printed in all 12 run logs is identical across runs apart from `pred_len` and `des` (parsed programmatically). It was compared key by key with every `Namespace(...)` line in every other notebook's outputs. Apart from `pred_len`/`des`:

| Notebook(s) | Keys that differ from Baseline-Matched-Full | Everything else |
|---|---|---|
| exp1_pre (`exp1_phase1_pre.ipynb` cells 6, 9), exp1_post (`exp1_post.ipynb` cells 6, 11), exp2 (`exp2.ipynb` cells 5, 10), exp3 (`exp3.ipynb` cell 5), exp3b (`exp3b.ipynb` cells 6, 9), exp5 (`Exp5_label_order.ipynb` cells 6, 9), exp5b (`exp5b_…MV.ipynb` cell 7) | `decay_a`, `pe_mode` absent (key set V0) | identical |
| exp1_post α0.5 rerun (`Exp1_post_alpha0_5.ipynb` cell 7) | `pe_mode` absent (V1); `decay_a=1.0` same | identical |
| exp6_lod_post (`EXP_6_LOD_POST.ipynb` cells 4, 6), exp6_lod_pre (`Exp6_LOD_PRE.ipynb` cells 5, 8, 10) | `decay_a` = 0.5 or 2.0 in the runs where α ≠ 1.0 | identical (incl. `pe_mode='vanilla'`) |
| Formula-A-pos (cells 5, 6), formula-A-sem (5, 6), Formula-B-pos (5, 6), Formula-B-sem (5, 6) | `pe_mode` = `ordering_pos` / `delta_pos` / `formula_b_pos` / `formula_b_sem` | identical (incl. `decay_a=1.0`) |
| Historical Baseline (`BaseLine_Model (1).ipynb` cells 4, 5) | `attn='prob'`; `decay_a`/`pe_mode` absent; cell 5 also `seq_len`/`label_len` 168 or 336 | identical |

"Identical" covers every remaining key, including `seq_len=96, label_len=48, attn='full', features='M', d_model=512, n_heads=8, e_layers=2, d_layers=1, s_layers=[3, 2, 1], d_ff=2048, factor=5, padding=0, distil=True, mix=True, dropout=0.05, embed='timeF', activation='gelu', output_attention=False, do_predict=False, cols=None, num_workers=0, itr=1, train_epochs=6, batch_size=32, patience=3, learning_rate=0.0001, loss='mse', lradj='type1', use_amp=False, inverse=False, use_gpu=True, gpu=0, use_multi_gpu=False, devices='0,1,2,3', freq='h', detail_freq='h', root_path, data_path, checkpoints`. The differing keys are exactly each ablation's own mechanism knob (or its absence in older runners); for this model both are inert (§A).

**Controlled relative to the 13 ablations:** every printed hyperparameter above; dataset file and URL (nb cell 4 downloads `ETTh1.csv` from the same `raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv` that the ablation notebooks use; printed length 2589657 bytes = the repo copy's size; byte-identity with the file each ablation used is NOT ESTABLISHED FROM CODEBASE); shared runner code path; GPU type (T4 in every notebook's metadata); copy-into-`Informer2020-original/models/` mechanism.

**Changed relative to each ablation:** the model files — the ablation's mechanism is absent **and** the sinusoidal PE is present. Every one of the 13 ablations removes the sinusoidal PE from the embedding sum (`comparisons/relationship_matrix.md` §1, "PE" column), so Baseline-Matched-Full vs ablation X = (X's added mechanism) + (PE removal), not the mechanism alone.

**Remaining confounders:**
- **Runner version.** Baseline-Matched-Full ran the committed runner (unchanged since `b2b73f5`). The 7 Apr-5 ablations (exp1_pre, exp1_post main runs, exp2, exp3, exp3b, exp5, exp5b) ran a V0 runner whose non-Namespace code (training loop, data loader, metrics) is NOT ESTABLISHED FROM CODEBASE (`shared_environment.md` §5). Comparisons with the V2 ablations (exp6_*, Formula-*) do not carry this caveat beyond the general "Drive copy = committed copy" assumption.
- **Library versions / date.** Runs were on 2026-12-07; ablations on Apr 5, May 16, Aug 5–16. torch/NumPy versions for any run: NOT ESTABLISHED FROM CODEBASE.
- **No seeding.** Labels are not paired random states (§A); with 3 unseeded replicates per horizon the sample std (§I) is the only noise estimate.
- **Horizon overlap.** Phase-2 grids: exp1_pre, exp1_post, exp3b, exp6_post, exp6_pre, all four Formula-* = {48, 96, 192, 336} × 3 (full overlap). exp2 and exp5 = {48, 96, 192} × 3. exp3 and exp5b have only phase-1 runs (pred 96, 192, label 2021) — their printed Namespaces equal the phase-2 ones apart from `des`, so the Baseline-Matched-Full pred 96/192 runs are config-matched comparators, but only as single unseeded runs (`config_matrix.md` §1).

**Clean control?** It is a clean, configuration-matched *vanilla Informer reference* for the full-attention, 96/48 setting. It is not a single-factor control for any individual mechanism, because all ablations also drop the PE.

**Legitimate conclusions:** the 12 printed numbers are what the committed vanilla model produced under the ablations' printed configuration on the committed runner. Ablation-vs-this comparisons are configuration-matched; they still must be qualified by (i) PE removal bundled into every ablation, (ii) runner-version uncertainty for V0 ablations, and (iii) unseeded 3-run noise.

---

## G. Implementation-specific observations

1. **Exit-status check is correct here.** `PYTHON_EXIT=${PIPESTATUS[0]}` (`script:150`) captures Python's status through the `| tee` pipe, and completion also requires `^mse:` in the run log (`script:152`). (The historical Baseline script tested `tee`'s status instead; `dossiers/Baseline.md` §G.4.) All 12 runs: `STATUS: COMPLETED`; summary `Total: 12 | Completed: 12 | Failed: 0 | Skipped: 0` (`master_run.log:106`).
2. **Resume guard.** In mode `full`, a run is skipped if its log already contains `^mse:` (`script:114-118`); skipped runs are counted as completed (`script:116`). Smoke mode always re-runs. No run was skipped (`Skipped: 0`), so all 12 logs come from one uninterrupted invocation (nb cell 7). If a run is skipped, its `.npy` folder is not re-copied (the copy at `script:157-159` happens only in the completed branch).
3. **Backup location.** The backup lives on the Colab VM disk (`/content/models_backup_$$`, `script:76`). If the VM is lost before the `EXIT` trap fires, the Drive `Informer2020-original/models/` would be left holding the baseline files. Not observed here (restore line printed).
4. **Summary parsing** uses `grep -oP` (`script:182-183`, GNU-only; worked on Colab) and Python `statistics.mean` / `statistics.stdev` (sample std, n−1) (`script:204-206`), written to CSV with 6 decimals (`script:208`). The master log prints 4 decimals (`script:207`; `master_run.log:124-127`).
5. **Smoke outputs location.** The script uses one `RESULTS_DIR` for both modes (`script:44`), so smoke writes `baseline_matched_full_SMOKE_runs.csv`, `…_SMOKE_summary.csv` and its `.npy` folder into `results/baseline_matched_full/` (`script:157-158`, `:176`, `:188`); nb cell 8's `ls` confirms they sat there next to the full-run files. In the repository they are in `results/baseline_matched_full/smoke/`, a sub-folder the script never creates, so they were moved after the run (by whom: NOT ESTABLISHED FROM CODEBASE). The smoke log directory `logs/baseline_matched_full_SMOKE/` (`script:47`) is not in the repository. Smoke run (1 epoch, pred 96): `mse:0.9723992943763733, mae:0.794708251953125` (nb cell 6; `results/baseline_matched_full/smoke/baseline_matched_full_SMOKE_runs.csv:2`) — **not a result**.
6. **Version control.** `logs/baseline_matched_full/` (13 files) is committed in `8d1db0f`; `results/` is untracked (`git status`: `?? results/`; not git-ignored). The CSVs and `.npy` files exist only on local disk.
7. **Early stopping / effective training length** (from the per-epoch lines in each run log; best epoch = last "Validation loss decreased"):

| pred_len | label | epochs run | best epoch (checkpoint used for test) | Early stopping printed |
|---|---|---|---|---|
| 48 | 2021 / 2022 / 2023 | 4 / 4 / 4 | 1 / 1 / 1 | yes / yes / yes |
| 96 | 2021 / 2022 / 2023 | 4 / 4 / 4 | 1 / 1 / 1 | yes / yes / yes |
| 192 | 2021 / 2022 / 2023 | 5 / 6 / 4 | 2 / 5 / 1 | yes / no / yes |
| 336 | 2021 / 2022 / 2023 | 6 / 6 / 6 | 3 / 5 / 5 | yes / no / no |

   Seven of 12 runs evaluate the epoch-1 checkpoint. The test MSE equals the `Test Loss` printed at the best epoch (e.g. pred48/2021: epoch-1 `Test Loss: 0.8687763`, final `mse:0.8687763810157776`), consistent with `exp_informer.py:192-193` reloading `checkpoint.pth` before `test()`.
8. **Window counts** match `Dataset_ETT_hour.__len__ = len(data_x) − seq_len − pred_len + 1` (`data/data_loader.py:96`) with borders at `:50-51`: train = 8640 − 96 − pl + 1 → 8497 / 8449 / 8353 / 8209 for pl 48/96/192/336; val = test = 2976 − 96 − pl + 1 → 2833 / 2785 / 2689 / 2545 (all as printed, log lines 5-7). Test uses `drop_last=True` (`exp_informer.py:79`), so 2816 / 2784 / 2688 / 2528 windows are scored (printed `test shape`; `pred.npy` shapes `(2816,48,7)`, `(2784,96,7)`, `(2688,192,7)`, `(2528,336,7)`).
9. **Test set evaluated every epoch** (`exp_informer.py:181`, `Test Loss` column), as in all ablations; early stopping uses validation loss only.
10. **Redundant patch.** nb cell 5's `sed` of `np.Inf` is a no-op against the committed `utils/tools.py:26` (already `np.inf`).

---

## H. Code references

| Claim | Location | Function / object |
|---|---|---|
| Mode selection, smoke vs full grids | `script:38`, `:46-54` | shell `MODE` |
| Paths (Drive project root, runner, results) | `script:41-44` | shell |
| Backup and restore of shared `models/` | `script:76-83` | `restore_models`, `trap … EXIT` |
| Files copied | `script:87-89` | `for f in …; cp` |
| `__pycache__` cleanup | `script:91` | `find … -exec rm -rf` |
| md5 printed | `script:93-94`; output `master_run.log:13-19` | `md5sum` |
| Run label only in RUN_ID / des | `script:105`, `:148`, `:180` | shell |
| Resume guard | `script:114-118` | `grep -q "^mse:"` |
| CLI passed to runner | `script:120-148` | `python -u main_informer.py` |
| Python exit status via PIPESTATUS | `script:150-152` | shell |
| `.npy` folders kept | `script:157-159` | `cp -r` |
| Per-run CSV | `script:176-186` | `grep -oP` |
| Mean and sample std | `script:188-210` (`st.stdev` at `:205-206`) | inline Python |
| `**kwargs` absorbs `pe_mode`/`decay_a` | `m/model.py:16`, `:89` | `Informer.__init__`, `InformerStack.__init__` |
| Keywords always passed by runner | `Informer2020-original/exp/exp_informer.py:54-55` | `Exp_Informer._build_model` |
| Full attention chosen | `m/model.py:26`, `:31`, `:50`, `:52` | `Informer.__init__` |
| Sinusoidal PE added | `m/embed.py:7-24`, `:96-109` | `PositionalEmbedding`, `DataEmbedding.forward` |
| Distil ConvLayer (96→48) | `m/model.py:39-43`; `m/encoder.py:5-24` | `ConvLayer` |
| Causal mask in decoder self-attention | `m/attn.py:24-28`; `Informer2020-original/utils/masking.py:3-11` | `FullAttention.forward`, `TriangularCausalMask` |
| `mix` head reshaping | `m/attn.py:158-161` | `AttentionLayer.forward` |
| `--pe_mode` argparse (only main_informer.py change vs 00073ab) | `Informer2020-original/main_informer.py:62-67` | argparse |
| `--decay_a` argparse (already in 00073ab) | `Informer2020-original/main_informer.py:41` | argparse |
| `np.inf` | `Informer2020-original/utils/tools.py:26` | `EarlyStopping.__init__` |
| lr halving (`type1`) | `Informer2020-original/utils/tools.py:4-7` | `adjust_learning_rate` |
| Best checkpoint reloaded before test | `Informer2020-original/exp/exp_informer.py:192-193` | `Exp_Informer.train` |
| Metric printed and saved | `Informer2020-original/exp/exp_informer.py:223-228` | `Exp_Informer.test` |
| MSE / MAE definitions | `Informer2020-original/utils/metrics.py:11-15`, `:26-33` | `MAE`, `MSE`, `metric` |
| No seed argument | `Informer2020-original/main_informer.py:9-67` | argparse |

---

## I. Results present in repo

Source of record: the 12 run logs `logs/baseline_matched_full/baseline_matched_full_ETTh1_pred<P>_seed<S>.log` (one `>>>>>>>testing : <setting>` line followed by one `mse:…, mae:…` line each). The same values appear verbatim in nb cell 7's output, in `master_run.log:109-120`, in `results/baseline_matched_full/baseline_matched_full_runs.csv:2-13` (string-equal to the logs, checked programmatically), and as float32 `[mae, mse, …]` in each `results/baseline_matched_full/<setting>/metrics.npy` (equal to the logs at full printed precision). Setting for every row: `informer_ETTh1_ftM_sl96_ll48_pl<P>_dm512_nh8_el2_dl1_df2048_atfull_fc5_ebtimeF_dtTrue_mxTrue_baseline_matched_full_ETTh1_pred<P>_seed<S>_0`. Each row is a **single run**; "seed" is a label only; no α applies. Metrics are on the standardized scale (`inverse=False`).

| # | pred_len | label | MSE | MAE | Source (log line) |
|---|---|---|---|---|---|
| 1 | 48 | 2021 | 0.8687763810157776 | 0.7394245266914368 | `…pred48_seed2021.log:44` |
| 2 | 48 | 2022 | 0.751952588558197 | 0.6559508442878723 | `…pred48_seed2022.log:44` |
| 3 | 48 | 2023 | 0.8109880089759827 | 0.6855464577674866 | `…pred48_seed2023.log:44` |
| 4 | 96 | 2021 | 1.080568790435791 | 0.8641099333763123 | `…pred96_seed2021.log:44` |
| 5 | 96 | 2022 | 0.8059535026550293 | 0.6951475143432617 | `…pred96_seed2022.log:44` |
| 6 | 96 | 2023 | 0.9150131344795227 | 0.7660896182060242 | `…pred96_seed2023.log:44` |
| 7 | 192 | 2021 | 1.028374433517456 | 0.8123471140861511 | `…pred192_seed2021.log:52` |
| 8 | 192 | 2022 | 1.0522874593734741 | 0.8332663178443909 | `…pred192_seed2022.log:60` |
| 9 | 192 | 2023 | 0.9635679721832275 | 0.7885492444038391 | `…pred192_seed2023.log:44` |
| 10 | 336 | 2021 | 1.0530117750167847 | 0.8093693256378174 | `…pred336_seed2021.log:60` |
| 11 | 336 | 2022 | 0.9387887716293335 | 0.7708138227462769 | `…pred336_seed2022.log:60` |
| 12 | 336 | 2023 | 1.161014437675476 | 0.8799137473106384 | `…pred336_seed2023.log:60` |

**Computed mean and sample standard deviation (ddof = 1, n = 3), recomputed by this dossier with exact decimal arithmetic from the per-run values above, and compared with `results/baseline_matched_full/baseline_matched_full_summary.csv` (6 d.p.).** Sample variance = Σ(xᵢ − x̄)² / (n − 1).

| pred_len | Metric | Sum / 3 | Mean (16 d.p.) | Deviations xᵢ − x̄ (2021, 2022, 2023) | Σdev² / 2 = sample variance | Sample std | CSV mean / std |
|---|---|---|---|---|---|---|---|
| 48 | MSE | (0.8687763810157776 + 0.751952588558197 + 0.8109880089759827) = 2.4317169785499573 / 3 | **0.8105723261833191** | +0.0582040548, −0.0586197376, +0.0004156828 | 0.006824158430 / 2 = 0.003412079215 | **0.0584130055** | 0.810572 / 0.058413 (match) |
| 48 | MAE | (0.7394245266914368 + 0.6559508442878723 + 0.6855464577674866) = 2.0809218287467957 / 3 | **0.6936406095822652** | +0.0457839171, −0.0376897653, −0.0080941518 | 0.003582200767 / 2 = 0.001791100384 | **0.0423213939** | 0.693641 / 0.042321 (match) |
| 96 | MSE | (1.080568790435791 + 0.8059535026550293 + 0.9150131344795227) = 2.8015354275703430 / 3 | **0.9338451425234477** | +0.1467236479, −0.1278916399, −0.0188320080 | 0.038238744932 / 2 = 0.019119372466 | **0.1382728190** | 0.933845 / 0.138273 (match) |
| 96 | MAE | (0.8641099333763123 + 0.6951475143432617 + 0.7660896182060242) = 2.3253470659255982 / 3 | **0.7751156886418661** | +0.0889942447, −0.0799681743, −0.0090260704 | 0.014396354444 / 2 = 0.007198177222 | **0.0848420722** | 0.775116 / 0.084842 (match) |
| 192 | MSE | (1.028374433517456 + 1.0522874593734741 + 0.9635679721832275) = 3.0442298650741576 / 3 | **1.0147432883580525** | +0.0136311452, +0.0375441710, −0.0511753162 | 0.004214285881 / 2 = 0.002107142941 | **0.0459036267** | 1.014743 / 0.045904 (match) |
| 192 | MAE | (0.8123471140861511 + 0.8332663178443909 + 0.7885492444038391) = 2.4341626763343811 / 3 | **0.8113875587781270** | +0.0009595553, +0.0218787591, −0.0228383144 | 0.001001189448 / 2 = 0.000500594724 | **0.0223739743** | 0.811388 / 0.022374 (match) |
| 336 | MSE | (1.0530117750167847 + 0.9387887716293335 + 1.161014437675476) = 3.1528149843215942 / 3 | **1.0509383281071981** | +0.0020734469, −0.1121495565, +0.1100761096 | 0.024698572098 / 2 = 0.012349286049 | **0.1111273416** | 1.050938 / 0.111127 (match) |
| 336 | MAE | (0.8093693256378174 + 0.7708138227462769 + 0.8799137473106384) = 2.4600968956947327 / 3 | **0.8200322985649109** | −0.0106629729, −0.0492184758, +0.0598814487 | 0.006121945257 / 2 = 0.003060972629 | **0.0553260574** | 0.820032 / 0.055326 (match) |

Compact form (mean ± sample std, 4 d.p.; same as `master_run.log:124-127`): MSE 48: 0.8106 ± 0.0584; 96: 0.9338 ± 0.1383; 192: 1.0147 ± 0.0459; 336: 1.0509 ± 0.1111. MAE 48: 0.6936 ± 0.0423; 96: 0.7751 ± 0.0848; 192: 0.8114 ± 0.0224; 336: 0.8200 ± 0.0553.

**Absent combinations:** none within the designed grid (12/12 printed). No pred_len 24 or 720 was designed. The smoke run (§G.5) is excluded.

---

## J. Open questions (NOT ESTABLISHED FROM CODEBASE)

1. Byte-identity of `m/*.py` with `github.com/zhouhaoyi/Informer2020` (`README.md:13`, `script:19`): upstream is not in the repo; only identity with `00073ab` (5 files) and the 2-line `**kwargs` difference in `model.py` are established.
2. Whether upstream's `main_informer.py` contains the `--decay_a` line that `00073ab` already has (affects the completeness of `README.md:34`, not the results).
3. Whether the Drive copy of `Informer2020-original/` (non-`models/` files) on 2026-12-07 matched the committed files; and whether the Drive `baseline_matched_full.sh` matched the committed one (the printed header text and md5 list are consistent with it).
4. Byte-identity of the freshly downloaded `ETTh1.csv` (nb cell 4) with the file each historical ablation used (sizes are consistent).
5. torch / NumPy / CUDA library versions (driver 580.82.07, CUDA 13.0 per nb cell 1 `nvidia-smi`; PyTorch version not printed).
6. Who moved the smoke outputs into `results/baseline_matched_full/smoke/`, and where the smoke log (`logs/baseline_matched_full_SMOKE/`) is.
7. Run-to-run noise floor beyond the 3 unseeded replicates per horizon (no seeding anywhere).
