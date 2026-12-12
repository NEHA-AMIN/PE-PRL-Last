# Baseline (`experiments/Baseline`)

> **Update 2026-12-12 — a config-matched control now exists.** `experiments/Baseline-Matched-Full` (commit `8d1db0f`, runs 2026-12-07; Paper-facing name: TBD (folder `Baseline-Matched-Full`)) runs the committed, md5-logged vanilla Informer with `--attn full` and seq_len/label_len 96/48 at pred_len 48/96/192/336 × labels 2021/2022/2023 through the shared `Informer2020-original/` runner. Its printed Namespace matches the ablations' except for their own `decay_a`/`pe_mode` knobs. See [`Baseline-Matched-Full.md`](Baseline-Matched-Full.md). This dossier is unchanged below and describes the **historical** Baseline (ProbSparse, phase-2 context 168/168 and 336/336, code not in repo). The statements below that "no config-matched" Baseline exists apply to this historical folder only.

Files inspected for this dossier (read in full): `experiments/Baseline/baseline_phase1.sh`, `baseline_phase2.sh`, `run_phase1_baseline.sh`, `setup_dataset.sh`, `COLAB_INSTRUCTIONS.md`, all cells (sources and outputs) of `BaseLine_Model (1).ipynb` (parsed with `python3 -I`). Also the shared runner under `Informer2020-original/` (see `knowledge_transfer/shared_environment.md`), git history of `Informer2020-original/` (`git log`, `git show 00073ab:...`), and the empty directories `Informer2020-original/checkpoints/*baseline_ph1*` and `results/baseline_ph1_*`.

Notation: `nb cell N` = cell index N (0-based) of `experiments/Baseline/BaseLine_Model (1).ipynb`.

---

## A. Identity

| Item | Value |
|---|---|
| Folder | `experiments/Baseline` |
| Paper-facing name | Baseline |
| Role in research design | Reference model against which the PE ablations are compared. The scripts label it "Standard Informer (No Ablation)" (`baseline_phase1.sh:18`, `baseline_phase2.sh:17`). |
| Entry-point scripts | `baseline_phase1.sh` (Colab, phase 1), `baseline_phase2.sh` (Colab, phase 2), `run_phase1_baseline.sh` (local macOS path, phase 1 only), `setup_dataset.sh` (dataset download). |
| Notebook | `BaseLine_Model (1).ipynb` (Colab, GPU T4 per notebook metadata). |
| Scripts the notebook actually executed | `!bash /content/drive/MyDrive/Dist-Abl-PRL-All-Exs-ETTH1/Informer2020/baseline_phase1.sh` (nb cell 4) and `.../Informer2020/baseline_phase2.sh` (nb cell 5). Note they were executed from **inside the Drive folder `Informer2020/`**, not from `experiments/Baseline/`. nb cell 1 lists that folder and shows `baseline_phase1.sh` (5049 bytes, same size as the repo file) and `setup_dataset.sh` (987 bytes, same size as the repo file). `baseline_phase2.sh` is **not** in that listing (it was run in cell 5 anyway, so it was placed there after cell 1 ran; its content at run time is NOT ESTABLISHED FROM CODEBASE, but its printed run names/configs match the repo file — see below). |
| Model implementation actually executed | Whatever was in the Google-Drive folder `/content/drive/MyDrive/Dist-Abl-PRL-All-Exs-ETTH1/Informer2020/` (`baseline_phase1.sh:9`, `:26`; `baseline_phase2.sh:8`, `:25`). **That folder is not in this repository** (no `Informer2020/` directory on disk and no path `Informer2020/*` anywhere in git history, checked with `git log --all -- 'Informer2020/*'`). **NOT ESTABLISHED FROM CODEBASE.** |
| Was it cloned from upstream? | The notebook contains **no `git clone`** and no URL for Informer code. nb cell 1's listing of `Informer2020/` shows a `.git` directory, so that folder was a git working copy of something, but the remote URL and commit are NOT ESTABLISHED FROM CODEBASE. `COLAB_INSTRUCTIONS.md:10` only says "Upload the entire `Informer2020` folder to your Google Drive". |
| Files that differ from the shared runner | Unknowable. nb cell 1 shows the Drive `Informer2020/main_informer.py` was **7204 bytes**; the repo's `Informer2020-original/main_informer.py` is 7717 bytes now and was 7327 bytes (CRLF) at the first commit `00073ab`. So the executed `main_informer.py` is byte-different from every committed version in the repo. The printed `Namespace(...)` (nb cell 4/5) has **no `decay_a` and no `pe_mode`** keys, whereas the current runner defines both (`Informer2020-original/main_informer.py:41`, `:66`) and `00073ab` defines `decay_a`. |
| Shared dependencies | None from this repo at run time (it cd's to a different folder). It uses the same dataset file name/URL (`setup_dataset.sh:15`). |

### Phase design and the scripts' CLI arguments

All three run scripts call `main_informer.py` with an identical argument list except `seq_len`/`label_len`/`pred_len`/`des`:

| Arg | `baseline_phase1.sh` | `baseline_phase2.sh` | `run_phase1_baseline.sh` |
|---|---|---|---|
| working dir | `$PROJECT_ROOT/Informer2020` (:9, :26) | `$PROJECT_ROOT/Informer2020` (:8, :25) | `/Users/nehaamin/.../Informer2020-original` (:7-8, :22) |
| interpreter | `python -u` (:55) | `python -u` (:69) | `python3 -u` (:49) |
| `--attn` | `prob` (:61) | `prob` (:75) | `prob` (:55) |
| `--seq_len` | `96` (:62) | `$SEQ_LEN` (:76): 96 if pred≤48, 168 if pred≤192, else 336 (:57-66) | `96` (:56) |
| `--label_len` | `48` (:63) | `$LABEL_LEN` (:77): 48 if pred≤48, 168 if pred≤192, else 336 (:57-66) | `48` (:57) |
| `--pred_len` loop | 96, 192 (:33) | 24, 48, 96, 192, 336, 720 (:32) | 96, 192 (:29) |
| seeds | `SEED=2021` (:31), used only in `RUN_ID` (:35) | 2021, 2022, 2023 (:33), used only in `RUN_ID` (:35) | `SEED=2021` (:27), only in `RUN_ID` (:31) |
| `--e_layers/--d_layers` | 2 / 1 (:65-66) | 2 / 1 (:79-80) | 2 / 1 (:59-60) |
| `--factor` | 5 (:67) | 5 (:81) | 5 (:61) |
| `--enc_in/--dec_in/--c_out` | 7/7/7 (:68-70) | 7/7/7 (:82-84) | 7/7/7 (:62-64) |
| `--d_model/--n_heads/--d_ff` | 512/8/2048 (:71-73) | 512/8/2048 (:85-87) | 512/8/2048 (:65-67) |
| `--dropout` | 0.05 (:74) | 0.05 (:88) | 0.05 (:68) |
| `--embed/--freq/--activation` | timeF / h / gelu (:75-77) | timeF / h / gelu (:89-91) | timeF / h / gelu (:69-71) |
| `--train_epochs/--patience` | 6 / 3 (:78-79) | 6 / 3 (:92-93) | 6 / 3 (:72-73) |
| `--learning_rate/--batch_size` | 0.0001 / 32 (:80-81) | 0.0001 / 32 (:94-95) | 0.0001 / 32 (:74-75) |
| `--itr` | 1 (:82) | 1 (:96) | 1 (:76) |
| `--des` | `baseline_ph1_ETTh1_pred${PRED_LEN}_seed${SEED}` (:35, :83) | `baseline_ph2_ETTh1_pred${PRED_LEN}_seed${SEED}` (:35, :97) | same as phase 1 (:31, :77) |
| not passed (runner default applies) | `distil`, `mix`, `padding`, `loss`, `lradj`, `use_amp`, `inverse`, `output_attention`, `s_layers` | same | same |

**Yes, there is a phase-dependent context-length change:** phase 2 uses `seq_len=label_len=168` for pred 96/192 and `seq_len=label_len=336` for pred 336/720 (`baseline_phase2.sh:56-66`, comment "Adjust seq_len and label_len based on pred_len for better performance"), while phase 1 uses 96/48 (`baseline_phase1.sh:62-63`). This is confirmed by the printed run names (nb cell 5): `..._sl168_ll168_pl96_...`, `..._sl168_ll168_pl192_...`, `..._sl336_ll336_pl336_...`, `..._sl336_ll336_pl720_...`; and by the printed Namespaces (`seq_len=168, label_len=168, pred_len=96`, etc.).

Printed defaults actually in effect (from the Namespace lines in nb cell 4/5, all 19 runs): `distil=True, mix=True, padding=0, s_layers=[3, 2, 1], loss='mse', lradj='type1', use_amp=False, inverse=False, output_attention=False, do_predict=False, num_workers=0, features='M', target='OT', freq='h', detail_freq='h', use_gpu=True, gpu=0, use_multi_gpu=False`.

**Seed:** no `--seed` is passed and the printed Namespace has no seed key. "seed2021/2022/2023" exists **only inside the `--des` string**. No seeding call exists in this folder. Whether the Drive `Informer2020/` code seeded anything: NOT ESTABLISHED FROM CODEBASE (the repo's runner does not seed at all — see shared_environment.md §6).

---

## B. Architectural reconstruction

**The executed model code is not in the repository. Every component below is NOT ESTABLISHED FROM CODEBASE as the executed implementation.** What can be established:

1. From CLI args / printed Namespace: an encoder–decoder model named `informer` with `e_layers=2`, `d_layers=1`, `d_model=512`, `n_heads=8`, `d_ff=2048`, `dropout=0.05`, `attn='prob'` (ProbSparse attention), `factor=5`, `embed='timeF'`, `freq='h'`, `activation='gelu'`, `distil=True`, `mix=True`, 7 input/7 output channels (`features='M'`).
2. From the printed log format (nb cell 4/5: `train 8449`, `val 2785`, `test 2785`, `Epoch: N, Steps: ... | Train Loss ... Vali Loss ... Test Loss ...`, `EarlyStopping counter`, `Updating learning rate to ...`, `test shape: (87, 32, 96, 7) ...`, `mse:..., mae:...`): these strings and the dataset sizes are **consistent with** the repo's `Informer2020-original/exp/exp_informer.py` (`:97`, `:183-184`, `:213`, `:216`, `:224`), `utils/tools.py` (`:17`, `:36`, `:46`) and `data/data_loader.py` (`Dataset_ETT_hour`, `:50-51`, `:96`). E.g. 8640−96−96+1 = 8449 train windows for sl96/pl96 and 8640−168−96+1 = 8377 for sl168/pl96 (printed `train 8377`). Consistency is not proof of identical code.

**Candidate reference only (not proven to be what ran).** If the Drive `Informer2020/` was the same Informer code as the repo's earliest committed shared tree (git commit `00073ab`, 2026-04-21), the forward pass would be as follows. Citations are to files on disk that are byte-identical to `00073ab` (`attn.py` md5 9705590c is unchanged since `00073ab`) or to `00073ab` git objects:

- Input: `x_enc ∈ R^{B×seq_len×7}`, `x_mark_enc ∈ R^{B×seq_len×4}`; decoder input `x_dec = concat(y[:, :label_len], zeros(B, pred_len, 7))` (`exp/exp_informer.py:269-273`, `_process_one_batch`).
- Embedding (`00073ab:Informer2020-original/models/embed.py:96-107`, `DataEmbedding`): `TokenEmbedding` (Conv1d k=3 circular, `:26-38`) + sinusoidal `PositionalEmbedding` (`:7-23`) + `TimeFeatureEmbedding` (Linear 4→512 for freq 'h', `:85-94`), then dropout.
- Encoder: 2 `EncoderLayer`s with `AttentionLayer(ProbAttention(mask_flag=False, factor=5), mix=False)`, one distilling `ConvLayer` between them (Conv1d + BatchNorm + ELU + MaxPool stride 2 → halves L), final LayerNorm (`00073ab` `model.py`, current `Informer2020-original/models/encoder.py:5-77`).
- Decoder: 1 `DecoderLayer` = masked ProbSparse self-attention (`AttentionLayer(ProbAttention(mask_flag=True), mix=True)`) + full cross-attention (`FullAttention(mask_flag=False)`) + conv FFN (`Informer2020-original/models/decoder.py:5-36`).
- Output: `Linear(512→7)` then keep last `pred_len` steps (`00073ab` `model.py`; current analogue `Informer2020-original/models/model.py:77`, `:86-91`).
- No Label / Order / Distance mechanism (none is requested by any Baseline arg).

---

## C. Mathematical reconstruction

NOT ESTABLISHED FROM CODEBASE for the executed code. Under the candidate reference above (`Informer2020-original/models/attn.py`, byte-identical to `00073ab`):

- Embedding: `X⁰_t = Conv1d_k3(x)_t + PE_t + W_time · mark_t + b`, with `PE_{t,2k} = sin(t·10000^{-2k/d})`, `PE_{t,2k+1} = cos(t·10000^{-2k/d})`, `d=512` (`PositionalEmbedding.__init__`, embed.py `:7-20`). Shapes `[B, L, 512]`. PE is a non-trainable buffer.
- ProbSparse attention (`ProbAttention.forward`, attn.py:100-125): per head (E=D=64), `U_part = min(factor·⌈ln L_K⌉, L_K)`, `u = min(factor·⌈ln L_Q⌉, L_Q)` (:108-112). Keys are **randomly sampled** with `torch.randint(L_K, (L_Q, U_part))` (:54); sparsity score `M(q_i) = max_j(q_i·k_j) − (1/L_K) Σ_j q_i·k_j` over the sampled keys (:59); top-u queries (:60) get full scores `Q_reduce Kᵀ` (:66), scaled by `1/√D` (:117-119), softmax over keys (:88), output `softmax(·)V` (:90-92). Non-selected queries receive `mean(V)` (unmasked, :72-75) or `cumsum(V)` (masked decoder self-attention, :76-78). For L=96: ⌈ln 96⌉=5 → u=25; L=48 (after distil): ⌈ln 48⌉=4 → u=20; decoder L=label+pred=144: ⌈ln 144⌉=5 → u=25.
- Masking in decoder self-attention: `ProbMask` (utils/masking.py:13-20) sets future positions to −inf pre-softmax (attn.py:84-86).
- Cross-attention: `FullAttention`, `A = softmax(QKᵀ/√E)`, no mask (attn.py:18-36).
- Gradient implications: the random key sampling makes the forward pass stochastic in train **and test** (no `torch.no_grad`-dependent switch), so with no seeding the reported test MSE has an uncontrolled sampling component in addition to init/shuffle randomness.

---

## D. Exact differences from baseline

This is the Baseline itself. The upstream vanilla Informer (zhouhaoyi/Informer2020) source is not in the repository, so a diff of the executed Baseline against upstream: NOT ESTABLISHED FROM CODEBASE.

Established differences between the Baseline **runs** and the **other 13 experiments' runs** (from scripts and printed run names; see `knowledge_transfer/config_matrix.md`):

| What | Baseline | All 13 other experiments |
|---|---|---|
| Attention type | `prob` (ProbSparse) — `atprob` in run names | `full` — `atfull` in run names |
| Code tree | Drive `Informer2020/` (not in repo) | Drive `Informer2020-original/` + copied experiment `models/*.py` |
| Phase-2 seq_len/label_len | 96/48 (pred 24, 48); 168/168 (pred 96, 192); 336/336 (pred 336, 720) | 96/48 for every pred_len |
| Phase-2 pred_len grid | 24, 48, 96, 192, 336, 720 | subsets of 48, 96, 192, 336 |
| `main_informer.py` arg set | no `decay_a`, no `pe_mode` in Namespace | varies (see shared_environment.md §5) |

---

## E. Experimental rationale

1. **Documented motivation:** "Standard Informer Baseline uses --attn prob" (`baseline_phase1.sh:54`; `baseline_phase2.sh:68`); "Components: Standard Informer (No Ablation)" (`baseline_phase1.sh:18`); phase 1 = "EXPLORATION", "trend detection only", single seed (`baseline_phase1.sh:17`, `:20-21`); phase 2 = "COMPREHENSIVE EVALUATION", seeds "(stability)" (`baseline_phase2.sh:16`, `:19`); seq/label change "for better performance" (`baseline_phase2.sh:56`). `run_phase1_baseline.sh:24` prints "Make sure Informer2020-original contains the ORIGINAL code!". Notebook markdown (nb cell 2) documents a manual `np.Inf → np.inf` fix to `utils/tools.py`.
2. **Inferred from implementation:** the context-length schedule 96/168/336 mirrors the common practice of longer inputs for longer horizons; why it was applied only to the Baseline and not to the ablations is not documented.
3. **Unknown:** why the Baseline uses ProbSparse attention while all ablations use full attention; why a separate `Informer2020/` folder was used instead of `Informer2020-original/`; the provenance (URL/commit) of that folder.

---

## F. What it isolates

- **Controlled (same as ablations, per scripts/run names):** dataset ETTh1, features M, d_model 512, n_heads 8, e_layers 2, d_layers 1, d_ff 2048, factor 5, dropout 0.05, embed timeF, freq h, batch 32, lr 1e-4, 6 epochs, patience 3, lradj type1 (default), distil/mix True, itr 1.
- **Changed relative to the ablations:** attention mechanism (prob vs full); code tree; in phase 2, input context length for pred ≥ 96.
- **Confounders:**
  - Any "Baseline vs ablation" difference conflates PE change with **ProbSparse-vs-full attention** and with **unknown code differences** in the unrepoed `Informer2020/` folder.
  - Phase-2 Baseline numbers at pred 96/192/336 use sl168/ll168 or sl336/ll336, so they are **not config-matched** to any ablation's phase-2 runs (which are sl96/ll48). Only phase-1 (pred 96, 192, sl96/ll48) and phase-2 pred 24/48 (sl96/ll48) runs share the context length with the ablations — and those still differ in attention type.
  - Seeds are labels only (no seeding), so "seed 2021" in the Baseline and "seed 2021" in an ablation are not the same random state.
  - Phase 1 pred96/seed2021 (MSE 0.7658224105834961, sl96) and phase 2 pred96/seed2021 (MSE 1.2970737218856812, sl168) are different configurations, not replicates.
- **Clean ablation?** No. It is a reference run under a different attention type and an unverifiable code base.
- **Legitimate conclusions:** the printed numbers are what this Drive `Informer2020/` code produced under the stated args. Comparisons to ablations must be qualified by the attention-type and code-base differences; comparisons at pred 96/192/336 in phase 2 additionally by the context-length difference.

---

## G. Implementation-specific observations

1. **Wrong-looking path is real:** `INFORMER_DIR="$PROJECT_ROOT/Informer2020"` (`baseline_phase1.sh:9`, `baseline_phase2.sh:8`) is not a typo for `Informer2020-original`; nb cell 1 shows a real Drive folder `Informer2020/` with its own `.git`, `main_informer.py` (7204 bytes) and the copied `baseline_phase1.sh`/`setup_dataset.sh`/`COLAB_INSTRUCTIONS.md`. Running these scripts against this repository as-is fails at the `cd` (`baseline_phase1.sh:26`).
2. **`run_phase1_baseline.sh` points at `Informer2020-original/`** with an absolute macOS path (`:7-8`). Empty directories exist at `Informer2020-original/checkpoints/informer_ETTh1_ftM_sl96_ll48_pl{96,192}_..._atprob_..._baseline_ph1_ETTh1_pred{96,192}_seed2021_0/` and at `results/baseline_ph1_ETTh1_pred{96,192}_seed2021/` (dated May 16). The checkpoint dirs are created by `exp_informer.py:132-134` at the start of `train()`, and the `results/` dirs by `run_phase1_baseline.sh:33`; both are empty, so no checkpoint was saved and `test()` never ran. Inference: a local run was attempted and did not complete an epoch. Why: NOT ESTABLISHED FROM CODEBASE. Also, with the **current** `Informer2020-original/` tree this script cannot reproduce a vanilla Informer: `exp/exp_informer.py:55` passes `decay_a=` but the on-disk `models/model.py:13-18` `Informer.__init__` has no `decay_a` parameter and no `**kwargs` → `TypeError`.
3. **Phase 2 was interrupted.** nb cell 5 has `execution_count = None`; its output ends mid-training of `baseline_ph2_ETTh1_pred720_seed2022` (epoch 3). `pred720/seed2022` and `pred720/seed2023` have no printed metrics.
4. **Shell exit-status check is ineffective:** `if python ... 2>&1 | tee "$RUN_LOG"; then` (`baseline_phase1.sh:55-84`) tests `tee`'s exit status, not Python's; failure is only detected by the subsequent `grep -q "^mse:"` (:86).
5. **Summary parsing uses `grep -oP`** (`baseline_phase1.sh:120-122`), which is GNU-only; it worked on Colab (nb cell 4 prints the table) but would fail on macOS grep.
6. **Markdown table vs outputs:** nb cell 6 is a hand-made markdown table of phase-2 results. It reformats some values (e.g. `1.2044571638107300` vs printed `1.20445716381073`; `0.8473746776580810` vs printed `0.847374677658081`) and omits the printed `pred720/seed2021` row. Section I uses only the printed cell outputs.
7. **Test-set evaluation printed every epoch** (`Test Loss` column) — consistent with `exp_informer.py:181`. Early stopping uses validation loss only.
8. `COLAB_INSTRUCTIONS.md:53` recommends `torch==1.8.0`, `numpy==1.19.4`; the notebook does not install these and needed the `np.Inf` patch (nb cell 2), so the NumPy version in use was ≥2.0 (inferred from the documented need for the patch). Exact library versions: NOT ESTABLISHED FROM CODEBASE.

---

## H. Code references

| Claim | Location | Function / object |
|---|---|---|
| Baseline runs from Drive `Informer2020/` | `experiments/Baseline/baseline_phase1.sh:8-9`, `:26` | shell `INFORMER_DIR`, `cd` |
| same for phase 2 | `experiments/Baseline/baseline_phase2.sh:7-8`, `:25` | shell |
| local variant targets `Informer2020-original` | `experiments/Baseline/run_phase1_baseline.sh:7-8`, `:22`, `:24` | shell |
| `--attn prob` | `baseline_phase1.sh:61`; `baseline_phase2.sh:75`; `run_phase1_baseline.sh:55` | CLI |
| phase-2 seq/label schedule | `baseline_phase2.sh:56-66`, `:76-77` | shell `if/elif` |
| pred_len loops | `baseline_phase1.sh:33`; `baseline_phase2.sh:32`; `run_phase1_baseline.sh:29` | shell `for` |
| seeds only in `des` | `baseline_phase1.sh:31`, `:35`, `:83`; `baseline_phase2.sh:33`, `:35`, `:97` | shell |
| dataset URL | `experiments/Baseline/setup_dataset.sh:15` | `wget` |
| notebook runs scripts inside `Informer2020/` | nb cells 4, 5 | `!bash` |
| Drive `Informer2020/` listing (has `.git`, main_informer.py 7204 B) | nb cell 1 output | `ls -la` |
| `np.Inf` manual fix documented | nb cell 2 (markdown) | — |
| No `decay_a`/`pe_mode` in executed Namespace | nb cell 4/5 outputs (`Namespace(...)` lines) | argparse print (`main_informer.py:99` analogue) |
| setting-string format matching run names | `Informer2020-original/main_informer.py:105-108` | `setting` |
| window counts (8449 etc.) | `Informer2020-original/data/data_loader.py:50-51`, `:96` | `Dataset_ETT_hour.__read_data__`, `__len__` |
| ProbSparse random key sampling (candidate ref.) | `Informer2020-original/models/attn.py:54` | `ProbAttention._prob_QK` |
| candidate reference DataEmbedding | `git show 00073ab:Informer2020-original/models/embed.py` lines 96-107 | `DataEmbedding` |
| On-disk model lacks `decay_a` kwarg | `Informer2020-original/models/model.py:13-18` vs `exp/exp_informer.py:54-55` | `Informer.__init__`, `Exp_Informer._build_model` |

---

## I. Results present in repo

Source: printed cell outputs of `experiments/Baseline/BaseLine_Model (1).ipynb`. Each row is a **single run** (one `>>>>>>>testing : <setting>` line followed by one `mse:..., mae:...` line). Run-name prefix for all rows: `informer_ETTh1_ftM_` … `_dm512_nh8_el2_dl1_df2048_atprob_fc5_ebtimeF_dtTrue_mxTrue_<des>_0`. No alpha applies.

| # | Run name (distinguishing part) | Phase | pred_len | seed (label) | sl/ll | MSE | MAE | Source |
|---|---|---|---|---|---|---|---|---|
| 1 | `sl96_ll48_pl96_..._baseline_ph1_ETTh1_pred96_seed2021_0` | 1 | 96 | 2021 | 96/48 | 0.7658224105834961 | 0.679190456867218 | nb cell 4 |
| 2 | `sl96_ll48_pl192_..._baseline_ph1_ETTh1_pred192_seed2021_0` | 1 | 192 | 2021 | 96/48 | 0.9261687994003296 | 0.7444363832473755 | nb cell 4 |
| 3 | `sl96_ll48_pl24_..._baseline_ph2_ETTh1_pred24_seed2021_0` | 2 | 24 | 2021 | 96/48 | 0.49535754323005676 | 0.5016863942146301 | nb cell 5 |
| 4 | `sl96_ll48_pl24_..._baseline_ph2_ETTh1_pred24_seed2022_0` | 2 | 24 | 2022 | 96/48 | 0.6392446160316467 | 0.5717778205871582 | nb cell 5 |
| 5 | `sl96_ll48_pl24_..._baseline_ph2_ETTh1_pred24_seed2023_0` | 2 | 24 | 2023 | 96/48 | 0.5344194769859314 | 0.5390632748603821 | nb cell 5 |
| 6 | `sl96_ll48_pl48_..._baseline_ph2_ETTh1_pred48_seed2021_0` | 2 | 48 | 2021 | 96/48 | 0.6693400740623474 | 0.6273155212402344 | nb cell 5 |
| 7 | `sl96_ll48_pl48_..._baseline_ph2_ETTh1_pred48_seed2022_0` | 2 | 48 | 2022 | 96/48 | 0.7257512807846069 | 0.6524583101272583 | nb cell 5 |
| 8 | `sl96_ll48_pl48_..._baseline_ph2_ETTh1_pred48_seed2023_0` | 2 | 48 | 2023 | 96/48 | 0.9293985366821289 | 0.7621724605560303 | nb cell 5 |
| 9 | `sl168_ll168_pl96_..._baseline_ph2_ETTh1_pred96_seed2021_0` | 2 | 96 | 2021 | 168/168 | 1.2970737218856812 | 0.9025352597236633 | nb cell 5 |
| 10 | `sl168_ll168_pl96_..._baseline_ph2_ETTh1_pred96_seed2022_0` | 2 | 96 | 2022 | 168/168 | 1.1551694869995117 | 0.847374677658081 | nb cell 5 |
| 11 | `sl168_ll168_pl96_..._baseline_ph2_ETTh1_pred96_seed2023_0` | 2 | 96 | 2023 | 168/168 | 1.0166363716125488 | 0.8072066307067871 | nb cell 5 |
| 12 | `sl168_ll168_pl192_..._baseline_ph2_ETTh1_pred192_seed2021_0` | 2 | 192 | 2021 | 168/168 | 1.20445716381073 | 0.8983949422836304 | nb cell 5 |
| 13 | `sl168_ll168_pl192_..._baseline_ph2_ETTh1_pred192_seed2022_0` | 2 | 192 | 2022 | 168/168 | 1.1976531744003296 | 0.8904136419296265 | nb cell 5 |
| 14 | `sl168_ll168_pl192_..._baseline_ph2_ETTh1_pred192_seed2023_0` | 2 | 192 | 2023 | 168/168 | 1.2741620540618896 | 0.92238849401474 | nb cell 5 |
| 15 | `sl336_ll336_pl336_..._baseline_ph2_ETTh1_pred336_seed2021_0` | 2 | 336 | 2021 | 336/336 | 1.3778516054153442 | 0.9498274326324463 | nb cell 5 |
| 16 | `sl336_ll336_pl336_..._baseline_ph2_ETTh1_pred336_seed2022_0` | 2 | 336 | 2022 | 336/336 | 1.3866355419158936 | 0.9564903974533081 | nb cell 5 |
| 17 | `sl336_ll336_pl336_..._baseline_ph2_ETTh1_pred336_seed2023_0` | 2 | 336 | 2023 | 336/336 | 1.375178337097168 | 0.9588176012039185 | nb cell 5 |
| 18 | `sl336_ll336_pl720_..._baseline_ph2_ETTh1_pred720_seed2021_0` | 2 | 720 | 2021 | 336/336 | 1.332313895225525 | 0.9243689179420471 | nb cell 5 |

The phase-1 summary table at the end of nb cell 4 repeats rows 1-2 with identical values.

**Computed means (phase 2, 3 seeds, arithmetic mean; computed by this dossier, not printed in the repo):**

| pred_len | sl/ll | MSE sum → mean | MAE sum → mean |
|---|---|---|---|
| 24 | 96/48 | (0.49535754323005676 + 0.6392446160316467 + 0.5344194769859314) = 1.66902163624763486 → /3 = 0.5563405454 | (0.5016863942146301 + 0.5717778205871582 + 0.5390632748603821) = 1.6125274896621704 → 0.5375091632 |
| 48 | 96/48 | (0.6693400740623474 + 0.7257512807846069 + 0.9293985366821289) = 2.3244898915290832 → 0.7748299638 | (0.6273155212402344 + 0.6524583101272583 + 0.7621724605560303) = 2.0419462919235230 → 0.6806487640 |
| 96 | 168/168 | (1.2970737218856812 + 1.1551694869995117 + 1.0166363716125488) = 3.4688795804977417 → 1.1562931935 | (0.9025352597236633 + 0.847374677658081 + 0.8072066307067871) = 2.5571165680885314 → 0.8523721894 |
| 192 | 168/168 | (1.20445716381073 + 1.1976531744003296 + 1.2741620540618896) = 3.6762723922729492 → 1.2254241308 | (0.8983949422836304 + 0.8904136419296265 + 0.92238849401474) = 2.7111970782279969 → 0.9037323594 |
| 336 | 336/336 | (1.3778516054153442 + 1.3866355419158936 + 1.375178337097168) = 4.1396654844284058 → 1.3798884948 | (0.9498274326324463 + 0.9564903974533081 + 0.9588176012039185) = 2.8651354312896729 → 0.9550451438 |
| 720 | 336/336 | only 1 of 3 seeds printed — no mean computed | — |

**Absent combinations:** phase 1 — only (96, 2021) and (192, 2021) were designed; none absent. Phase 2 — (720, 2022) started but interrupted without metrics; (720, 2023) never started. Phase 1 has no pred 24/48/336/720 by design. No phase-1-style (sl96/ll48) Baseline run exists for pred 336 or 720, and no sl96/ll48 Baseline run exists for pred 96/192 with seeds 2022/2023.

Metrics are on the standardized scale (`inverse=False` in every printed Namespace).

---

## J. Open questions

1. Contents of the Drive folder `Informer2020/` (all of `main_informer.py`, `exp/`, `data/`, `models/`, `utils/`): NOT ESTABLISHED FROM CODEBASE.
2. Its git remote URL and commit (it had a `.git` per nb cell 1): NOT ESTABLISHED FROM CODEBASE.
3. Whether it was identical to upstream vanilla Informer or to the repo's `00073ab` tree: NOT ESTABLISHED FROM CODEBASE (its `main_informer.py` size, 7204 B, matches no committed version; its Namespace lacks the `decay_a` arg present in `00073ab`).
4. Content of `baseline_phase2.sh` as executed (it was not in the folder listing of nb cell 1): NOT ESTABLISHED FROM CODEBASE; printed run names and Namespaces are consistent with the repo file.
5. Whether any seeding occurred in the executed code: NOT ESTABLISHED FROM CODEBASE.
6. Library versions (torch, numpy, pandas) used on Colab: NOT ESTABLISHED FROM CODEBASE.
7. Why the Baseline uses ProbSparse attention while all ablations use full attention, and why the phase-2 context-length schedule was applied only to the Baseline: unknown motivation.
8. What happened to the local `run_phase1_baseline.sh` attempt (empty checkpoint/result dirs): NOT ESTABLISHED FROM CODEBASE.
