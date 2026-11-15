# Knowledge Transfer — Positional-Encoding Ablation on Informer (ETTh1)

This is the primary technical handover for this repository. It is written for an AI assistant that has **never seen** the conversations, explanations or paper drafts that produced this code, and has only the repository and these documents.

**The repository is the final authority.** Every implementation claim here was derived from source code, shell scripts and executed notebook outputs, and was then checked by independent verification passes (logs: [`knowledge_transfer/_verification_log_set1.md`](knowledge_transfer/_verification_log_set1.md), [`_verification_log_set2.md`](knowledge_transfer/_verification_log_set2.md)). If this document and the code ever disagree, the code wins. Anything the repository cannot prove is written **NOT ESTABLISHED FROM CODEBASE**.

Sources deliberately **not** used: the paper draft, its Table 4 / Table 5, conversation history, and assumptions about intended behaviour. READMEs, `theory.md`, `NOTE.md`, docstrings and comments are cited only as *documented motivation*, never as proof of behaviour.

## Document map

| Document | What it contains |
|---|---|
| **This file** | Research question, execution model, environment, all 14 experiments in summary, results overview, synthesis, warnings, instructions for the next AI |
| [`EXPERIMENT_COMPARISON.md`](EXPERIMENT_COMPARISON.md) | Architectural, mathematical and configuration comparison of all 14; ablation relationships; research implications |
| [`CODEBASE_INDEX.md`](CODEBASE_INDEX.md) | Repository navigation: files, classes, functions, line numbers, execution paths, dependencies |
| [`UNVERIFIED_AND_OPEN_QUESTIONS.md`](UNVERIFIED_AND_OPEN_QUESTIONS.md) | Everything the repository does not establish; confounders; items needing manual verification |
| [`knowledge_transfer/dossiers/`](knowledge_transfer/dossiers/) | One full technical dossier per experiment (sections A–J: identity, architecture, math, diff from baseline, rationale, what it isolates, observations, code references, results, open questions) |
| [`knowledge_transfer/comparisons/`](knowledge_transfer/comparisons/) | Family comparisons and matrices: `lod_matrix.md`, `formula_matrix.md`, `relationship_matrix.md`, `distance_family.md`, `label_family.md`, `label_order_family.md`, `full_lod_family.md`, `formula_A.md`, `formula_B.md` |
| [`knowledge_transfer/shared_environment.md`](knowledge_transfer/shared_environment.md) | The shared runner: argparse, data pipeline, training loop, metrics, copy mechanism, runner-version history |
| [`knowledge_transfer/config_matrix.md`](knowledge_transfer/config_matrix.md) | Configuration of every experiment, sourced from scripts and printed run Namespaces |
| [`knowledge_transfer/_manifest.md`](knowledge_transfer/_manifest.md) | File inventory and md5 diff map of every model file |
| [`knowledge_transfer/_qc_report.md`](knowledge_transfer/_qc_report.md) | How these documents were produced and verified; final quality-control checklist |

---

## 1. What the research investigates

**Documented motivation** (READMEs and script headers; not proof of behaviour): the project studies what sinusoidal positional encoding (PE) contributes to a time-series Transformer. It replaces Informer's sinusoidal absolute PE with explicit components and tests whether they reproduce its performance:

- **Label (L):** a fixed table of Legendre polynomial values, one row per position, added to the input embedding.
- **Order (O):** a signal describing how embeddings change between positions (a consecutive difference, a mean-deviation, or a pairwise operator, depending on the experiment).
- **Distance (D):** an index-distance decay `α(i,j) = 1/(1 + |i−j|^a)` applied inside attention (to logits or probabilities) or as an embedding-level operator.

**What the code establishes:** 13 ablation folders each modify Informer's embedding and/or attention in a specific way and train on ETTh1 multivariate forecasting; one Baseline folder records runs of an Informer whose code is not in this repository. Whether the ablations collectively answer the documented question is a matter of interpretation — see §8 and §9.

## 2. How experiments actually execute (read this before anything else)

No experiment runs from its own folder. The real execution path (established in [`shared_environment.md`](knowledge_transfer/shared_environment.md) §1 and §12):

1. A Colab notebook in `experiments/<folder>/` mounts Google Drive, `cd`s to `/content/drive/MyDrive/Dist-Abl-PRL-All-Exs-ETTH1`, downloads `ETTh1.csv` into `Informer2020-original/data/ETT/` if missing, and patches `np.Inf → np.inf` in `Informer2020-original/utils/tools.py`.
2. It runs `!bash experiments/<folder>/<script>.sh`.
3. The script **copies the experiment's `models/*.py` over `Informer2020-original/models/`**, optionally `sed`-patches a copied file, `cd`s into `Informer2020-original/`, and runs `python -u main_informer.py <args>` per (pred_len, seed label[, α]).
4. Some scripts finish with `git checkout ./models/`.

Consequences that are easy to get wrong:

- **Executed code = the experiment's copied model files + the never-copied shared files** (`main_informer.py`, `exp/`, `data/`, `utils/`) **as they existed on Drive at run time.**
- **`Informer2020-original/` on disk is not vanilla Informer.** Its `models/` holds whatever was last copied (it contains `legendre_embedding.py`).
- **The shared runner changed over time.** Printed Namespaces identify three runner versions: V0 (Apr 5 runs; **not in git**), V1 (May 16), V2 (Aug 5–16) ([`shared_environment.md`](knowledge_transfer/shared_environment.md) §5). The current `exp/exp_informer.py:54-55` passes `pe_mode=` and `decay_a=` keywords that most experiments' `model.py` reject, so **only the two Full LOD experiments can be constructed by the current runner unchanged**.
- **Several scripts the notebooks executed are missing from the repo, and several repo scripts were committed after the runs and contradict the printed runs** ([`shared_environment.md`](knowledge_transfer/shared_environment.md) §14; [`config_matrix.md`](knowledge_transfer/config_matrix.md) §5). For those runs, the executed CLI is known only from the printed `Namespace(...)`.
- **The Baseline ran from a Drive folder `Informer2020/` that is not in the repo** (`experiments/Baseline/baseline_phase1.sh:9,26`). Its model code is NOT ESTABLISHED FROM CODEBASE.
- No import is missing from any script's copy list (no stale-module risk from the scripts as written), but leftover copies of `distance_operator.py`, `ordering_operator.py`, `test_attn.py` can persist in the shared `models/` folder ([`shared_environment.md`](knowledge_transfer/shared_environment.md) §13).

## 3. Shared environment (established from code and printed Namespaces)

Identical across every printed run of all 14 experiments ([`shared_environment.md`](knowledge_transfer/shared_environment.md) §5; [`config_matrix.md`](knowledge_transfer/config_matrix.md) §4):

| Setting | Value |
|---|---|
| Dataset | ETTh1, `features='M'` (7 variables in, 7 out), `freq='h'`, `embed='timeF'` (4 time features in [−0.5, 0.5]) |
| Splits | train rows [0, 8640), val [8640−seq_len, 11520), test [11520−seq_len, 14400); rows 14400–17419 unused (`data/data_loader.py:50-51`) |
| Scaling | `StandardScaler` fit on the train slice only, population std; metrics in standardized units (`data_loader.py:61-64`; `inverse=False`) |
| Model | d_model 512, n_heads 8, e_layers 2, d_layers 1, d_ff 2048, factor 5, dropout 0.05, activation gelu, distil True, mix True, padding 0 |
| Training | Adam, lr 1e-4, `lradj='type1'` (halves each epoch after the 2nd), MSE loss, batch 32, 6 epochs, early-stopping patience 3, `itr=1`, `use_amp=False` |
| Checkpoint | best-validation `checkpoint.pth` reloaded before test (`exp/exp_informer.py:192-193`) |
| Metrics | MSE and MAE as means over all test windows × horizon × 7 channels (`utils/metrics.py:11-15`); the last partial test batch is dropped (`drop_last=True`) |
| Seeding | **None.** No `--seed` argument and no `manual_seed`/`np.random.seed`/`random.seed` anywhere. "seed 2021/2022/2023" are labels inside `--des` only ([`shared_environment.md`](knowledge_transfer/shared_environment.md) §6) |
| Saved artifacts | checkpoints, `metrics.npy`, `pred.npy` are **not in the repo**. The executed notebook cell outputs are the only surviving results |

Per-experiment differences (attention type, sequence lengths, horizons, α) are in [`config_matrix.md`](knowledge_transfer/config_matrix.md) and summarised below. The largest: **the Baseline uses ProbSparse attention (`--attn prob`); all 13 ablations use full attention (`--attn full`).** The Baseline's phase 2 also changes context length (seq_len/label_len 168/168 for pred 96 and 192; 336/336 for pred 336 and 720), while every ablation uses 96/48.

## 4. The 14 experiments at a glance

Names are exact and must be preserved. Do not use "Exp 1 / Exp 2 / Exp 4 / Exp 5" as identifiers. "Primitives in code" reflects what the code computes, not what the name says.

| Folder (`experiments/…`) | Paper-facing name | Role | Primitives in code | Where the change acts | Dossier |
|---|---|---|---|---|---|
| `Baseline` | Baseline | control | NOT ESTABLISHED (code absent) | — | [Baseline.md](knowledge_transfer/dossiers/Baseline.md) |
| `exp1_distance_pre_softmax_decay` | Distance Decay - Pre Softmax | ablation | D (PE also removed) | attention logits × α, all three attentions | [dossier](knowledge_transfer/dossiers/exp1_distance_pre_softmax_decay.md) |
| `exp1_distance_post_softmax` | Distance Decay - Post Softmax | ablation | D (PE also removed) | attention probabilities × α, no renormalization, all three attentions | [dossier](knowledge_transfer/dossiers/exp1_distance_post_softmax.md) |
| `exp2_full_paper` | Label, Order, and Distance | combined, embedding-level | L + one fixed O/D table | input embedding only; attention unmodified | [dossier](knowledge_transfer/dossiers/exp2_full_paper.md) |
| `exp3_label_only` | Label only (excluding Temporal Embedding) | ablation | L (no temporal) | input embedding | [dossier](knowledge_transfer/dossiers/exp3_label_only.md) |
| `E-96-3b-Label-Temporal-Controlled` | Label with Temporal Embedding | ablation | L + temporal | input embedding | [dossier](knowledge_transfer/dossiers/E-96-3b-Label-Temporal-Controlled.md) |
| `exp5_label_order` | Label + Order - Pre Attention | ablation | L + O (O is an affine copy of P) | input embedding | [dossier](knowledge_transfer/dossiers/exp5_label_order.md) |
| `exp5b_label_order_clean_delta_MV` | Label + Order (Decoupled Value Delta) | alternative O | L (Q/K) + value-space δ (V) | encoder self-attention V only | [dossier](knowledge_transfer/dossiers/exp5b_label_order_clean_delta_MV.md) |
| `exp6_lod_post` | Full LOD (Distance Post-Softmax) | combined, attention-level | L + δ in V + D | embedding, V of enc & dec self-attn, α post-softmax (enc self + cross) | [dossier](knowledge_transfer/dossiers/exp6_lod_post.md) |
| `exp6_lod_pre` | Full LOD (Distance Pre-Softmax) | combined, attention-level | L + δ in V + D | as Post, but α pre-softmax and dropout on δ | [dossier](knowledge_transfer/dossiers/exp6_lod_pre.md) |
| `Formula-A-pos` | Delta Ordering in Positional (Legendre) Space | alternative O | L + O (fixed table) | input embedding | [dossier](knowledge_transfer/dossiers/Formula-A-pos.md) |
| `formula-A-sem` | Delta Ordering Semantic Space | alternative O | O on value embedding (no L) | input embedding | [dossier](knowledge_transfer/dossiers/formula-A-sem.md) |
| `Formula-B-pos` | Normalized Delta Ordering in Positional (Legendre) Space | alternative O | L + mean-deviation of P (no delta) | input embedding | [dossier](knowledge_transfer/dossiers/Formula-B-pos.md) |
| `Formula-B-sem` | Normalized Delta Ordering in Semantic Space | alternative O | mean-deviation of V (no delta, no L) | input embedding | [dossier](knowledge_transfer/dossiers/Formula-B-sem.md) |

Run chronology, from timestamps printed in the notebooks: Apr 5 — both Distance Decay folders, Label, Order, and Distance, both Label folders, both Label + Order folders; May 16 — Baseline and a Distance Decay - Post Softmax rerun; Aug 5–11 — the four Formula folders; Aug 16 — both Full LOD folders ([`relationship_matrix.md`](knowledge_transfer/comparisons/relationship_matrix.md) §2).

## 5. Experiment summaries

Each summary gives the operation as the code computes it, the subtleties that matter, and what the experiment isolates. Full derivations with tensor shapes, line-by-line citations and every printed result are in the linked dossiers.

Notation: `X` = value (token) embedding (Conv1d of the 7 input channels, `[B, L, 512]`); `T` = temporal embedding; `PE` = sinusoidal PE; `P` = Legendre label table `[L, 512]`; `α(i,j) = 1/(1+|i−j|^a)`.

### Baseline (`experiments/Baseline`)
- Scripts `cd` to `$PROJECT_ROOT/Informer2020` (absent from repo) and copy no model files; the notebook never clones code. Executed model code, PE presence and cross-attention type are **NOT ESTABLISHED FROM CODEBASE**.
- Printed Namespaces: `attn='prob'` in all 19 runs. Phase 1: 96/48 at pred 96, 192. Phase 2: 96/48 (pred 24, 48), 168/168 (pred 96, 192), 336/336 (pred 336, 720); pred 720 has only the 2021 label.
- Isolates nothing within this repo. It is **not a config-matched control** for any ablation (attention type, context length and code all differ).
- `COLAB_INSTRUCTIONS.md` contains an "Expected Output Format" table (96 | 0.4523 | 0.4321) that is a template, not a result.

### Distance Decay - Pre Softmax (`exp1_distance_pre_softmax_decay`)
- `S'_ij = (Q_i·K_j) · α(i,j)` is applied to raw scores, then scaled and softmaxed (`models/attn.py:28-35`). Applied in encoder self-, decoder self- and cross-attention (`models/model.py:31,50,52`).
- Sinusoidal PE is built but **not added**; the embedding is `X + T` (`models/embed.py:101,109`). So this experiment removes PE *and* adds D: two changes.
- Multiplying logits by α pulls them toward 0. When nearby logits are negative, distant keys can *gain* relative weight. "Decay" is not monotone suppression.
- In cross-attention, |i−j| compares decoder positions with distilled encoder positions, which are not time-aligned.
- **Effective α is NOT ESTABLISHED for any run.** The Apr 5 Namespaces have no `decay_a` key, so the "α 0.5 / 1.0 / 2.0" Phase-1 sweep may be three replicates of the default.

### Distance Decay - Post Softmax (`exp1_distance_post_softmax`)
- `A'_ij = softmax(S)_ij · α(i,j)`, applied after softmax **and after dropout**, with **no renormalization**, so attention rows sum to less than 1 (`models/attn.py:34-43`). Same three attentions; `embed.py`, `model.py`, `encoder.py`, `decoder.py` are byte-identical to Pre.
- Pre vs Post differs only in `attn.py`, but that one change moves α *and* drops normalization: two factors.
- **The "alpha0.5" Phase-2 rerun executed α = 1.0.** `exp1_remaining_ball.sh:32` uses `sed` to change only the default in `attn.py:11`, while `model.py:31,50,52` passes `decay_a` explicitly (default 1.0, `:16`), and every printed Namespace shows `decay_a=1.0`.
- In `Exp1_post_alpha0_5.ipynb`, 10 of 12 "alpha0.5" runs exist only as text pasted into a markdown cell, not as executed output.

### Label, Order, and Distance (`exp2_full_paper`)
- Embedding: `X + T + P + D_op(P)/√512` (`models/embed.py:155-159`), where `D_op(P)_i = Σ_{j≠i} α(i,j) · w_ij · (P_i − P_j)` with `w_ij = 1/(1+‖P_i−P_j‖_1)` (`models/distance_operator.py:43-75`). Attention is plain (`attn.py` identical to the reference).
- Order and Distance are **one fixed, parameter-free table of P**: equivalently `(I + L_W/√512)·P`, a graph-Laplacian transform. It never sees data and gets no gradient. There is no separate Order term and no attention-level distance.
- `a = 1.0` is hard-coded (`embed.py:122`) and only changeable by `sed`. The Phase-2 α is NOT ESTABLISHED (the README's α = 0.5 claim is contradicted by the notebook's printed "decay_a = 1.0 (fixed)").
- Builds a `[B, L, L, D]` pairwise tensor each forward pass, which is why horizons 336 and 720 were not run.

### Label only (excluding Temporal Embedding) (`exp3_label_only`)
- Embedding: `X + P` (`models/embed.py:131-134`). The temporal module is built but never called (`:102`); PE is built but unused.
- **Legendre table** (shared in semantics with Label with Temporal Embedding, Label, Order, and Distance, and both Label + Order experiments): `P[n,k] = L_k(2n/4999 − 1) / √512`, computed once over `max_len = 5000` positions and sliced to the first L rows (`models/legendre_embedding.py`). Rows are positions, columns are polynomial degrees 0–511. It is a frozen buffer.
  - For L = 96 the encoder sees only x ∈ [−1, −0.962], not [−1, 1].
  - Each row has L2 norm at most 1, versus about 16 for sinusoidal PE.
  - The rows are not orthogonal, despite the docstrings.
- Phase 1 only (pred 96, 192, one run each).

### Label with Temporal Embedding (`E-96-3b-Label-Temporal-Controlled`)
- Embedding: `X + T + P` (`models/embed.py:134-140`); PE is not built.
- Versus Label only, **the only forward-pass change is adding T**: the Legendre files differ only cosmetically, and model/attn/encoder/decoder are byte-identical. This is a clean single-factor pair in code (though unseeded).
- The on-disk scripts pass `--distil --mix` (both `store_false`, which would turn them off), yet every printed run shows `distil=True, mix=True`. The scripts are not what ran.

### Label + Order - Pre Attention (`exp5_label_order`)
- Embedding: `X + T + P + O(P)/√512`, with `O_i = (1/(L−1)) Σ_{j≠i} (P_i − P_j)` (`models/ordering_operator.py:39-50`; `models/embed.py:145-151`).
- This reduces exactly to `O_i = (L/(L−1)) · (P_i − P̄)`, an affine copy of P: about a 4.5% rescale plus one constant vector. It is symmetric in j, carries **no directional order information**, and is constant (no gradient).
- Still materialises a `[B, L, L, D]` tensor (about 0.58 GiB in the encoder).
- Versus Label with Temporal Embedding: a single added term (`+O/√512`). Versus Label, Order, and Distance: only the operator's pair weights differ. This is the cleanest code-level pair in the LOD family.

### Label + Order (Decoupled Value Delta) (`exp5b_label_order_clean_delta_MV`)
- The embedding returns a tuple: `combined = X + T + P` (dropout applied) feeds Q and K; `δ_i = X_i − X_{i−1}` with δ_0 = 0, on the **value embedding** and **without dropout**, feeds V (`models/embed.py:142-159`; `models/attn.py:223-232`).
- δ is used as V in **both encoder layers**, so V is never the layer's hidden state. Layer 2 receives δ through the same distilling ConvLayer as the hidden state, sharing BatchNorm running statistics (`models/encoder.py:82-88`).
- The decoder is standard: no δ, and its embedding has no order term.
- This is a different operation from Label + Order - Pre Attention's order term (different formula, input tensor, injection point and decoder treatment), not the same term moved into V.
- Phase 1 only (pred 96, 192, one run each).

### Full LOD (Distance Post-Softmax) (`exp6_lod_post`)
- All three primitives run:
  - **L:** a **per-length** Legendre grid over [−1, 1], a different tensor from the 5000-point sliced table in every other Label experiment (`models/legendre_embedding.py`, 34 lines).
  - **O:** δ of the value embedding, fed as V into encoder **and decoder** self-attention.
  - **D:** α post-softmax with no renormalization.
- `--decay_a` reaches encoder self-attention and cross-attention. **Decoder self-attention is always α = 1.0**, because `model.py:52` does not pass `decay_a` (default in `attn.py:11`). This contradicts the README's claim that α reaches all layers.
- In the decoder, δ is zero across the interior of the forecast segment, because the decoder input there is zero placeholders.
- Phase 1: α ∈ {0.5, 1.0, 2.0} at pred 96 and 192. Phase 2: α = 0.5 at pred 48–336 × 3 seed labels. Unlike the Distance Decay folders, the printed Namespace shows the α actually used.
- Not "Label + Order (Decoupled Value Delta) + distance": the Legendre grid and decoder treatment also differ.

### Full LOD (Distance Pre-Softmax) (`exp6_lod_pre`)
- As Post, but α multiplies logits before softmax, and **dropout is applied to δ** (`models/embed.py:128`; Post does not, `:127`). So Pre vs Post differs in two factors. The other file differences are cosmetic; `encoder.py` is identical.
- Phase 2 ran twice: α = 2.0 and α = 0.5, each at pred 48–336 × 3 labels.
- Both Full LOD notebooks ran on 16 Aug with overlapping timestamps against a shared models folder. Cross-contamination is **inferred possible but NOT ESTABLISHED** either way.

### Delta Ordering in Positional (Legendre) Space (`Formula-A-pos`)
- Class `DataEmbedding_ordering_pos` (`models/embed.py:117-183`): `X + T + P + (P_i − P_{i−1})/(p̄ + 1e-8)`, with the difference at position 0 set to 0. P is detached, and p̄ is the mean row norm of P, which depends only on L.
- `P + O` is a fixed table per L. The code is **Label + Order**, not pure Order, and Label and Order cannot be separated within it.
- Attention, encoder and decoder are byte-identical to the reference.

### Delta Ordering Semantic Space (`formula-A-sem`)
- Class `DataEmbedding_delta_pos` (`models/embed.py:154-267`), despite its "positional" banner and `pe_mode='delta_pos'`: `X + ΔX + T`, with `ΔX_i = X_i − X_{i−1}`, `ΔX_0 = X_0`, **no normalization**, no P.
- This works out to `2X_i − X_{i−1} + T`, a shift-equivariant convolution of the input with **no absolute position information** for i ≥ 1.
- Versus Delta Ordering in Positional (Legendre) Space it changes four things: reference space, value at position 0, normalization, and the P term.

### Normalized Delta Ordering in Positional (Legendre) Space (`Formula-B-pos`)
- `X + T + P + (μ_P − P_i)/(p̄ + 1e-8)`, where μ_P is the mean over all L positions, including i itself (`models/embed.py:206-220,239`).
- **No delta is computed.** Combined with the raw P term, the embedding collapses to `X + T + (1 − 1/p̄)·P + μ_P/p̄`. With the logged p̄ values of 0.126–0.174, that is the Legendre label **sign-flipped and amplified about 5–7×**: a content-independent table with no directional structure.
- Cost O(B·L·D), with no pairwise tensor.
- Versus Delta Ordering in Positional (Legendre) Space, only the operator line differs (plus a diagnostic print): a single-factor pair in code.

### Normalized Delta Ordering in Semantic Space (`Formula-B-sem`)
- `X + T + (μ_X − X_i)/(x̄ + 1e-8)` (`models/embed.py:260-269,288`); no P, no PE.
- The ordering term is **permutation-equivariant**: permuting positions just permutes it. It therefore adds no position information, and the docstring's claim of order sensitivity (`:204-205`) is false. In effect this is Informer with no PE.
- In the decoder, the window mean is dominated by the zero placeholders, which carry 50–87.5% of the weight depending on horizon.

## 6. How the experiments relate

Full matrices: [`lod_matrix.md`](knowledge_transfer/comparisons/lod_matrix.md) (7 LOD experiments, every cell cited), [`formula_matrix.md`](knowledge_transfer/comparisons/formula_matrix.md) (Formula four-way), [`relationship_matrix.md`](knowledge_transfer/comparisons/relationship_matrix.md) (all 14).

**The LOD family does not combine components additively.**
- "Order" is three different operations:
  - a symmetric pairwise operator on P (Label + Order - Pre Attention; folded into D in Label, Order, and Distance);
  - a consecutive difference of the value embedding fed into V (Label + Order (Decoupled Value Delta); both Full LOD);
  - and, in the Formula family, consecutive differences or mean-deviations at the input.
- "Label" is two different tensors: the 5000-point sliced table, and the per-length grid used only by Full LOD.

**Pairs that differ by exactly one forward-pass factor in code** (no pair is seed-matched, so none is a clean controlled experiment):

| Pair | The one difference |
|---|---|
| Label only (excluding Temporal Embedding) → Label with Temporal Embedding | + temporal embedding |
| Label with Temporal Embedding → Label + Order - Pre Attention | + `O(P)/√512` (affine copy of P) |
| Label with Temporal Embedding → Label, Order, and Distance | + one fixed O/D table (O and D inseparable) |
| Label + Order - Pre Attention ↔ Label, Order, and Distance | order operator's pair weights only; same runner, same phase-2 grid (**cleanest pair**) |
| Label with Temporal Embedding → Label + Order (Decoupled Value Delta) | encoder V ← δ |
| Delta Ordering in Positional (Legendre) Space ↔ Normalized Delta Ordering in Positional (Legendre) Space | operator line only |

**Multi-factor comparisons** include every positional-vs-semantic Formula pair, Distance Decay Pre vs Post (placement + normalization), Full LOD Pre vs Post (placement + δ dropout), Label + Order - Pre Attention vs Decoupled Value Delta (at least 8 factors), Decoupled Value Delta vs Full LOD (grid, decoder δ, distance), and Label, Order, and Distance vs Full LOD (at least 10 factors).

**Not directly comparable:**
- **Baseline vs any ablation:** code absent, ProbSparse vs full attention, and a different phase-2 context length.
- **Apr 5 experiments vs Aug experiments:** the runner, data loader and training loop used on Apr 5 are not in git, so code-level single-factor pairs across those dates are environment-confounded.

## 7. Results present in the repository

All numbers below are **arithmetic means of three unseeded Phase-2 runs** (seed labels 2021/2022/2023) at pred_len = 96, taken from each dossier's section I. There, every individual run is listed at full precision with its notebook cell, and the arithmetic is shown. Values are rounded here to 4 decimal places. Phase 1 runs are separate, single runs and are not pooled.

| Experiment | MSE₉₆ (mean of 3) | MAE₉₆ (mean of 3) | Caveat | Source |
|---|---|---|---|---|
| Baseline | 1.1563 | 0.8524 | **seq_len/label_len 168/168, ProbSparse**; the only 96/48 run is Phase 1 single run 0.7658 / 0.6792 | [Baseline.md](knowledge_transfer/dossiers/Baseline.md) §I |
| Distance Decay - Pre Softmax | 0.8670 | 0.7178 | α label 1.0; effective α NOT ESTABLISHED | [dossier](knowledge_transfer/dossiers/exp1_distance_pre_softmax_decay.md) §I |
| Distance Decay - Post Softmax | 0.8995 | 0.7086 | α label 1.0; the "α0.5" rerun set (0.9289 / 0.7139) mixes pasted and executed runs and ran α = 1.0 | [dossier](knowledge_transfer/dossiers/exp1_distance_post_softmax.md) §I |
| Label, Order, and Distance | 0.8534 | 0.7250 | Phase-2 α NOT ESTABLISHED | [dossier](knowledge_transfer/dossiers/exp2_full_paper.md) §I |
| Label only (excluding Temporal Embedding) | — | — | Phase 1 only: single run 1.0989 / 0.8541 | [dossier](knowledge_transfer/dossiers/exp3_label_only.md) §I |
| Label with Temporal Embedding | 0.8858 | 0.7436 | | [dossier](knowledge_transfer/dossiers/E-96-3b-Label-Temporal-Controlled.md) §I |
| Label + Order - Pre Attention | 0.8655 | 0.7370 | | [dossier](knowledge_transfer/dossiers/exp5_label_order.md) §I |
| Label + Order (Decoupled Value Delta) | — | — | Phase 1 only: single run 0.9004 / 0.7599 | [dossier](knowledge_transfer/dossiers/exp5b_label_order_clean_delta_MV.md) §I |
| Full LOD (Distance Post-Softmax) | 0.7883 | 0.6958 | α = 0.5 (printed); decoder self-attn α = 1.0 | [dossier](knowledge_transfer/dossiers/exp6_lod_post.md) §I |
| Full LOD (Distance Pre-Softmax) | 0.8946 (α 0.5) / 0.9917 (α 2.0) | 0.7470 / 0.8011 | two Phase-2 sets | [dossier](knowledge_transfer/dossiers/exp6_lod_pre.md) §I |
| Delta Ordering in Positional (Legendre) Space | 0.8117 | 0.7080 | | [dossier](knowledge_transfer/dossiers/Formula-A-pos.md) §I |
| Delta Ordering Semantic Space | 0.8494 | 0.7257 | | [dossier](knowledge_transfer/dossiers/formula-A-sem.md) §I |
| Normalized Delta Ordering in Positional (Legendre) Space | 0.9629 | 0.7947 | | [dossier](knowledge_transfer/dossiers/Formula-B-pos.md) §I |
| Normalized Delta Ordering in Semantic Space | 0.8142 | 0.7046 | | [dossier](knowledge_transfer/dossiers/Formula-B-sem.md) §I |

Horizons 48, 192 and 336 (where run) are in the dossiers. Coverage gaps:
- Label only and Label + Order (Decoupled Value Delta) have no Phase 2.
- Label, Order, and Distance and Label + Order - Pre Attention have no pred 336.
- Pred 24 and 720 exist only for the Baseline.

**Noise:** same-label repeats differ substantially. Examples: Delta Ordering in Positional (Legendre) Space pred 96 "seed2021", 0.8910 (Phase 1) vs 0.8046 (Phase 2); Label, Order, and Distance pred 192, 0.9002 vs 1.1408. With three unseeded runs and no measured noise floor, **differences of a few hundredths of MSE between experiments are not established as real.**

## 8. Cross-experiment synthesis

**Progression (by run date):**
- **Apr 5:** single-primitive and pairwise ablations (D alone, L alone, L + T, L + O, L + O + D at the embedding, value-delta O).
- **May 16:** the Baseline and a Distance rerun.
- **Aug 5–11:** four alternative Order formulations.
- **Aug 16:** attention-level Full LOD.

The ordering of the code is established. Why each step was taken is documented in READMEs, but that is motivation, not evidence.

**Controls, ablations, alternatives:**
- **Control:** Baseline (but not config-matched).
- **Ablations:**
  - Distance Decay Pre/Post: D only.
  - Label only and Label with Temporal Embedding: L, without/with T.
  - Label + Order - Pre Attention: L + O.
  - Label, Order, and Distance: L + fixed O/D table.
  - Full LOD Pre/Post: L + δ + D at attention level.
- **Alternative Order formulations:** Label + Order (Decoupled Value Delta) and the four Formula experiments.

**Patterns that recur across experiments:**
1. Sinusoidal PE is removed in every ablation, so every comparison with the Baseline also confounds PE removal.
2. Most "Order" terms are fixed tables of P or position-independent functions of the input. Only the value-space deltas (Label + Order (Decoupled Value Delta), both Full LOD, Delta Ordering Semantic Space) depend on the data, and Normalized Delta Ordering in Semantic Space is permutation-equivariant.
3. No experiment introduces a learnable parameter.
4. Cross-attention distance decays measure |i−j| between decoder positions and distilled encoder positions that are not time-aligned.
5. The α values recorded in `--des` labels are not proof of the α executed, except in Full LOD, whose Namespaces print `decay_a`.

**Negative results and limitations supported by repository evidence:**
- Every ablation's Phase-2 pred-96 mean is above the Baseline's single 96/48 Phase-1 run (0.7658). But that Baseline number is one unseeded ProbSparse run of code not in the repo, so the gap is **not a controlled comparison**.
- The best ablation mean at pred 96 is Full LOD (Distance Post-Softmax) at 0.7883.
- A vanilla-PE path under full attention exists in the Formula `model.py` files (`pe_mode='vanilla'`), but no script or notebook ever ran it.

## 9. What the evidence supports and what it does not

| Supported by the repository | Not established by the repository |
|---|---|
| Exactly what each ablation computes (§5; dossiers §C) | That any ablation is worse than sinusoidal PE under matched conditions: no config-matched baseline exists |
| Which comparisons are single-factor in code (§6) | That any between-experiment difference exceeds run-to-run noise: nothing is seeded and the noise floor is unmeasured |
| That several components do not match their names (Formula B computes no delta; Label + Order - Pre Attention's order is an affine copy of P; Normalized Delta Ordering in Semantic Space carries no position) | The α actually executed in both Distance Decay experiments and in Label, Order, and Distance Phase 2 |
| The α actually used in Full LOD runs (printed) | The Apr 5 runner, the Baseline code, and several executed scripts |
| The printed MSE/MAE of every run (dossiers §I) | Whether concurrent Drive runs contaminated any Full LOD or Formula run |

**Hypotheses requiring further experiments:** a full-attention, 96/48, PE-on baseline run with the current runner (`pe_mode='vanilla'` exists); seeded repeats to measure noise; an Order term that is not a fixed function of P; decoder self-attention included in the α sweep.

## 10. Critical warnings and research integrity

**Never assume:**
- that `Informer2020-original/models/` is vanilla Informer, or that it is what any experiment ran;
- that a repo `.sh` file is the script that produced a notebook's results: check the printed Namespace;
- that "seed 2021" means a seeded run;
- that an α in a run name is the α executed;
- that the Baseline is a matched control;
- that a "Label" experiment keeps the temporal embedding (Label only does not);
- that the value-delta implementation equals the ordinary ordering implementation (it does not);
- that "Normalized Delta" computes a delta (it does not);
- that positional and semantic variants differ only in the reference tensor (they also differ in the P term, normalization and boundary rules);
- that pre-softmax and post-softmax differ only in placement (normalization also differs, and in Full LOD so does δ dropout);
- that sinusoidal PE is present in any ablation (it is not).

**Naming pitfalls:**
- Folder names, internal class names and `pe_mode` strings disagree with paper-facing names. For example, `formula-A-sem` uses `DataEmbedding_delta_pos` with `pe_mode='delta_pos'` while computing from the value embedding.
- Old "Exp N" labels (exp1, exp5, exp6…) appear in folder names, run names and READMEs. Use only the paper-facing names in writing.
- Never rename folders or files: run names, notebooks, scripts and the paper refer to them.

**Documentation that is wrong about the code:** listed in [`UNVERIFIED_AND_OPEN_QUESTIONS.md`](UNVERIFIED_AND_OPEN_QUESTIONS.md). Examples:
- the Full LOD READMEs' α-in-all-layers claim;
- the Normalized Delta Ordering in Semantic Space docstring;
- Legendre docstrings claiming orthogonality and a [−1, 1] domain;
- README numbers that appear in no notebook output.

**Unused or obsolete code:**
- Several embedding classes in the Formula `embed.py` files are never instantiated.
- PE and temporal modules are built but unused in several embeddings.
- Leftover operator modules can persist in the shared models folder.
- `exp1_distance_post_softmax/models/test_attn.py` is a 2-line stub.

**Manual verification needed** (only the researcher can do it): Google Drive contents (the `Informer2020/` Baseline folder, the Apr 5 runner, the missing scripts), Colab library versions (SciPy accuracy for Legendre degrees up to 511), and whether the decay placements and the decoder α = 1.0 default were intended.

---

## Instructions for the Next AI Assistant

1. **Treat this document as initial technical context, not as a replacement for source-code verification.** Before relying on any claim, open the cited file and line.
2. **Treat the repository as the final authority.** If the code contradicts this document, a README, a paper draft or the user's description, the code wins. Say so plainly.
3. **Preserve the exact 14 experiment names** (§4). Never introduce "Exp 1/2/4/5" identifiers in paper-facing text, and never rename folders or files.
4. **Never fabricate experiment results.** Quote only numbers printed in executed notebook outputs (see the dossiers' section I). If a value does not exist, say it does not exist. Do not round, average or "fill in" without stating exactly what you did.
5. **Never modify mathematical formulations without explicit permission** from the user, in code or in the paper.
6. **Never change numerical values in paper tables without verification** against the executed notebook outputs, with run name, horizon and seed label.
7. **Never confuse positional and semantic representations.** Positional variants compute on the Legendre table P and also add raw P; semantic variants compute on the value embedding and add no P.
8. **Never confuse pre-softmax and post-softmax distance injection.** Pre multiplies logits (pulling them toward 0). Post multiplies probabilities after dropout without renormalizing. In Full LOD, Pre also applies dropout to δ.
9. **Never assume temporal embedding is present in every label experiment.** Label only (excluding Temporal Embedding) omits it.
10. **Never assume the value-delta implementation is equivalent to the ordinary ordering implementation.** The value delta `X_i − X_{i−1}` routed into V (Label + Order (Decoupled Value Delta), Full LOD) is a different operation from the pairwise operator added to the input (Label + Order - Pre Attention).
11. **Verify the actual execution path before making code changes:** notebook → script → copy list → shared runner version → `model.py` dispatch → embedding/attention class. The current runner cannot construct most experiments' models unchanged.
12. **Clearly distinguish implementation facts from research hypotheses** in everything you write: code facts, printed results, interpretation and hypotheses are four different things.
13. **Maintain reproducibility.** Any new run should seed RNGs, use a config-matched baseline, record the exact runner commit and CLI, and keep executed outputs.
14. **Ask before making changes that alter the scientific meaning of an experiment**, including renaming, re-scaling, moving an injection point, changing α plumbing or changing which runs are reported.
