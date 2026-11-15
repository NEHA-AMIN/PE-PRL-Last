# Formula B: Positional vs Semantic, and Formula A vs Formula B (code-derived)

Scope: `experiments/Formula-B-pos` and `experiments/Formula-B-sem`. Formula A is included only through `experiments/Formula-A-pos/models/{embed.py, model.py}` and `experiments/formula-A-sem/models/{embed.py, model.py}`; I did not read the Formula-A scripts, READMEs or notebooks. Paths are relative to the repo root. Per-experiment detail and results are in `knowledge_transfer/dossiers/Formula-B-pos.md` and `knowledge_transfer/dossiers/Formula-B-sem.md`.

**Bottom line.**
- Neither "Normalized Delta Ordering" variant computes a delta. Both compute a **sign-flipped deviation from the window mean, divided by the window's mean token norm**.
- In both spaces this term is an affine function of the tensor it is computed from:
  - **Positional:** the order term only rescales the Legendre label P (by ≈ −4.8× to −6.9×) and adds a constant vector.
  - **Semantic:** the order term is permutation-equivariant and carries no positional information, so the model is effectively Informer with no positional encoding.

---

## 1. Exact equations (from code)

Notation, per sample:
- L is the sequence length (encoder 96; decoder 48 + pred_len) and D = 512.
- V_i = `TokenEmbedding(x)_i` (Conv1d k=3, circular, with bias).
- T_i = `TimeFeatureEmbedding(x_mark)_i` (Linear 4→512).
- P_i = row i of the frozen Legendre buffer (`legendre_embedding.py:51,57-59,65-66,88`): P_i[k] = L_k(2i/4999 − 1)/√512.
- ε = 1e-8.
- All means are over the sequence axis (dim=1) and **include position i**.

### Formula B, positional (`Formula-B-pos/models/embed.py:200-239`, `DataEmbedding_formula_b_pos.forward`)

  μ_P = (1/L) Σ_k P_k  (`:209`) p̄ = (1/L) Σ_k ‖P_k‖₂  (`:218`)
  O_i = (μ_P − P_i)/(p̄ + ε)  (`:212,:220`)
  X̃_i = Dropout(V_i + T_i + P_i + O_i)  (`:239`)
   = Dropout(V_i + T_i + (1 − 1/(p̄+ε))·P_i + μ_P/(p̄+ε))

- The reference tensor is P, detached (`:206`); it is a buffer, so the detach is redundant.
- O is content-independent: it depends only on (i, L).
- Logged p̄ = 0.1737/0.1576/0.1400/0.1260 for L = 96/144/240/384, so the effective P coefficient is ≈ −4.757/−5.345/−6.143/−6.937.

### Formula B, semantic (`Formula-B-sem/models/embed.py:253-288`, `DataEmbedding_formula_b_sem.forward`)

  μ_V = (1/L) Σ_k V_k  (`:260`) x̄ = (1/L) Σ_k ‖V_k‖₂  (`:266`)
  O_i = (μ_V − V_i)/(x̄ + ε)  (`:263,:269`)
  X̃_i = Dropout(V_i + T_i + O_i)  (`:288`)
   = Dropout((1 − 1/(x̄+ε))·V_i + μ_V/(x̄+ε) + T_i)

- The reference tensor is V, **not detached**, so gradients flow through μ_V and x̄ and couple all positions.
- Logged x̄ ≈ 27.5–33.2 in the encoder and ≈ 5.9–17.4 in the decoder, so the effective V coefficient is ≈ 0.96–0.97 (encoder) and ≈ 0.83–0.94 (decoder).

### Formula A, positional (comparison; `Formula-A-pos/models/embed.py:163-183`, `DataEmbedding_ordering_pos.forward`)

  δ_0 = 0, δ_i = P_i − P_{i−1} (i ≥ 1)  (`:172-173`); p̄ as above (`:179`)
  X̃_i = Dropout(V_i + T_i + P_i + δ_i/(p̄+ε))  (`:181,:183`)

### Formula A, semantic (comparison; `formula-A-sem/models/embed.py:230-267`, class `DataEmbedding_delta_pos`, pe_mode `'delta_pos'`)

  Δ_0 = V_0, Δ_i = V_i − V_{i−1} (i ≥ 1)  (`:248-250`); no normalization
  X̃_i = Dropout(V_i + Δ_i + T_i)  (`:267`)

Note that this class's banner comment reads "Experiment 4c — Delta Ordering in Positional Space" (`formula-A-sem/models/embed.py:150-152`) although it computes from V. This is a naming inconsistency only.

---

## 2. Tensor shapes, complexity, injection point

| | Formula-B-pos | Formula-B-sem |
|---|---|---|
| Reference tensor | P `[B,L,512]` (batch-expanded buffer; identical across batch) | V `[B,L,512]` |
| Mean | μ_P `[B,1,512]` (`keepdim=True`) | μ_V `[B,1,512]` |
| Normalizer | p̄ `[B,1,1]` (norm over D, mean over L) | x̄ `[B,1,1]` |
| Ordering | `[B,L,512]` | `[B,L,512]` |
| Complexity | O(B·L·D): mean + norm reductions, elementwise ops; **no `[B,L,L,·]` tensor** | same |
| New trainable params | 0 | 0 |
| Grad through ordering | none (buffer) | yes, into the TokenEmbedding conv |
| Injection point | Embedding output, before encoder and decoder (`model.py:81,84`) | same (`model.py:79,82`) |
| Dropout | once, on the full sum, p=0.05 (`embed.py:185,239`) | once, on the full sum (`embed.py:238,288`) |
| Attention | unchanged FullAttention; no distance term (AST-identical to `Informer2020-original/models/attn.py`) | same |
| Sinusoidal PE | removed | removed |
| Label (raw P) added | **yes** (`+ leg`, `:239`) | no |

The decoder uses the same class in both variants (`model.py:30` in each folder). On `x_dec = [48 real ; pred_len zeros]` (`Informer2020-original/exp/exp_informer.py:270,273`):

- **pos:** the zeros are irrelevant, because P is content-free. Only L_dec changes μ_P and p̄, so the decoder ordering differs by horizon.
- **sem:** μ_V and x̄ include the placeholder rows, weighted pred_len/(48+pred_len) = 0.50/0.667/0.80/0.875. The interior placeholders all embed to the conv bias b, so they all receive the same V+O vector. Within the horizon only T distinguishes them before attention.

---

## 3. Directionality and permutation behaviour

| Variant | Ordering depends on | Directional (predecessor/successor)? | Permutation property |
|---|---|---|---|
| A-pos | position index only | yes: first difference P_i − P_{i−1}, antisymmetric under reversal | fixed absolute code; content-independent |
| **B-pos** | position index only | **no**: reflection of P_i about the window mean | fixed absolute code; content-independent; as a map of P rows it is permutation-equivariant |
| A-sem | V_i, V_{i−1} | yes: local first difference | not permutation-equivariant |
| **B-sem** | V_i, mean(V), mean‖V‖ | **no** | **permutation-equivariant**: O(ΠV) = Π·O(V), because μ and x̄ are permutation-invariant. It adds no order information. The docstring claim at `Formula-B-sem/models/embed.py:204-205` is false. |

---

## 4. Positional vs semantic: is it a single-factor comparison?

**No.** Every difference between the two folders:

1. **embed.py:** the shared classes (`PositionalEmbedding, TokenEmbedding, FixedEmbedding, TemporalEmbedding, TimeFeatureEmbedding, DataEmbedding`) are AST-identical. The ordering classes differ in:
   - (a) the reference tensor, P vs V;
   - (b) **the raw P_i is added only in pos** (Label present vs absent);
   - (c) gradient flow through the ordering, none (pos) vs full (sem);
   - (d) Legendre module instantiated plus a `sys.path` import (pos `:181-184`);
   - (e) normalizer name p̄ vs x̄ (same formula applied to a different tensor);
   - (f) diagnostic tag/text (cosmetic).
2. **model.py:** only the imported class name, the `pe_mode` string (`'formula_b_pos'` vs `'formula_b_sem'`) and whitespace/line wrapping (verified with `diff -u`; cosmetic). `Informer.__init__` signatures are identical, and neither accepts `decay_a`.
3. **attn.py / encoder.py / decoder.py:** byte-different (B-sem adds docstrings, B-pos strips comments) but **AST-identical**. Cosmetic.
4. **legendre_embedding.py:** present only in pos (md5 `1edee49d`, identical to `Informer2020-original/models/` and `Formula-A-pos`). It is not imported by sem.
5. **Scripts:** the ph2 `diff` shows only comments, names, `pe_mode`, and pos's extra `cp legendre_embedding.py`. The ph1 command-line arguments are identical apart from `pe_mode`/`--des`.

So pos − sem = "add the Legendre label P" **plus** "compute the ordering from P instead of V". In the effective form (§1), pos is (1 − 1/p̄)P + μ_P/p̄ + V + T and sem is (1 − 1/x̄)V + μ_V/x̄ + T. The comparison mixes "has an absolute positional code" with "where the ordering is computed".

---

## 5. Formula A vs Formula B (code diff of the used classes)

**Positional (A-pos `DataEmbedding_ordering_pos` vs B-pos `DataEmbedding_formula_b_pos`):**
- `__init__`: same components (value, temporal, `sys.path` + Legendre, dropout). B adds `self._diag_step = 0`.
- `forward`: the **only numerical difference** is the δ construction:
  - A (`:172-173`): `delta_p = zeros_like(leg_d); delta_p[:,1:,:] = leg_d[:,1:,:] - leg_d[:,:-1,:]`
  - B (`:209,:212`): `mu_p = leg_d.mean(dim=1, keepdim=True); delta_p = mu_p - leg_d`
- `p_bar`, `ordering` and the return expression are identical (A `:179,:181,:183` ≡ B `:218,:220,:239`). B adds a training-only print.
- `model.py` differs only in dispatch string/class name (`'ordering_pos'` vs `'formula_b_pos'`) plus whitespace. attn/encoder/decoder are AST-identical, and legendre is byte-identical.
- **This is a single-factor comparison at the embedding-code level.** Hyperparameter equality with A-pos's scripts was not verified here, because I did not read them. [Verifier: now verified — the `main_informer.py` argument blocks of all eight Formula ph1/ph2 scripts are identical apart from `--des` and `--pe_mode`.]

**Semantic (A-sem `DataEmbedding_delta_pos` vs B-sem `DataEmbedding_formula_b_sem`):**
- A: `delta[:,0]=val[:,0]; delta[:,1:]=val[:,1:]-val[:,:-1]` (`:248-250`), no normalization, `return dropout(val + delta + temp)` (`:267`).
- B: `(mean(val) − val)/(mean‖val‖ + 1e-8)`, `return dropout(val + temp + ordering)`.
- Differences:
  1. reference construction (consecutive vs global mean);
  2. sign convention (V_i − V_{i−1} vs μ − V_i);
  3. **normalization added** (none vs ÷x̄);
  4. boundary rule (Δ_0 = V_0 vs none).
- `model.py` dispatch string `'delta_pos'` vs `'formula_b_sem'`. attn/encoder/decoder are byte-identical (md5 `dc8d2156/94d2fe5d/9603e6ff`).
- **Not a single-factor comparison.** At least two substantive factors (reference and normalization) change together.

Note on documented framing: the B-pos docstring says "The ordering computation is the ONLY thing that differs between A and B" (`Formula-B-pos/models/embed.py:150-151`), which the code confirms. The B-sem docstring/README contrasts A-sem "unnormalised" with B-sem "normalised" (`Formula-B-sem/models/embed.py:213-216`), which is consistent with the code but means A-sem vs B-sem is multi-factor.

---

## 6. Results (phase 2, computed means of 3 unseeded runs per horizon; full-precision single runs and arithmetic are in the dossiers)

There is no RNG seeding anywhere in `Informer2020-original/`. Seed labels 2021/2022/2023 are run-name labels only.

| pred_len | B-pos mean MSE | B-pos mean MAE | B-sem mean MSE | B-sem mean MAE |
|---|---|---|---|---|
| 48 | 0.8221749265988668 | 0.7160920699437459 | 0.9364060163497925 | 0.7612659732500712 |
| 96 | 0.9629481633504232 | 0.7946753501892090 | 0.8141562541325887 | 0.7045691410700480 |
| 192 | 1.0158996184666951 | 0.7954913377761841 | 0.9555517633756002 | 0.7901018857955933 |
| 336 | 1.0531720121701559 | 0.8226117491722107 | 0.9670998056729635 | 0.7930276393890381 |

Sources: `Formula-B-pos/Order_formula_b_pos (1).ipynb` cell 6 and `Formula-B-sem/Order_Forumla_B_sem.ipynb` cell 6.

The same-label repeats in phase 1 vs phase 2 differ by up to about 0.13 MSE (B-pos pred192 "seed2021": 0.9874743819236755 vs 1.1172220706939697). Between-variant gaps of this size are therefore not separable from run-to-run noise with n = 3.

---

## 7. Execution caveats shared by both

- The current `Informer2020-original/exp/exp_informer.py:54-55` passes `decay_a=`. Neither Formula-B `model.py` accepts it (`model.py:13-18`), so re-runs should raise `TypeError`. At run time (git `fc48916`/`c107b25`, whose `exp_informer.py` is the unchanged `849ad99` content) `pe_mode` was passed positionally (`exp_informer.py:54`).
- Formula-B-sem phase 2 and Formula-B-pos phase 1 overlapped in wall-clock time (Aug 5 2026, about 13:40–13:47 UTC, per `date` output printed in each notebook) and both target `Informer2020-original/models/` under the same Drive path string. That they shared one physical Drive folder is inferred, NOT ESTABLISHED FROM CODEBASE. Per-run diagnostic tags (`[FORMULA_B_POS]` / `[FORMULA_B_SEM]`, two per run at step 0, all 14 runs in each notebook) establish which embedding class executed. attn/encoder/decoder are AST-identical, so mixing them would be harmless. Whether B-pos's `legendre_embedding.py` could have been replaced is NOT ESTABLISHED FROM CODEBASE.

## 8. Not established

- Intent behind the sign μ − x_i.
- Whether the affine collapse and the permutation-equivariance were known.
- ~~Hyperparameter parity with Formula-A scripts (not read).~~ Resolved by verifier: CLI blocks identical across all four Formula experiments except `--des`/`--pe_mode`.
- scipy/torch versions.
- Colab-time contents of the shared runner beyond the git evidence.
