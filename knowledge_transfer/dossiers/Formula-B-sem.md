# Normalized Delta Ordering in Semantic Space (`experiments/Formula-B-sem`)

All paths are relative to the repo root `/Users/nehaamin/Desktop/PRL-SHIVANSH/Dist-Abl-PRL-All-Exs-ETTH1`. Line numbers refer to the files as they are on disk now. "AST-identical" means I parsed both files with Python `ast`, removed docstrings, and compared the dumps, so comments and whitespace are ignored.

**Files I read in full:** `experiments/Formula-B-sem/{README.md, formula-B-sem-ph1.sh, formula-B-sem-ph2.sh, models/__init__.py (0 bytes), models/attn.py, models/decoder.py, models/embed.py, models/encoder.py, models/model.py}`. I also read every code cell and output of `Order_Forumla_B_sem.ipynb`, parsed with `python3 -I`. The folder also contains a `.DS_Store`, which I did not inspect because it is not code. Shared runner: `Informer2020-original/main_informer.py` and `Informer2020-original/exp/{exp_informer.py, exp_basic.py}`, both in full. I read only the relevant parts of `data/data_loader.py`, `utils/timefeatures.py` and `utils/metrics.py`. For comparison only: `experiments/formula-A-sem/models/{embed.py, model.py}` (the ordering class and dispatch), and `experiments/Formula-B-pos/models/*`.

---

## A. Identity

| Item | Value |
|---|---|
| Folder | `experiments/Formula-B-sem` |
| Paper-facing name | Normalized Delta Ordering in Semantic Space |
| Role in design | Semantic-space member of the "Formula A / Formula B × positional / semantic" ordering family. This is the only Formula-B variant with **no positional component at all** (no sinusoidal PE, no Legendre). |
| Entry points | Notebook `Order_Forumla_B_sem.ipynb`: cell 5 runs `formula-B-sem-ph1.sh` and cell 6 runs `formula-B-sem-ph2.sh`. Cells 0–4 mount Drive, `chdir`, download ETTh1 and patch `np.Inf`. |
| Flag | `--pe_mode formula_b_sem` (`formula-B-sem-ph1.sh:138`, `formula-B-sem-ph2.sh:142`) |
| Files copied over `Informer2020-original/models/` | `__init__.py, attn.py, embed.py, encoder.py, decoder.py, model.py` (ph1 `:72-77`, ph2 `:75-80`). All 6 files in `models/` are copied. |
| Executed embedding class | `DataEmbedding_formula_b_sem` for **both** the encoder and the decoder (`models/model.py:28-30`) |
| Executed attention | `FullAttention` everywhere (`--attn full` gives `Attn = FullAttention` at `model.py:38`; cross-attention at `model.py:63`) |
| Model class | `Informer` (`--model informer`). `InformerStack` (`model.py:93-173`) is unused. |
| Files that differ from the shared runner tree | `embed.py` (adds `DataEmbedding_formula_b_sem`) and `model.py` (dispatch). `attn.py` / `encoder.py` / `decoder.py` (md5 `dc8d2156` / `94d2fe5d` / `9603e6ff`) are byte-identical to `experiments/formula-A-sem/models/`. They are **AST-identical** to `Informer2020-original/models/` and to `Formula-B-pos/models/`: the only differences are added docstrings ("UNCHANGED from baseline"), removed comments and reformatting. |
| Shared dependencies (not copied) | `Informer2020-original/main_informer.py`, `exp/`, `data/`, `utils/` |

**Import check (stale-file risk).** This folder has no `legendre_embedding.py`, and **neither `embed.py` nor `model.py` imports one**:
- `embed.py:1-4` imports only `torch`, `torch.nn`, `torch.nn.functional` and `math`.
- `model.py:5-9` imports `utils.masking`, `models.encoder`, `models.decoder`, `models.attn` and `models.embed` (`DataEmbedding`, `DataEmbedding_formula_b_sem`). All `models.*` modules are copied.
- **There is no stale-file risk.** The `legendre_embedding.py` still sitting in `Informer2020-original/models/` is never imported by this experiment.

**Flag plumbing.**
- `main_informer.py:66-67` parses `--pe_mode`. All 14 Namespace printouts show `pe_mode='formula_b_sem'`.
- `model.py:13-18` (`Informer.__init__`) has a `pe_mode` parameter but **no `decay_a` and no `**kwargs`**. The current `exp_informer.py:54-55` passes `pe_mode=…, decay_a=…`, which would raise `TypeError` with this `model.py`.
- In git commits `fc48916` (2026-08-05) and `c107b25` (2026-08-11), `exp_informer.py:54` was the positional `self.args.pe_mode,`. The `decay_a` kwarg was added in `b2b73f5` (2026-08-16), after these runs (Aug 5 2026 per notebook timestamps). The completed runs fit the older version. [Verifier note] `exp_informer.py` is unchanged from `849ad99` (2026-07-27) until `b2b73f5`, so `fc48916`/`c107b25` merely carry that content; `fc48916` was committed 2026-08-05 14:35 UTC, after these runs. **Re-running now against the current runner should fail.**
- An unknown `pe_mode` raises `ValueError` (`model.py:31-35`); there is no silent fallback. `--decay_a` (default 1.0, `main_informer.py:41`) is parsed but unused.

---

## B. Architectural reconstruction (as executed)

Hyperparameters (`ph1:110-140`, `ph2:114-144`, Namespace printouts): identical to Formula-B-pos. The scripts differ only in `pe_mode`/names. Values: `seq_len=96, label_len=48, pred_len∈{48,96,192,336}, d_model=512, n_heads=8, e_layers=2, d_layers=1, d_ff=2048, dropout=0.05, attn=full, embed=timeF, freq=h, gelu, distil=True, mix=True, batch 32, lr 1e-4, 6 epochs, patience 3, itr 1, padding 0, features M, 7→7`.

1. **Inputs:** `x_enc` `[B,96,7]`, `x_mark_enc` `[B,96,4]` (HourOfDay, DayOfWeek, DayOfMonth, DayOfYear; `utils/timefeatures.py:74`). Decoder input is `cat(batch_y[:, :48], zeros[B,pred_len,7])` (`exp_informer.py:270,273`). `x_mark_dec` holds the real timestamps (`data_loader.py:91`).
2. **Value embedding V:** `TokenEmbedding` (`embed.py:30-47`; Conv1d 7→512, k=3, circular padding, default bias=True). Instantiated at `:229`, called at `:253`.
3. **Temporal embedding T:** `TimeFeatureEmbedding` `Linear(4,512)` (`embed.py:103-113`), selected at `:232-236` because `embed='timeF'`.
4. **Positional embedding:** **none.** Sinusoidal `PositionalEmbedding` (`embed.py:7-27`) is used only by `DataEmbedding` (`:120-147`, `pe_mode='vanilla'`), which is not used. No Legendre.
5. **Order term:** `ordering = (mean_L(V) − V_i)/(x̄ + 1e-8)` (`embed.py:260-269`; see C).
6. **Sum + dropout:** `dropout(V + T + ordering)` with p=0.05 (`embed.py:238, 288`).
7. **Encoder:** 2 EncoderLayers (unmasked FullAttention, FFN, LayerNorms; `encoder.py:29-50`) with one distil ConvLayer in between (`encoder.py:6-26`; 96 → 48). Final LayerNorm (`model.py:41-54`).
8. **Decoder:** 1 DecoderLayer (`decoder.py:6-32`). Causal masked FullAttention self-attention (`attn.py:27-30`; `model.py:60`, `mix=True`), then cross-attention over the encoder output, FFN and LayerNorms.
9. **Output:** `Linear(512,7)` (`model.py:75`), then `[:, -pred_len:, :]` (`model.py:90`). MSE on standardized data.
10. **Attention:** no distance/decay term. `attn.py` is AST-identical to `Informer2020-original/models/attn.py` and to `Formula-B-pos/models/attn.py`.

---

## C. Mathematical reconstruction

Code: `experiments/Formula-B-sem/models/embed.py`, `DataEmbedding_formula_b_sem.forward`.

```python
253 val = self.value_embedding(x)           # V  [B,L,D]
256 temp = self.temporal_embedding(x_mark)  # T  [B,L,D]
260 global_mean = val.mean(dim=1, keepdim=True)                         # [B,1,D]
263 delta = global_mean - val                                           # [B,L,D]
266 x_bar = val.norm(dim=-1).mean(dim=1, keepdim=True).unsqueeze(-1)    # [B,1,1]
269 ordering = delta / (x_bar + 1e-8)                                   # [B,L,D]
288 return self.dropout(val + temp + ordering)
```

**C.1 Reference tensor:** V = TokenEmbedding(x), the **semantic/value embedding**. It is **not detached**.

**C.2 Global mean:** μ_b = (1/L) Σ_{k=0}^{L−1} V_{b,k}, the mean over the sequence axis (dim=1) **including i itself**. It is computed per sample b, shape `[B,1,D]`.

**C.3 Deviation:** Δ_{b,i} = μ_b − V_{b,i}, sign "mean minus token". **This is not a consecutive delta.** No V_{i−1} term appears.

**C.4 Normalizer:** x̄_b = (1/L) Σ_i ‖V_{b,i}‖₂. The norm is over D (dim=−1) and the mean over L (dim=1). Shape `[B,1,1]`. It is data-dependent and differs per sample and per step. ε = 1e-8.
- The notebook logs `x_bar` = `val_norm` because both are the batch mean of per-token norms.
- Logged ranges across all `[FORMULA_B_SEM …]` lines in cells 5–6: encoder x̄ ∈ [27.5283, 33.2370]. Decoder x̄ ∈ [15.2773, 17.3647] for pred48, [11.0728, 12.7006] for pred96, [7.8834, 9.1535] for pred192 and [5.9311, 6.7301] for pred336.

**C.5 Ordering:** O_{b,i} = (μ_b − V_{b,i})/(x̄_b + ε).

**C.6 Output:** X̃_{b,i} = Dropout(V_{b,i} + T_{b,i} + O_{b,i}). **No P term and no sinusoidal PE.**

**C.7 Algebraic collapse (key fact):**

  X̃_{b,i} = Dropout( (1 − 1/(x̄_b+ε))·V_{b,i} + μ_b/(x̄_b+ε) + T_{b,i} )

The "ordering" is therefore a per-sample scalar shrinkage of V plus a **per-sample constant vector that is the same at every position**. With the logged x̄, the shrinkage coefficient `1 − 1/x̄` is ≈ 0.964–0.970 in the encoder and ≈ 0.83–0.94 in the decoder (my arithmetic). By the triangle inequality ‖μ_b‖ ≤ x̄_b, so the offset μ_b/x̄_b has norm ≤ 1. The logged `ordering/val` is 0.0176–0.0268 in the encoder and 0.0572–0.1571 in the decoder.

**C.8 Permutation behaviour / directionality:**
- For any permutation Π of positions, μ and x̄ are invariant, so O(ΠV) = Π·O(V). **The ordering operator is permutation-equivariant. It adds no positional or order information beyond what V already contains.**
- The docstring's claim (`embed.py:204-205`) that permuting "changes every Δ_i because the global mean μ changes" is **false for the code as written**. Repeated at `README.md:150-151`.
- Positional sensitivity in the executed model comes only from:
  - V's 3-tap circular convolution (local neighbourhood, including wrap-around between positions 0 and L−1);
  - T, the per-timestamp calendar features, which do differ step to step;
  - the encoder's distil ConvLayer;
  - the decoder's causal mask.
- In the encoder, FullAttention without a mask is permutation-equivariant.

**C.9 Shapes:** V, T, Δ, O and the output are `[B,L,512]`. μ is `[B,1,512]` and x̄ is `[B,1,1]`. Encoder L = 96; decoder L = 48 + pred_len.

**C.10 Complexity:** O(B·L·D) from one mean reduction (`:260`), one norm+mean (`:266`) and element-wise ops (`:263,:269`). **No pairwise `[B,L,L,D]` tensor.**

**C.11 Gradient flow:** V is not detached, so gradients flow through all three uses of V: the direct term, μ and x̄. For one sample, with I the D×D identity and δ_ik the Kronecker delta:

  ∂O_i/∂V_k = ((1/L) − δ_ik)/(x̄+ε) · I − (μ − V_i) ⊗ (V_k/‖V_k‖) / (L·(x̄+ε)²)

Every position's ordering therefore back-propagates into every other position's V (global coupling), so the Conv1d weights receive gradient through the ordering path. No new parameters are added. If some V_k had ‖V_k‖ = 0 exactly, the norm gradient would be undefined; the conv bias makes this unlikely, and it was not observed (NOT ESTABLISHED either way).

**C.12 Where it acts:** embeddings only. Attention is unchanged.

**C.13 Decoder placeholders:**
- On `x_dec = [48 real rows ; pred_len zero rows]`, the TokenEmbedding output at the zero rows j = 49..L−2 is exactly the conv bias vector b. Their 3-tap window is all zeros.
- Row 48 sees real row 47. Row L−1 wraps to real row 0 via circular padding.
- μ_dec therefore includes the placeholders with weight pred_len/(48+pred_len): 0.50, 0.667, 0.80 and 0.875 for pred_len 48, 96, 192 and 336. This is my arithmetic from `exp_informer.py:270-273` and `embed.py:260`.
- Consequences:
  1. μ_dec and x̄_dec are dominated by b at long horizons, which is consistent with the logged decoder x̄ falling from ≈16 to ≈6.
  2. All interior placeholder rows get **the identical** V + O vector (1−1/x̄)b + μ/x̄. Within the forecast window, only T_j (timestamps) distinguishes positions before attention.
  3. The real label rows' ordering vectors are measured against a mean that is mostly bias. This is a horizon-dependent shift that the encoder does not have.

---

## D. Exact differences from baseline

The baseline is `DataEmbedding` in this same file (`embed.py:120-147`: V + sinusoidal PE + T). It is selectable via `pe_mode='vanilla'` but is not run here. Whether the repository's Baseline experiment executed this exact code is outside this dossier (see manifest).

| Kind | Item | Location |
|---|---|---|
| Removed | Sinusoidal PE term | `DataEmbedding.forward` `:144-146` is not used; the new class has no `position_embedding` |
| Added | O = (mean_L(V) − V)/(x̄+ε) | `embed.py:260-269` |
| Added | Diagnostic print every 100 training steps (no numerical effect) | `embed.py:241, 272-285` |
| Modified | pe_mode dispatch | `model.py:24-35` (+ `InformerStack` `:105-116`, unused) |
| Unchanged (AST) | `PositionalEmbedding, TokenEmbedding, FixedEmbedding, TemporalEmbedding, TimeFeatureEmbedding, DataEmbedding`; `attn.py, encoder.py, decoder.py` | vs `Informer2020-original/models/` and `Formula-B-pos/models/` |
| Unchanged | Runner, data, loss, optimizer, schedule, early stopping | `Informer2020-original/exp/exp_informer.py` |

Versus **formula-A-sem** (`experiments/formula-A-sem/models/embed.py:154-267`, class `DataEmbedding_delta_pos`, pe_mode `'delta_pos'`): A computes `delta[:,0]=V_0; delta[:,1:]=V_i − V_{i−1}` (`:248-250`), applies **no normalization**, and returns `dropout(val + delta + temp)` (`:267`). B differs in:
1. reference construction (consecutive → global-mean deviation);
2. sign convention (V_i − V_{i−1} vs μ − V_i);
3. normalization (none → ÷x̄);
4. boundary rule (Δ_0 = V_0 → none).

**Not a single-factor comparison.** attn/encoder/decoder are byte-identical between A-sem and B-sem.

---

## E. Experimental rationale

1. **Documented motivation:**
   - The embed.py docstring (`:157-163`) says to replace PE_i with an ordering signal built from each token's deviation from the global sequence mean, and that this signal is "non-causal" and captures each token's position relative to the window's "centre of mass".
   - Claimed properties (`:200-211`): order-sensitive (refuted for the code in C.8), scale-invariant, no new parameters.
   - README hypotheses H1–H3 (`README.md:355-373`): global context is informative, normalization helps vs Formula A, and global vs local ordering. Phase-1 goal: match Exp1-Pre (`ph1:34-38`), with hard-coded references 0.8683/0.8463 (`ph1:182-184`).
2. **Inferred motivation:** to test whether the sinusoidal PE can be replaced by a content-derived, window-relative signal without any explicit positional code. This is inferred from the README §2 question (`README.md:16-18`).
3. **Unknown:**
   - why phase 2 was run after phase 1 "lost both". `README.md:488-491` acknowledges this but gives no reason beyond "robustness confirmation";
   - why the sign μ − V_i was chosen;
   - whether the collapse in C.7 was known.

   NOT ESTABLISHED FROM CODEBASE.

---

## F. What it isolates

- **Controlled:** identical runner and hyperparameters to Formula-B-pos (verified by script diff). attn/encoder/decoder are AST-identical across all four Formula experiments and to `Informer2020-original/models/`.
- **Changed vs vanilla DataEmbedding:**
  - (i) sinusoidal PE removed;
  - (ii) O added, but O is an affine function of V that is identical at every position (C.7).

  **In effect this experiment approximates "Informer with no positional encoding"**, with V slightly shrunk (≈3–4% in the encoder) plus a per-sample offset vector. It is a clean ablation of "remove PE" only if one accepts that O carries no positional information, which follows from C.8.
- **Changed vs Formula-B-pos:** no P added, ordering computed from V instead of P, and gradient flows through O. Not single-factor.
- **Changed vs formula-A-sem:** four code-level differences (D). Not single-factor.
- **Confounders:**
  - No RNG seeding anywhere. "seed" is a label in `--des`/run names. The same label `pred96_seed2021` gave MSE 0.8911137580871582 (phase 1) vs 0.7835373878479004 (phase 2), and `pred192_seed2021` gave 0.9621934294700623 vs 0.9376522302627563.
  - Early stopping (patience 3, 6 epochs).
- **Legitimate conclusions:** these numbers measure an Informer whose only order cues are the conv kernel, the timestamps, the distil conv and the decoder causal mask. They do not measure a "delta" or a "directional ordering" signal.

---

## G. Implementation-specific observations

1. **Name vs code:** "Normalized Delta Ordering" computes no delta. It computes the sign-flipped deviation from the window mean, divided by the mean token norm (`embed.py:260-269`).
2. **Docstring error:** the "order-sensitive" claim (`embed.py:204-205`; `README.md:148-151`) is false. μ is permutation-invariant (C.8).
3. **README table claims:** `README.md:204-211` lists Formula B as "Encodes global dynamics: Yes" and "Scale-invariant: Yes". Scale invariance of O holds asymptotically (ε negligible). The output V + T + O, however, is not scale-invariant. These are documented claims, not verified properties.
4. **Docstring "bit-for-bit identical" claim** (`embed.py:222`) holds for the other classes at AST level. It does not hold for attn/encoder/decoder at the byte level (they have docstrings added), but it does at AST level.
5. **Decoder placeholder effect** (C.13): this is the biggest behavioural difference from the encoder. The decoder's centring reference is mostly the conv bias.
6. **Circular padding wrap-around** in TokenEmbedding mixes row 0 with row L−1. This is shared with the baseline, but it is now one of the few sources of order information.
7. **Dead code:** `DataEmbedding`, `PositionalEmbedding`, `TemporalEmbedding`, `FixedEmbedding`, `InformerStack`, `ProbAttention`, `EncoderStack`.
8. **Numerics:** ε = 1e-8 against x̄ ≥ 5.9 is negligible. Diagnostics call `.item()` every 100 training steps. `_diag_step` is per instance and never reset.
9. **Concurrency:**
   - Phase 2 (cell 6, Aug 5 13:14:40–13:46:54 UTC) overlapped with Formula-B-pos phase 1 (13:40:23–13:46:31 UTC), which copies its own embed.py/model.py into the same `Informer2020-original/models/`. Runs 11 (start 13:40:13, 10 s before the B-pos banner at 13:40:23) and 12 (start 13:42:59) started around or after that copy. The overlap is inferred from `date` output printed in two separate notebooks; that both used the same physical Drive folder is NOT ESTABLISHED FROM CODEBASE.
   - Both still print `[FORMULA_B_SEM …]`, a tag that exists only in this embed.py, and complete without ImportError/ValueError (a mixed model.py/embed.py pair would fail). So the executed embedding class is established for all 14 runs: the tag appears exactly twice at step=0 in each run.
   - attn/encoder/decoder are AST-identical across the Formula experiments, so mixing them would have no numerical effect.
   - How the two sessions saw each other's writes (separate Colab VMs, Drive sync lag) is NOT ESTABLISHED FROM CODEBASE.
10. **Reproducibility hazard:** the current `exp_informer.py:55` passes `decay_a=`, which this `model.py` cannot accept.
11. **README `--seed` row** (`README.md:321`): no such argument exists.

---

## H. Code references

| Claim | path:line | Symbol |
|---|---|---|
| pe_mode parsed | `Informer2020-original/main_informer.py:66-67` | argparse |
| pe_mode/decay_a passed (current) | `Informer2020-original/exp/exp_informer.py:54-55` | `_build_model` |
| pe_mode positional at run time | git `fc48916`, `c107b25`: `exp_informer.py:54` | `_build_model` |
| No decay_a in signature | `experiments/Formula-B-sem/models/model.py:13-18` | `Informer.__init__` |
| Enc/dec embedding selection | `model.py:28-30` | `Informer.__init__` |
| ValueError fallback | `model.py:31-35` | `Informer.__init__` |
| FullAttention | `model.py:38, 63` | `Informer.__init__` |
| Output slice | `model.py:90` | `Informer.forward` |
| No imports beyond torch/math | `embed.py:1-4` | module |
| V | `embed.py:229, 253` | `DataEmbedding_formula_b_sem` |
| T (timeF) | `embed.py:232-236, 103-113` | `__init__`, `TimeFeatureEmbedding` |
| μ over dim=1 incl. self | `embed.py:260` | `forward` |
| Δ = μ − V | `embed.py:263` | `forward` |
| x̄ `[B,1,1]` | `embed.py:266` | `forward` |
| O = Δ/(x̄+1e-8) | `embed.py:269` | `forward` |
| Output V+T+O, dropout | `embed.py:288` | `forward` |
| Diagnostics | `embed.py:272-285` | `forward` |
| False order-sensitivity claim | `embed.py:204-205` | docstring |
| Decoder zeros | `exp_informer.py:270, 273` | `_process_one_batch` |
| Causal mask | `attn.py:27-30` | `FullAttention.forward` |
| Conv bias default / circular | `embed.py:37-39` | `TokenEmbedding` |

---

## I. Results present in repo

Source: `experiments/Formula-B-sem/Order_Forumla_B_sem.ipynb`. Phase 1 is cell 5 (Aug 5 2026, 13:06:57–13:12:24 UTC) and phase 2 is cell 6 (Aug 5 2026, 13:14:40–13:46:54 UTC). Each value comes from the `mse:…, mae:…` line after `>>>>>>>testing : informer_ETTh1_ftM_sl96_ll48_pl{P}_…_formula_b_sem_ph{N}_ETTh1_pred{P}_seed{S}_0`. **"seed" is a label only.** Every row is a single run.

| Run name (des) | Phase | pred_len | seed label | MSE | MAE | Cell |
|---|---|---|---|---|---|---|
| formula_b_sem_ph1_ETTh1_pred96_seed2021 | 1 | 96 | 2021 | 0.8911137580871582 | 0.7640805244445801 | 5 |
| formula_b_sem_ph1_ETTh1_pred192_seed2021 | 1 | 192 | 2021 | 0.9621934294700623 | 0.7902503609657288 | 5 |
| formula_b_sem_ph2_ETTh1_pred48_seed2021 | 2 | 48 | 2021 | 0.9602015018463135 | 0.7683544158935547 | 6 |
| formula_b_sem_ph2_ETTh1_pred96_seed2021 | 2 | 96 | 2021 | 0.7835373878479004 | 0.682116687297821 | 6 |
| formula_b_sem_ph2_ETTh1_pred192_seed2021 | 2 | 192 | 2021 | 0.9376522302627563 | 0.7857064008712769 | 6 |
| formula_b_sem_ph2_ETTh1_pred336_seed2021 | 2 | 336 | 2021 | 0.9643481969833374 | 0.7918732762336731 | 6 |
| formula_b_sem_ph2_ETTh1_pred48_seed2022 | 2 | 48 | 2022 | 0.8936455249786377 | 0.7376778721809387 | 6 |
| formula_b_sem_ph2_ETTh1_pred96_seed2022 | 2 | 96 | 2022 | 0.7975202798843384 | 0.6957442164421082 | 6 |
| formula_b_sem_ph2_ETTh1_pred192_seed2022 | 2 | 192 | 2022 | 1.0187780857086182 | 0.8290572166442871 | 6 |
| formula_b_sem_ph2_ETTh1_pred336_seed2022 | 2 | 336 | 2022 | 0.9252648949623108 | 0.7778674960136414 | 6 |
| formula_b_sem_ph2_ETTh1_pred48_seed2023 | 2 | 48 | 2023 | 0.9553710222244263 | 0.7777656316757202 | 6 |
| formula_b_sem_ph2_ETTh1_pred96_seed2023 | 2 | 96 | 2023 | 0.8614110946655273 | 0.7358465194702148 | 6 |
| formula_b_sem_ph2_ETTh1_pred192_seed2023 | 2 | 192 | 2023 | 0.910224974155426 | 0.7555420398712158 | 6 |
| formula_b_sem_ph2_ETTh1_pred336_seed2023 | 2 | 336 | 2023 | 1.0116863250732422 | 0.8093421459197998 | 6 |

**Computed means: phase 2 only, 3 runs per pred_len (seed labels 2021/2022/2023). These are my arithmetic, not printed values.**
- pred48: MSE (0.9602015018463135 + 0.8936455249786377 + 0.9553710222244263)/3 = 2.8092180490493775/3 = **0.9364060163497925**; MAE (0.7683544158935547 + 0.7376778721809387 + 0.7777656316757202)/3 = 2.2837979197502136/3 = **0.7612659732500712**
- pred96: MSE (0.7835373878479004 + 0.7975202798843384 + 0.8614110946655273)/3 = 2.4424687623977661/3 = **0.8141562541325887**; MAE (0.682116687297821 + 0.6957442164421082 + 0.7358465194702148)/3 = 2.1137074232101440/3 = **0.7045691410700480**
- pred192: MSE (0.9376522302627563 + 1.0187780857086182 + 0.910224974155426)/3 = 2.8666552901268005/3 = **0.9555517633756002**; MAE (0.7857064008712769 + 0.8290572166442871 + 0.7555420398712158)/3 = 2.3703056573867798/3 = **0.7901018857955933**
- pred336: MSE (0.9643481969833374 + 0.9252648949623108 + 1.0116863250732422)/3 = 2.9012994170188904/3 = **0.9670998056729635**; MAE (0.7918732762336731 + 0.7778674960136414 + 0.8093421459197998)/3 = 2.3790829181671143/3 = **0.7930276393890381**

**Absent:** phase 1 has no pred_len 48 or 336 and no seed labels 2022/2023. No pred_len 24 or 720 runs exist.

---

## J. Open questions (NOT ESTABLISHED FROM CODEBASE)

1. Whether the Colab-time `exp_informer.py` matched git `fc48916` (consistent evidence only).
2. How the overlapping Formula-B-pos session's file copies interacted with this session's imports. The executed class is established by the diagnostic tags; the mechanism is not.
3. Whether the authors knew that O is permutation-equivariant and collapses to (1−1/x̄)V + μ/x̄ (C.7–C.8).
4. The scipy and torch versions used.
5. The provenance of the Exp1-Pre reference numbers hard-coded in `ph1:182-184`.
6. The rationale for running phase 2 after the phase-1 rule said "stop" (`ph1:189`).
