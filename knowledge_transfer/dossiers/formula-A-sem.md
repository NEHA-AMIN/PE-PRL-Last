# Delta Ordering Semantic Space (`experiments/formula-A-sem`)

Scope note: the repository is the only authority. README text, script headers and docstrings are cited only as *documented motivation*. No paper draft or results table was used. "NOT ESTABLISHED FROM CODEBASE." marks claims the repo cannot settle.

Files read completely for this dossier:
- `experiments/formula-A-sem/README.md`, `formula-A-sem-ph1.sh`, `formula-A-sem-ph2.sh`
- `experiments/formula-A-sem/models/{__init__,attn,decoder,embed,encoder,model}.py`. The folder has no `legendre_embedding.py`.
- `experiments/formula-A-sem/Order_Formula_A_sem.ipynb`: every cell's source and outputs, parsed with `python3 -I` JSON parsing.
- Shared runner: `Informer2020-original/main_informer.py`, `exp/exp_informer.py`, `exp/exp_basic.py`, `utils/masking.py`, `utils/metrics.py`, `utils/tools.py` lines 1–40, `data/data_loader.py` lines 1–100.
- For comparison: `Informer2020-original/models/{attn,encoder,decoder,embed,model}.py`, `experiments/Formula-A-pos/models/*`, and an AST-level check of `experiments/Formula-B-sem/models/{attn,encoder,decoder}.py`.

---

## A. Identity

| Item | Value |
|---|---|
| Folder | `experiments/formula-A-sem` |
| Paper-facing name | Delta Ordering Semantic Space |
| Role in design | The "semantic space, Formula A" cell of the 2×2 ordering grid. The grid is documented in `README.md:19-26`. |
| Entry notebook | `Order_Formula_A_sem.ipynb`. Cell 5 runs `!bash .../formula-A-sem/formula-A-sem-ph1.sh`. Cell 6 runs `!bash .../formula-A-sem/formula-A-sem-ph2.sh`. In Cell 2, `ls -la` printed size 6849 for the ph1 script, which matches the tracked file size. |
| pe_mode passed | `--pe_mode delta_pos` (`formula-A-sem-ph1.sh:133`, `formula-A-sem-ph2.sh:137`) |
| **Embedding class actually used (encoder AND decoder)** | **`DataEmbedding_delta_pos`**, `models/embed.py:154-267`, selected at `models/model.py:28-30`. The class name ends in `_pos`, and its docstring calls it "Experiment 4c: Delta Ordering injected into the Positional Pathway" (`embed.py:155`). It is still the semantic-space experiment, because its delta is taken on the TokenEmbedding output X. |
| Files copied over `Informer2020-original/models/` | `__init__.py, attn.py, embed.py, encoder.py, decoder.py, model.py` (`ph1.sh:67-72`, `ph2.sh:70-75`). This is every file present in the folder. |
| Not overwritten | `main_informer.py`, `exp/`, `data/`, `utils/`, and any `models/legendre_embedding.py` already present |
| md5 vs shared | attn `dc8d2156`, decoder `9603e6ff`, encoder `94d2fe5d` (byte-identical to Formula-B-sem's copies, checked with `cmp`), embed `f28e6086`, model `eca6183d` |

**Import check (stale-file risk):**
- `embed.py:1-4` imports only `torch`, `torch.nn`, `torch.nn.functional` and `math`.
- `model.py:5-9` imports `utils.masking` (shared, unchanged) and `models.{encoder,decoder,attn,embed}`, all of which are copied.
- Neither file imports `legendre_embedding`, and no other `.py` in the folder references it. A stale `Informer2020-original/models/legendre_embedding.py` could exist on Drive, but it is never imported. **There is no stale-file risk.**

**pe_mode flow:**
- `main_informer.py:66-67` parses `--pe_mode`. Its help text lists `vanilla | ordering_sem | ordering_pos`, not `delta_pos`. argparse has no `choices=`, so `delta_pos` is accepted.
- The printed Namespace shows `pe_mode='delta_pos'` for all 14 runs.
- `model.py:25-35` handles `'vanilla'` and `'delta_pos'` and raises `ValueError` otherwise. There is no silent fallback.
- **Positive execution evidence:** every one of the 14 runs printed 22 `[DELTA_POS step=…]` diagnostic lines (308 in total). These lines are emitted only by `DataEmbedding_delta_pos.forward` (`embed.py:253-262`), and a repo-wide grep finds no other `DELTA_POS` print.

**Runner-compatibility finding:**
- `Informer.__init__` (`model.py:13-18`) has no `decay_a` parameter and no `**kwargs`.
- HEAD `exp_informer.py:54-55` passes `decay_a=` as a keyword. Run against HEAD, the model would therefore raise `TypeError` (inferred from the signatures, not executed).
- `decay_a=` was added in commit `b2b73f5` (2026-08-16). The earlier commit `849ad99` passed `pe_mode` positionally, which matches this signature.
- The Aug 5, 2026 runs completed, so the runner at run time was most likely the `849ad99`-style one (inferred). The exact file executed is NOT ESTABLISHED FROM CODEBASE.

---

## B. Architectural reconstruction (as executed)

The configuration is identical to Formula-A-pos. The CLI blocks of the two experiments' scripts differ only in `--pe_mode` (checked with `diff`): `informer, attn=full, M, seq_len=96, label_len=48, pred_len∈{48,96,192,336}, e_layers=2, d_layers=1, d_model=512, n_heads=8, d_ff=2048, dropout=0.05, embed=timeF, freq=h, gelu, distil=True, mix=True, batch 32, lr 1e-4, 6 epochs, patience 3`.

1. Data and decoder input: same as the shared runner. `dec_inp = cat(batch_y[:, :48], zeros[B,pred_len,7])` (`exp_informer.py:269-273`).
2. **Encoder embedding** (`embed.py:230-267`, `DataEmbedding_delta_pos.forward`), applied to x_enc [B,96,7]:
   - `val = TokenEmbedding(x)`: circular Conv1d, 7→512, kernel 3, bias on by default (`embed.py:30-47`). Shape [B,96,512].
   - `temp = TimeFeatureEmbedding(x_mark)`: Linear 4→512 (`embed.py:103-113`, selected at `:219-223`).
   - `delta`: Δ_0 = X_0, Δ_j = X_j − X_{j−1} (`embed.py:248-250`).
   - Optional diagnostic print (training only, every 100 steps).
   - Output: `Dropout(0.05)(val + delta + temp)` (`embed.py:267`).
   - **No sinusoidal PE, no Legendre P, no normalization.**
3. Encoder: two `EncoderLayer`s using `FullAttention(mask_flag=False)`, with one `ConvLayer` (distil, 96→48) between them, then a final LayerNorm (`model.py:41-54`, `encoder.py:29-78`).
4. **Decoder embedding**: a separate instance of the same class (`model.py:30`), applied to `dec_inp` [B,48+pred_len,7] (`model.py:82`). The delta is therefore also computed on the decoder input. See C4 for the label/zero boundary.
5. Decoder: one `DecoderLayer` (`decoder.py:6-32`). Self-attention is `FullAttention(mask_flag=True)` with a default causal mask (`attn.py:27-30`) and `mix=True`. Cross-attention is `FullAttention(False)` to the encoder output. Then come the FFN and a final LayerNorm.
6. Projection `Linear(512→7)`; the model returns the last pred_len steps (`model.py:75,85,90`).

**Attention and the other model files are semantically unmodified:**
- `attn.py`, `encoder.py` and `decoder.py` differ in bytes from `Informer2020-original/models/`, and therefore from Formula-A-pos's byte-identical copies.
- A Python-AST comparison that ignores comments, whitespace and docstrings reports all three as **AST-EQUAL** to the shared versions, and AST-EQUAL to Formula-B-sem's (which are also byte-identical).
- `diff -u` shows only these classes of change, all **cosmetic**:
  - docstrings added ("UNCHANGED from baseline")
  - comments removed
  - blank lines
  - spacing around operators (`1./sqrt(E)` → `1. / sqrt(E)`, `4*d_model` → `4 * d_model`)
  - line-wrapping of call arguments
  - alignment padding (`self.self_attention  =`)
  - `x_stack = []; attns = []` split onto two lines
- `FullAttention.forward` (`attn.py:21-38`) is plain scaled dot-product attention with no distance term. `--decay_a 1.0` appears in the Namespace but is not consumed.

---

## C. Mathematical reconstruction

Notation: B = 32, L ∈ {96 (encoder), 48+pred_len (decoder)}, D = 512, j = position.

### C1. Value embedding X (`embed.py:45-47`, `TokenEmbedding.forward`)
X = Conv1d_circ(x). Per position, X_j = w_0·x_{j−1} + w_1·x_j + w_2·x_{j+1} + b, with indices taken mod L because of circular padding. PyTorch Conv1d is cross-correlation with padding 1. Each w_t is a 512×7 matrix and b ∈ ℝ^512. `nn.Conv1d` keeps its default `bias=True` because `embed.py:37-39` does not override it. Shape [B,L,D]. Trainable.

### C2. Delta (`embed.py:248-250`)
```python
delta = torch.zeros_like(val)
delta[:, 0, :] = val[:, 0, :]                      # Δ_0 = X_0   (NOT zero)
delta[:, 1:, :] = val[:, 1:, :] - val[:, :-1, :]  # Δ_j = X_j − X_{j−1}
```
- The reference tensor Z is **X only**: the TokenEmbedding output, before temporal embedding and before dropout.
- **Not detached.** Gradients flow through Δ into the TokenEmbedding weights.
- The difference is taken along the sequence axis (dim 1).
- Boundary: Δ_0 = X_0. This differs from Formula-A-pos, where δ_0 = 0, and from the unused `DataEmbedding_ordering_sem` in `Informer2020-original/models/embed.py:161`, where δ_0 = 0.
- Note: the in-code comments say both "Δ(X_1) = X_1" (`embed.py:249`) and "Δ(X_0) = X_0" (`:246`). The code sets index 0.

### C3. Normalization
**None.** There is no division at all. The docstring states "normalization NO — raw delta (no division)" (`embed.py:187`), and the code agrees.

### C4. Final sum, dropout, and the equivalent form (`embed.py:267`)
```python
return self.dropout(val + delta + temp)
```
- For j ≥ 1: E_j = Dropout_{0.05}( X_j + (X_j − X_{j−1}) + T_j ) = Dropout( **2X_j − X_{j−1}** + T_j ).
- For j = 0: E_0 = Dropout( **2X_0** + T_0 ).

**Derived consequence (my algebra, not documented).** X is a linear convolution of x plus a bias, so for j ≥ 1:
  2X_j − X_{j−1} = −w_0·x_{j−2} + (2w_0 − w_1)·x_{j−1} + (2w_1 − w_2)·x_j + 2w_2·x_{j+1} + b.
- This is a **constrained 4-tap convolution of the raw input**. It is shift-equivariant, and the bias stays b (2b − b).
- The "ordering signal" therefore adds **no absolute-position information** at positions j ≥ 1. It only reparameterizes the token embedding and widens its receptive field from 3 to 4 taps.
- The only explicit position-dependent effects are:
  - (a) position 0, which gets 2X_0 with no −X_{−1} term, including a doubled bias 2b. Note the delta does not use the circular wrap X_{L−1}.
  - (b) the circular wrap inside TokenEmbedding, which vanilla Informer also has.
  - (c) the decoder causal mask.
  - (d) the timeF calendar features T. These encode wall-clock time, not sequence index.
- What this means for the "Order replaces PE" hypothesis is an interpretation. The algebra above follows directly from `embed.py:37-47,248-250,267`.

### C5. Decoder input across the label/zero boundary
The decoder input has real values at decoder positions 0..47 and zeros at 48..L−1 (`exp_informer.py:270-273`). With the circular kernel 3:
- X_48 = w_0·x_47 + b
- X_j = b for 49 ≤ j ≤ L−2
- X_{L−1} = w_2·x_0 + b, from the wrap-around
- X_0 = w_1·x_0 + w_2·x_1 + b, since its wrap term x_{L−1} is 0

Hence:
- Δ_48 = X_48 − X_47 (non-zero)
- Δ_49 = −w_0·x_47
- **Δ_j = 0 for 50 ≤ j ≤ L−2**: the whole forecast segment except its last position gets no ordering signal at all
- Δ_{L−1} = w_2·x_0, a spurious non-zero value created by the circular wrap

For pred_len = 48, the zero segment is 48..95. These boundary values are derived from the code, not logged.

### C6. Diagnostics (`embed.py:227-264`)
- These are training-only prints every 100 forward passes, one counter per embedding instance. They use `torch.no_grad()` and `.item()`, so they have no numerical effect on training. They add a GPU sync every 100 steps.
- The encoder embedding prints first and the decoder second, because of the call order in `model.py:79,82`.
- Over the 308 printed lines (154 encoder, 154 decoder), computed by me from the notebook output:

| Instance | `val_norm` | `delta_norm` | `temp_norm` | `delta/val` |
|---|---|---|---|---|
| Encoder | 27.0965–33.1557 | 9.6319–11.3734 | 7.4262–7.9568 | 0.3096–0.3987 |
| Decoder | 5.8897–17.7346 | 1.3792–6.4164 | — | 0.2206–0.3922 |

  - The decoder's smaller norms are consistent with the bias-only zero segment.
  - `README.md:243-244,433-436` claims "`delta/val` ≈ 0.31–0.39 throughout training across all runs". That holds for the **encoder** instance only.

---

## D. Exact differences from baseline (vanilla `DataEmbedding`, `embed.py:120-147`, AST-equal to the shared copy)

| Category | Item | Location |
|---|---|---|
| Removed | sinusoidal `PositionalEmbedding` from the sum | `embed.py:230-267` (class has no `position_embedding`) |
| Added | Δ = consecutive difference of X with Δ_0 = X_0, added un-normalized | `embed.py:248-250,267` |
| Added | diagnostic printing, numerically inert | `embed.py:227-228,252-264` |
| Not added | Legendre P, normalization, distance operator | — |
| Modified | `model.py`: `pe_mode=='delta_pos'` → `DataEmbedding_delta_pos` for encoder and decoder. After renaming the class and mode strings, the file is AST-equal to Formula-A-pos's `model.py`. | `model.py:24-35` (and `InformerStack`, `:105-116`, unused) |
| Unchanged (AST) | `PositionalEmbedding`, `TokenEmbedding`, `FixedEmbedding`, `TemporalEmbedding`, `TimeFeatureEmbedding`, `DataEmbedding` (byte differences are only added docstrings and line wrapping) | `embed.py:7-147` |
| Unchanged (AST) | `attn.py`, `encoder.py`, `decoder.py` | see B |
| Unchanged | runner, data, loss, hyperparameters | — |

---

## E. Experimental rationale

1. **Documented motivation**
   - `README.md:15-17`: "Can first-order differences between consecutive token embeddings, injected into the positional pathway, carry enough sequential structure to replace absolute sinusoidal positional encoding?"
   - Script header goal (`ph1.sh:28-32`): match or exceed Exp1-Pre (α=1.0). The reference MSEs 0.8683 and 0.8463 are hard-coded in the script and were not verified.
   - The README states hypotheses H1 (ordering carries structure), H2 (scale instability without normalization) and H3 (boundary artefact at Δ_0 = X_0) (`README.md:409-425`).
2. **Inferred motivation**
   - This experiment is the semantic counterpart of Formula-A-pos, testing a content-dependent ordering signal in place of PE.
   - Separately, the shared runner's help text names `'ordering_sem' : DataEmbedding_ordering_sem (Exp4 revised — ordering in semantic space)` (`main_informer.py:64`). The shared `Informer2020-original/models/embed.py:117-172` contains a class with the *same structure as Formula-A-pos*: δ_0 = 0, division by the mean ‖X_j‖, no P.
   - formula-A-sem does **not** use that class. Its class has Δ_0 = X_0 and no normalization.
   - Why the matched `ordering_sem` class was replaced by `delta_pos` for this experiment: NOT ESTABLISHED FROM CODEBASE.
3. **Unknown**: why no normalization was applied in Formula A sem when Formula A pos does normalize, and why the Label P was not added. NOT ESTABLISHED FROM CODEBASE.

---

## F. What it isolates

- **Controlled**: all hyperparameters (identical CLI to Formula-A-pos apart from `--pe_mode`), the attention, encoder and decoder semantics, the data, and training.
- **Changed vs vanilla**: the sinusoidal PE is replaced by the un-normalized consecutive delta of X, with Δ_0 = X_0. Equivalently, the token embedding becomes 2X_j − X_{j−1} (C4).
- **Confounders**
  1. No seeding exists anywhere in the runner: `grep -rn seed` over `Informer2020-original/**/*.py` returns nothing. The "seed" values appear only in `--des`, and the README acknowledges this (`README.md:310-312`). As a result, Phase 1 and Phase 2 "seed2021" runs differ: at pred 96, 0.853510856628418 vs 0.8431422114372253; at pred 192, 0.9195334911346436 vs 0.9949384927749634.
  2. Because Δ is a linear function of X, the model can largely absorb it into the TokenEmbedding weights. Whether a performance difference is due to "ordering" or to removing PE altogether cannot be separated in this experiment.
  3. All 14 runs selected the epoch-1 checkpoint (best validation loss at epoch 1, then early stopping at epoch 4), so training length is effectively 1 epoch for evaluation.
- **Clean ablation?** It is clean with respect to attention and training. It is **not** a clean single-factor counterpart of Formula-A-pos (see `comparisons/formula_A.md`).
- **Legitimate conclusions**: you may conclude ETTh1 test MSE/MAE for "vanilla Informer with sinusoidal PE removed and the token embedding replaced by X + ΔX (Δ_0 = X_0), no normalization", over 3 unseeded replicates per horizon. You may not conclude that the difference from Formula-A-pos is due to "semantic vs positional reference space" alone.

---

## G. Implementation-specific observations

1. **The class name contradicts the paper-facing name.** The class `DataEmbedding_delta_pos` and the mode `delta_pos` implement the *semantic* variant. The naming refers to the "positional pathway" slot (`embed.py:155-163`), not to the reference space.
2. **Errors in the README (documented text vs code)**
   - `README.md:131` says Formula-A-pos uses `pe_mode` `delta_pos`; it uses `ordering_pos`.
   - `README.md:474-477` shows Formula-A-pos as `X_i + Δ(P_i) + T_i` with no P term and no normalization; the code has both.
   - `README.md:188-189` frames normalization as what distinguishes Formula B, but Formula-A-pos already normalizes.
   - `README.md:243` presents the delta/val range as general; it holds for the encoder only (C6).
3. **Boundary double-counting (H3)**: E_0 = 2X_0 + T_0, which includes the doubled bias 2b. This is real in the code. Its impact on results: NOT ESTABLISHED FROM CODEBASE.
4. **The decoder forecast segment gets zero ordering signal** for 50 ≤ j ≤ L−2, plus a circular-wrap artefact at j = L−1 (C5).
5. **No numerical-stability risk**: there is no division, so no ε is needed.
6. **Dead code**:
   - `DataEmbedding`, `PositionalEmbedding`, `TemporalEmbedding` and `FixedEmbedding` are not instantiated in these runs.
   - `InformerStack`, `EncoderStack` and `ProbAttention` are unused.
   - The diagnostic block affects only logs.
7. **Concurrency on the shared Drive `models/` folder**:
   - Phase 2 of this experiment ran 12:32:57–13:05:53 UTC. The Formula-A-pos Phase 2 script copied *its* files into the same `Informer2020-original/models/` at 12:46:16, so runs 7–12 here started after that copy.
   - Those runs nevertheless accepted `--pe_mode delta_pos` (A-pos's `model.py` would raise `ValueError`) and printed `[DELTA_POS …]` lines.
   - So they executed this folder's `model.py` and `embed.py`. A repo-wide grep finds `'delta_pos'` and `DELTA_POS` only in this folder.
   - attn, encoder and decoder are AST-equal across both folders, so a mix of those files would not change semantics anyway.
   - The overlap itself is inferred from `date` output printed in two separate notebooks; that both sessions used the same physical Drive folder (same Google account) is NOT ESTABLISHED FROM CODEBASE. Why the Drive copy did not affect this session is NOT ESTABLISHED. Possible causes include per-session Drive caching or the sessions using different Drives that share only the path string.

---

## H. Code references

| Claim | path:line | class/function |
|---|---|---|
| pe_mode parsed (help omits delta_pos) | `Informer2020-original/main_informer.py:62-67` | argparse |
| Runner passes decay_a (HEAD) | `Informer2020-original/exp/exp_informer.py:54-55` | `Exp_Informer._build_model` |
| Model signature lacks decay_a | `experiments/formula-A-sem/models/model.py:13-18` | `Informer.__init__` |
| delta_pos branch / ValueError | `experiments/formula-A-sem/models/model.py:25-35` | `Informer.__init__` |
| Enc/dec embedding calls | `experiments/formula-A-sem/models/model.py:79,82` | `Informer.forward` |
| Class used | `experiments/formula-A-sem/models/embed.py:154-267` | `DataEmbedding_delta_pos` |
| X = TokenEmbedding | `experiments/formula-A-sem/models/embed.py:30-47,216,240` | `TokenEmbedding`; `forward` |
| T = timeF linear | `experiments/formula-A-sem/models/embed.py:103-113,219-223,243` | `TimeFeatureEmbedding` |
| Δ_0 = X_0, Δ_j = X_j − X_{j−1} | `experiments/formula-A-sem/models/embed.py:248-250` | `DataEmbedding_delta_pos.forward` |
| No normalization | `experiments/formula-A-sem/models/embed.py:187` (docstring), `:248-267` (code) | same |
| Sum + dropout | `experiments/formula-A-sem/models/embed.py:267` | same |
| Diagnostics | `experiments/formula-A-sem/models/embed.py:252-264` | same |
| Full attention (unchanged, AST) | `experiments/formula-A-sem/models/attn.py:21-38` | `FullAttention.forward` |
| Copy list (no legendre) | `formula-A-sem-ph1.sh:67-72`; `formula-A-sem-ph2.sh:70-75` | — |
| Phase loops | `formula-A-sem-ph1.sh:83-88`; `formula-A-sem-ph2.sh:88-92` | — |
| Decoder input zeros | `Informer2020-original/exp/exp_informer.py:269-273` | `_process_one_batch` |
| Unused normalized semantic class in shared tree | `Informer2020-original/models/embed.py:117-172` | `DataEmbedding_ordering_sem` |

---

## I. Results present in repo

Source: `experiments/formula-A-sem/Order_Formula_A_sem.ipynb`, cell 5 (Phase 1) and cell 6 (Phase 2), using 0-based cell indices. Each row pairs a `mse:…, mae:…` line with the preceding `>>>>>>>testing : informer_ETTh1_ftM_sl96_ll48_pl<P>_…_<des>_0` line. All rows are **single runs**; "seed" is a label only.

| Run name (des) | Phase | pred_len | "seed" | MSE | MAE | Source |
|---|---|---|---|---|---|---|
| formula_a_sem_ph1_ETTh1_pred96_seed2021 | 1 | 96 | 2021 | 0.853510856628418 | 0.7282997369766235 | cell 5 |
| formula_a_sem_ph1_ETTh1_pred192_seed2021 | 1 | 192 | 2021 | 0.9195334911346436 | 0.7540802955627441 | cell 5 |
| formula_a_sem_ph2_ETTh1_pred48_seed2021 | 2 | 48 | 2021 | 0.8772595524787903 | 0.7386218309402466 | cell 6 |
| formula_a_sem_ph2_ETTh1_pred96_seed2021 | 2 | 96 | 2021 | 0.8431422114372253 | 0.7324570417404175 | cell 6 |
| formula_a_sem_ph2_ETTh1_pred192_seed2021 | 2 | 192 | 2021 | 0.9949384927749634 | 0.8178584575653076 | cell 6 |
| formula_a_sem_ph2_ETTh1_pred336_seed2021 | 2 | 336 | 2021 | 0.9097078442573547 | 0.7581148147583008 | cell 6 |
| formula_a_sem_ph2_ETTh1_pred48_seed2022 | 2 | 48 | 2022 | 0.7995040416717529 | 0.69896000623703 | cell 6 |
| formula_a_sem_ph2_ETTh1_pred96_seed2022 | 2 | 96 | 2022 | 0.8310517072677612 | 0.7140151858329773 | cell 6 |
| formula_a_sem_ph2_ETTh1_pred192_seed2022 | 2 | 192 | 2022 | 0.8169058561325073 | 0.7183377742767334 | cell 6 |
| formula_a_sem_ph2_ETTh1_pred336_seed2022 | 2 | 336 | 2022 | 0.9712790846824646 | 0.7961394190788269 | cell 6 |
| formula_a_sem_ph2_ETTh1_pred48_seed2023 | 2 | 48 | 2023 | 0.8388440608978271 | 0.7162598967552185 | cell 6 |
| formula_a_sem_ph2_ETTh1_pred96_seed2023 | 2 | 96 | 2023 | 0.8739127516746521 | 0.7304813265800476 | cell 6 |
| formula_a_sem_ph2_ETTh1_pred192_seed2023 | 2 | 192 | 2023 | 0.8467883467674255 | 0.7108168601989746 | cell 6 |
| formula_a_sem_ph2_ETTh1_pred336_seed2023 | 2 | 336 | 2023 | 0.8964798450469971 | 0.7633677124977112 | cell 6 |

**Computed means (Phase 2 only, 3 unseeded replicates; exact decimal arithmetic, rounded to 16 d.p.)**

| pred_len | Metric | Arithmetic | Mean |
|---|---|---|---|
| 48 | MSE | (0.8772595524787903 + 0.7995040416717529 + 0.8388440608978271)/3 = 2.5156076550483703/3 | **0.8385358850161234** |
| 48 | MAE | (0.7386218309402466 + 0.69896000623703 + 0.7162598967552185)/3 = 2.1538417339324951/3 | **0.7179472446441650** |
| 96 | MSE | (0.8431422114372253 + 0.8310517072677612 + 0.8739127516746521)/3 = 2.5481066703796386/3 | **0.8493688901265462** |
| 96 | MAE | (0.7324570417404175 + 0.7140151858329773 + 0.7304813265800476)/3 = 2.1769535541534424/3 | **0.7256511847178141** |
| 192 | MSE | (0.9949384927749634 + 0.8169058561325073 + 0.8467883467674255)/3 = 2.6586326956748962/3 | **0.8862108985582987** |
| 192 | MAE | (0.8178584575653076 + 0.7183377742767334 + 0.7108168601989746)/3 = 2.2470130920410156/3 | **0.7490043640136719** |
| 336 | MSE | (0.9097078442573547 + 0.9712790846824646 + 0.8964798450469971)/3 = 2.7774667739868164/3 | **0.9258222579956055** |
| 336 | MAE | (0.7581148147583008 + 0.7961394190788269 + 0.7633677124977112)/3 = 2.3176219463348389/3 | **0.7725406487782796** |

**Absent combinations:**
- Phase 1 has no pred_len 48/336 and no seeds 2022/2023 (by design).
- No pred_len 24 or 720 was run.
- No `logs/formula-A-sem-phase*/` files exist in the repo; the notebook is the only local record.

---

## J. Open questions (NOT ESTABLISHED FROM CODEBASE)

1. The exact `exp_informer.py` executed on Drive. It is inferred to be the `849ad99`-style version with positional `pe_mode`.
2. Why this experiment uses `DataEmbedding_delta_pos` (Δ_0 = X_0, un-normalized, no P) rather than the shared tree's `DataEmbedding_ordering_sem` (δ_0 = 0, normalized), which is the structural mirror of Formula-A-pos.
3. Whether the Δ_0 = X_0 boundary or the zero ordering signal over the decoder forecast segment measurably affects the results.
4. Why the concurrent Formula-A-pos copy at 12:46:16 did not affect this experiment's Phase 2 runs 7–12. Possible causes include Drive caching and session isolation.
5. Whether other notebooks wrote to `Informer2020-original/models/` during these runs.
