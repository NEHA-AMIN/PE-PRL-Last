# Formula family matrix (4 experiments), verified against source

Scope: the four ordering-formula experiments. Each cell was re-checked against the experiment's own `models/*.py`, which its scripts copy over `Informer2020-original/models/` (`shared_environment.md` §12.1). `formula_A.md`, `formula_B.md` and the four dossiers were used as leads only. Nothing was executed (notebook outputs were parsed with `python3 -I` for printed tags only). No result numbers appear here.

**Path prefixes**

| Prefix | Folder | Paper-facing name |
|---|---|---|
| `APOS/` | `experiments/Formula-A-pos/models/` | Delta Ordering in Positional (Legendre) Space |
| `ASEM/` | `experiments/formula-A-sem/models/` | Delta Ordering Semantic Space |
| `BPOS/` | `experiments/Formula-B-pos/models/` | Normalized Delta Ordering in Positional (Legendre) Space |
| `BSEM/` | `experiments/Formula-B-sem/models/` | Normalized Delta Ordering in Semantic Space |

Notation: V = X = `TokenEmbedding(x)` (Conv1d 7→512, k=3, circular, bias); T = `TimeFeatureEmbedding(x_mark)` (Linear 4→512); P = Legendre label; L = 96 (encoder) or 48 + pred_len (decoder); ε = 1e-8.

---

## 1. Which code executes

| Item | Delta Ordering in Positional (Legendre) Space | Delta Ordering Semantic Space | Normalized Delta Ordering in Positional (Legendre) Space | Normalized Delta Ordering in Semantic Space |
|---|---|---|---|---|
| `--pe_mode` passed | `ordering_pos` (`Formula-A-pos/formula-A-pos-ph1.sh:143`, `Formula-A-pos-ph2.sh:147`) | `delta_pos` (`formula-A-sem-ph1.sh:133`, `-ph2.sh:137`) | `formula_b_pos` (`formula-B-pos-ph1.sh:145`, `-ph2.sh:149`) | `formula_b_sem` (`formula-B-sem-ph1.sh:138`, `-ph2.sh:142`) |
| Embedding class, encoder **and** decoder | `DataEmbedding_ordering_pos` (`APOS/model.py:28-30`; class `APOS/embed.py:117-183`) | `DataEmbedding_delta_pos` (`ASEM/model.py:28-30`; class `ASEM/embed.py:154-267`) | `DataEmbedding_formula_b_pos` (`BPOS/model.py:28-30`; class `BPOS/embed.py:122-239`) | `DataEmbedding_formula_b_sem` (`BSEM/model.py:28-30`; class `BSEM/embed.py:154-288`) |
| Unknown `pe_mode` | `ValueError` (`APOS/model.py:31-33`) | `ValueError` (`ASEM/model.py:31-35`) | `ValueError` (`BPOS/model.py:31-33`) | `ValueError` (`BSEM/model.py:31-35`) |
| Run-time evidence | Namespace `pe_mode='ordering_pos'` (`Ordering_Formula_A_Pos.ipynb` cells 5, 6); no diagnostic prints in this class | Namespace `pe_mode='delta_pos'` + 308 `[DELTA_POS …]` lines (`Order_Formula_A_sem.ipynb` cells 5: 44, 6: 264) | Namespace `pe_mode='formula_b_pos'` + 334 `[FORMULA_B_POS …]` lines (`Order_formula_b_pos (1).ipynb` cells 5: 50, 6: 284) | Namespace `pe_mode='formula_b_sem'` + 314 `[FORMULA_B_SEM …]` lines (`Order_Forumla_B_sem.ipynb` cells 5: 44, 6: 270) |
| `legendre_embedding.py` copied / imported | copied (`formula-A-pos-ph1.sh:82`), imported `APOS/embed.py:157-160` (md5 1edee49d) | not copied (`formula-A-sem-ph1.sh:67-72`), not imported | copied (`formula-B-pos-ph1.sh:84`), imported `BPOS/embed.py:181-184` (1edee49d) | not copied, not imported |
| Runner key set / dates | V2, Aug 5–11 (`shared_environment.md` §5) | V2 | V2 | V2 |

## 2. Main matrix

| Aspect | Delta Ordering in Positional (Legendre) Space | Delta Ordering Semantic Space | Normalized Delta Ordering in Positional (Legendre) Space | Normalized Delta Ordering in Semantic Space |
|---|---|---|---|---|
| Reference tensor Z | **P** (Legendre, 5000-point table sliced `[:L]`, ÷√512; `APOS/legendre_embedding.py:31-35,51,58,62,66,88`), detached `APOS/embed.py:171` | **V** = TokenEmbedding output `ASEM/embed.py:240` | **P** (same file, same values), detached `BPOS/embed.py:206` | **V** `BSEM/embed.py:253` |
| Ordering formula (exact) | δ_i = P_i − P_{i−1} (i ≥ 1) `APOS/embed.py:173`; O_i = δ_i / (p̄ + ε) `:181` | Δ_i = V_i − V_{i−1} (i ≥ 1) `ASEM/embed.py:250`; O_i = Δ_i (no division) | δ_i = μ_P − P_i, μ_P = mean_L(P) `BPOS/embed.py:209,212`; O_i = δ_i / (p̄ + ε) `:220` | Δ_i = μ_V − V_i, μ_V = mean_L(V) `BSEM/embed.py:260,263`; O_i = Δ_i / (x̄ + ε) `:269` |
| δ_0 boundary rule | **δ_0 = 0** (`torch.zeros_like`, `APOS/embed.py:172`) | **Δ_0 = V_0** (not zero) `ASEM/embed.py:249` | none needed (mean over all L includes i) | none needed |
| Normalization | p̄ = mean over L of ‖P_i‖₂ (norm over D, mean over L) → [B,1,1] `APOS/embed.py:179`; ε = 1e-8 `:181` | **none** | p̄ identical formula `BPOS/embed.py:218`; ε = 1e-8 `:220` | x̄ = mean over L of ‖V_i‖₂ `BSEM/embed.py:266`; ε = 1e-8 `:269` |
| Normalizer value | constant per L (P is content-free). Not printed by this class; the same formula on the same table is printed by Normalized Delta Ordering in Positional space as p_bar = 0.1737 / 0.1576 / 0.1400 / 0.1260 for the four L values seen (`Order_formula_b_pos (1).ipynb` cells 5–6) | — | same p̄ values (printed, cells 5–6) | per sample, data-dependent; printed x_bar range 5.9311–33.237 (`Order_Forumla_B_sem.ipynb` cells 5–6) |
| Raw P also added | **yes** `APOS/embed.py:183` | **no** (`ASEM/embed.py:267`) | **yes** `BPOS/embed.py:239` | **no** (`BSEM/embed.py:288`) |
| Sinusoidal PE kept | no (class has no PE module, `APOS/embed.py:148-161`) | no (`ASEM/embed.py:212-228`) | no (`BPOS/embed.py:173-188`) | no (`BSEM/embed.py:225-241`) |
| Temporal T kept | yes `APOS/embed.py:166,183` | yes `ASEM/embed.py:243,267` | yes `BPOS/embed.py:201,239` | yes `BSEM/embed.py:256,288` |
| Detach / gradient through ordering | `leg.detach()` `APOS/embed.py:171`; redundant (P is a buffer, `legendre_embedding.py:35`); no gradient | **not detached**; gradient flows through Δ into TokenEmbedding | `leg.detach()` `BPOS/embed.py:206`; redundant; no gradient | **not detached**; gradient flows through μ_V, x̄ and Δ into TokenEmbedding (couples all positions) |
| Dropout | once on the full sum, p = 0.05 `APOS/embed.py:161,183` | once on the full sum `ASEM/embed.py:225,267` | once on the full sum `BPOS/embed.py:185,239` | once on the full sum `BSEM/embed.py:238,288` |
| Complexity of added op | O(B·L·D) (slice-difference, norm, mean) | O(B·L·D) | O(B·L·D) | O(B·L·D) |
| Directional / order-sensitive | directional: backward difference of P (antisymmetric under reversal); content-free | directional: backward difference of V | **not directional**: reflection of P_i about the window mean | **not directional** |
| Permutation behaviour (permuting the input time steps) | ordering term is a fixed table of (i, L); unaffected by content permutation | not permutation-equivariant (depends on the neighbour V_{i−1}) | fixed table of (i, L); as a map on P rows it is permutation-equivariant | **permutation-equivariant in V**: μ_V and x̄ are permutation-invariant, so O(ΠV) = Π·O(V). Position information enters only through the k=3 circular conv producing V, the calendar features T and the decoder causal mask. The docstring claim "Order-sensitive: permuting the sequence changes every Δ_i because the global mean μ changes" (`BSEM/embed.py:204-205`) is false. |
| Data dependence | none | per sample | none | per sample |
| Attention changes | none: `attn.py`, `encoder.py`, `decoder.py` byte-identical to `Informer2020-original/models/` (9705590c / 6dfa9298 / 1b3e3c99, `_manifest.md` §5) | none: files dc8d2156 / 94d2fe5d / 9603e6ff differ from the reference only in docstrings, comments and line wrapping (`diff -w` checked) | none: 000e3823 / cbc427c7 / 2c152e8c differ only in removed comments and wrapping (`diff -w` checked) | none: byte-identical to Delta Ordering Semantic Space's three files |
| Attention type | `--attn full` (`formula-A-pos-ph1.sh:121` per `config_matrix.md` §1) → FullAttention enc self / dec self (`APOS/model.py:36,42,61`); cross FullAttention (`:64`) | same structure (`ASEM/model.py:38`; formatting-only diff vs APOS) | same | same |
| Distance term | none | none | none | none |
| Learnable parameters introduced | none (`APOS/embed.py:144-145` docstring agrees; Legendre is a buffer) | none | none | none |
| Diagnostics | none | prints every 100 training steps, inside `torch.no_grad()` (`ASEM/embed.py:253-264`) | same pattern (`BPOS/embed.py:223-236`) | same pattern (`BSEM/embed.py:272-285`) |
| **Effective embedding formula** (simplified from code) | E_i = Dropout(V_i + T_i + P_i + (P_i − P_{i−1})/(p̄+ε)), E_0 = Dropout(V_0 + T_0 + P_0) | E_i = Dropout(2V_i − V_{i−1} + T_i), E_0 = Dropout(2V_0 + T_0) | E_i = Dropout(V_i + T_i + (1 − 1/(p̄+ε))·P_i + μ_P/(p̄+ε)); with printed p̄ = 0.1737 (L = 96) the coefficient on P_i is ≈ −4.76 | E_i = Dropout((1 − 1/(x̄+ε))·V_i + μ_V/(x̄+ε) + T_i) |

Derived notes (code-based, not executed):

- Both positional variants add a fixed, content-free table to X + T: (P + ΔP/p̄) and ((1 − 1/p̄)P + μ_P/p̄). The ordering term in the Normalized positional variant is therefore an affine reparameterization of the same Legendre table; it computes no delta despite the name.
- Delta Ordering Semantic Space: for i ≥ 1, 2V_i − V_{i−1} is a fixed linear combination of two shifted outputs of the same k=3 conv, i.e. still a shift-equivariant convolution of x with no absolute position code. On the decoder input (48 real steps then zeros, `Informer2020-original/exp/exp_informer.py:269-273`) V_j equals the conv bias for 49 ≤ j ≤ L−2, so Δ_j = 0 for 50 ≤ j ≤ L−2 and Δ_{L−1} = w_2·x_0 (circular wrap).
- Normalized Delta Ordering in Semantic Space: on the decoder input, μ_V and x̄ include the placeholder rows, and every interior placeholder row embeds to the same conv bias, so they all receive the same V + O vector; only T distinguishes them before attention.
- The Legendre grid in both positional variants is the 5000-point sliced table (x_n = 2n/4999 − 1, `legendre_embedding.py:51,88`); for L = 96 it covers x ∈ [−1, −0.962]. Numerical accuracy of scipy degree ≤ 511 evaluation on the executed SciPy version: NOT ESTABLISHED FROM CODEBASE (the printed p̄ is consistent with the recurrence-based reconstruction reported in `formula_A.md` §2.1, which is weak supporting evidence only).

## 3. Pairwise comparisons

### 3.1 Delta Ordering in Positional (Legendre) Space vs Delta Ordering Semantic Space

| # | Difference | Evidence | Kind |
|---|---|---|---|
| 1 | Z: P vs V | `APOS/embed.py:171-173` vs `ASEM/embed.py:248-250` | **semantic (intended factor)** |
| 2 | Boundary: δ_0 = 0 vs Δ_0 = V_0 | `APOS/embed.py:172` vs `ASEM/embed.py:249` | **semantic** |
| 3 | Normalization ÷(p̄+ε) vs none | `APOS/embed.py:179-181` vs `ASEM/embed.py:267` | **semantic** |
| 4 | Raw P added vs not | `APOS/embed.py:183` vs `ASEM/embed.py:267` | **semantic** |
| 5 | Gradient through ordering: none vs into TokenEmbedding | follows from #1 | semantic consequence |
| 6 | Legendre module and copy | `APOS/embed.py:157-160`, `formula-A-pos-ph1.sh:82` | follows from #1/#4 |
| 7 | Diagnostic prints (sem only) | `ASEM/embed.py:253-264` | cosmetic (adds a host sync) |
| 8 | attn/encoder/decoder bytes | INF bytes vs reformatted | cosmetic |
| 9 | `model.py` | class/mode names and wrapping only | cosmetic |
| 10 | Scripts | `--pe_mode`, names, copy list | — |

**Verdict: MULTI-FACTOR** (4 semantic factors). Agrees with `formula_A.md` §3.

### 3.2 Normalized Delta Ordering in Positional (Legendre) Space vs Normalized Delta Ordering in Semantic Space

| # | Difference | Evidence | Kind |
|---|---|---|---|
| 1 | Z: P vs V | `BPOS/embed.py:206-212` vs `BSEM/embed.py:260-263` | **semantic (intended factor)** |
| 2 | Raw P added vs not | `BPOS/embed.py:239` vs `BSEM/embed.py:288` | **semantic** |
| 3 | Gradient through ordering: none vs full (through μ_V and x̄) | follows from #1 | semantic consequence |
| 4 | Normalizer: same formula on P vs on V (p̄ constant vs x̄ per sample) | `BPOS/embed.py:218` vs `BSEM/embed.py:266` | follows from #1 |
| 5 | Legendre module / copy | `BPOS/embed.py:181-184`, `formula-B-pos-ph1.sh:84` | follows from #2 |
| 6 | Diagnostic tag/text | `BPOS/embed.py:223-236` vs `BSEM/embed.py:272-285` | cosmetic |
| 7 | attn/encoder/decoder bytes | comment-stripped vs docstring-added | cosmetic |

**Verdict: MULTI-FACTOR** (reference space + Label presence). Agrees with `formula_B.md` §4.

### 3.3 Delta Ordering in Positional (Legendre) Space vs Normalized Delta Ordering in Positional (Legendre) Space

| # | Difference | Evidence | Kind |
|---|---|---|---|
| 1 | Ordering operator: P_i − P_{i−1} (δ_0 = 0) vs μ_P − P_i | `APOS/embed.py:172-173` vs `BPOS/embed.py:209-212` | **semantic (the factor)** |
| 2 | Normalizer p̄, ε, raw P added, T, dropout, detach | identical statements (`APOS/embed.py:171,179,181,183` vs `BPOS/embed.py:206,218,220,239`) | same |
| 3 | `legendre_embedding.py` | both 1edee49d | same |
| 4 | Diagnostic prints (B only) | `BPOS/embed.py:223-236` | cosmetic |
| 5 | attn/encoder/decoder | INF bytes vs comment-stripped | cosmetic |
| 6 | `model.py` | class/mode names only | cosmetic |
| 7 | Scripts | non-comment `diff` of ph1: only paths, RUN_ID and `--pe_mode` | — |

**Verdict: SINGLE-FACTOR.** The one changed operator bundles three properties (local vs global reference, directional vs reflective, explicit δ_0 boundary vs none). Both ordering terms are fixed functions of (i, L), so the pair compares two deterministic linear transforms of the same Legendre table added on top of P.

### 3.4 Delta Ordering Semantic Space vs Normalized Delta Ordering in Semantic Space

| # | Difference | Evidence | Kind |
|---|---|---|---|
| 1 | Ordering operator: V_i − V_{i−1} vs μ_V − V_i (sign and reference both change) | `ASEM/embed.py:248-250` vs `BSEM/embed.py:260-263` | **semantic (intended factor)** |
| 2 | Boundary: Δ_0 = V_0 vs none | `ASEM/embed.py:249` | **semantic** (part of the operator) |
| 3 | Normalization: none vs ÷(x̄+ε) | `ASEM/embed.py:267` vs `BSEM/embed.py:266-269` | **semantic** |
| 4 | Directional / permutation: non-equivariant vs equivariant | follows from #1 | consequence |
| 5 | attn/encoder/decoder | byte-identical (dc8d2156 / 94d2fe5d / 9603e6ff) | none |
| 6 | Helper classes in `embed.py` | identical apart from one docstring word (`diff -w` of lines 1-119) | cosmetic |
| 7 | Diagnostic text | — | cosmetic |
| 8 | Scripts | ph1 non-comment `diff`: paths, RUN_ID, `--pe_mode`, whitespace in `cp` lines | — |

**Verdict: MULTI-FACTOR** (operator + normalization). Agrees with `dossiers/Formula-B-sem.md:141,170`.

## 4. Cross-family relations visible only in code

- Normalized Delta Ordering in Positional (Legendre) Space and **Label + Order - Pre Attention** (`experiments/exp5_label_order`) compute the same kind of term on the same Legendre table (5000-point sliced, ÷√512; `exp5_label_order/models/legendre_embedding.py` is semantically identical to 1edee49d per `label_family.md` §2): a multiple of (P_i − P̄) added to X + T + P. Label + Order - Pre Attention uses coefficient +L/((L−1)·√512) ≈ +0.045 (`exp5_label_order/models/ordering_operator.py:50`, `embed.py:148`); the Normalized positional variant uses −1/(p̄+ε) ≈ −5.76 at L = 96. The two also ran under different runners (V0 Apr 5 vs V2 Aug 5–11, `shared_environment.md` §5).
- Both positional Formula variants are code-level "Label with Temporal Embedding + one fixed table": `E-96-3b-Label-Temporal-Controlled/models/embed.py:134-142` computes X + T + P with the same table values. Cross-runner and cross-date, so see `relationship_matrix.md` for comparability.

## 5. NOT ESTABLISHED FROM CODEBASE

- The exact `exp_informer.py` used (inferred E1, `849ad99`, from dates and Namespace keys, `shared_environment.md` §4.1, §5). All four `model.py` files reject the `decay_a=` keyword passed by the current runner (`APOS/model.py:13-18`; `Informer2020-original/exp/exp_informer.py:55`).
- Whether the concurrent Drive copies on Aug 5 (`dossiers/formula-A-sem.md:207-208`, `dossiers/Formula-A-pos.md:184`) affected any run. The printed class-specific tags and the `ValueError` on unknown `pe_mode` are consistent with each experiment's own `model.py`/`embed.py` having run.
- SciPy version and accuracy of high-degree Legendre evaluation.
- Rationale for the asymmetries (boundary, normalization, Label presence) between positional and semantic variants.
