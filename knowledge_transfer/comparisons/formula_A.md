# Formula A: positional vs semantic, derived from code

The two folders compared are `experiments/Formula-A-pos` (paper-facing name "Delta Ordering in Positional (Legendre) Space") and `experiments/formula-A-sem` (paper-facing name "Delta Ordering Semantic Space").

Every equation below is reconstructed from the executed embedding classes. The repository is the only authority. Full evidence is in `knowledge_transfer/dossiers/Formula-A-pos.md` and `knowledge_transfer/dossiers/formula-A-sem.md`.

## 1. Which code runs

| | Formula-A-pos | formula-A-sem |
|---|---|---|
| Script flag | `--pe_mode ordering_pos` | `--pe_mode delta_pos` |
| Selector | `Formula-A-pos/models/model.py:28-30` | `formula-A-sem/models/model.py:28-30` |
| Class (encoder **and** decoder) | `DataEmbedding_ordering_pos`, `Formula-A-pos/models/embed.py:117-183` | `DataEmbedding_delta_pos`, `formula-A-sem/models/embed.py:154-267` |
| Extra module | `legendre_embedding.py`, which is copied (`formula-A-pos-ph1.sh:82`) | none; nothing imports it |
| Unknown pe_mode | `ValueError`, no fallback | `ValueError`, no fallback |
| Execution evidence | Namespace shows `pe_mode='ordering_pos'`. Only this `model.py` in the repo accepts that value. | Namespace shows `pe_mode='delta_pos'`, and 308 `[DELTA_POS …]` diagnostic lines were printed by this class |

Both `model.py` files are AST-identical once the class and mode names are normalized. Neither accepts the `decay_a=` keyword that HEAD `Informer2020-original/exp/exp_informer.py:55` passes, so **both fail with `TypeError` against the current runner**. This is inferred from the signatures. The Aug 5 runs predate that runner change, which was introduced in commit `b2b73f5` on 2026-08-16.

## 2. Equations as executed

Notation:
- B = 32 is the batch size and D = 512 the model width.
- L = 96 for the encoder and L = 48 + pred_len for the decoder.
- j = 0..L−1 indexes positions.
- x ∈ ℝ^{B×L×7} is the standardized input. For the decoder it is the first 48 real steps followed by pred_len zeros (`exp_informer.py:269-273`).
- x_mark ∈ ℝ^{B×L×4} holds the timeF features.

Terms shared by both variants (AST-identical classes):
- X = TokenEmbedding(x) ∈ ℝ^{B×L×D}. This is a circular Conv1d with kernel 3, 7→512 channels and a bias: X_j = w_0x_{j−1} + w_1x_j + w_2x_{j+1} + b, with indices mod L.
- T = TimeFeatureEmbedding(x_mark) = Linear(4→512) ∈ ℝ^{B×L×D}.
- Dropout p = 0.05 is applied once, to the full sum.
- The sinusoidal `PositionalEmbedding` is **not** used in either variant.

### 2.1 Formula A — positional space (`Formula-A-pos/models/embed.py:163-183`)

```
t_j      = 2j/4999 − 1                         (grid fixed by max_len=5000, first L rows used)
P_j,k    = L_k(t_j) / √512                     k = 0..511     P ∈ ℝ^{L×D}, broadcast to [B,L,D], buffer
δ_0      = 0
δ_j      = P_j − P_{j−1}                         j ≥ 1           (P detached; buffer anyway)
p̄_L      = (1/L) Σ_j ‖P_j‖₂                     shape [B,1,1], identical across b, constant per L
O^pos_j  = δ_j / (p̄_L + 1e-8)
E_j      = Dropout( X_j + T_j + P_j + O^pos_j )
```

Points to note:
- **The Label P is added as well as the Order term O.** This variant is therefore Label + Order.
- P + O^pos is a fixed table that depends only on (j, L). It receives no gradient.
- p̄ is about 0.17 for L = 96 and about 0.13 for L = 384. These values come from my own pure-Python recurrence reconstruction and assume scipy evaluated the Legendre polynomials accurately. [Verifier note] They match the `p_bar` values printed at run time by Formula-B-pos (0.1737 / 0.1576 / 0.1400 / 0.1260 for L = 96 / 144 / 240 / 384), which uses the byte-identical `legendre_embedding.py` and the same p̄ formula.

### 2.2 Formula A — semantic space (`formula-A-sem/models/embed.py:230-267`)

```
Δ_0      = X_0                                   (NOT zero)
Δ_j      = X_j − X_{j−1}                         j ≥ 1           (not detached; gradient flows to TokenEmbedding)
(no normalization)
E_j      = Dropout( X_j + Δ_j + T_j )
         = Dropout( 2X_j − X_{j−1} + T_j )        j ≥ 1
         = Dropout( 2X_0 + T_0 )                  j = 0
```

**Equivalent form (derived from the code).** For j ≥ 1:

2X_j − X_{j−1} = −w_0x_{j−2} + (2w_0−w_1)x_{j−1} + (2w_1−w_2)x_j + 2w_2x_{j+1} + b

This is a constrained 4-tap convolution of x. It is shift-equivariant, so it carries **no absolute position information**. Position information arises only from:
- the j = 0 boundary;
- the circular wrap;
- the decoder causal mask;
- the calendar features T.

**Decoder boundary.** Positions 0..47 hold real values and positions 48..L−1 are zeros. As a result:
- Δ_48 and Δ_49 are non-zero.
- **Δ_j = 0 for 50 ≤ j ≤ L−2.** The ordering signal vanishes over the forecast segment.
- Δ_{L−1} = w_2x_0 is a spurious value caused by the circular wrap.

In Formula-A-pos the delta is content-free and has no boundary at decoder position 48.

### 2.3 Injection point

In both variants the extra term is injected in the same place: the additive embedding sum, before the first encoder or decoder layer. It replaces the sinusoidal PE slot.
- Encoder: `model.py:81` (pos) and `:79` (sem).
- Decoder: `model.py:84` (pos) and `:82` (sem).

Attention is unmodified in both. Formula-A-pos's `attn.py`, `encoder.py` and `decoder.py` are byte-identical to `Informer2020-original/models/`. formula-A-sem's copies differ only cosmetically and are AST-equal to Informer2020-original's and to Formula-B-sem's. Neither variant adds a distance term.

## 3. Positional vs semantic: every code difference

| # | Aspect | Formula-A-pos | formula-A-sem | Semantic or cosmetic |
|---|---|---|---|---|
| 1 | Reference tensor Z for the delta | Legendre P (fixed buffer) | X = TokenEmbedding(x) (learned, input-dependent) | semantic — the intended factor |
| 2 | Boundary at j=0 | δ_0 = 0 | Δ_0 = X_0, so E_0 contains 2X_0 | **semantic, confound** |
| 3 | Normalization | ÷ (p̄_L + 1e-8), mean row-L2 over L | none | **semantic, confound** |
| 4 | Label term P_j in the sum | added | absent | **semantic, confound** |
| 5 | Gradient through the ordering term | none (constant) | flows into TokenEmbedding | follows from #1 |
| 6 | Content dependence | identical for every sample | per-sample | follows from #1 |
| 7 | Decoder label/zero boundary | no effect on the delta | Δ = 0 over the forecast segment, plus a wrap artefact | follows from #1 |
| 8 | Diagnostics | none | prints every 100 training steps (`embed.py:252-264`), numerically inert | cosmetic (adds a GPU sync) |
| 9 | Extra module and init cost | `legendre_embedding.py` with scipy Legendre evaluation, 512 polynomials × 5000 points, done twice (encoder and decoder) | none | cosmetic for the math |
| 10 | Shared classes in embed.py (TokenEmbedding, TimeFeatureEmbedding, …) | — | AST-equal to pos | cosmetic (docstrings, wrapping) |
| 11 | `model.py` | — | AST-equal after renaming the class and mode | cosmetic |
| 12 | attn / encoder / decoder | Informer2020-original bytes | reformatted, AST-equal | cosmetic |
| 13 | Script CLI | — | identical except `--pe_mode` | — |
| 14 | Copy list | also copies `legendre_embedding.py` | does not | not needed by sem |

**Verdict.** pos vs sem is **not a single-factor comparison**. Besides the reference space (#1), three further code factors change at once: the boundary condition (#2), normalization (#3) and the presence of the Label term (#4). A clean single-factor semantic mirror of Formula-A-pos would compute X + T + P + (X_j − X_{j−1})/(x̄ + 1e-8) with δ_0 = 0.

The shared tree's unused `Informer2020-original/models/embed.py:117-172`, `DataEmbedding_ordering_sem`, is close to that mirror (δ_0 = 0, ÷ mean‖X_j‖, ε = 1e-8) but still lacks P. It is **not** what formula-A-sem executed. Why the experiment uses `DataEmbedding_delta_pos` instead: NOT ESTABLISHED FROM CODEBASE.

Documentation inconsistency: `formula-A-sem/README.md:131,474-477` describes Formula-A-pos as `X + Δ(P) + T` with pe_mode `delta_pos`. The code has `X + T + P + ΔP/p̄` with pe_mode `ordering_pos`.

## 4. Results side by side

All values below are copied verbatim from the two notebooks:
- `Formula-A-pos/Ordering_Formula_A_Pos.ipynb`, cells 5 and 6
- `formula-A-sem/Order_Formula_A_sem.ipynb`, cells 5 and 6

How to read them:
- Each Phase 1 value is a single run.
- Each Phase 2 value is the computed mean over 3 runs labelled seed 2021/2022/2023. The runner applies **no seeding**, so these are unseeded replicates. The arithmetic for every mean is in the dossiers.
- The two experiments differ in more than one factor (see §3), so these numbers are not a single-factor comparison.

| pred_len | Phase 1 pos MSE / MAE | Phase 1 sem MSE / MAE | Phase 2 mean pos MSE / MAE | Phase 2 mean sem MSE / MAE |
|---|---|---|---|---|
| 48 | — | — | 0.8589694499969483 / 0.7342627644538880 | 0.8385358850161234 / 0.7179472446441650 |
| 96 | 0.8909913301467896 / 0.7516491413116455 | 0.853510856628418 / 0.7282997369766235 | 0.8116748531659444 / 0.7080020308494568 | 0.8493688901265462 / 0.7256511847178141 |
| 192 | 0.8714473843574524 / 0.74016934633255 | 0.9195334911346436 / 0.7540802955627441 | 0.9325372576713562 / 0.7655731439590454 | 0.8862108985582987 / 0.7490043640136719 |
| 336 | — | — | 1.1142313877741496 / 0.8557026982307434 | 0.9258222579956055 / 0.7725406487782796 |

Absent: pred_len 24 and 720 in both experiments; Phase 1 runs at 48 and 336.

## 5. Not established from the codebase

- The exact `exp_informer.py` executed. It was most likely the `849ad99` version, which passes `pe_mode` positionally.
- The scipy version on Colab and how accurate its high-degree Legendre evaluation was.
- The rationale for the asymmetries in boundary, normalization and Label between pos and sem.
- Whether the concurrent Drive copies at 12:46:16 UTC on Aug 5 affected anything. The evidence says they did not affect sem's runs; the mechanism is unknown. Likewise Formula-B-sem's copies (banners 13:06:57 and 13:14:40 UTC) fall inside A-pos Phase 2, whose runs 9–12 still completed with `ordering_pos`. Overlaps are inferred from printed `date` output; a shared physical Drive is not established.
