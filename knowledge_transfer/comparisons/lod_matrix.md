# LOD family matrix (7 experiments), verified against source

Scope: the seven Label / Order / Distance experiments. Every cell was re-checked against the experiment's own `models/*.py` (the files each `.sh` copies over `Informer2020-original/models/`, `knowledge_transfer/shared_environment.md` §12.1). Dossiers and the earlier comparison notes (`label_family.md`, `label_order_family.md`, `full_lod_family.md`) were used as leads only. Nothing was executed. No result numbers appear here; results live in the dossiers.

**Path prefixes used in citations**

| Prefix | Folder | Paper-facing name |
|---|---|---|
| `E2/` | `experiments/exp2_full_paper/models/` | Label, Order, and Distance |
| `E3/` | `experiments/exp3_label_only/models/` | Label only (excluding Temporal Embedding) |
| `E3B/` | `experiments/E-96-3b-Label-Temporal-Controlled/models/` | Label with Temporal Embedding |
| `E5/` | `experiments/exp5_label_order/models/` | Label + Order - Pre Attention |
| `E5B/` | `experiments/exp5b_label_order_clean_delta_MV/models/` | Label + Order (Decoupled Value Delta) |
| `E6POST/` | `experiments/exp6_lod_post/models/` | Full LOD (Distance Post-Softmax) |
| `E6PRE/` | `experiments/exp6_lod_pre/models/` | Full LOD (Distance Pre-Softmax) |
| `INF/` | `Informer2020-original/` | shared runner |

Notation: X = `TokenEmbedding(x)` (Conv1d 7→512, k=3, circular padding, with bias; e.g. `E2/embed.py:30-31`); T = `TimeFeatureEmbedding(x_mark)` (Linear 4→512 for `embed='timeF'`, `freq='h'`); P = Legendre label; D = 512; L = sequence length seen by that embedding (encoder 96; decoder 48 + pred_len).

**Shared, byte-identical files** (md5 from `_manifest.md` §5, re-checked): `model.py` 28546fe6, `attn.py` 9705590c, `encoder.py` a90d3931, `decoder.py` e2173c2e are shared by Label, Order, and Distance / Label only / Label with Temporal Embedding / Label + Order - Pre Attention. For those four, the only per-experiment files are `embed.py`, `legendre_embedding.py` and (for two of them) an operator file.

---

## 1. Embedding composition

| Experiment | Embedding forward (encoder) | Value embedding X kept | Temporal T kept | Sinusoidal PE kept | Decoder embedding |
|---|---|---|---|---|---|
| Label, Order, and Distance | Dropout(X + T + P + O_D/√D) `E2/embed.py:142-162` | yes `E2/embed.py:142` | yes `E2/embed.py:145,159` | **no**; module built but never added `E2/embed.py:102` | same class `E2/model.py:24` |
| Label only (excluding Temporal Embedding) | Dropout(X + P) `E3/embed.py:130-137` | yes `E3/embed.py:130` | **no**; Linear built but never called `E3/embed.py:102` | **no**; built, unused `E3/embed.py:101` | same class `E3/model.py:24` |
| Label with Temporal Embedding | Dropout(X + T + P) `E3B/embed.py:134-142` | yes `E3B/embed.py:134` | yes `E3B/embed.py:135,139` | **no**; not built (comment `E3B/embed.py:119-120`) | same class `E3B/model.py:24` |
| Label + Order - Pre Attention | Dropout(X + T + P + O/√D) `E5/embed.py:135-154` | yes `E5/embed.py:135` | yes `E5/embed.py:136,151` | **no**; built, unused `E5/embed.py:99` | same class `E5/model.py:24` (so the decoder also gets O) |
| Label + Order (Decoupled Value Delta) | returns (Dropout(X + T + P), δ) `E5B/embed.py:138-159` | yes `E5B/embed.py:138` | yes `E5B/embed.py:147,153` | **no**; built, unused `E5B/embed.py:100` | **different class** `DataEmbeddingDecoder` = Dropout(X + T + P), no δ `E5B/model.py:25-26`, `E5B/embed.py:162-198` (PE built, unused `:170`) |
| Full LOD (Distance Post-Softmax) | returns (Dropout(X + T + P), δ) `E6POST/embed.py:106-127` | yes `:108` | yes `:116,122` | **no**; not built `E6POST/embed.py:101-104` | same class, δ returned and used `E6POST/model.py:25,80-81` |
| Full LOD (Distance Pre-Softmax) | returns (Dropout(X + T + P), **Dropout(δ)**) `E6PRE/embed.py:106-128` | yes | yes | **no**; not built | same class `E6PRE/model.py:25,80-81` |

None of the seven adds the sinusoidal PE. "Unused" modules hold only a non-trainable buffer (`PositionalEmbedding`) or, in Label only, an untouched `nn.Linear` that receives no gradient; they have no effect on the forward pass.

## 2. Label (Legendre P)

| Experiment | Legendre implementation (exact variant) | Grid for length L | Scaling | Trainable? | Label injection point |
|---|---|---|---|---|---|
| Label, Order, and Distance | `E2/legendre_embedding.py` (md5 ffad6f01): table for **max_len = 5000** built once (`:31`), `scipy.special.legendre(k)` poly1d in float64 (`:4,58-62`), cast to float32 (`:65`), buffer (`:34`), **rows sliced `[:L]`** (`:94`) | x_n = 2n/4999 − 1, n < L (`:52`) → L=96 covers x ∈ [−1, −0.962] | ÷√512, `scaling=True` (`:69-70`; `E2/embed.py:114-118`) | no (buffer) | added in embedding sum `E2/embed.py:159` (Q, K, V and residual all see it) |
| Label only (excluding Temporal Embedding) | `E3/legendre_embedding.py` (1edee49d): same statements (`:31-35,51,58,62,66,88`) | same 5000-point sliced grid | ÷√512 (`:66`) | no | embedding sum `E3/embed.py:134` |
| Label with Temporal Embedding | `E3B/legendre_embedding.py` (a7f59f00) = 1edee49d + 2 trailing lines (`diff`) | same | ÷√512 (`:66`) | no | embedding sum `E3B/embed.py:139` |
| Label + Order - Pre Attention | `E5/legendre_embedding.py` = **byte-identical to Label, Order, and Distance** (ffad6f01; `diff` rc=0) | same | ÷√512 | no | embedding sum `E5/embed.py:151` |
| Label + Order (Decoupled Value Delta) | `E5B/legendre_embedding.py` (d93fab8e): same statements as ffad6f01 (`:36,39,59,65-72,76-77,101`); only comments/docstrings/self-test differ | same 5000-point sliced grid | ÷√512 (`:76-77`) | no | **combined stream only**: Q/K and residual (`E5B/embed.py:153`); not in encoder self-attn V (V = δ) |
| Full LOD (Distance Post-Softmax) | `E6POST/legendre_embedding.py` (4ff24932): **per-length**, recomputed every forward, **three-term recurrence in float32 on device** (`:18-27`), no buffer, `max_len` ignored (`:5-8`) | x_n = 2n/(L−1) − 1 (`:18`) → spans the **full [−1, 1] for every L**; encoder and decoder grids differ | ÷ d_model**0.5 (`:29-30`) | no (no parameters) | combined stream only `E6POST/embed.py:122` |
| Full LOD (Distance Pre-Softmax) | `E6PRE/legendre_embedding.py` (4a500989): same algorithm (`diff`: comments and `math.sqrt` vs `**0.5` only) | per-length, full [−1, 1] | ÷ `math.sqrt(d_model)` (`:29`) | no | combined stream only `E6PRE/embed.py:122` |

Two Label variants exist in this family: the **5000-point sliced scipy table** (five experiments) and the **per-length recurrence grid** (both Full LOD experiments). Their values differ for every L. Whether scipy's poly1d evaluation of degrees up to 511 was numerically accurate on the executed SciPy version: NOT ESTABLISHED FROM CODEBASE (no SciPy version is recorded; `INF/requirements.txt` is not installed by any notebook, `shared_environment.md` §16).

Import path for P: Label, Order, and Distance / Label only / Label + Order - Pre Attention / Label + Order (Decoupled Value Delta) insert their own directory on `sys.path` and import inside `__init__` (`E2/embed.py:107-110`, `E3/embed.py:106-109`, `E5/embed.py:104-109`, `E5B/embed.py:105-108`). Label with Temporal Embedding and both Full LOD experiments use a top-level `from legendre_embedding import …` (`E3B/embed.py:5`, `E6POST/embed.py:4`, `E6PRE/embed.py:4`), which the repo scripts resolve via `PYTHONPATH` (`E-96-3b-…/exp3b_phase1.sh:119`) or a root-level copy (`exp6_lod_post_phase1.sh:95-96`). Because the Label with Temporal Embedding phase-1 script that ran (`exp3b.sh`) is not in the repo (`shared_environment.md` §14), which `legendre_embedding.py` it resolved is NOT ESTABLISHED FROM CODEBASE (all 5000-table copies in the repo are semantically identical, so any of them would give the same P).

## 3. Order

| Experiment | Order operation (exact formula from code) | Input tensor | Injection point | Layers / decoder | Scaling | Dropout on order signal |
|---|---|---|---|---|---|---|
| Label, Order, and Distance | **merged with Distance**: O_D,i = Σ_{j≠i} α_ij · w_ij · (P_i − P_j) `E2/distance_operator.py:43-75` (computed as P_i·ΣW − W·P, `:71-75`) | **P** (`E2/embed.py:155`) | added to the input sum `E2/embed.py:159` | encoder and decoder embeddings (each over its own L); then all layers via the residual stream | × 1/√512 `E2/embed.py:127,156` | yes (inside the sum, `E2/embed.py:162`) |
| Label only | none | — | — | — | — | — |
| Label with Temporal Embedding | none | — | — | — | — | — |
| Label + Order - Pre Attention | O_i = (1/(L−1)) Σ_{j≠i} (P_i − P_j) `E5/ordering_operator.py:39-50` ⇒ algebraically O_i = (L/(L−1))·(P_i − P̄) (P̄ = mean over all L rows). The diagonal mask (`:44-46`) is a no-op because P_i − P_i = 0 | **P** (`E5/embed.py:145`) | added to the input sum `E5/embed.py:151` | encoder and decoder (same class); all layers via residual | ÷√512 `E5/embed.py:148` | yes `E5/embed.py:154` |
| Label + Order (Decoupled Value Delta) | δ_i = X_i − X_{i−1}, δ_0 = 0 (`torch.roll` then zero row 0) `E5B/embed.py:142-144` | **X** (value embedding) | **V input of encoder self-attention only** `E5B/encoder.py:48-54` → `E5B/attn.py:229-230` | encoder layer 1 (raw δ) and layer 2 (`ConvLayer(δ)`, the same ConvLayer instance as the hidden state, `E5B/encoder.py:82-88`); **no decoder order** (`E5B/model.py:83-84`) | none | **no** (δ returned outside dropout, `E5B/embed.py:156-159`) |
| Full LOD (Distance Post-Softmax) | δ_i = X_i − X_{i−1}, δ_0 = 0 `E6POST/embed.py:112-113` | **X** | V input of encoder self-attention (`E6POST/encoder.py:43-47`, `E6POST/attn.py:171-172`) **and decoder self-attention** (`E6POST/decoder.py:21-25`); not cross-attention (`:28-32`) | enc l1 raw δ, enc l2 `ConvLayer(δ)` (`E6POST/encoder.py:71-76`), decoder self-attn with decoder δ | none | **no** `E6POST/embed.py:127` |
| Full LOD (Distance Pre-Softmax) | same δ `E6PRE/embed.py:112-113` | **X** | same as post (`E6PRE/encoder.py` byte-identical fe92dbaf; `E6PRE/decoder.py:21-25`) | same | none | **yes** `E6PRE/embed.py:128` |

Derived consequences (from the code above; no execution):

- In Label, Order, and Distance and Label + Order - Pre Attention, the order term is a function of P only. P is identical for every sample (`E2/legendre_embedding.py:97`, `.expand`), so the term is a **fixed, non-learnable, content-independent table per L**. In Label + Order - Pre Attention it is exactly an affine copy of P: positional term = (1 + c)·P_i − c·P̄ with c = L/((L−1)·√512) ≈ 0.0447 for L = 96. It carries no directional (predecessor/successor) information beyond P itself.
- In Label + Order (Decoupled Value Delta) and both Full LOD experiments, δ is data-dependent and receives gradient through `value_projection`.
- Decoder δ (Full LOD only): the decoder input is 48 real steps followed by `pred_len` zeros (`INF/exp/exp_informer.py:269-273`). With a k=3 circular conv, X_j equals the conv bias for 49 ≤ j ≤ L−2, so **δ_j = 0 for 50 ≤ j ≤ L−2**; δ_48, δ_49 are non-zero and δ_{L−1} = w_2·x_0 is a circular-wrap artefact. Over the forecast segment the decoder self-attention V is therefore only the `value_projection` bias, except at those three positions.
- The shared ConvLayer applied to δ (Decoupled Value Delta and Full LOD) also updates the ConvLayer's `BatchNorm1d` running statistics with δ batches (`E5B/encoder.py:14,83-86`; `E6POST/encoder.py:14,72-74`).

## 4. Distance

| Experiment | Distance operation (formula) | Location | enc self | dec self | cross | Renormalization | α value(s) actually set |
|---|---|---|---|---|---|---|---|
| Label, Order, and Distance | α_ij = 1/(1+|i−j|^a) (`E2/distance_operator.py:44-47`) × w_ij = 1/(1 + ‖P_i − P_j‖₁) (`:51-59`, `torch.cdist p=1`), diagonal zeroed (`:65-66`), applied to P_i − P_j (see §3) | **embedding operator** (before attention) | none | none | none | **none**: Σ_j W_ij is not normalized (`:71`) | a = 1.0 hard-coded `E2/embed.py:121-124`; the repo scripts `sed` it (`exp2_phase1.sh:70`), but those scripts did not produce the printed runs. Phase 1 printed "decay_a = 1.0 (fixed), distance = L1" (`exp2.ipynb` cell 5); Phase 2 value NOT ESTABLISHED FROM CODEBASE |
| Label only | none | — | — | — | — | — | — |
| Label with Temporal Embedding | none | — | — | — | — | — | — |
| Label + Order - Pre Attention | none (uniform 1/(L−1) weights, no α) | — | — | — | — | (the 1/(L−1) is an Order normalization) | — |
| Label + Order (Decoupled Value Delta) | none; FullAttention is unchanged apart from docstrings (`E5B/attn.py:53-66`) | — | — | — | — | — | — |
| Full LOD (Distance Post-Softmax) | A = Dropout(softmax(scale·mask(QKᵀ))) then **A ← A ⊙ α**, α_ij = 1/(1+|i−j|^a) `E6POST/attn.py:25-46` | **attention probabilities** | a = `--decay_a` `E6POST/model.py:32-33` | **a = 1.0 always** (constructed without `decay_a`, `E6POST/model.py:52`; default `E6POST/attn.py:11`) | a = `--decay_a` `E6POST/model.py:54-55` | **none**: rows sum to Σ_j α_ij A_ij < 1; dropout is applied before α (`:34,46`) | from CLI (`exp6_lod_post_phase1.sh:112,164`): ph1 {0.5, 1.0, 2.0}; ph2 0.5 (`exp6_lod_post_ph2.sh:148`); Namespace shows `decay_a` (`EXP_6_LOD_POST.ipynb` cells 4, 6 per `config_matrix.md` §1) |
| Full LOD (Distance Pre-Softmax) | scores ← (QKᵀ) ⊙ α **before** mask and softmax; A = Dropout(softmax(scale·scores)) `E6PRE/attn.py:25-46` | **attention logits** (multiplicative, not additive) | a = `--decay_a` (`E6PRE/model.py:32-33`) | **a = 1.0 always** (`E6PRE/model.py:52`) | a = `--decay_a` (`E6PRE/model.py:54-55`) | softmax renormalizes (rows sum to 1 before dropout) | ph1 {0.5, 1.0, 2.0}; ph2 2.0 and 0.5 (`exp6_lod_pre_phase2_a2.0.sh:150`, `…_a0.5.sh:150`) |

Cross-attention index alignment (Full LOD): `dist_matrix = |q_idx − k_idx|` over raw array indices (`E6POST/attn.py:38-40`, `E6PRE/attn.py:29-31`). Queries index the decoder sequence [0, 48+pred_len); keys index the **distilled** encoder output, length 48 after `ConvLayer`'s MaxPool stride 2 (`E6POST/encoder.py:16`, distil=True in every printed Namespace, `shared_environment.md` §5). These index sets are not time-aligned. Encoder layer 2 likewise measures |i−j| on the half-resolution sequence.

## 5. Attention, Q/K/V sources, parameters

| Experiment | Attention type (enc self / dec self / cross) | Q/K source | V source | Learnable parameters introduced |
|---|---|---|---|---|
| Label, Order, and Distance | Full / Full / Full: `--attn full` (`exp2_phase1.sh` per `config_matrix.md` §1; printed `atfull`) selects FullAttention `E2/model.py:26,31,50`; cross always FullAttention `:52` | hidden state (layer 1 = embedding output) `E2/model.py:69-73` | hidden state (standard) | none (P buffer; operator parameter-free `E2/distance_operator.py:25-28`) |
| Label only | Full / Full / Full (same `model.py`) | hidden state | hidden state | none (`E3/legendre_embedding.py:35` buffer) |
| Label with Temporal Embedding | Full / Full / Full (same `model.py`) | hidden state | hidden state | none |
| Label + Order - Pre Attention | Full / Full / Full (same `model.py`) | hidden state (contains O) | hidden state (contains O) | none (`E5/ordering_operator.py:22-23`, no parameters) |
| Label + Order (Decoupled Value Delta) | Full / Full / Full `E5B/model.py:28,33,52,54` | hidden state; layer 1 = Dropout(X+T+P) | **enc self: W_v·δ (l1), W_v·ConvLayer(δ) (l2)**, never the hidden state `E5B/attn.py:229-230`; dec self and cross: hidden state / `enc_out` (fallback `:231-232`) | none (δ reuses the existing `value_projection`) |
| Full LOD (Distance Post-Softmax) | Full / Full / Full `E6POST/model.py:27,32,52,54` | hidden state; layer 1 = Dropout(X+T+P) | **enc self and dec self: W_v·δ** (`E6POST/attn.py:171-172`); cross: `enc_out` (`E6POST/decoder.py:28-32`) | none (α constant; Legendre parameter-free) |
| Full LOD (Distance Pre-Softmax) | Full / Full / Full (same structure) | same | same; δ dropped out in training | none |

ProbAttention is present in every `attn.py` but never selected, because every LOD script passes `--attn full` (`config_matrix.md` §1, verified at `exp6_lod_post_phase1.sh:142`, `exp3b_phase1.sh:128`).

## 6. Complexity of the added operations (from the code)

| Experiment | Added cost |
|---|---|
| Label, Order, and Distance | `cdist` [B,L,L] + `bmm` (`E2/distance_operator.py:52,73`): O(B·L²·D), no [B,L,L,D] tensor |
| Label + Order - Pre Attention | explicit [B,L,L,D] tensor `delta_x` (`E5/ordering_operator.py:39-41`) plus a masked copy (`:46`): O(B·L²·D) memory |
| Label + Order (Decoupled Value Delta), Full LOD ×2 | δ: O(B·L·D); Full LOD adds an [L,S] α matrix per attention call; Full LOD also re-evaluates the Legendre recurrence (D−2 steps over L) every forward |
| Label only, Label with Temporal Embedding | table slice only |

---

## 7. Pairwise comparisons

"Semantic" = changes the forward pass or training; "cosmetic" = comments, docstrings, unused modules, import plumbing. The verdict counts semantic code factors only, then notes run-configuration differences separately.

### 7.1 Label only (excluding Temporal Embedding) vs Label with Temporal Embedding

| # | Difference | Evidence | Kind |
|---|---|---|---|
| 1 | T added to the sum | `E3/embed.py:134` vs `E3B/embed.py:135,139` | **semantic (the factor)** |
| 2 | Sinusoidal module built-unused vs not built | `E3/embed.py:101` vs `E3B/embed.py:119-120` | cosmetic (buffer only) |
| 3 | Legendre import inside `__init__` vs top-level | `E3/embed.py:106-109` vs `E3B/embed.py:5` | plumbing |
| 4 | `legendre_embedding.py` 1edee49d vs a7f59f00 | 2 appended lines | cosmetic |
| 5 | `model.py`, `attn.py`, `encoder.py`, `decoder.py` | identical md5 | none |

Run config: both V0 runner (Apr 5, `shared_environment.md` §5); both executed scripts absent from the repo, and the repo scripts pass `--distil --mix` while all printed runs are `dtTrue_mxTrue` (`config_matrix.md` §5.1). Label only has phase 1 only (pred 96, 192; one run each); Label with Temporal Embedding has phase 1 and phase 2.

**Verdict: SINGLE-FACTOR** (in code).

### 7.2 Label with Temporal Embedding vs Label, Order, and Distance

| # | Difference | Evidence | Kind |
|---|---|---|---|
| 1 | + O_D/√512 = (Σ_j α_ij w_ij (P_i − P_j))/√512 added to the sum | `E2/embed.py:121-127,155-159`; `E2/distance_operator.py:43-75` | **semantic (the factor)** |
| 2 | Sinusoidal module built-unused | `E2/embed.py:102` | cosmetic |
| 3 | Import plumbing (`sys.path` inside `__init__`) | `E2/embed.py:107-111` | plumbing |
| 4 | Legendre file ffad6f01 vs a7f59f00 | comments + unused `verify_orthogonality`/`__main__` only | cosmetic |
| 5 | New module `distance_operator.py` | — | follows from #1 |

Run config: same runner key set (V0). Executed exp2 scripts differ from the repo (`config_matrix.md` §5.3). Phase-2 grids differ: Label, Order, and Distance {48, 96, 192}; Label with Temporal Embedding {48, 96, 192, 336}. α in Phase 2 of Label, Order, and Distance: NOT ESTABLISHED.

**Verdict: SINGLE-FACTOR in code**, but the one added term bundles "Order" and "Distance" (and α with w_ij) into a single fixed table (I + W̃/√512)·P that depends only on (i, L). The pair cannot separate O from D, and the added term carries no data dependence.

### 7.3 Label with Temporal Embedding vs Label + Order - Pre Attention

| # | Difference | Evidence | Kind |
|---|---|---|---|
| 1 | + O/√512, O_i = (L/(L−1))(P_i − P̄) | `E5/embed.py:117-118,145-151`; `E5/ordering_operator.py:39-50` | **semantic (the factor)** |
| 2 | Sinusoidal module built-unused | `E5/embed.py:99` | cosmetic |
| 3 | Import plumbing | `E5/embed.py:104-109` | plumbing |
| 4 | Legendre ffad6f01 vs a7f59f00 | semantically identical | cosmetic |
| 5 | New `ordering_operator.py`; [B,L,L,D] allocation | `E5/ordering_operator.py:39-46` | cost only |

Run config: both V0. Label + Order - Pre Attention's repo scripts match the run (9601 B both, `shared_environment.md` §14). Phase-2 grids: {48, 96, 192} vs {48, 96, 192, 336}.

**Verdict: SINGLE-FACTOR in code.** This resolves the open item in `label_order_family.md` §3 (marked NOT ESTABLISHED because the Label with Temporal Embedding files were not read; the same item in `dossiers/exp5_label_order.md` has since been annotated as resolved by a verifier, consistent with this finding): the two Legendre files are semantically identical and nothing else in the forward pass differs. The single factor is, however, a ≈4.5 % rescale of P plus a constant vector (§3), not a directional order signal.

### 7.4 Label + Order - Pre Attention vs Label, Order, and Distance (added pair)

Both files sets share `model.py`, `attn.py`, `encoder.py`, `decoder.py` and the **same** `legendre_embedding.py` (ffad6f01). Code-only `diff` of `embed.py` (comments/blank lines stripped) shows only the operator swap.

| # | Difference | Evidence | Kind |
|---|---|---|---|
| 1 | Pair weights: uniform 1/(L−1) vs α_ij·w_ij (index decay × L1 similarity in P space), unnormalized | `E5/ordering_operator.py:50` vs `E2/distance_operator.py:47,59,62,71` | **semantic (the factor)** |
| 2 | Memory pattern ([B,L,L,D] vs cdist/bmm) | as §6 | cost only |

Run config: same runner key set; Phase-2 grids **match** ({48, 96, 192} × 3 seed labels in both).

**Verdict: SINGLE-FACTOR** (one operator replaced). The replacement changes three weight properties at once (index decay, P-space similarity weight, removal of the 1/(L−1) normalization), so it is not a test of "adding Distance" alone.

### 7.5 Label with Temporal Embedding vs Label + Order (Decoupled Value Delta) (added pair)

| # | Difference | Evidence | Kind |
|---|---|---|---|
| 1 | Encoder self-attention V ← W_v·δ (l1) and W_v·ConvLayer(δ) (l2) instead of the hidden state | `E5B/encoder.py:48-54,82-88`; `E5B/attn.py:229-230` | **semantic (the factor)** |
| 2 | ConvLayer (and its BatchNorm running stats) also applied to δ | `E5B/encoder.py:83-86` | semantic, inseparable from #1 |
| 3 | Decoder embedding class renamed (`DataEmbeddingDecoder`) | `E5B/embed.py:187-198` computes the same X+T+P as `E3B/embed.py:134-142` | none |
| 4 | Sinusoidal module built-unused (enc and dec) | `E5B/embed.py:100,170` | cosmetic |
| 5 | `AttentionLayer` accepts unused `delta_queries`/`delta_keys` | `E5B/attn.py:202` | plumbing |
| 6 | Legendre d93fab8e vs a7f59f00 | semantically identical | cosmetic |

Run config: both V0. Decoupled Value Delta has phase 1 only (96, 192; one run each).

**Verdict: SINGLE-FACTOR (one mechanism)**, with the caveat that the mechanism removes the hidden state from V and inserts δ at the same time; those two effects cannot be separated by this pair.

### 7.6 Label + Order - Pre Attention vs Label + Order (Decoupled Value Delta)

| # | Difference | Evidence |
|---|---|---|
| 1 | Operator: mean-centred all-pairs (O ∝ P_i − P̄) vs lag-1 difference | `E5/ordering_operator.py:39-50` vs `E5B/embed.py:142-144` |
| 2 | Input tensor: P vs X | `E5/embed.py:145` vs `E5B/embed.py:142` |
| 3 | Injection: input sum (Q, K, V, residual) vs encoder self-attn V only | `E5/embed.py:151` vs `E5B/attn.py:229-230` |
| 4 | Encoder V decoupled from the hidden state at both layers | `E5B/encoder.py:82-88` |
| 5 | Decoder order: present vs absent | `E5/model.py:24` vs `E5B/model.py:25-26` |
| 6 | Scaling ÷√512 vs none | `E5/embed.py:148` vs `E5B/embed.py:142` |
| 7 | Dropout on order signal: yes vs no | `E5/embed.py:154` vs `E5B/embed.py:156-159` |
| 8 | Shared ConvLayer/BatchNorm on δ | `E5B/encoder.py:83-86` |
| 9 | Data dependence and gradient: none vs through `value_projection` | follows from #1-#2 |
| 10 | Q/K stream: X+T+P+O/√D vs X+T+P | `E5/embed.py:151` vs `E5B/embed.py:153` |

Run config: both V0; Pre Attention has phase 2 {48, 96, 192}; Decoupled Value Delta has none.

**Verdict: MULTI-FACTOR** (at least 8 semantic factors). Agrees with `label_order_family.md` §3.

### 7.7 Label + Order (Decoupled Value Delta) vs Full LOD (Distance Post-Softmax)

| # | Difference | Evidence | Kind |
|---|---|---|---|
| 1 | Post-softmax α in every FullAttention (enc/cross a = CLI; dec self a = 1.0) | `E6POST/attn.py:36-46`; `E6POST/model.py:32-33,52,54-55` | **semantic (intended)** |
| 2 | Legendre variant: 5000-point sliced scipy table vs per-length float32 recurrence over full [−1, 1] | `E5B/legendre_embedding.py:36,59,101` vs `E6POST/legendre_embedding.py:15-27` | **semantic** |
| 3 | Decoder self-attention V ← decoder δ (absent in Decoupled Value Delta) | `E6POST/model.py:80-81`, `E6POST/decoder.py:21-25` vs `E5B/model.py:83-84` | **semantic** |
| 4 | δ dropout: none in both | `E5B/embed.py:159`, `E6POST/embed.py:127` | same |
| 5 | Sinusoidal module built-unused vs not built | `E5B/embed.py:100,170` vs `E6POST/embed.py:101-104` | cosmetic |
| 6 | `Informer.__init__` gains `decay_a=1.0, **kwargs` | `E6POST/model.py:16` vs `E5B/model.py:12-16` | plumbing; forces a different runner |
| 7 | `EncoderStack` threads δ | `E6POST/encoder.py:95-101` | unused (`--model informer`) |
| 8 | Unused `delta_queries/keys` removed | `E5B/attn.py:202` vs `E6POST/attn.py:162` | plumbing |

Run config: Apr 5 V0 runner vs Aug 16 V2 runner (`shared_environment.md` §5); Decoupled Value Delta has no phase 2.

**Verdict: MULTI-FACTOR** (3 semantic factors). Agrees with `full_lod_family.md` §2.

### 7.8 Label + Order (Decoupled Value Delta) vs Full LOD (Distance Pre-Softmax)

Same list as 7.7 with #1 replaced by pre-softmax multiplicative α on logits (`E6PRE/attn.py:27-46`) and #4 changed: **δ is dropped out** in Pre-Softmax (`E6PRE/embed.py:128`). **Verdict: MULTI-FACTOR** (4 semantic factors).

### 7.9 Full LOD (Distance Pre-Softmax) vs Full LOD (Distance Post-Softmax)

| # | Difference | Evidence | Kind |
|---|---|---|---|
| 1 | α on logits before mask/softmax vs on probabilities after softmax | `E6PRE/attn.py:37-46` vs `E6POST/attn.py:27-46` | **semantic (intended)** |
| 2 | Normalization: rows sum to 1 vs sub-stochastic rows | follows from #1 | semantic, bundled with #1 |
| 3 | Dropout on δ: yes vs no | `E6PRE/embed.py:128` vs `E6POST/embed.py:127` | **semantic (confound)** |
| 4 | Legendre `math.sqrt` vs `** 0.5` | `E6PRE/legendre_embedding.py:29` vs `E6POST/…:30` | cosmetic |
| 5 | `model.py`, `decoder.py`, `__init__.py` | comment/whitespace only (`diff`) | cosmetic |
| 6 | `encoder.py` | byte-identical fe92dbaf | none |

Run config: identical CLI apart from α values; Phase 2 α: Pre has 2.0 and 0.5, Post has 0.5 only. Both arms leave decoder self-attention at a = 1.0. The two notebooks ran concurrently against the same Drive `models/` directory on 16 Aug (timeline reconstructed from notebook timestamps in `full_lod_family.md` §1; not re-verified in this pass); whether any run imported the other arm's code is NOT ESTABLISHED FROM CODEBASE.

**Verdict: MULTI-FACTOR** (placement-with-normalization + δ dropout). Agrees with `full_lod_family.md` §1.

### 7.10 Label, Order, and Distance vs Full LOD (Distance Post-Softmax)

| # | Difference | Evidence |
|---|---|---|
| 1 | Legendre variant (sliced 5000-table vs per-length recurrence) | `E2/legendre_embedding.py:31,52,94` vs `E6POST/legendre_embedding.py:15-27` |
| 2 | Order operator: fixed α·w-weighted all-pairs on P vs lag-1 δ on X | `E2/distance_operator.py:43-75` vs `E6POST/embed.py:112-113` |
| 3 | Order input: P vs X | `E2/embed.py:155` vs `E6POST/embed.py:112` |
| 4 | Order injection: input sum vs self-attention V only (enc + dec) | `E2/embed.py:159` vs `E6POST/attn.py:171-172`, `decoder.py:21-25` |
| 5 | Distance location: embedding operator vs attention probabilities | `E2/embed.py:155` vs `E6POST/attn.py:46` |
| 6 | Distance in attention layers: none vs enc self/cross (CLI a) + dec self (a = 1.0) | `E2/attn.py:23-31` vs `E6POST/model.py:32-33,52,54-55` |
| 7 | P-space similarity weight w_ij: present vs absent | `E2/distance_operator.py:51-59` |
| 8 | Self-attention V: hidden state vs δ | `E2/model.py:31,50` (standard) vs `E6POST/attn.py:171-172` |
| 9 | Dropout on order: yes vs no | `E2/embed.py:162` vs `E6POST/embed.py:127` |
| 10 | Encoder distillation also applied to δ | `E6POST/encoder.py:72-74` |
| 11 | Model signature / runner version (V0 vs V2) | `E2/model.py:12-16` vs `E6POST/model.py:16` |
| 12 | α: a = 1.0 hard-coded (phase-2 value not established) vs CLI-swept | `E2/embed.py:122` vs `exp6_lod_post_phase1.sh:112,164` |

Run config: Phase-2 grids {48, 96, 192} vs {48, 96, 192, 336}.

**Verdict: MULTI-FACTOR** (≥10 semantic factors). The two experiments share the letters L, O, D but implement each primitive differently.

### 7.11 Summary of verdicts

| Pair | Verdict |
|---|---|
| Label only vs Label with Temporal Embedding | **SINGLE-FACTOR** (+T) |
| Label with Temporal Embedding vs Label, Order, and Distance | **SINGLE-FACTOR** (+ fixed O_D table; O and D inseparable) |
| Label with Temporal Embedding vs Label + Order - Pre Attention | **SINGLE-FACTOR** (+ fixed affine P term) |
| Label + Order - Pre Attention vs Label, Order, and Distance | **SINGLE-FACTOR** (operator weights swapped; 3 weight properties change together) |
| Label with Temporal Embedding vs Label + Order (Decoupled Value Delta) | **SINGLE-FACTOR** (encoder V ← δ mechanism) |
| Label + Order - Pre Attention vs Label + Order (Decoupled Value Delta) | MULTI-FACTOR (≥8) |
| Label + Order (Decoupled Value Delta) vs Full LOD (Distance Post-Softmax) | MULTI-FACTOR (3) |
| Label + Order (Decoupled Value Delta) vs Full LOD (Distance Pre-Softmax) | MULTI-FACTOR (4) |
| Full LOD (Distance Pre-Softmax) vs Full LOD (Distance Post-Softmax) | MULTI-FACTOR (2) |
| Label, Order, and Distance vs Full LOD (Distance Post-Softmax) | MULTI-FACTOR (≥10) |

All "single-factor" verdicts are code-level only. No pair is seed-matched (no seeding anywhere, `shared_environment.md` §6), so every pair's run-to-run noise floor is NOT ESTABLISHED FROM CODEBASE beyond what the unseeded repeats in the dossiers show.

## 8. Is the family additive? (answer from code)

No. Reading the names as "Label with Temporal Embedding + O = Label + Order - Pre Attention; + D = Label, Order, and Distance; … Full LOD = Decoupled Value Delta + D" does not match the code:

- "Order" is three different operations: a fixed mean-centred copy of P (Pre Attention, `E5/ordering_operator.py:39-50`), a fixed decay-weighted Laplacian of P merged with Distance (Label, Order, and Distance, `E2/distance_operator.py:43-75`), and a data-dependent lag-1 difference of X routed into V (Decoupled Value Delta and both Full LOD, `E5B/embed.py:142-144`, `E6POST/embed.py:112-113`).
- "Distance" is two different operations: an embedding-level weighting of P differences (Label, Order, and Distance) and an attention-level multiplicative α (both Full LOD).
- "Label" is two different tensors: the 5000-point sliced table and the per-length grid (§2).
- Full LOD is not Decoupled Value Delta + Distance: it also changes the Label grid and adds δ to decoder self-attention (§7.7).

## 9. NOT ESTABLISHED FROM CODEBASE

- Executed scripts for Label only, Label with Temporal Embedding (phase 1) and Label, Order, and Distance (both phases), and therefore α in Phase 2 of Label, Order, and Distance.
- The runner (`main_informer.py`, `exp_informer.py`, data loader) used by the Apr-5 runs of the first five experiments (`shared_environment.md` §5).
- Numerical accuracy of scipy high-degree Legendre evaluation on the executed SciPy version.
- Whether concurrent Drive copies contaminated any Full LOD run.
- Why decoder self-attention keeps a = 1.0, why δ dropout differs between the Full LOD arms, and why the Legendre grid changed between Decoupled Value Delta and Full LOD (no rationale in code).
