# Label, Order, and Distance (`experiments/exp2_full_paper`)

Conventions
- `EXP2/` = `experiments/exp2_full_paper/`; `E3B/` = `experiments/E-96-3b-Label-Temporal-Controlled/`; `INF/` = `Informer2020-original/`.
- Files inspected: every file in `EXP2/` — `NOTE.md`, `README-E2.md`, `README-DEEP.md` (0 bytes, empty), `exp2_phase1.sh`, `exp2_phase2_alpha0.5.sh`, `exp2.ipynb` (code cells + outputs + markdown, parsed with `python3 -I`), `models/{__init__,attn,decoder,distance_operator,embed,encoder,legendre_embedding,model}.py`; `.DS_Store` only hashed. Plus git history of `EXP2/` (including `git show 00073ab:experiments/exp2_full_paper/models/distance_operator.py`), and the shared runner files listed in the exp3 dossier.
- Shared material (model.py / encoder / decoder / attn identical to exp3 & exp3b; runner incompatibility; no seeding; Legendre construction) is documented in `knowledge_transfer/dossiers/exp3_label_only.md` and restated only where needed.

---

## A. Identity

| Item | Value |
|---|---|
| Folder | `experiments/exp2_full_paper` |
| Paper-facing name | Label, Order, and Distance |
| Role | "Full LOD" embedding-side variant: value + temporal + Legendre label + a parameter-free "distance operator" applied to the Legendre label. No attention change. |
| Entry points actually executed (per notebook) | `exp2.ipynb` cell 5: `!bash experiments/exp2_full_paper/exp2_phase1.sh` (cell 2 output: `-rw------- 1 root root 7821 Apr  5 11:01 experiments/exp2_full_paper/exp2_phase1.sh`); cell 10: `!bash experiments/exp2_full_paper/exp2_phase2.sh`. |
| Script status | **`exp2_phase2.sh` is not in the folder, the tree, or git history.** The on-disk `exp2_phase1.sh` (7859 B) was added to git on 2026-08-16 (commit `663f97e`) and its content **does not match** the executed one: the executed run printed "Exp2 \| PHASE 1 — EXPLORATION … decay_a = 1.0 (fixed), distance = L1 … Total runs: 2" and run ids `exp2_lod_ph1_ETTh1_pred{96,192}_seed2021`, while the on-disk file is an alpha sweep {0.5,1.0,2.0} with 6 runs and ids `exp2_ph1_ETTh1_alpha${ALPHA}_…` (`EXP2/exp2_phase1.sh:42-48, 67-77`). `exp2_phase2_alpha0.5.sh` (added 2026-05-16, commit `12dddbf`) was **never invoked** by the notebook and has no outputs in this folder. |
| Model implementation executed | `EXP2/models/embed.py` (DataEmbedding), `legendre_embedding.py`, `distance_operator.py`, `model.py`, `encoder.py`, `decoder.py`, `attn.py`, `__init__.py` (on-disk scripts copy all with `cp -r "$EXP_DIR/models/"* ./models/`, `EXP2/exp2_phase1.sh:55`, `EXP2/exp2_phase2_alpha0.5.sh:25`). Executed scripts' cp lists: NOT ESTABLISHED FROM CODEBASE (output prints only "Files copied."). |
| Version caveat | `distance_operator.py` on disk (583cf34a, mtime 2026-05-16) was rewritten in commit `12dddbf` (2026-05-16) **after** the runs (2026-04-05). The first committed version (git `00073ab`, 2026-04-21) is the explicit [B,L,L,D] implementation. The two are mathematically equivalent for `distance_type='l1'` (see C4); which one ran: NOT ESTABLISHED FROM CODEBASE (inferred: not the on-disk one). All other `EXP2/models/*` files are unchanged since `00073ab` (git log). |
| Files differing from `INF/models` (current) | `embed.py` (1ca9330a), `legendre_embedding.py` (ffad6f01; shared with exp5_label_order), `model.py` (28546fe6), `distance_operator.py` (not present in INF), `encoder.py`/`decoder.py` cosmetic. `attn.py` identical (9705590c). |

Execution path: notebook → `exp2_phase1.sh` (executed version absent) / `exp2_phase2.sh` (absent) → cp models → `cd INF; python3 -u main_informer.py …` → `Exp_Informer._build_model` → `EXP2/models/model.py:12` `Informer` → `:23-24` `DataEmbedding` → `EXP2/models/embed.py:107-111` (`sys.path.insert`, `from legendre_embedding import …`, `from distance_operator import DistancePositionOperator`).

---

## B. Architectural reconstruction

Printed Namespace (`exp2.ipynb` cells 5 and 10, all 11 runs): identical to exp3 and exp3b apart from `pred_len`/`des` (`distil=True, mix=True, attn='full', embed='timeF', d_model=512, seq_len=96, label_len=48, dropout=0.05, lr=1e-4, batch 32, 6 epochs, patience 3`). No `decay_a`, `pe_mode`, or `seed` field.

1. Inputs: x [32,96,7]; x_mark [32,96,4]; decoder input [32,48+pred_len,7].
2. Value embedding: Conv1d(7→512,k=3,circular) (`EXP2/models/embed.py:100`).
3. Temporal embedding: Linear(4→512), used (`:103`, `:145`).
4. Sinusoidal PE: instantiated (`:102`), **never called** (dead buffer).
5. Label: `legendre_pos = self.legendre_embedding(x)` [B,L,512] (`:148`), frozen buffer, same values as exp3/exp3b.
6. "Order + Distance": `distance_pos = self.distance_operator(legendre_pos)` then `* self.distance_scale` with `distance_scale = 1/√512` (`:155-156`, `:127`). Input is **the Legendre label P**, not the value embedding.
7. Sum + dropout: `x = value_emb + temporal_emb + legendre_pos + distance_pos`; `return self.dropout(x)` (`:159`, `:162`).
8–11. Encoder/decoder/attention/projection: byte-identical code to exp3/exp3b (`EXP2/models/model.py` 28546fe6; `attn.py` 9705590c = plain `FullAttention`, `EXP2/models/attn.py:18-36`). **No distance term exists inside attention** — scores are `einsum(Q,K)`, masked pre-softmax only by the causal mask in decoder self-attention (`EXP2/models/attn.py:23-30`).

---

## C. Mathematical reconstruction

### C1. Label P
As in exp3: P[n,k] = L_k(x_n)/√512, x_n = 2n/4999 − 1 (table over max_len=5000), rows sliced `[:L]` (`EXP2/models/legendre_embedding.py:31, 49-52, 55-62, 65, 69-70, 34, 87-97`). Encoder L=96 → x ∈ [−1, −0.961992]; decoder L=48+pred_len (96/144/240) → upper x = −0.961992 / −0.942789 / −0.904381.

### C2. Distance operator (on-disk version, `EXP2/models/distance_operator.py:30-77`, `DistancePositionOperator.forward`)
```python
B, L, D = X.shape                                         # X = legendre_pos, [B, L, 512]
i_idx = torch.arange(L).unsqueeze(1); j_idx = torch.arange(L).unsqueeze(0)
index_dist = torch.abs(i_idx - j_idx).float()             # [L, L]
alpha = 1.0 / (1.0 + index_dist ** self.decay_a)          # [L, L]
d_ij = torch.cdist(X, X, p=1.0)                           # [B, L, L]
w_ij = 1.0 / (1.0 + d_ij)                                 # [B, L, L]
W = alpha.unsqueeze(0) * w_ij                             # [B, L, L]
W = W.masked_fill(torch.eye(L).bool().unsqueeze(0), 0.0)  # zero diagonal
O = X * W.sum(dim=2, keepdim=True) - torch.bmm(W, X)      # [B, L, D]
```
Math, for each batch element (all identical, since X = P expanded over the batch):

  α_ij = 1/(1+|i−j|^a), a = `decay_a` (=1.0 as hard-coded at `EXP2/models/embed.py:122`)
  d_ij = ‖P_i − P_j‖₁ = Σ_k |P_{ik} − P_{jk}|
  w_ij = 1/(1+d_ij)
  W_ij = α_ij w_ij for i≠j, W_ii = 0
  O_i = Σ_{j≠i} W_ij (P_i − P_j)
  distance_pos_i = O_i / √512

Variables/shapes: i, j ∈ {0,…,L−1} index positions; k ∈ {0,…,511} indexes feature dimensions; α [L,L] broadcast to [B,L,L]; w, W [B,L,L]; O [B,L,512]. **No [B,L,L,D] tensor is formed** in the on-disk version (it uses `cdist` + `bmm`); the original version (git `00073ab`) formed `delta_x = X_i − X_j` of shape [B,L,L,D] explicitly.

Matrix form: O = (Diag(W·1) − W) P = L_W P, the graph Laplacian of the symmetric weight matrix W (W_ij = W_ji because α and d are symmetric). Therefore the full positional contribution is

  P + distance_pos = (I + L_W/√512) P,

a **fixed linear transform of the Legendre table**, data-independent (X never contains value or temporal information), identical for every sample in the batch, and containing no trainable parameters (`DistancePositionOperator.__init__` stores only two Python attributes, `EXP2/models/distance_operator.py:25-28`).

Normalization / scaling: no row-normalization of W (Σ_j W_ij is not 1); output scaled by the constant 1/√512 ≈ 0.0441942 (`EXP2/models/embed.py:127, 156`); no learnable scale. Diagonal handling: W_ii zeroed (`:65-66`), which is redundant for O since P_i − P_i = 0, but it does exclude the diagonal from W_sum (consistent with the formula).

### C3. Magnitude bound (derived from code; nothing was run)
For each term, ‖W_ij (P_i−P_j)‖₂ = α_ij ‖ΔP‖₂/(1+‖ΔP‖₁) ≤ α_ij ‖ΔP‖₁/(1+‖ΔP‖₁) < α_ij. Hence ‖distance_pos_i‖₂ < (1/√512) Σ_{j≠i} α_ij. With a = 1 the maximum over i of Σ_{j≠i} 1/(1+|i−j|) is 6.938 (L=96), 7.7353 (L=144), 8.746 (L=240), giving

  ‖distance_pos_i‖₂ < 0.3066 (encoder, L=96); < 0.3419 (L=144); < 0.3865 (L=240).

(For comparison: ‖P_i‖₂ ≤ 1, ‖sinusoidal PE_i‖₂ = 16. If a were 0.5 the L=96 bound would be 0.8275; if 2.0, 0.0933.) So the "Order + Distance" term is a small, constant, position-dependent offset. Its actual (not bounded) size: NOT ESTABLISHED FROM CODEBASE (not computed).

### C4. Equivalence of the two distance_operator versions
`git diff 00073ab 12dddbf -- EXP2/models/distance_operator.py`: old L1 path `d_ij = torch.abs(delta_x).sum(-1)` vs new `torch.cdist(X,X,p=1.0)` — same quantity; old masks `weighted_delta` diagonal vs new masks W diagonal — same O because Δ_ii = 0. Old L2 path added `+1e-8` inside the sqrt; L2 is never selected (`distance_type='l1'`, `EXP2/models/embed.py:123`). **Semantically equivalent; differences are memory/floating-point only.** Old version memory for a single [B,L,L,D] float32 tensor: 32·96·96·512·4 B ≈ 0.60 GB (L=96), ≈ 1.36 GB (L=144), ≈ 3.77 GB (L=240), ≈ 9.66 GB (L=384) (arithmetic only).

### C5. Gradient flow
X = P is a buffer (requires_grad False) and the operator has no parameters, so no autograd graph is built through `distance_pos`; it contributes **zero trainable capacity**. Gradients flow only to the Conv1d value embedding and the temporal Linear.

### C6. Encoder vs decoder
The operator is recomputed for each call with that call's L, so the decoder's O for its first rows differs from the encoder's O for the same row indices (different neighbour sets / boundary), even though the P rows are identical. Each forward recomputes cdist over [B,L,L] (×2 calls: encoder and decoder embedding), redundantly for all B identical copies.

### C7. What "Order" and "Distance" mean in this code
- **Order:** there is no separate order term. The only "order" ingredient is the *signed* displacement P_i − P_j inside the operator (comment `EXP2/models/embed.py:120`: "Order + Distance component"). Since W is symmetric in (i,j) and depends on |i−j|, the operator does not distinguish "j before i" from "j after i" except through the values of P; there is no causal or directional weighting.
- **Distance:** α(i,j) = 1/(1+|i−j|^a) and w_ij appear **only inside the embedding operator**, as weights of a fixed Laplacian applied to P. They never touch attention scores, probabilities or values.
- **Accuracy of the paper-facing name.** "Label, Order, and Distance" is a fair *label* for the documented intent, but what executes is: value + temporal + P + (L_W P)/√512, where the "O+D" part is a parameter-free, input-independent smoothing/sharpening of the Label. The name also omits that the temporal embedding is included.

---

## D. Exact differences

### D1. vs exp3b (the cleanest neighbour)
`EXP2/models/embed.py` vs `E3B/models/embed.py`:
| Change | Semantic? | Where |
|---|---|---|
| `+ distance_pos` in the sum (operator on P, ×1/√512) | **Yes — the only forward-pass difference** | `EXP2/models/embed.py:155-159` |
| `self.distance_operator`, `self.distance_scale` constructed | Supports the above | `:121-127` |
| `self.position_embedding` constructed (unused) | No (dead buffer) | `:102` |
| Import via `sys.path.insert` inside `__init__` rather than module-level | No | `:107-111` |
| Legendre file ffad6f01 vs a7f59f00 | No — extra docstrings, `verify_orthogonality()` method (`EXP2/models/legendre_embedding.py:99-130`) and `__main__` test block (`:133-162`), neither called during training; numerical code identical | — |

### D2. vs vanilla DataEmbedding (git `00073ab:Informer2020-original/models/embed.py:107`)
Sinusoidal `position_embedding(x)` replaced by `legendre_pos + distance_pos`; value and temporal unchanged; dropout placement unchanged.

### D3. Unchanged
`model.py`, `encoder.py`, `decoder.py`, `attn.py` byte-identical to exp3/exp3b; attention is plain (`EXP2/models/attn.py:18-36`).

---

## E. Experimental rationale

1. **Documented.** `README-E2.md:5-12`: combine Label (Legendre), Order ("Directional information via signed feature-space displacements"), Distance ("index-based decay and feature-space weighting") to test synergy. `EXP2/models/distance_operator.py:8-23` docstring gives O_i = Σ α(i,j)(w_ij ⊙ Δx_ij). `EXP2/models/embed.py:150-154` comment: "CRITICAL: Applied to legendre_pos (positional), NOT value_emb (semantic)". Notebook markdown cell 8: proceed to Phase 2 despite mixed results; cell 9: "script with 720 and 336 removed , removed in the interest of time and compute"; cell 12: conclusion "not recommended as a reliable improvement". `NOTE.md` (added 2026-07-28, after the runs) is a post-hoc analysis arguing w_ij double-counts α and that middle-position contributions cancel.
2. **Inferred.** The operator's docstring describes Δx_ij in *feature* space (`distance_operator.py:14`), but the call site feeds the Label; the "positional-space" choice was deliberate per the comment at `embed.py:150-154`. The later sed-based alpha patching (`exp2_phase1.sh:70`, `exp2_phase2_alpha0.5.sh:33`) indicates an intended alpha study that is not evidenced by any output in this folder.
3. **Unknown.** Why the distance operator is applied to a constant (P) rather than to data, and whether a learnable scale was ever considered: NOT ESTABLISHED FROM CODEBASE.

Corrections to documented claims (code-based):
- `NOTE.md:126` "positions î are evenly spaced in [−1,1]" for L=96 is false for the executed path (C1); its symmetry/cancellation argument (`NOTE.md:202-224`) assumes a domain symmetric about 0 and therefore does not apply as written.
- Notebook cell 7/12 "adds representational capacity" — the operator adds no parameters (C5).
- `README-E2.md:137, 171-177, 221` state Phase 2 used alpha = 0.5; the notebook ran `exp2_phase2.sh` with run ids `exp2_ph2_ETTh1_lod_*` and no printed alpha; the alpha-0.5 script's run ids (`exp2_ph2_ETTh1_alpha0.5_*`, `exp2_phase2_alpha0.5.sh:39`) never appear in any output. `README-E2.md:164-168` describes a Phase-1 alpha sweep; the executed Phase 1 printed "decay_a = 1.0 (fixed)" and ran 2 runs.

---

## F. What it isolates

- **exp3b → exp2:** exactly one forward-pass term added: (L_W P)/√512. All printed args identical; architecture identical; Label identical. It isolates "adding the fixed O+D transform of the label", but O and D cannot be separated (single combined operator), and α vs w_ij cannot be separated either.
- **exp3 → exp2:** two forward changes (temporal + O/D) — not a single-factor comparison.
- **Confounders:** no seeding (proof of nondeterminism within this notebook: Phase-1 vs Phase-2 runs with the same nominal config and seed label 2021: pred 96 MSE 0.8242268562316895 vs 0.8475832939147949; pred 192 MSE 0.9002336859703064 vs 1.1407545804977417); Phase-2 decay_a not printed; distance_operator version not established (equivalent math, possibly different memory/speed); unknown run-time runner.
- **Legitimate conclusions:** within this setup, adding the constant O+D transform to value+temporal+Legendre produced the MSE/MAE in section I; differences vs exp3b are of the same order as the spread between nominally identical runs (see I), so no directional claim is robust with n=3 unseeded runs.

---

## G. Implementation-specific observations

1. **Phase-2 configuration from printed evidence only.** Header printed in cell 10: "Exp2 | PHASE 2 — VALIDATION / Components: Full LOD (L + O + D) / Seeds: 2021, 2022, 2023 / Pred lengths: 48, 96, 192 / Total runs: 9 (3 pred_lens × 3 seeds)". Printed Namespace identical to Phase 1. `decay_a` used in Phase 2: NOT ESTABLISHED FROM CODEBASE (if the absent script did not patch `embed.py`, it was the hard-coded 1.0 at `EXP2/models/embed.py:122` — inferred, not proven).
2. **CLI `--decay_a` is never plumbed to the embedding.** In every version of the runner, `DistancePositionOperator(decay_a=1.0, …)` is hard-coded (`EXP2/models/embed.py:121-124`); the only mechanism to change it is the `sed` patch in the on-disk scripts (`EXP2/exp2_phase1.sh:70`). The sed regex `decay_a=[0-9.]*` matches only `embed.py:122` in this file.
3. **Flag semantics differ between on-disk exp2 scripts and exp3/exp3b scripts:** exp2 scripts do *not* pass `--distil`/`--mix` (`EXP2/exp2_phase1.sh:96-125`), which with `store_false` (`INF/main_informer.py:35,43`) keeps both True — consistent with the printed Namespace. exp3/exp3b on-disk scripts do pass them (see those dossiers).
4. **Compute cost (printed).** Epoch-1 wall time, Phase 1: pred 96 → 47.163257122039795 s; pred 192 → 93.1333475112915 s (`exp2.ipynb` cell 5). For comparison exp3b Phase 1 epoch 1: 23.90915036201477 s and 35.78206467628479 s (`exp3b.ipynb` cell 6). Attributing the difference to the distance operator is an inference (it is the only code difference), consistent with C4/C6.
5. **Redundant computation:** cdist recomputed every forward for B identical copies and for both encoder and decoder, although the result is a constant that could be precomputed once per L.
6. **Docstring vs code:** `distance_operator.py:14,17` describe X as "token embeddings" and Δx as "feature-space displacement"; the call site passes the Legendre label (`embed.py:155`). The w_ij "feature-space weighting" is therefore a function of position only.
7. **`verify_orthogonality`** (`EXP2/models/legendre_embedding.py:99-130`) is never called in training and its "diagonal ~1, off-diagonal ~0" expectation is not guaranteed for rows (see exp3 dossier G4); the `__main__` block prints "should be ~1/d_model" for the diagonal (`:157`), contradicting the method's own comment (`:117`).
8. **`README-DEEP.md` is empty (0 bytes).**
9. **Same runner incompatibility** as exp3/exp3b: current `INF/exp/exp_informer.py:54-55` passes `pe_mode`/`decay_a` kwargs that `EXP2/models/model.py:12-16` rejects.
10. **Stale-file risk:** `distance_operator.py` exists only in this experiment among the 14; if an executed script had not copied it, the import at `EXP2/models/embed.py:111` would fail unless a copy was already present in `INF/models/`. All 11 runs completed, so some copy was present; which version: see A (Version caveat).

---

## H. Code references

| Claim | path:line | class/function |
|---|---|---|
| Notebook runs `exp2_phase1.sh`, `exp2_phase2.sh` | `EXP2/exp2.ipynb` cells 2, 5, 10 | — |
| On-disk Phase-1 is an alpha sweep (mismatch) | `EXP2/exp2_phase1.sh:42-48, 67-77` | — |
| sed patch of decay_a | `EXP2/exp2_phase1.sh:70`; `EXP2/exp2_phase2_alpha0.5.sh:33` | — |
| alpha-0.5 run ids | `EXP2/exp2_phase2_alpha0.5.sh:30, 39` | — |
| Imports via sys.path | `EXP2/models/embed.py:107-111` | `DataEmbedding.__init__` |
| Legendre scaling=True | `EXP2/models/embed.py:114-118` | `DataEmbedding.__init__` |
| decay_a=1.0, l1 hard-coded | `EXP2/models/embed.py:121-124` | `DataEmbedding.__init__` |
| distance_scale = 1/√d_model | `EXP2/models/embed.py:127` | `DataEmbedding.__init__` |
| Operator applied to legendre_pos, scaled | `EXP2/models/embed.py:155-156` | `DataEmbedding.forward` |
| Final sum + dropout | `EXP2/models/embed.py:159, 162` | `DataEmbedding.forward` |
| Dead sinusoidal PE | `EXP2/models/embed.py:102` | `DataEmbedding.__init__` |
| α(i,j) | `EXP2/models/distance_operator.py:44-47` | `DistancePositionOperator.forward` |
| d_ij = cdist L1 | `EXP2/models/distance_operator.py:51-56` | same |
| w_ij | `EXP2/models/distance_operator.py:59` | same |
| W, diagonal mask | `EXP2/models/distance_operator.py:62, 65-66` | same |
| O = X·ΣW − WX | `EXP2/models/distance_operator.py:71-75` | same |
| No parameters | `EXP2/models/distance_operator.py:25-28` | `__init__` |
| Original [B,L,L,D] version | `git show 00073ab:experiments/exp2_full_paper/models/distance_operator.py` | `DistancePositionOperator.forward` |
| Legendre table / slice | `EXP2/models/legendre_embedding.py:31-34, 49-70, 84-97` | `LegendrePositionEmbedding` |
| Unused verify/main | `EXP2/models/legendre_embedding.py:99-130, 133-162` | `verify_orthogonality`, `__main__` |
| Plain attention | `EXP2/models/attn.py:18-36` | `FullAttention.forward` |
| store_false flags | `INF/main_informer.py:35, 43` | argparse |

---

## I. Results present in repo

Source: `exp2.ipynb` cell 5 (Phase 1) and cell 10 (Phase 2). Run-name prefix: `informer_ETTh1_ftM_sl96_ll48_pl{P}_dm512_nh8_el2_dl1_df2048_atfull_fc5_ebtimeF_dtTrue_mxTrue_` + des + `_0`. Every row is a **single run**; "seed" is a label only. Alpha: Phase 1 printed "decay_a = 1.0 (fixed)"; Phase 2 alpha not printed (NOT ESTABLISHED).

| des (run identifier) | Phase | pred_len | seed label | MSE | MAE | Source |
|---|---|---|---|---|---|---|
| exp2_lod_ph1_ETTh1_pred96_seed2021 | 1 | 96 | 2021 | 0.8242268562316895 | 0.7278665900230408 | cell 5 |
| exp2_lod_ph1_ETTh1_pred192_seed2021 | 1 | 192 | 2021 | 0.9002336859703064 | 0.7511471509933472 | cell 5 |
| exp2_ph2_ETTh1_lod_pred48_seed2021 | 2 | 48 | 2021 | 0.9983188509941101 | 0.7944712042808533 | cell 10 |
| exp2_ph2_ETTh1_lod_pred96_seed2021 | 2 | 96 | 2021 | 0.8475832939147949 | 0.7158960700035095 | cell 10 |
| exp2_ph2_ETTh1_lod_pred192_seed2021 | 2 | 192 | 2021 | 1.1407545804977417 | 0.8647921085357666 | cell 10 |
| exp2_ph2_ETTh1_lod_pred48_seed2022 | 2 | 48 | 2022 | 0.7759807109832764 | 0.6871257424354553 | cell 10 |
| exp2_ph2_ETTh1_lod_pred96_seed2022 | 2 | 96 | 2022 | 0.8439303040504456 | 0.7218665480613708 | cell 10 |
| exp2_ph2_ETTh1_lod_pred192_seed2022 | 2 | 192 | 2022 | 0.8643380999565125 | 0.734501302242279 | cell 10 |
| exp2_ph2_ETTh1_lod_pred48_seed2023 | 2 | 48 | 2023 | 0.9124845862388611 | 0.7590146660804749 | cell 10 |
| exp2_ph2_ETTh1_lod_pred96_seed2023 | 2 | 96 | 2023 | 0.8687946200370789 | 0.7373179793357849 | cell 10 |
| exp2_ph2_ETTh1_lod_pred192_seed2023 | 2 | 192 | 2023 | 0.882317841053009 | 0.7523099780082703 | cell 10 |

**Computed Phase-2 means (3 runs each; computed by me, not printed):**

| pred_len | MSE arithmetic | Mean MSE | MAE arithmetic | Mean MAE |
|---|---|---|---|---|
| 48 | (0.9983188509941101 + 0.7759807109832764 + 0.9124845862388611)/3 = 2.6867841482162476/3 | 0.8955947160720825 | 2.2406116127967834/3 | 0.7468705375989279 |
| 96 | (0.8475832939147949 + 0.8439303040504456 + 0.8687946200370789)/3 = 2.5603082180023193/3 | 0.8534360726674398 | 2.1750805974006653/3 | 0.7250268658002218 |
| 192 | (1.1407545804977417 + 0.8643380999565125 + 0.882317841053009)/3 = 2.887410521507263/3 | 0.9624701738357544 | 2.351603388786316/3 | 0.7838677962621053 |

Sample std (n−1) of MSE: 48 → 0.112127; 96 → 0.013426; 192 → 0.15466. Range (max−min): 0.222338; 0.024864; 0.276416.

Absent: pred_len 336 and 720 (notebook cell 9 says they were removed); Phase 1 at 48; any alpha ≠ 1.0 result (no output of `exp2_phase2_alpha0.5.sh` or of an alpha sweep exists in this folder). The Phase-1 summary also prints hard-coded "REFERENCE — Exp1-Pre/Exp1-Post" numbers; those are script text, not results of this experiment.

---

## J. Open questions

- Content of the executed `exp2_phase1.sh` (7821 B) and of `exp2_phase2.sh`: NOT ESTABLISHED FROM CODEBASE.
- decay_a value used in Phase 2: NOT ESTABLISHED FROM CODEBASE.
- Which `distance_operator.py` version executed (pre-`00073ab` unknown / `00073ab` [B,L,L,D] / on-disk cdist): NOT ESTABLISHED FROM CODEBASE (math equivalent).
- Whether the alpha-0.5 script or an alpha sweep was ever run, and where its outputs are: NOT ESTABLISHED FROM CODEBASE (no outputs in this folder).
- Actual numerical size of distance_pos relative to P and to the value embedding: NOT ESTABLISHED FROM CODEBASE (only the upper bound in C3 is derived).
- Run-time versions of `INF/main_informer.py` / `INF/exp/exp_informer.py` (printed Namespace lacks `decay_a`): NOT ESTABLISHED FROM CODEBASE.
- SciPy version / accuracy of high-degree Legendre columns: NOT ESTABLISHED FROM CODEBASE.
