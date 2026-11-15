# Distance family: Pre-Softmax vs Post-Softmax decay

This note compares two experiments:

- **PRE** = `experiments/exp1_distance_pre_softmax_decay` ("Distance Decay - Pre Softmax")
- **POST** = `experiments/exp1_distance_post_softmax` ("Distance Decay - Post Softmax")

Paths are relative to the repo root `/Users/nehaamin/Desktop/PRL-SHIVANSH/Dist-Abl-PRL-All-Exs-ETTH1`. The full evidence is in `knowledge_transfer/dossiers/exp1_distance_pre_softmax_decay.md` and `knowledge_transfer/dossiers/exp1_distance_post_softmax.md`. Everything here comes from code I read. READMEs count only as documented motivation.

This note does not cover the LOD variants (`exp6_lod_pre`, `exp6_lod_post`), which also have pre and post distance placement. They have their own `attn.py` files (md5 a361ea19 / 41840104) and dossiers.

---

## 1. Shared vs differing files

| File | PRE md5 | POST md5 | Status |
|---|---|---|---|
| `models/attn.py` | c1c8bf8a (177 lines) | f1353481 (177 lines) | **Differs. This is the only semantic difference.** |
| `models/embed.py` | 08c40203 | 08c40203 | byte-identical |
| `models/encoder.py` | a90d3931 | a90d3931 | byte-identical |
| `models/decoder.py` | e2173c2e | e2173c2e | byte-identical |
| `models/model.py` | 9a7ce13d | 9a7ce13d | byte-identical |
| `models/__init__.py` | empty | empty | identical |
| `models/test_attn.py` | — | 957bdf9f (2 lines) | POST only. It is imported nowhere, so it is inert. |

Both folders run on the same uncopied runner: `Informer2020-original/main_informer.py`, `exp/exp_informer.py`, `data/data_loader.py`, `utils/*`.

**What the shared files change relative to vanilla-like Informer** (the `00073ab` git snapshot of `Informer2020-original/models/`):
- `embed.py:109` (`DataEmbedding.forward`) drops `+ self.position_embedding(x)`. The `PositionalEmbedding` is still constructed at `embed.py:101`, but its output is not added.
- `model.py:16,31,50,52` adds a `decay_a=1.0` argument to `Informer`, which is passed **explicitly** to the encoder self-attention, decoder self-attention and decoder cross-attention constructors.
- `encoder.py` and `decoder.py` are byte-identical to that snapshot.

---

## 2. Exact code difference (`diff -u PRE/models/attn.py POST/models/attn.py`)

```diff
@@ -23,25 +23,25 @@
         scores = torch.einsum("blhe,bshe->bhls", queries, keys)
-        # === EXPERIMENT 1: DISTANCE DECAY ONLY ===
-        q_idx = torch.arange(L).unsqueeze(1).to(queries.device)
-        k_idx = torch.arange(S).unsqueeze(0).to(queries.device)
-        dist_matrix = torch.abs(q_idx - k_idx).float()
-        alpha = 1.0 / (1.0 + dist_matrix ** self.decay_a)
-        scores = scores * alpha.unsqueeze(0).unsqueeze(0)
         if self.mask_flag:
             ...
             scores.masked_fill_(attn_mask.mask, -np.inf)
+        # === EXPERIMENT 1-POST: DISTANCE DECAY AFTER SOFTMAX ===
         A = self.dropout(torch.softmax(scale * scores, dim=-1))
+        q_idx = ...; k_idx = ...; dist_matrix = torch.abs(q_idx - k_idx).float()
+        alpha = 1.0 / (1.0 + dist_matrix ** self.decay_a)
+        A = A * alpha.unsqueeze(0).unsqueeze(0)
         V = torch.einsum("bhls,bshd->blhd", A, values)
```

Some comment lines are abbreviated above. The construction of `dist_matrix` and `alpha` is **character-identical** in the two files. The only semantic change is the *operand* and *position* of the multiply:

- PRE `attn.py:35`: `scores = scores * alpha…`, before the mask at `:38-42` and before the softmax at `:44`.
- POST `attn.py:43`: `A = A * alpha…`, after the mask at `:26-30`, after the softmax and dropout at `:34`, and before the value product at `:45`.

Everything else in `attn.py` is identical in the two files: `ProbAttention` (with no `decay_a`) and `AttentionLayer`.

---

## 3. Math side by side

Notation: s_{ij} = q_i·k_j (per batch and head); c = 1/√E = 1/8; α_{ij} = 1/(1+|i−j|^a); M = causal mask (decoder self-attention only); p = 0.05.

| | PRE | POST |
|---|---|---|
| Logits | c·α_{ij}·s_{ij} | c·s_{ij} |
| Mask | −∞ where M (after α; order is irrelevant) | −∞ where M |
| Weights | A = Drop(softmax_j(c·α⊙s)) | Â = α ⊙ Drop(softmax_j(c·s)) |
| Row sum (eval) | **exactly 1** | **Σ_j P_{ij}α_{ij} ≤ max_j α_{ij} ≤ 1**. Equals 1 only if all mass is on j=i, which is impossible for forecast rows of cross-attention |
| Output | convex combination of v_j | r_i × (convex combination), with r_i < 1 |
| What α acts on | logits (a per-pair temperature) | probabilities (a reweighting plus a shrinkage) |
| Is the effect sign-dependent? | **Yes.** α pulls logits toward 0. Far keys move toward weight exp(0)=1 relative to the others, so far keys **gain** weight when near logits are negative. | **No.** Far keys always lose relative weight, because α decreases with distance. |
| Dropout position | before value product, after softmax | α is applied after dropout. The two elementwise multiplies commute, so this is equivalent to α before dropout. |
| Learnable? | no (α is constant) | no |
| Gradient through (i,j) | to q,k: scaled by α_{ij} | to softmax input: upstream gradient scaled by α_{ij}; to v_j: scaled by α_{ij}P_{ij} |

**Toy example** (one query, two keys: d=0 and d=10, with a=1, so α = 1 and 1/11 ≈ 0.0909; both raw scaled logits equal):

| Raw scaled logits (near, far) | Vanilla | PRE weights (near, far) | POST weights (near, far), row sum |
|---|---|---|---|
| (+1, +1) | 0.5, 0.5 | 0.7128, 0.2872 | 0.5, 0.04545, sum 0.54545 |
| (−1, −1) | 0.5, 0.5 | **0.2872, 0.7128** | 0.5, 0.04545, sum 0.54545 |

In the negative-logit row, PRE gives the far key more weight than the near key. POST behaves the same way whatever the sign, but the row no longer sums to 1.

**Effect of a (both variants).**
- α(0)=1 and α(1)=0.5 for every a > 0.
- For d ≥ 2, a larger a gives a smaller α. For example, at d=10: a=0.5 gives 0.240, a=1 gives 0.0909, a=2 gives 0.0099.
- In PRE, a larger a means far logits are flattened more strongly toward 0, so attention becomes more uniform over far keys.
- In POST, a larger a means far probability mass is removed more strongly and rows shrink more.

**Index alignment (both variants, same code).**
- `dist_matrix` is |i−j| over raw array indices, with shape [L_Q, L_K].
- Encoder layer 0: 96×96. Encoder layer 1, after the distil MaxPool with stride 2: 48×48, so one index step equals two input steps.
- Decoder self-attention: (48+pl)×(48+pl), causal.
- Decoder cross-attention: (48+pl)×48. The decoder and encoder indices are **not time-aligned**, and every forecast query has d ≥ i−47.
- At long horizons this makes PRE's cross-attention close to uniform (all logits ≈ 0). It also makes POST's cross-attention output close to zero (for pl=336 at a=1, the last row sums to ≤ 0.003).

This consequence follows from the code. Its contribution to the observed horizon trends is NOT ESTABLISHED FROM CODEBASE.

---

## 4. Which factor the pair isolates, and is it clean?

- **The intended factor** (documented in `POST/README.md:4-6,17-27`) is the placement of the same α relative to softmax.
- **At the code level the change is clean:** one block moves within one file, and every other model file is byte-identical.
- **Conceptually it is not single-factor.** Moving α from logits to probabilities changes two things at once:
  1. how distance interacts with the softmax competition (temperature-like and sign-dependent in PRE, versus monotone reweighting in POST);
  2. whether attention stays normalized (PRE stays stochastic; POST becomes sub-stochastic, which shrinks the attention branch relative to the residual).

  There is no "POST + renormalize" control, so these two effects cannot be separated.
- **Both arms share the PE-removal change.** The pair says nothing about PE versus no PE.

**Experimental-hygiene confounders that weaken any pre-vs-post comparison:**

1. **No seeding.** Seeds are labels in `--des` only. There is no `--seed` in `main_informer.py`, and no `manual_seed`/`np.random.seed`/`random.seed` in `Informer2020-original/**/*.py`. Pre and post runs with the same "seed" do not share initialization or data order.
2. **The executed scripts are missing or reconstructed.**
   - PRE's repo scripts were committed 2026-08-16, after the 2026-04-05 runs. The Drive copy was 6344 bytes, while the repo copy is 7214 bytes.
   - POST's April scripts (`exp1_post_phase1.sh`, `exp1_post_phase2.sh`) are absent from the repo.
3. **The effective α is not established for any April run.** The printed Namespaces contain no `decay_a`, so the runner did not parse `--decay_a`. Under every committed runner, `Informer` receives `decay_a=1.0`, by default or explicitly, and `model.py:31,50,52` passes it explicitly, overriding any edited default in `attn.py`.
4. **POST's May "alpha0.5" Phase 2 ran with a=1.0 per code.** The scripts `sed` only the `attn.py` default (`exp1_alpha_0.5.sh:33`), which `model.py` overrides, and the Namespace prints `decay_a=1.0`.
5. **The current repo cannot run either experiment.** `exp_informer.py:54` passes `pe_mode=`, which these `model.py` files reject.

**Verdict.**
- As code, this is a clean single-block contrast, but one that bundles placement with normalization.
- As an experiment, the repo evidence supports only a comparison of **PRE (labelled α=1.0) against POST (labelled α=1.0)** under unseeded single runs. The effective α of each run cannot be verified from the codebase.
- It is **not** a clean single-factor ablation of "placement" in the causal sense.

---

## 5. Results side by side (copied from executed notebook outputs; means computed by me)

These are Phase-2 runs labelled α=1.0. PRE comes from `PRE/exp1_phase1_pre.ipynb` cell 9 and POST from `POST/exp1_post.ipynb` cell 11. Each mean is over 3 unseeded single runs labelled seed 2021/2022/2023. The per-run values and the arithmetic are in the dossiers' §I.

| pl | PRE mean MSE | POST mean MSE | PRE mean MAE | POST mean MAE |
|---|---|---|---|---|
| 48 | 0.7979922294616699 | 0.7892346978187561 | 0.685122549533844 | 0.6568094293276469 |
| 96 | 0.8670300642649332 | 0.8994967540105184 | 0.7178292671839396 | 0.7086437543233236 |
| 192 | 0.9373373786608378 | 1.0764036575953166 | 0.7485756476720175 | 0.7797890901565552 |
| 336 | 1.0368145902951558 | 1.1198854446411133 | 0.789231022198995 | 0.8025934894879659 |

MSE range (max−min) across the three runs:

| pl | PRE | POST |
|---|---|---|
| 48 | 0.083894 | 0.077482 |
| 96 | 0.028769 | 0.043861 |
| 192 | 0.014760 | 0.076046 |
| 336 | 0.285211 | 0.051592 |

**Phase 1** (single runs, labelled seed 2021, pl 96/192, α labels 0.5/1.0/2.0) is listed in each dossier §I.1. Because of confounder 3, those α labels cannot be treated as verified α values.

**POST "alpha0.5" Phase 2** (`Exp1_post_alpha0_5.ipynb`) has mixed provenance: 10 runs exist only as text pasted into a markdown cell, and 2 are executed re-runs. Per code these runs used a=1.0. They are tabulated in the POST dossier §I.3. Read them as a second, unseeded replicate set of POST at a=1.0, not as an α=0.5 result.

---

## 6. Open questions (NOT ESTABLISHED FROM CODEBASE)

- The executed versions of all April scripts and of the runner (`main_informer.py`, `exp_informer.py`) on Google Drive.
- The effective α per run.
- Whether sub-stochastic POST rows and misaligned cross-attention distances were intended.
- The run-to-run noise floor without seeding. This is needed before treating a PRE-POST gap at any single pl as real.
