# Distance Decay - Post Softmax (`experiments/exp1_distance_post_softmax`)

All paths are relative to the repo root `/Users/nehaamin/Desktop/PRL-SHIVANSH/Dist-Abl-PRL-All-Exs-ETTH1`. "POST" means `experiments/exp1_distance_post_softmax`; "PRE" means `experiments/exp1_distance_pre_softmax_decay`.

**Files read in full:**
- `POST/models/{__init__,attn,embed,encoder,decoder,model,test_attn}.py`
- `POST/exp1_alpha_0.5.sh`, `POST/exp1_post_phase2_alpha0.5.sh`, `POST/exp1_remaining_ball.sh`
- `POST/README.md`
- Every code cell, markdown cell and output of `POST/exp1_post.ipynb` and `POST/Exp1_post_alpha0_5.ipynb`, parsed with `python3 -I`. Embedded images in `exp1_post.ipynb` cells 7, 12 and 13 were not decoded.
- `Informer2020-original/main_informer.py`, `exp/exp_informer.py`, `utils/masking.py`, `utils/metrics.py`
- Git history of the runner and of this folder

The shared files (`embed.py`, `encoder.py`, `decoder.py`, `model.py`) are byte-identical to PRE (md5 checked: 08c40203, a90d3931, e2173c2e, 9a7ce13d). For those files this dossier summarises and points to `knowledge_transfer/dossiers/exp1_distance_pre_softmax_decay.md` §B/§C2/§D, which covers them in full.

---

## A. Identity

| Item | Value |
|---|---|
| Folder | `experiments/exp1_distance_post_softmax` |
| Paper-facing name | Distance Decay - Post Softmax |
| Role in research design | The placement-control sibling of PRE. It uses the same α(i,j)=1/(1+\|i−j\|^a) and the same PE-free embedding, but multiplies the attention **probabilities** after softmax instead of the logits. |
| Notebook 1 | `POST/exp1_post.ipynb`, executed 2026-04-05. Cell 6 runs Phase 1 via `!bash experiments/exp1_distance_post_softmax/exp1_post_phase1.sh`. Cell 11 runs Phase 2 via `!bash experiments/exp1_distance_post_softmax/exp1_post_phase2.sh`. **Neither script exists in the repo or anywhere in git history.** Cell 3 lists `exp1_post_phase1.sh` as 7463 bytes, dated Apr 5. |
| Notebook 2 | `POST/Exp1_post_alpha0_5.ipynb`, executed 2026-05-16. Cell 2 runs `…/exp1_distance_post_softmax/setup_dataset.sh`, which is **not in this folder** (a file of that name exists only in `experiments/Baseline/`). Cell 4 is a **markdown cell** holding a pasted log of a Phase-2 "alpha=0.5" run that was interrupted during run 11/12. Cell 6 tries `…/exp1_alpha0.5.sh` and fails: `No such file or directory`. Cell 7 runs `…/exp1_remaining_ball.sh`, which completed 2 runs. Cell 8 is a markdown summary table. |
| Scripts in repo | `exp1_alpha_0.5.sh` and `exp1_post_phase2_alpha0.5.sh` are **byte-identical** (md5 3ef9c8b1…). Both are the 12-run "Phase 2 alpha=0.5" script. `exp1_remaining_ball.sh` is a forced re-run of seed 2023, pl 192 and 336. The header that the 12-run script prints (`exp1_alpha_0.5.sh:15-20`) matches the pasted log in `Exp1_post_alpha0_5.ipynb` cell 4, so a script with that header produced it. |
| How models are copied | `cd "$INFORMER_DIR"` then `cp -r ../experiments/exp1_distance_post_softmax/models/* ./models/` (`exp1_alpha_0.5.sh:22,25`; `exp1_remaining_ball.sh:22,25`). This copies **all 7 files**, including `test_attn.py`, into `Informer2020-original/models/`. The two missing April scripts are not available; what they copied is NOT ESTABLISHED. |
| Code executed (per repo) | `POST/models/attn.py`, `embed.py`, `encoder.py`, `decoder.py`, `model.py`, plus the uncopied runner files (`main_informer.py`, `exp/`, `data/`, `utils/`). |
| Imports check | Same import set as PRE (`model.py:5-9`, `attn.py:8`). All are covered by the copy. `test_attn.py` is imported nowhere (grep across `.py`, `.sh` and `.ipynb` found no references). |
| Differs from PRE | **Only `attn.py`** (f1353481 vs c1c8bf8a), plus the extra `test_attn.py`. |

---

## B. Architectural reconstruction

Identical to PRE §B except at step 8, the attention. In summary:

- **Inputs.** Standardized ETTh1, with x_enc [B,96,7] and x_dec = [label 48 ; zeros pl] (`exp_informer.py:261-273`).
- **Embedding.** TokenConv(7→512) + TimeFeatureEmbedding Linear(4→512) (`POST/models/embed.py:109`). The sinusoidal `PositionalEmbedding` is **constructed but not added** (`embed.py:101` vs `:109`). The temporal embedding is **kept**.
- **Encoder.** 2 layers of FullAttention self-attention (L=96, then L=48 after the distil ConvLayer/MaxPool stride 2, `encoder.py:16`).
- **Decoder.** 1 layer with causal FullAttention self-attention (L=S=48+pl) and unmasked FullAttention cross-attention (L=48+pl, S=48) (`model.py:31,50,52`).
- **Output.** Linear(512→7), with the last pl steps returned (`model.py:65,81`).
- **Settings.** All scripts and Namespaces show `attn='full'`, `embed='timeF'`, `e_layers=2`, `d_layers=1`, `d_model=512`, `n_heads=8`, `d_ff=2048`, `dropout=0.05` (`exp1_alpha_0.5.sh:57-86`; Namespaces in both notebooks).

**Distance mechanism.** It is applied inside every `FullAttention.forward`, which covers encoder self-attention, decoder self-attention and decoder cross-attention, after softmax and dropout (see C1). `ProbAttention` is untouched and does not accept `decay_a` (`POST/models/attn.py:53`), so `--attn prob` would raise a TypeError at `model.py:31`.

---

## C. Mathematical reconstruction

### C1. Introduced operation: multiplicative index-distance decay on attention probabilities

Code: `POST/models/attn.py:19-50`, `FullAttention.forward`.

```python
B, L, H, E = queries.shape                                   # :20
_, S, _, D = values.shape                                    # :21
scale = self.scale or 1./sqrt(E)                             # :22
scores = torch.einsum("blhe,bshe->bhls", queries, keys)      # :24
if self.mask_flag: ... scores.masked_fill_(attn_mask.mask, -np.inf)   # :26-30
A = self.dropout(torch.softmax(scale * scores, dim=-1))      # :34
q_idx = torch.arange(L).unsqueeze(1).to(queries.device)      # :36
k_idx = torch.arange(S).unsqueeze(0).to(queries.device)      # :37
dist_matrix = torch.abs(q_idx - k_idx).float()               # :38
alpha = 1.0 / (1.0 + dist_matrix ** self.decay_a)            # :40
A = A * alpha.unsqueeze(0).unsqueeze(0)                      # :43
V = torch.einsum("bhls,bshd->blhd", A, values)               # :45
return (V.contiguous(), A)  # if output_attention              :47-48
```

**Notation.** As in PRE §C1: s_{bhij} = q·k with shape [B,H,L,S]; E=64; scale = 1/8; d_{ij}=|i−j| with shape [L,S]; α_{ij}=1/(1+d_{ij}^a) broadcast to [1,1,L,S]; p = 0.05.

**Formula as executed.**

  P_{bhij} = softmax_j( (1/√E) · s_{bhij} ), with s = −∞ where masked (decoder self-attention)

  Â_{bhij} = α_{ij} · Dropout_p(P)_{bhij}

  out_{bih·} = Σ_j Â_{bhij} · v_{bjh·}

**Where it sits.**
- The decay is applied **after masking, after scaling, after softmax and after dropout**, and **before the value product**.
- Dropout is an elementwise multiply by a Bernoulli/(1−p) mask, and α is an elementwise constant. The two multiplications commute, so "after dropout" is equivalent to "before dropout".
- **No renormalization follows.**
- Masked entries are already 0, so α does not affect them.

**Row sums are no longer 1.** At eval time (no dropout), r_{bhi} = Σ_j P_{bhij} α_{ij} ≤ max_j α_{ij} ≤ 1.
- Equality with 1 needs all mass on j = i, which is only possible when i < S.
- Rows are therefore **sub-stochastic**. The output is a down-weighted, non-convex combination of values: out_i = r_i · (convex combination of v under the reweighted distribution P α / r_i).
- Illustrative bounds, computed from the formula assuming uniform P over the attended keys:

| a | Encoder L=96, row 0 | Encoder L=96, row 48 | Cross-attn row i=0 (S=48) | Cross-attn last row, pl=96 (i=143) | Cross-attn last row, pl=336 (i=383) |
|---|---|---|---|---|---|
| 0.5 | 0.1608 | 0.2055 | 0.2146 | 0.08418 | 0.05012 |
| 1.0 | 0.0536 | 0.0827 | 0.0929 | 0.00841 | 0.00278 |
| 2.0 | 0.0215 | 0.0324 | 0.0428 | 0.00007 | 0.00001 |

**What it changes.**
- It changes the **attention probabilities**, and through them the **magnitude** of the attention output.
- Unlike the pre-softmax variant, it does **not** change the competition among keys inside the softmax. P is exactly the vanilla softmax of the PE-free logits.
- After α the relative weights become P_{ij}α_{ij} / Σ_k P_{ik}α_{ik}, so the *shape* of the effective distribution is also tilted toward small |i−j|. That tilt is then hidden inside the shrinking magnitude r_i.
- This is a genuine locality bias: since α is monotone decreasing in d, far keys always lose relative weight, whatever the sign of the logits. Pre-softmax decay does not guarantee this (see PRE §C1).

**Cross-attention with L_Q ≠ L_K.** The same raw-index `dist_matrix` [48+pl, 48] is used as in PRE. Decoder and encoder indices are not aligned in time.
- For forecast queries (i ≥ 48), every α in the row is ≤ 1/(1+(i−47)^a).
- So for a = 1 and long horizons, the cross-attention output of late forecast tokens is shrunk by more than 100× (≤ 0.00297 at i=383).
- The decoder's residual path (`decoder.py:27-30`) then carries almost only the self-attention stream for those positions. This follows from the code. Its effect on the reported metrics is NOT ESTABLISHED FROM CODEBASE.

**Gradient flow.** α is constant, with no parameters.
- ∂out_i/∂P_{ij} = α_{ij} v_j and ∂out_i/∂v_j = α_{ij} P_{ij}. Gradients into the softmax for distant pairs, and into values attended from far away, are scaled down by α.
- The softmax Jacobian is unchanged, but its upstream gradient is α-weighted.
- Because the output magnitude shrinks by r_i, the model is pushed either to concentrate P near the diagonal, which raises r_i, or to rely on `out_projection` (`attn.py:154,177`) and the residual/LayerNorm path (`encoder.py:48-50`, `decoder.py:21-25`) to compensate.
- LayerNorm is applied to x + dropout(attn_out). It does not undo the relative down-weighting of the attention branch against the residual.

### C2. PE removal

Identical to PRE §C2 (`POST/models/embed.py:106-112`; byte-identical file).

### C3. `decay_a` plumbing, and why the "alpha=0.5" label is not realized

- `FullAttention.__init__(…, decay_a=1.0)` and `self.decay_a = decay_a` (`attn.py:11,17`).
- `Informer.__init__(…, decay_a=1.0)` passes `decay_a=decay_a` **explicitly** to every attention (`model.py:16,31,50,52`).
- The repo's Phase 2 scripts set α with `sed -i.bak -e "s/decay_a=[0-9.]*/decay_a=${ALPHA}/g" ./models/attn.py` (`exp1_alpha_0.5.sh:33`; `exp1_remaining_ball.sh:32`). They **do not pass `--decay_a`** (`exp1_alpha_0.5.sh:57-86`; `exp1_remaining_ball.sh:56-85`).
- The `sed` rewrites only `attn.py:11`'s **default** (`decay_a=1.0` → `decay_a=0.5`). `attn.py:17` (`self.decay_a = decay_a`, with spaces) does not match the pattern. `model.py` is not edited.
- `FullAttention` is always constructed with an explicit `decay_a=` from `model.py`, so the edited default is **never used**.
- The value `Informer` receives is 1.0 in every possible case:
  - **Case 1:** the runner passes `args.decay_a`. The printed Namespace shows `decay_a=1.0` for all 12 run names: 11 Namespaces in the text pasted into **markdown** cell 4 (runs 1–11; not an executed output) and 2 in **executed** cell 7 of `Exp1_post_alpha0_5.ipynb` (13 Namespace prints in total, all `decay_a=1.0`).
  - **Case 2:** the runner does not pass it, as in the `00073ab` `exp_informer.py`. Then the `model.py:16` default of 1.0 applies.
- **Conclusion from code:** the runs labelled `alpha0.5` executed with **a = 1.0**, provided the Drive copy of `model.py` equalled the repo copy. That copy was committed 2026-04-21 and is unchanged since; the runs were on 2026-05-16.

---

## D. Exact differences from baseline

Relative to the `00073ab` snapshot of `Informer2020-original/models/` (closest vanilla-like reference; see PRE §D for caveats):

| Kind | What | Where | Location |
|---|---|---|---|
| Added | `decay_a` argument and `self.decay_a` | `FullAttention.__init__` | `POST/models/attn.py:11,17` |
| Added | `dist_matrix`, `alpha` [L,S]; `A = A * alpha` | after softmax and dropout, before A·V | `attn.py:32-44` |
| Added | `decay_a` plumbing in `Informer`/`InformerStack` | construction | `model.py:16,31,50,52,89,107,127,129` |
| Added (inert) | `test_attn.py`: a two-line top-level `def __init__(…, decay_a=0.5): self.decay_a = decay_a`. It parses but is imported nowhere. It was added in commit `12dddbf` (2026-05-16) together with `exp1_post_phase2_alpha0.5.sh`. | — | `POST/models/test_attn.py:1-2` |
| Removed | `+ self.position_embedding(x)` | embedding | `embed.py:109` |
| Unchanged | ProbAttention, AttentionLayer, all encoder/decoder/embedding classes other than the `DataEmbedding.forward` sum | — | — |

`diff -u Informer2020-original/models/attn.py POST/models/attn.py` shows five hunks (`11c11`, `16a17`, `23a25`, `29a32,33`, `30a35,44`) that form two semantic changes (the rest are blank/comment lines):
1. The signature and storage of `decay_a` (semantic).
2. The 10-line block (`:35-44`) inserted between `torch.softmax` at `:34` and the value einsum at `:45` (semantic). The comments (`:32-33`, `:42`, `:44`) are cosmetic.

Diff against PRE: see `knowledge_transfer/comparisons/distance_family.md` §2.

---

## E. Experimental rationale

1. **Documented** (`POST/README.md`, not proof):
   - The experiment tests "whether the ORDER of distance decay application relative to softmax affects forecasting performance" (`README.md:4-6`).
   - It was "directly motivated by mentor feedback that the distance decay in Exp1 is 'too aggressive'" (`README.md:45-48`).
   - It expected post-softmax to be "softer" (`README.md:37-42`).
   - The notebook markdown (`exp1_post.ipynb` cells 8, 14, 15) records the author's post-hoc reading that post-softmax is worse.
   - Notebook 2's markdown (cell 5) says the 12-run alpha=0.5 job "got interrupted", which is why `exp1_remaining_ball.sh` exists.
2. **Inferred:** the alpha=0.5 Phase 2 (notebook 2) was meant to test a gentler decay after the April Phase 2 at alpha=1.0. `test_attn.py` looks like a scratch note of the intended `decay_a=0.5` default.
3. **Unknown:** why α is not renormalized after multiplication; whether sub-stochastic rows were intended; why the α change was made by `sed` on a default rather than with `--decay_a`. All NOT ESTABLISHED FROM CODEBASE.

---

## F. What it isolates

- **Versus vanilla:** two simultaneous changes, the same as PRE: PE is removed and post-softmax distance decay is added. This is **not** a single-factor ablation against a PE-ful Informer.
- **Versus PRE:** only `attn.py` differs, so code-wise it is a one-file, one-block change: the position of the α multiply. Conceptually that one change bundles two effects:
  - (i) where α acts: on logits vs on probabilities;
  - (ii) whether attention rows remain normalized.

  Pre keeps rows stochastic. Post makes them sub-stochastic. A "post-softmax + renormalize" control would be needed to separate these two effects. It does not exist.
- **Other confounders:**
  - No seeding. Seed is a label only: there is no `--seed` in `main_informer.py`, and grep for `manual_seed`/`np.random.seed`/`random.seed` over `Informer2020-original/**/*.py` returns nothing.
  - Effective α is unknown for the April runs (G1) and is 1.0, not 0.5, for the May runs per code (C3).
  - Cross-attention indices are misaligned (C1).
- **Legitimate conclusions from code:** the folder implements PE-free Informer with fixed multiplicative decay on post-softmax attention probabilities, without renormalization, in all three FullAttention sites. Comparisons of α values within this folder cannot be supported by the repo, because of G1 and C3.

---

## G. Implementation-specific observations

**G1. The April runs (notebook 1) used scripts that are not in the repo.**
- `exp1_post_phase1.sh` and `exp1_post_phase2.sh` are absent.
- The printed Namespaces in cells 6 and 11 contain **no `decay_a`** and no `pe_mode`, so the executed `main_informer.py` had no `--decay_a` argument.
- How the run-name α values (0.5/1.0/2.0) were applied is NOT ESTABLISHED. If they used the same `sed`-on-`attn.py`-default technique as the May scripts, the `model.py:31,50,52` explicit argument would override it, and **every April run would also have been a = 1.0**. That is an inference, not established.

**G2. May run: the alpha label does not match the code (C3).** Every Namespace prints `decay_a=1.0`, and the `sed` edit is overridden by `model.py`.

**G3. `README.md:115-118` is inconsistent with the repo.**
- It tells the reader to run `exp1_post_phase2_alpha0.5.sh` for Phase 2 and adds "despite the filename, Phase 2 was executed with alpha=1.0 … See exp1_post.ipynb".
- The script it names hard-codes `ALPHA="0.5"` (`:30`) and labels runs `alpha0.5`.
- The alpha=1.0 Phase 2 in `exp1_post.ipynb` cell 11 was produced by the missing `exp1_post_phase2.sh`.

**G4. `git checkout ./models/` at `exp1_alpha_0.5.sh:106`.**
- This would run inside `Informer2020-original/`.
- `exp1_remaining_ball.sh:103` says "the directory isn't a git repo".
- In the recorded May session the 12-run script was interrupted (pasted log ends mid-run 11), so this line was never reached.
- If the Drive folder *were* a git checkout, this line would revert `models/` to the committed versions after the runs, which is harmless to results.

**G5. Interrupted run and re-run.**
- `exp1_remaining_ball.sh` renames old logs to `.old_<timestamp>` (`:44-48`) and re-runs seed 2023 at pl 192 and 336.
- Its output says it renamed an existing `…pred336_seed2023.log`, but the pasted log never reached that run. Where that 336 log came from is NOT ESTABLISHED.

**G6. Status detection is better here than in PRE.** These scripts check `grep -q "^mse:"` after the pipeline (`exp1_alpha_0.5.sh:88-95`). A crash is therefore reported as FAILED even though `tee` masks the exit code. Resume logic also keys on `^mse:` (`:50`).

**G7. `output_attention` would return the decayed, unnormalized Â** (`attn.py:47-48`). Anyone visualizing it must not read it as a probability map. In all runs `output_attention=False`.

**G8. The current repo cannot run these scripts.** The current `exp_informer.py:54` passes `pe_mode=`, which `POST/models/model.py:12-16` does not accept (TypeError). Static reading; not executed.

**G9. Edge cases.** Same as PRE: a=0 gives α≡0.5; a<0 gives α(0)=0. Efficiency: α is rebuilt every forward pass.

**G10. Notebook commentary mixes sources.** `exp1_post.ipynb` cell 8 compares the April post Phase-1 values to PRE Phase-1 values. The PRE reference table printed in cell 6 is hard-coded text in the missing script, not a computation.

---

## H. Code references

| Claim | path:line | Class/function |
|---|---|---|
| Mask before softmax | `experiments/exp1_distance_post_softmax/models/attn.py:26-30` | `FullAttention.forward` |
| Softmax(scale·scores) then dropout | `…/attn.py:34` | `FullAttention.forward` |
| dist_matrix \|i−j\| [L,S] | `…/attn.py:36-38` | `FullAttention.forward` |
| α formula | `…/attn.py:40` | `FullAttention.forward` |
| α multiplies probabilities, no renormalization | `…/attn.py:43-45` | `FullAttention.forward` |
| Returns decayed A if `output_attention` | `…/attn.py:47-48` | `FullAttention.forward` |
| Default `decay_a=1.0` | `…/attn.py:11` | `FullAttention.__init__` |
| Explicit `decay_a=decay_a` to all attentions | `…/model.py:31,50,52` | `Informer.__init__` |
| Informer default `decay_a=1.0` | `…/model.py:16` | `Informer.__init__` |
| PE not added | `…/embed.py:109` | `DataEmbedding.forward` |
| `sed` changes only the attn default | `…/exp1_alpha_0.5.sh:33`; `…/exp1_remaining_ball.sh:32` | shell |
| No `--decay_a` passed | `…/exp1_alpha_0.5.sh:57-86`; `…/exp1_remaining_ball.sh:56-85` | shell |
| `cp -r models/*` | `…/exp1_alpha_0.5.sh:25`; `…/exp1_remaining_ball.sh:25` | shell |
| Inert fragment | `…/models/test_attn.py:1-2` | top-level `__init__` |
| `--decay_a` parse (current runner) | `Informer2020-original/main_informer.py:41` | module |
| Runner kwargs (current) | `Informer2020-original/exp/exp_informer.py:54-55` | `Exp_Informer._build_model` |

---

## I. Results present in repo

The alpha column is the **run-name label**. Effective α: unknown for notebook 1 (G1); 1.0 per code for notebook 2 (C3). Seeds are labels only.

### I.1 `exp1_post.ipynb`, Phase 1 (cell 6, executed output, 2026-04-05 09:43–10:01 UTC). Single runs.

| Run name | Phase | pl | seed | alpha (label) | MSE | MAE | Source |
|---|---|---|---|---|---|---|---|
| exp1post_ph1_ETTh1_alpha0.5_pred96_seed2021 | 1 | 96 | 2021 | 0.5 | 0.9369711875915527 | 0.7260536551475525 | exp1_post.ipynb cell 6 |
| exp1post_ph1_ETTh1_alpha0.5_pred192_seed2021 | 1 | 192 | 2021 | 0.5 | 1.0284911394119263 | 0.7714496850967407 | cell 6 |
| exp1post_ph1_ETTh1_alpha1.0_pred96_seed2021 | 1 | 96 | 2021 | 1.0 | 0.8992418050765991 | 0.7045114040374756 | cell 6 |
| exp1post_ph1_ETTh1_alpha1.0_pred192_seed2021 | 1 | 192 | 2021 | 1.0 | 1.0779473781585693 | 0.7826637029647827 | cell 6 |
| exp1post_ph1_ETTh1_alpha2.0_pred96_seed2021 | 1 | 96 | 2021 | 2.0 | 0.95578932762146 | 0.7271323800086975 | cell 6 |
| exp1post_ph1_ETTh1_alpha2.0_pred192_seed2021 | 1 | 192 | 2021 | 2.0 | 1.03753662109375 | 0.7738386392593384 | cell 6 |

### I.2 `exp1_post.ipynb`, Phase 2 (cell 11, executed output, 2026-04-05 10:09–10:46 UTC). Run names say **alpha1.0**. Single runs.

| Run name | Phase | pl | seed | alpha (label) | MSE | MAE | Source |
|---|---|---|---|---|---|---|---|
| exp1post_ph2_ETTh1_alpha1.0_pred48_seed2021 | 2 | 48 | 2021 | 1.0 | 0.8222159743309021 | 0.6654097437858582 | cell 11 |
| exp1post_ph2_ETTh1_alpha1.0_pred96_seed2021 | 2 | 96 | 2021 | 1.0 | 0.9205813407897949 | 0.704178512096405 | cell 11 |
| exp1post_ph2_ETTh1_alpha1.0_pred192_seed2021 | 2 | 192 | 2021 | 1.0 | 1.1061111688613892 | 0.804437518119812 | cell 11 |
| exp1post_ph2_ETTh1_alpha1.0_pred336_seed2021 | 2 | 336 | 2021 | 1.0 | 1.1292598247528076 | 0.8098345398902893 | cell 11 |
| exp1post_ph2_ETTh1_alpha1.0_pred48_seed2022 | 2 | 48 | 2022 | 1.0 | 0.800753653049469 | 0.6491311192512512 | cell 11 |
| exp1post_ph2_ETTh1_alpha1.0_pred96_seed2022 | 2 | 96 | 2022 | 1.0 | 0.8767201900482178 | 0.7195665240287781 | cell 11 |
| exp1post_ph2_ETTh1_alpha1.0_pred192_seed2022 | 2 | 192 | 2022 | 1.0 | 1.0930347442626953 | 0.7798002362251282 | cell 11 |
| exp1post_ph2_ETTh1_alpha1.0_pred336_seed2022 | 2 | 336 | 2022 | 1.0 | 1.1409940719604492 | 0.8024703860282898 | cell 11 |
| exp1post_ph2_ETTh1_alpha1.0_pred48_seed2023 | 2 | 48 | 2023 | 1.0 | 0.7447344660758972 | 0.6558874249458313 | cell 11 |
| exp1post_ph2_ETTh1_alpha1.0_pred96_seed2023 | 2 | 96 | 2023 | 1.0 | 0.9011887311935425 | 0.7021862268447876 | cell 11 |
| exp1post_ph2_ETTh1_alpha1.0_pred192_seed2023 | 2 | 192 | 2023 | 1.0 | 1.0300650596618652 | 0.7551295161247253 | cell 11 |
| exp1post_ph2_ETTh1_alpha1.0_pred336_seed2023 | 2 | 336 | 2023 | 1.0 | 1.089402437210083 | 0.7954755425453186 | cell 11 |

**Computed means (by me; n=3; Phase 2 alpha1.0 label):**

| pl | Mean MSE | Mean MAE |
|---|---|---|
| 48 | (0.8222159743309021 + 0.800753653049469 + 0.7447344660758972)/3 = 0.7892346978187561 | (0.6654097437858582 + 0.6491311192512512 + 0.6558874249458313)/3 = 0.6568094293276469 |
| 96 | (0.9205813407897949 + 0.8767201900482178 + 0.9011887311935425)/3 = 0.8994967540105184 | (0.704178512096405 + 0.7195665240287781 + 0.7021862268447876)/3 = 0.7086437543233236 |
| 192 | (1.1061111688613892 + 1.0930347442626953 + 1.0300650596618652)/3 = 1.0764036575953166 | (0.804437518119812 + 0.7798002362251282 + 0.7551295161247253)/3 = 0.7797890901565552 |
| 336 | (1.1292598247528076 + 1.1409940719604492 + 1.089402437210083)/3 = 1.1198854446411133 | (0.8098345398902893 + 0.8024703860282898 + 0.7954755425453186)/3 = 0.8025934894879659 |

### I.3 `Exp1_post_alpha0_5.ipynb`, Phase 2 "alpha0.5" label (2026-05-16)

The **printed Namespace in every run says `decay_a=1.0`**, and the effective α per code is 1.0 (C3).

**Executed code-cell output (cell 7, `exp1_remaining_ball.sh`).** Single runs:

| Run name | Phase | pl | seed | alpha (label) | MSE | MAE | Source |
|---|---|---|---|---|---|---|---|
| exp1post_ph2_ETTh1_alpha0.5_pred192_seed2023 (re-run) | 2 | 192 | 2023 | 0.5 (label; code ⇒ 1.0) | 1.0402499437332153 | 0.7550259828567505 | Exp1_post_alpha0_5.ipynb cell 7 |
| exp1post_ph2_ETTh1_alpha0.5_pred336_seed2023 (re-run) | 2 | 336 | 2023 | 0.5 (label; code ⇒ 1.0) | 1.0935609340667725 | 0.7818585634231567 | cell 7 |

**Not an executed output.** The following 10 runs appear only as text pasted into **markdown cell 4**, preceded by `>>>>>>>testing : …` lines. Cell 8, also markdown, repeats them rounded to 10 decimals. I list them for completeness with this provenance flag. They do not meet the "printed in a cell output" standard.

| Run name | pl | seed | alpha (label) | MSE | MAE | Source |
|---|---|---|---|---|---|---|
| exp1post_ph2_ETTh1_alpha0.5_pred48_seed2021 | 48 | 2021 | 0.5 | 0.8368735313415527 | 0.7083427309989929 | markdown cell 4 (pasted) |
| exp1post_ph2_ETTh1_alpha0.5_pred96_seed2021 | 96 | 2021 | 0.5 | 0.9341089129447937 | 0.7257674932479858 | markdown cell 4 |
| exp1post_ph2_ETTh1_alpha0.5_pred192_seed2021 | 192 | 2021 | 0.5 | 1.0011125802993774 | 0.7463927865028381 | markdown cell 4 |
| exp1post_ph2_ETTh1_alpha0.5_pred336_seed2021 | 336 | 2021 | 0.5 | 1.0854859352111816 | 0.785200297832489 | markdown cell 4 |
| exp1post_ph2_ETTh1_alpha0.5_pred48_seed2022 | 48 | 2022 | 0.5 | 0.7947472333908081 | 0.6721062660217285 | markdown cell 4 |
| exp1post_ph2_ETTh1_alpha0.5_pred96_seed2022 | 96 | 2022 | 0.5 | 0.9021872878074646 | 0.6953125596046448 | markdown cell 4 |
| exp1post_ph2_ETTh1_alpha0.5_pred192_seed2022 | 192 | 2022 | 0.5 | 1.0810928344726562 | 0.7923176884651184 | markdown cell 4 |
| exp1post_ph2_ETTh1_alpha0.5_pred336_seed2022 | 336 | 2022 | 0.5 | 1.1433380842208862 | 0.8151294589042664 | markdown cell 4 |
| exp1post_ph2_ETTh1_alpha0.5_pred48_seed2023 | 48 | 2023 | 0.5 | 0.8547910451889038 | 0.7146947383880615 | markdown cell 4 |
| exp1post_ph2_ETTh1_alpha0.5_pred96_seed2023 | 96 | 2023 | 0.5 | 0.9504245519638062 | 0.7206427454948425 | markdown cell 4 |

The pasted run 11 (pl192 seed2023) ends after epoch 1 and has no MSE.

**Computed means (by me) mixing pasted runs with the 2 executed re-runs, n=3 each.** These are mixed-provenance and labelled alpha0.5 but are effectively α=1.0 per code:

| pl | Mean MSE | Mean MAE |
|---|---|---|
| 48 | (0.8368735313415527 + 0.7947472333908081 + 0.8547910451889038)/3 = 0.8288039366404215 | (0.7083427309989929 + 0.6721062660217285 + 0.7146947383880615)/3 = 0.698381245136261 |
| 96 | (0.9341089129447937 + 0.9021872878074646 + 0.9504245519638062)/3 = 0.9289069175720215 | (0.7257674932479858 + 0.6953125596046448 + 0.7206427454948425)/3 = 0.7139075994491577 |
| 192 | (1.0011125802993774 + 1.0810928344726562 + 1.0402499437332153)/3 = 1.040818452835083 | (0.7463927865028381 + 0.7923176884651184 + 0.7550259828567505)/3 = 0.7645788192749023 |
| 336 | (1.0854859352111816 + 1.1433380842208862 + 1.0935609340667725)/3 = 1.10746165116628 | (0.785200297832489 + 0.8151294589042664 + 0.7818585634231567)/3 = 0.7940627733866373 |

**Absent combinations:**
- No Phase 1 runs at pl 48, 336 or 720.
- No Phase 2 at α label 2.0.
- No α=0.5 Phase 2 in which α was actually 0.5.
- No pl 720.
- No ProbSparse runs.
- No renormalized post-softmax variant.
- No RMSE, MAPE or MSPE printed.

---

## J. Open questions (NOT ESTABLISHED FROM CODEBASE)

1. The content of `exp1_post_phase1.sh` (7463 bytes on Drive) and `exp1_post_phase2.sh`, and how they set α in the April runs.
2. The effective α in the April runs (G1).
3. Whether the Drive `model.py` on 2026-05-16 equalled the repo copy. If it did, the "alpha0.5" runs used a=1.0.
4. The origin of the pre-existing `…pred336_seed2023.log` that `exp1_remaining_ball.sh` renamed.
5. The content of `experiments/exp1_distance_post_softmax/setup_dataset.sh`, which the notebook ran but which is absent from the repo.
6. Whether non-normalized post-softmax rows were intended.
7. Whether cross-attention decay with misaligned indices was intended.
8. Run-to-run noise floor. With no seeding, differences between single runs, such as α comparisons, cannot be separated from noise.
9. The contents of the embedded images in `exp1_post.ipynb` cells 7, 12 and 13.
