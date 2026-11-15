# Full LOD (Distance Post-Softmax) (`experiments/exp6_lod_post`)

All paths are relative to the repository root `/Users/nehaamin/Desktop/PRL-SHIVANSH/Dist-Abl-PRL-All-Exs-ETTH1`. Line numbers refer to the files as they are on disk now. Nothing was executed. The notebook was parsed with `python3 -I`.

**Files actually read in full for this dossier:**
- Every file in `experiments/exp6_lod_post/`: `models/__init__.py`, `models/attn.py`, `models/decoder.py`, `models/embed.py`, `models/encoder.py`, `models/legendre_embedding.py`, `models/model.py`, `exp6_lod_post_phase1.sh`, `exp6_lod_post_ph2.sh`, `exp6_lod_post_phase2_a0.5.sh` (diffed against `ph2.sh`), `README-E6-POST.md`, and every cell and output of `EXP_6_LOD_POST.ipynb`.
- All exp6_lod_pre files, diffed file by file against this folder.
- `Informer2020-original/main_informer.py`, `exp/exp_informer.py`, `exp/exp_basic.py`, `utils/masking.py`, plus the relevant parts of `data/data_loader.py` and `models/{attn,embed,model}.py`.

The detailed derivations shared with the pre arm (Label, Order, encoder/decoder flow, cross-attention misalignment) are written out in full in `knowledge_transfer/dossiers/exp6_lod_pre.md`. They are restated here with this folder's own line numbers. Every exp6_lod_post file was checked by `diff` against the pre version (see D and the comparison file).

---

## A. Identity

| Item | Value |
|---|---|
| Folder | `experiments/exp6_lod_post` |
| Paper-facing name | Full LOD (Distance Post-Softmax) |
| Role | Same Label + Order structure as exp6_lod_pre. The Distance decay `alpha(i,j)=1/(1+|i-j|^a)` multiplies the attention probabilities **after** softmax and attention dropout, with **no renormalization**. Unlike pre, δ (the Order signal) gets no dropout. |
| Entry point | `EXP_6_LOD_POST.ipynb`. Cells 0–3 do the Colab setup. Cell 4 runs `exp6_lod_post_phase1.sh`. Markdown cell 5 says "Alpha 0.5 had best performence and hence was carried forward into phase 2". Cell 6 runs `exp6_lod_post_ph2.sh`. **`exp6_lod_post_phase2_a0.5.sh` is never invoked.** It differs from `ph2.sh` only by a trailing newline (diff at line 261), so the two are functionally identical. |
| Runner | `Informer2020-original/main_informer.py` → `exp/exp_informer.py` → `models.model.Informer` |
| Executed model code (intended) | All seven files of `experiments/exp6_lod_post/models/` are copied (`exp6_lod_post_phase1.sh:86-91,95`, `exp6_lod_post_ph2.sh:72-81`). `legendre_embedding.py` is also copied to `Informer2020-original/legendre_embedding.py` (`phase1.sh:96`, `ph2.sh:82`). |
| Shared (not overwritten) | `main_informer.py`, `exp/`, `data/`, `utils/` (with `utils/tools.py` patched by notebook cell 3) |
| After the runs | `git checkout ./models/` and `rm -f legendre_embedding.py` (`phase1.sh:186-188`, `ph2.sh:170-172`). The notebook prints "Updated 7 paths from the index" after cells 4 and 6. |

**Import check.** The imports are the same as in pre: `models/embed.py:4` has the bare `from legendre_embedding import ...`, which resolves to the root copy through `sys.path[0]`=`Informer2020-original/`. `models/model.py:5-9` imports only modules that are copied or shared. **No stale imported module.**

**CLI flags.**
- `--decay_a` is parsed at `main_informer.py:41` and forwarded at `exp_informer.py:55`. The notebook Namespace shows `decay_a` ∈ {0.5,1.0,2.0} in Phase 1 and 0.5 in Phase 2, with `attn='full'` throughout.
- `pe_mode` is swallowed by `**kwargs` (`model.py:16`). The ph2 script comment says so (`ph2.sh:23`).
- **No seed argument exists anywhere** (`main_informer.py:9-67`). `SEED` only appears in the run name.

---

## B. Architectural reconstruction

The configuration is the same as in pre: `phase1.sh:136-166`, `ph2.sh:120-150` (`--attn full --seq_len 96 --label_len 48 --e_layers 2 --d_layers 1 --d_model 512 --n_heads 8 --d_ff 2048 --dropout 0.05 --embed timeF --freq h`, with `distil=True` and `mix=True`).

1. **Inputs:** `x_enc` [B,96,7] and `x_mark_enc` [B,96,4]. `x_dec` is the last 48 steps plus P zeros, giving [B,48+P,7] (`exp_informer.py:269-273`, `data_loader.py:82`).
2. **Embedding** `DataEmbedding.forward` (`embed.py:106-127`):
   - `value_emb` = circular Conv1d (`embed.py:108`, defined at `:31-32`).
   - `delta_x = value_emb - roll(value_emb,1)`, and `delta_x[:,0]=0` (`:112-113`).
   - `temporal_emb` = Linear(4→512) (`:116`, `:86-95`).
   - `legendre_pos` (`:119`).
   - `combined_emb = value_emb + temporal_emb + legendre_pos` (`:122`).
   - **`return self.dropout(combined_emb), delta_x`** (`:127`). δ gets no dropout.
   - Sinusoidal PE is not instantiated (`:97-104`).
3. **Encoder** (`encoder.py`, byte-identical to pre, md5 `fe92dbaf`):
   - Layer 1 (L=96): Q/K come from the combined embedding and V from δ (`encoder.py:43-47`, `attn.py:171-172`). Then residual, FFN and norms.
   - ConvLayer is applied to the hidden state and, with the same module, to δ (`encoder.py:72-74`). Length goes 96→48.
   - Layer 2 (L=48): V comes from ConvLayer(δ).
   - Final LayerNorm.
4. **Decoder embedding:** the same `DataEmbedding`, returning `(dropout(combined_dec), delta_dec)` (`model.py:25,80`).
5. **Decoder** (`decoder.py:20-38`):
   - Self-attention: masked FullAttention, `decay_a` **not passed** so it defaults to 1.0 (`model.py:52`). V comes from `delta_dec` (`decoder.py:24`).
   - Cross-attention: `FullAttention(False, ..., decay_a=decay_a)` (`model.py:54-55`), with K/V from `enc_out` and `delta_values=None` (`decoder.py:31`).
6. **Output:** Linear(512→7), returning the last P steps (`model.py:68,82,89`).

| Attention | Q, K from | V from | Distance |
|---|---|---|---|
| Encoder self, layer 1 | dropout(value+temporal+Legendre) | δ (no dropout) | `--decay_a`, post-softmax |
| Encoder self, layer 2 | hidden state | ConvLayer(δ) | `--decay_a`, downsampled indices |
| Decoder self | dropout(decoder combined) | decoder δ (no dropout) | **1.0 fixed**, post-softmax, causal |
| Cross | Q: decoder state, K: enc_out | enc_out | `--decay_a`, |i-j| without alignment |

---

## C. Mathematical reconstruction

### C1. Label: `LegendrePositionEmbedding` (`models/legendre_embedding.py:4-32`, 34 lines)

The algorithm is identical to the pre version. The only difference is that scaling is written `P / (self.d_model ** 0.5)` (`:29-30`) instead of `P / math.sqrt(self.d_model)`. For d_model=512 both give exactly 22.627416997969522 (checked in Python: `math.sqrt(512)==512**0.5` is `True`), so the difference is **cosmetic**.

- Grid: `x_k = 2k/(L-1) - 1` over the **current** L (`:15-18`), so the encoder uses L=96 and the decoder uses L=48+P. Columns are degrees 0..511, computed with the Bonnet recurrence (`:21-27`). Each value is divided by sqrt(512).
- The embedding has no buffer or parameter and `max_len` is unused (`:5-8`). It is recomputed every forward and returned as an expand view (`:32`).
- Consequences (see the pre dossier C1): entries are at most 0.0442 in magnitude; column 0 is a constant; labels for the same timestamp differ between encoder and decoder; the grid depends on pred_len.

### C2. Order: δ = first difference of the value embedding (`embed.py:112-113,127`)

- `δ_i = v_i - v_{i-1}` for i ≥ 1 and `δ_0 = 0`. Because TokenConv is linear and circular, `δ_i = Σ_k W_k (x_{i+k} - x_{i+k-1})`; the bias cancels.
- **No dropout on δ** (`embed.py:127`). In pre, `dropout(delta_x)` is applied (`exp6_lod_pre/models/embed.py:128`).
- δ is used only as the V input (`attn.py:171-172`), in encoder layer 1, encoder layer 2 (after the shared ConvLayer, `encoder.py:73-74`) and decoder self-attention. It is not used in cross-attention.
- It is never recomputed from hidden states. No self-attention V sees processed hidden states.
- In the decoder, δ is ≈0 across most of the zero-padded prediction block, so V there is ≈ the projection bias.

### C3. Distance: post-softmax multiplicative decay without renormalization (`attn.py:19-54`, `FullAttention.forward`)

```python
scores = torch.einsum("blhe,bshe->bhls", queries, keys)                 # :25
if self.mask_flag: ... scores.masked_fill_(attn_mask.mask, -np.inf)     # :27-31
A = self.dropout(torch.softmax(scale * scores, dim=-1))                 # :34
dist_matrix = torch.abs(q_idx - k_idx).float()                          # :38-40  [L,S]
alpha = 1.0 / (1.0 + dist_matrix ** self.decay_a)                       # :43
A = A * alpha.unsqueeze(0).unsqueeze(0)                                  # :46  [B,H,L,S]*[1,1,L,S]
V = torch.einsum("bhls,bshd->blhd", A, values)                          # :49
```

- Math: `Â_ij = Dropout(softmax_j(q_i·k_j / sqrt(E)))` with masked logits at -inf. Then `A'_ij = α_ij · Â_ij` and `out_i = Σ_j A'_ij v_j`.
- Order of operations: raw scores → causal mask (decoder self only) → ×scale → softmax → **dropout** → ×α → ·V. Dropout comes **before** α. The dropout mask and its 1/(1-p)=1/0.95 rescale are applied to the softmax output, and α is multiplied in afterwards.
- **No renormalization.** Row sums are `r_i = Σ_j α_ij Â_ij`, which is at most 1 before dropout and strictly less than 1 unless all mass sits on j=i. Every off-diagonal weight is at least halved, because α=0.5 at distance 1 for every a. Masked entries are already 0, so α does not interact with the mask.
- **Subtle consequence 1 (exact, from linearity):** `v_j = W_v δ_j + b_v`, so `out_i = Σ_j A'_ij W_v δ_j + r_i · b_v`. The value bias enters scaled by a **position- and content-dependent row sum** `r_i`. In pre, rows sum to 1 and the bias term is constant (before dropout). Post therefore injects an extra position-dependent signal through `r_i`. One reason is that edge positions have fewer near neighbours.
- **Subtle consequence 2 (from the formula):** the output magnitude shrinks. With a=0.5 and L=96, the smallest α in a row is 1/(1+sqrt(95)) ≈ 0.093, so `r_i ≥ 0.093` before dropout (in training mode dropout can zero entries, so the bound need not hold). With a=2 and distance d, α≈1/d². Downstream `out_projection`, the residual and LayerNorm see a down-scaled attention output. The README phrase "Maintains sum-to-one property (approximately)" (`README-E6-POST.md:93`) and the sanity check `A_sum.allclose(1, atol=0.1)` (`README-E6-POST.md:599-600`) are **not** satisfied by this code in general (inferred from the formula; not run).
- **Cross-attention (L_Q=48+P, S=48):** `|i-j|` is counted from 0 on both sides, with no temporal alignment (see the pre dossier C3). For prediction tokens i ≥ 48 the smallest distance is i-47. With a=2 and P=336, the last tokens have α≈8.9e-6 for all keys, so cross-attention output for those tokens is ≈0 (plus `r_i·b_v`, also ≈0). **Cross-attention is effectively switched off for far-horizon decoder tokens** when a is large. Pre behaves differently: there the same α turns cross-attention into near-uniform averaging (inferred from the formulas).
- Gradient: `∂L/∂Â_ij = α_ij ∂L/∂A'_ij`. Logit gradients pass through the softmax Jacobian of these α-scaled upstream gradients. Gradients into `v_j` from query i are scaled by `A'_ij`. α itself has no gradient.
- `ProbAttention` is unchanged and has no `decay_a`. It is unused because `--attn full`.

---

## D. Exact differences from the reference Informer and from exp6_lod_pre

**Compared with the reference FullAttention** (`Informer2020-original/models/attn.py:10-36`): the only change is `A = A * alpha` inserted between dropout(softmax) and the V einsum (`attn.py:38-46`), plus the `decay_a` constructor argument (`attn.py:11,17`). The other differences from the reference (Legendre in place of sinusoidal PE, δ as V, encoder/decoder threading, model signature) match the pre dossier section D, with this folder's lines: `embed.py:97-127`, `attn.py:162-174`, `encoder.py:38-101`, `decoder.py:20-48`, `model.py:16-81`.

**File-by-file diff with exp6_lod_pre** (raw `diff`):

| File | Difference | Classification |
|---|---|---|
| `attn.py` | Mask+softmax+dropout moved before the α computation, and α applied to `A` instead of `scores` (post lines 26-46 vs pre lines 27-46) | **Semantic**: the factor under study |
| `embed.py` | post `:127` `return self.dropout(combined_emb), delta_x` vs pre `:127-128` `return self.dropout(combined_emb), self.dropout(delta_x)` | **Semantic** (training-time only; dropout is the identity in eval). **A confounder.** |
| `legendre_embedding.py` | pre imports `math` and uses `math.sqrt`; post uses `** 0.5`; post adds two comments | Cosmetic (numerically identical for 512) |
| `decoder.py` | whitespace inside two comments (lines 24, 31) | Cosmetic |
| `model.py` | comment text at line 79 | Cosmetic |
| `encoder.py` | none (byte-identical) | — |
| `__init__.py` | none (both "\n# Made with Bob") | — |

---

## E. Experimental rationale

1. **Documented motivation:** `README-E6-POST.md:10-19` says it applies decay after normalization to "preserve the learned attention distribution". `phase1.sh:24-27` says "Pre: … [stronger suppression]; Post: … [softer, linear]". The Phase 1 decision guide (`phase1.sh` summary section) asks whether post beats Exp5b and Exp1-Pre and compares pre vs post at equal alpha. Notebook markdown cell 5 documents why only a=0.5 went to Phase 2.
2. **Inferred motivation:** this is the post-softmax arm of a 2-arm placement comparison with exp6_lod_pre, on top of the exp5b-style L+O model.
3. **Unknown:** why δ dropout was removed relative to pre (the scripts only state that it differs, `phase1.sh:18`); why the decoder self-attention keeps a=1.0. NOT ESTABLISHED FROM CODEBASE.

---

## F. What it isolates

- **Controlled within the folder:** all code and hyperparameters across the alpha sweep.
- **Changed:** `decay_a` in encoder self-attention and cross-attention. **Decoder self-attention is fixed at a=1.0.**
- **Confounders:**
  - No seeding (identical configs differ: a0.5/pred96 gave 0.79213947057724 in Phase 1, cell 4, and 0.7239963412284851 in Phase 2 with seed label 2021, cell 6).
  - Single runs in Phase 1.
  - Possible concurrent-notebook file contamination (G1).
  - Compared with pre: δ dropout.
  - Compared with exp5b: Legendre grid, decoder Order, distance added.
- **Clean?** It is an unseeded within-folder alpha sweep of one code version, under the caveats above. **The pre-vs-post comparison is not single-factor** (α placement and δ dropout both differ). Post also changes the attention row sums, so "placement" includes a change in normalization.
- **Legitimate conclusions:** only the printed MSE/MAE of these specific runs and their spread.

---

## G. Implementation-specific observations

1. **Concurrent execution with exp6_lod_pre on the same Drive directory (CRITICAL, unresolved; INFERENCE from timestamps).** The times below are the scripts' printed `date` lines, each from its own Colab VM clock; overlap assumes both clocks were correct UTC. Both notebooks use the same path string `/content/drive/MyDrive/Dist-Abl-PRL-All-Exs-ETTH1`; that this was the same physical Drive folder is likely but NOT ESTABLISHED FROM CODEBASE. Checkout times are the last `End:` line (checkout ran at or just after it).
   - Post Phase 1 (cell 4) ran 09:15:39–09:49:50 UTC on 16 Aug 2026. Post Phase 2 (cell 6) ran 09:54:19–10:58:20.
   - In parallel: pre Phase 2 a2.0 ran 08:56:19–10:11:54 (ending in `git checkout`), and pre Phase 2 a0.5 copied PRE files at 10:12:47.
   - **Post Phase 1** (all 6 runs) has no foreign copy event inside its window, so it ran POST code under any assumption.
   - **Post Phase 2**: runs 1–4 (starts 09:54:19–10:07:39) ran POST code. Run 5 (start 10:12:25) falls 31 s after pre a2.0's `git checkout` at 10:11:54 and before pre a0.5's copy at 10:12:47. Runs 6–12 (starts 10:17:08–10:52:03) fall after the pre a0.5 copy.
   - **If** writes propagated between the two Colab VMs, run 5 would have imported the git-index models and runs 6–12 would have imported **PRE** attention/embedding code.
   - Evidence against propagation: the HEAD index `Informer.__init__` (`Informer2020-original/models/model.py:13-18`) takes no `decay_a` and no `**kwargs`, so an index-model run should have crashed with a TypeError (`exp_informer.py:55`). All runs completed. This assumes the Drive repo's index held the committed `models/model.py` (local HEAD is a138b0c; the file was last changed in commit 849ad99, 27 Jul 2026), which is NOT ESTABLISHED. **Which code post Phase 2 runs 5–12 executed is NOT ESTABLISHED FROM CODEBASE.**
2. **Decoder self-attention ignores `--decay_a`** (`model.py:52`, default at `attn.py:11`). This contradicts `README-E6-POST.md:687` ("decay_a forwarded through all encoder and decoder attention layers").
3. **Rows do not sum to 1.** The value bias scales with the row sum, and attention output shrinks (C3).
4. **Cross-attention is nearly disabled at large a for far prediction tokens**, because distance is not aligned between decoder and encoder indices (C3).
5. **Shared ConvLayer/BatchNorm for x and δ** (`encoder.py:72-74`), so running statistics mix two distributions. Layer-2 V is ELU-transformed δ.
6. **Legendre** has the same issues as pre: labels depend on L; it is rebuilt each forward (a Python loop of 510 steps, twice per forward); `max_len` is unused.
7. `output_attention` (unused here) would return the α-scaled, non-normalized `A` (`attn.py:51-52`).
8. **README inconsistencies (documentation only):**
   - `README-E6-POST.md:472-475` cites "Exp6-Pre (α=1.0) MSE 0.8694 / 0.9571". Those numbers do not appear in `Exp6_LOD_PRE.ipynb`, where pre α=1.0 Phase 1 printed 1.0043070316314697 / 1.0571106672286987, and α=1.0 was the worst pre alpha, not the best.
   - `README-E6-POST.md:683` says the Legendre embedding is "Consistent with … exp5b". exp5b's Legendre uses a different grid (see the comparison file).

---

## H. Code references

| Claim | path:line | Class/function |
|---|---|---|
| Bare Legendre import | `experiments/exp6_lod_post/models/embed.py:4` | module |
| δ computation | `experiments/exp6_lod_post/models/embed.py:112-113` | `DataEmbedding.forward` |
| Combined Q/K embedding | `experiments/exp6_lod_post/models/embed.py:122` | same |
| No dropout on δ | `experiments/exp6_lod_post/models/embed.py:127` | same |
| Legendre grid | `experiments/exp6_lod_post/models/legendre_embedding.py:15-18` | `LegendrePositionEmbedding.forward` |
| Recurrence | `experiments/exp6_lod_post/models/legendre_embedding.py:21-27` | same |
| Scaling `** 0.5` | `experiments/exp6_lod_post/models/legendre_embedding.py:29-30` | same |
| Raw scores | `experiments/exp6_lod_post/models/attn.py:25` | `FullAttention.forward` |
| Mask before softmax | `experiments/exp6_lod_post/models/attn.py:27-31` | same |
| softmax + dropout | `experiments/exp6_lod_post/models/attn.py:34` | same |
| dist/alpha | `experiments/exp6_lod_post/models/attn.py:38-43` | same |
| α × probabilities, no renorm | `experiments/exp6_lod_post/models/attn.py:46,49` | same |
| decay_a default 1.0 | `experiments/exp6_lod_post/models/attn.py:11` | `FullAttention.__init__` |
| V from delta_values | `experiments/exp6_lod_post/models/attn.py:171-174` | `AttentionLayer.forward` |
| δ through ConvLayer | `experiments/exp6_lod_post/models/encoder.py:72-74` | `Encoder.forward` |
| Decoder δ in self-attention only | `experiments/exp6_lod_post/models/decoder.py:21-32` | `DecoderLayer.forward` |
| decay_a to encoder / cross; not decoder self | `experiments/exp6_lod_post/models/model.py:32-33,52,54-55` | `Informer.__init__` |
| Tuple unpacking | `experiments/exp6_lod_post/models/model.py:73-81` | `Informer.forward` |
| `--decay_a` parsed | `Informer2020-original/main_informer.py:41` | argparse |
| No seed | `Informer2020-original/main_informer.py:9-67` | argparse |
| decay_a forwarded | `Informer2020-original/exp/exp_informer.py:55` | `_build_model` |
| Copy list Phase 1 / Phase 2 | `experiments/exp6_lod_post/exp6_lod_post_phase1.sh:86-96`; `exp6_lod_post_ph2.sh:72-82` | script |
| Phase 1 sweep | `experiments/exp6_lod_post/exp6_lod_post_phase1.sh:110-116,164` | script |
| Phase 2 sweep (a fixed 0.5) | `experiments/exp6_lod_post/exp6_lod_post_ph2.sh:96-100,148` | script |
| Restore | `experiments/exp6_lod_post/exp6_lod_post_phase1.sh:186-188`; `ph2.sh:170-172` | script |
| Duplicate Phase 2 script | `experiments/exp6_lod_post/exp6_lod_post_phase2_a0.5.sh` (identical apart from a trailing newline at line 261) | script |

---

## I. Results present in repo

Source: `experiments/exp6_lod_post/EXP_6_LOD_POST.ipynb`. Each `mse:..., mae:...` line was paired with the preceding `>>>>>>>testing : informer_ETTh1_ftM_sl96_ll48_pl{P}_dm512_nh8_el2_dl1_df2048_atfull_fc5_ebtimeF_dtTrue_mxTrue_{RUN_ID}_0` line, and the same cell's Namespace confirms pred_len and decay_a. All values are **single runs**. Seed is a label only.

### Phase 1 (cell 4), seed label 2021

| RUN_ID | pred_len | alpha | MSE | MAE |
|---|---|---|---|---|
| exp6post_ph1_ETTh1_lod_post_a0.5_pred96_seed2021 | 96 | 0.5 | 0.79213947057724 | 0.6940954327583313 |
| exp6post_ph1_ETTh1_lod_post_a0.5_pred192_seed2021 | 192 | 0.5 | 0.8021528720855713 | 0.6937472224235535 |
| exp6post_ph1_ETTh1_lod_post_a1.0_pred96_seed2021 | 96 | 1.0 | 0.9164600372314453 | 0.7008794546127319 |
| exp6post_ph1_ETTh1_lod_post_a1.0_pred192_seed2021 | 192 | 1.0 | 1.1427932977676392 | 0.8031872510910034 |
| exp6post_ph1_ETTh1_lod_post_a2.0_pred96_seed2021 | 96 | 2.0 | 1.0846896171569824 | 0.7789736986160278 |
| exp6post_ph1_ETTh1_lod_post_a2.0_pred192_seed2021 | 192 | 2.0 | 1.1892716884613037 | 0.8282927870750427 |

### Phase 2, alpha = 0.5 (cell 6, `exp6_lod_post_ph2.sh`; runs 5–12 fall in the overlap window described in G1)

| RUN_ID | pred_len | seed label | MSE | MAE |
|---|---|---|---|---|
| exp6post_ph2_ETTh1_lod_post_a0.5_pred48_seed2021 | 48 | 2021 | 0.7353359460830688 | 0.6634814143180847 |
| exp6post_ph2_ETTh1_lod_post_a0.5_pred48_seed2022 | 48 | 2022 | 0.7317635416984558 | 0.6689267754554749 |
| exp6post_ph2_ETTh1_lod_post_a0.5_pred48_seed2023 | 48 | 2023 | 0.7185477614402771 | 0.6619631052017212 |
| exp6post_ph2_ETTh1_lod_post_a0.5_pred96_seed2021 | 96 | 2021 | 0.7239963412284851 | 0.6624867916107178 |
| exp6post_ph2_ETTh1_lod_post_a0.5_pred96_seed2022 | 96 | 2022 | 0.8194853067398071 | 0.7094253897666931 |
| exp6post_ph2_ETTh1_lod_post_a0.5_pred96_seed2023 | 96 | 2023 | 0.8214573264122009 | 0.7154382467269897 |
| exp6post_ph2_ETTh1_lod_post_a0.5_pred192_seed2021 | 192 | 2021 | 0.834628701210022 | 0.7170958518981934 |
| exp6post_ph2_ETTh1_lod_post_a0.5_pred192_seed2022 | 192 | 2022 | 0.8189764618873596 | 0.7027294039726257 |
| exp6post_ph2_ETTh1_lod_post_a0.5_pred192_seed2023 | 192 | 2023 | 0.8609811663627625 | 0.7218409180641174 |
| exp6post_ph2_ETTh1_lod_post_a0.5_pred336_seed2021 | 336 | 2021 | 0.9503873586654663 | 0.7660955190658569 |
| exp6post_ph2_ETTh1_lod_post_a0.5_pred336_seed2022 | 336 | 2022 | 0.9987733364105225 | 0.7828776836395264 |
| exp6post_ph2_ETTh1_lod_post_a0.5_pred336_seed2023 | 336 | 2023 | 0.9330756664276123 | 0.7554452419281006 |

### Computed means (alpha = 0.5; arithmetic shown; agrees with the script's printed 4-dp mean±population-std)

| pred_len | MSE: sum /3 = mean | MAE: sum /3 = mean | printed by script (cell 6) |
|---|---|---|---|
| 48 | (0.7353359460830688+0.7317635416984558+0.7185477614402771)=2.185647249221802 /3 = 0.7285490831 | 1.994371294975281/3 = 0.6647904317 | 0.7285±0.0072 / 0.6648±0.0030 |
| 96 | (0.7239963412284851+0.8194853067398071+0.8214573264122009)=2.364938974380493 /3 = 0.7883129915 | 2.087350428104401/3 = 0.6957834760 | 0.7883±0.0455 / 0.6958±0.0237 |
| 192 | (0.834628701210022+0.8189764618873596+0.8609811663627625)=2.514586329460144 /3 = 0.8381954432 | 2.141666173934937/3 = 0.7138887246 | 0.8382±0.0173 / 0.7139±0.0081 |
| 336 | (0.9503873586654663+0.9987733364105225+0.9330756664276123)=2.882236361503601 /3 = 0.9607454538 | 2.304418444633484/3 = 0.7681394815 | 0.9607±0.0278 / 0.7681±0.0113 |

**Absent combinations:** Phase 2 for a=1.0 and a=2.0; Phase 1 at pred_len 48/336; pred_len 720; other datasets; any run of `exp6_lod_post_phase2_a0.5.sh` itself (it is a duplicate and was never invoked). All 18 runs printed `STATUS: COMPLETED`, with 0 failed and 0 skipped.

---

## J. Open questions (NOT ESTABLISHED FROM CODEBASE)

1. Which code Phase 2 runs 5–12 actually imported, given the concurrent pre notebook (G1).
2. The Drive git index contents that `git checkout ./models/` restored.
3. Software and hardware versions (the README asserts a "T4 GPU" at `README-E6-POST.md:362`; the notebook output shown does not establish it).
4. The rationale for removing δ dropout relative to pre, and for fixing the decoder self-attention at a=1.0.
5. The source of the "Exp6-Pre α=1.0 0.8694/0.9571" numbers quoted in the README.
6. The per-run logs on Drive (`logs/exp6_lod_post_*`) are not in the repo.
