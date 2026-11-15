# Distance Decay - Pre Softmax (`experiments/exp1_distance_pre_softmax_decay`)

All paths are relative to the repo root `/Users/nehaamin/Desktop/PRL-SHIVANSH/Dist-Abl-PRL-All-Exs-ETTH1`. Line numbers refer to the files as they are on disk at the time of writing. "PRE" below means `experiments/exp1_distance_pre_softmax_decay`.

**Files I read in full:** `PRE/models/{__init__,attn,embed,encoder,decoder,model}.py`, `PRE/exp1_pre_distance.sh`, `PRE/exp1_pre_dist_phase2.sh`, `PRE/README-E1.md`, every code cell and every output of `PRE/exp1_phase1_pre.ipynb` (parsed with `python3 -I`; the embedded images in markdown cells 7 and 10 were not decoded), `Informer2020-original/main_informer.py`, `Informer2020-original/exp/exp_informer.py`, `Informer2020-original/utils/masking.py`, `Informer2020-original/utils/metrics.py`. **Partly read:** `Informer2020-original/data/data_loader.py` (`Dataset_ETT_hour` only), `Informer2020-original/utils/tools.py` (`adjust_learning_rate` only). **Also used:** git history (`git log`, `git show 00073ab:…`) of these files, to get the version of the shared runner that existed when the notebooks were committed.

---

## A. Identity

| Item | Value |
|---|---|
| Folder | `experiments/exp1_distance_pre_softmax_decay` |
| Paper-facing name | Distance Decay - Pre Softmax |
| Role in research design | The "Distance only" arm. It removes the sinusoidal absolute PE and adds a fixed index-distance multiplier on the attention logits before softmax. Its sibling `exp1_distance_post_softmax` applies the same multiplier after softmax instead (see `knowledge_transfer/comparisons/distance_family.md`). |
| Notebook | `PRE/exp1_phase1_pre.ipynb`. It holds both Phase 1 (cell 6) and Phase 2 (cell 9), despite its name. |
| Scripts invoked by the notebook | `!bash experiments/exp1_distance_pre_softmax_decay/exp1_pre_distance.sh` (cell 6), `!bash experiments/exp1_distance_pre_softmax_decay/exp1_pre_dist_phase2.sh` (cell 9) |
| Scripts in the repo | `PRE/exp1_pre_distance.sh` (Phase 1), `PRE/exp1_pre_dist_phase2.sh` (Phase 2). **Both were added to git on 2026-08-16 in commit `663f97e` ("missing scripts corrected"), about four months after the notebook ran (2026-04-05). Several clues show that the repo scripts are not byte-identical to the scripts that ran (see G1).** |
| Model files copied by the scripts | `__init__.py`, `attn.py`, `embed.py`, `encoder.py`, `decoder.py`, `model.py` (`PRE/exp1_pre_distance.sh:53-58`, `PRE/exp1_pre_dist_phase2.sh:56-61`) |
| Code that executes (according to the repo) | `PRE/models/attn.py`, `PRE/models/embed.py`, `PRE/models/encoder.py`, `PRE/models/decoder.py`, `PRE/models/model.py` (copied into `Informer2020-original/models/`), together with the uncopied `Informer2020-original/main_informer.py`, `exp/exp_informer.py`, `exp/exp_basic.py`, `data/data_loader.py`, `utils/{masking,tools,metrics,timefeatures}.py` |
| Imports check | `PRE/models/model.py:5-9` imports only `utils.masking`, `models.encoder`, `models.decoder`, `models.attn`, `models.embed`. `PRE/models/attn.py:8` imports `utils.masking`. Every `models.*` import is covered by the copy list, so there is **no stale-module risk** for this experiment's model package. A leftover `Informer2020-original/models/legendre_embedding.py` may exist but nothing imports it. |
| Files that differ from the shared runner's own `models/` | All five `.py` files are copied over the runner's versions. Relative to the closest vanilla-like reference in the repo, which is the `00073ab` (2026-04-21) git snapshot of `Informer2020-original/models/`: `attn.py` and `embed.py` differ semantically, `model.py` differs semantically (it adds `decay_a` plumbing) and in trailing whitespace (line endings do **not** differ: both this file and the `00073ab` `model.py` use CRLF on all 158 lines — verifier correction), and `encoder.py` and `decoder.py` are byte-identical to that snapshot (md5 `a90d3931`, `e2173c2e`). See D. |
| Byte-identical to sibling `exp1_distance_post_softmax` | `embed.py` (08c40203), `encoder.py` (a90d3931), `decoder.py` (e2173c2e), `model.py` (9a7ce13d), `__init__.py` (empty). I confirmed this with md5. **Only `attn.py` differs.** |

---

## B. Architectural reconstruction (forward pass as coded)

Configuration comes from the script flags (`PRE/exp1_pre_distance.sh:95-131`) and is confirmed by the printed `Namespace` in notebook cell 6: `--model informer --features M --seq_len 96 --label_len 48 --pred_len {96,192 | 48,96,192,336} --enc_in 7 --dec_in 7 --c_out 7 --d_model 512 --n_heads 8 --e_layers 2 --d_layers 1 --d_ff 2048 --factor 5 --dropout 0.05 --attn full --embed timeF --activation gelu --train_epochs 6 --batch_size 32 --patience 3 --learning_rate 1e-4 --lradj type1 --itr 1`. `distil=True` and `mix=True` are defaults (`main_informer.py:35,43`).

1. **Input batch** (`exp_informer.py:261-273`, `_process_one_batch`):
   - `x_enc`: [B, 96, 7], z-scored with train-split statistics (`data_loader.py:61-64`).
   - `x_mark_enc`: [B, 96, 4] time features. `timeenc=1` because `embed='timeF'` (`exp_informer.py:76`).
   - Decoder input `x_dec = cat(batch_y[:, :48, :], zeros[B, pred_len, 7])`, shape [B, 48+pred_len, 7] (`exp_informer.py:269-273`).
2. **Value embedding**: `TokenEmbedding`, Conv1d(7→512, k=3, circular padding) (`PRE/models/embed.py:26-38`).
3. **Temporal embedding**: `TimeFeatureEmbedding`, Linear(4→512), because `embed_type=='timeF'` (`embed.py:85-94`, selected at `embed.py:102`). **Kept.**
4. **Positional embedding**: `PositionalEmbedding` (sinusoidal buffer, max_len 5000) is **still constructed** at `embed.py:101`, but it is **not added** in `DataEmbedding.forward`, `embed.py:109`: `x = self.value_embedding(x) + self.temporal_embedding(x_mark)`. The object has no parameters (only a registered buffer `pe`, `embed.py:21`). It is dead code at run time, but `pe` still appears in the `state_dict`.
5. **Embedding dropout**: `embed.py:112`, p=0.05.
6. **Encoder** (`model.py:28-45`; `encoder.py:56-81`): with `e_layers=2` and `distil=True`:
   - EncoderLayer 0: self-attention on L=96 → ConvLayer (Conv1d + BatchNorm + ELU + MaxPool k=3 s=2 p=1, `encoder.py:5-24`) → length 48.
   - EncoderLayer 1: self-attention on L=48.
   - Final LayerNorm. Encoder output shape: [B, 48, 512].
   - Each EncoderLayer (`encoder.py:38-54`): `x = norm1(x + dropout(attn(x,x,x)))`, then a conv FFN with residual and `norm2`.
   - Self-attention is `AttentionLayer(FullAttention(mask_flag=False, …, decay_a=decay_a), mix=False)` (`model.py:31`). `Attn = FullAttention` because `attn='full'` (`model.py:26`).
7. **Decoder** (`model.py:47-62`; `decoder.py:5-36`), 1 layer:
   - Self-attention: `AttentionLayer(FullAttention(mask_flag=True, …, decay_a=decay_a), mix=True)` (`model.py:50`), with a causal `TriangularCausalMask` built inside `FullAttention` because `dec_self_mask=None` (`attn.py:38-42`).
   - Cross-attention: `AttentionLayer(FullAttention(mask_flag=False, …, decay_a=decay_a), mix=False)` (`model.py:52`). Queries are the decoder states [B, 48+pl, 512]; keys and values are the encoder output [B, 48, 512].
   - Each sub-block has residual + LayerNorm; then the conv FFN and `norm3` (`decoder.py:20-36`); then a final LayerNorm (`decoder.py:48-49`).
8. **Distance mechanism**: applied inside every `FullAttention.forward` call, so it acts in **all three** attention types (encoder self, decoder self, decoder cross). See C.
9. **Output projection**: Linear(512→7) (`model.py:65`). The prediction is `dec_out[:, -pred_len:, :]` (`model.py:81`).
10. **Loss and metric**: MSE loss on normalized data (`exp_informer.py:111-113`). The checkpoint with the best validation loss is reloaded (`exp_informer.py:192-193`). Test MSE and MAE come from `utils/metrics.py:11-15,26-33` and are printed as `mse:{}, mae:{}` (`exp_informer.py:223-224`). `inverse=False`, so the metrics are on the standardized scale.

---

## C. Mathematical reconstruction

### C1. Introduced operation: multiplicative index-distance decay on logits (pre-softmax)

Code: `PRE/models/attn.py:19-45`, `FullAttention.forward`.

```python
B, L, H, E = queries.shape                                   # :20
_, S, _, D = values.shape                                    # :21
scale = self.scale or 1./sqrt(E)                             # :22
scores = torch.einsum("blhe,bshe->bhls", queries, keys)      # :24
q_idx = torch.arange(L).unsqueeze(1).to(queries.device)      # :28
k_idx = torch.arange(S).unsqueeze(0).to(queries.device)      # :29
dist_matrix = torch.abs(q_idx - k_idx).float()               # :30
alpha = 1.0 / (1.0 + dist_matrix ** self.decay_a)            # :32
scores = scores * alpha.unsqueeze(0).unsqueeze(0)            # :35
if self.mask_flag: ... scores.masked_fill_(attn_mask.mask, -np.inf)   # :38-42
A = self.dropout(torch.softmax(scale * scores, dim=-1))      # :44
V = torch.einsum("bhls,bshd->blhd", A, values)               # :45
```

**Notation.**
- Batch b, head h, query index i ∈ {0..L−1}, key index j ∈ {0..S−1}.
- E = D = d_model / n_heads = 64, so scale = 1/√64 = 1/8 (`attn.py:22`; `AttentionLayer` sets d_keys = d_model // n_heads at `attn.py:147`).
- s_{bhij} = q_{bih}·k_{bjh}, tensor `scores`, shape [B, H, L, S].
- d_{ij} = |i − j|, tensor `dist_matrix`, shape [L, S], float32.
- a = `self.decay_a`, a Python float.
- α_{ij} = 1 / (1 + d_{ij}^a), tensor `alpha`, shape [L, S]. It is broadcast to [1, 1, L, S] (`:35`).
- M = causal mask (decoder self-attention only), with entries True where j > i (`utils/masking.py:3-7`, `triu(diagonal=1)`).

**Formula as executed.**

  s̃_{bhij} = α_{ij} · s_{bhij}

  s̃_{bhij} = −∞  if M_{ij}  (decoder self-attention only)

  A_{bhij} = Dropout_p( softmax_j( (1/√E) · s̃_{bhij} ) )

  out_{bih·} = Σ_j A_{bhij} · v_{bjh·}

**Where it sits.**
- The decay is applied to **raw logits, before scaling**. Since α > 0 and scale > 0 are both scalars per element, (1/√E)·(α·s) = α·((1/√E)·s). So "before or after scaling" makes no mathematical difference.
- It is applied **before masking**. The decay is finite and positive, so masked entries still become −∞ and the order does not matter.
- It is applied **before softmax** and therefore **before dropout**.
- The softmax renormalizes, so each row of A sums to 1 before dropout. During training, dropout rescales the kept entries by 1/(1−p), so rows sum to 1 only in expectation. At eval time rows sum to exactly 1.
- The softmax is **not followed by any further renormalization or mask**.

**Shapes.** All shapes below use `seq_len=96`, `label_len=48` and `e_layers=2`, `distil=True`.

| Attention site | L (= L_Q) | S (= L_K) | Mask |
|---|---|---|---|
| Encoder layer 0 self-attention | 96 | 96 | none (`mask_flag=False`, `model.py:31`) |
| Encoder layer 1 self-attention (after distil MaxPool) | 48 | 48 | none |
| Decoder self-attention | 48+pl | 48+pl | causal (`model.py:50`, `attn.py:38-42`) |
| Decoder cross-attention | 48+pl | 48 | none (`model.py:52`, `FullAttention(False, …)`) |

**Cross-attention with L_Q ≠ L_K.** The code builds `dist_matrix` of shape [L, S] = [48+pl, 48] using raw array indices, `|i − j|` (`attn.py:28-30`). It does **not** align the two index spaces.
- Decoder index i=0 is the first label-token timestep. In original encoder time that is position seq_len − label_len = 48. After distillation it is about encoder index 24.
- The code nevertheless treats decoder i=0 as closest to encoder j=0, which is the earliest encoder token.
- Every forecast query (i ≥ 48) has d_{ij} ≥ i − 47 for all keys. For pl=336 the last query has d ≥ 336, so α ≤ 1/337 ≈ 0.00297 when a=1.
- Note also that in encoder layer 1, one index step corresponds to about two original timesteps, because MaxPool has stride 2 (`encoder.py:16`). The same a therefore decays twice as fast per original timestep in that layer.

**Numerical values of α (computed from the formula):**

| d | a=0.5 | a=1.0 | a=2.0 |
|---|---|---|---|
| 0 | 1.0 | 1.0 | 1.0 |
| 1 | 0.5 | 0.5 | 0.5 |
| 2 | 0.41421 | 0.33333 | 0.2 |
| 10 | 0.24025 | 0.09091 | 0.0099 |
| 47 | 0.1273 | 0.02083 | 0.00045 |
| 95 | 0.09305 | 0.01042 | 0.00011 |
| 383 | 0.04861 | 0.0026 | 0.00001 |

Two facts to note. α(1) = 0.5 for every a. α(0) = 1 only because torch evaluates `0.0 ** a = 0` for a > 0. If a = 0, then 0**0 = 1 and α ≡ 0.5 everywhere.

**What it changes.** It changes the **attention logits**. It does not touch values or embeddings.

**Key subtlety: multiplicative logit decay is not a locality penalty.** Multiplying a logit by α ∈ (0,1] pulls it **toward 0**, not toward −∞.
- For a distant key, s̃ ≈ 0 whatever the sign of s, so exp(scale·s̃) ≈ 1.
- If nearby keys have negative logits, distant keys receive **more** weight than nearby ones after softmax.
- If nearby logits are positive and large, distant keys receive less.
- So the operation acts as a **per-pair temperature** (τ_{ij} = 1/(α_{ij}·scale)): it flattens the softmax over distant keys toward uniform. It does not subtract a distance penalty. ALiBi, by contrast, adds −m·|i−j| and always suppresses.
- Consequence for cross-attention at long horizons: for forecast queries every α in the row is tiny (≤ 1/(1+(i−47)^a)), all logits collapse toward 0, and attention over the 48 encoder tokens becomes **nearly uniform**, roughly the mean of the encoder values. This follows from the code. Its effect on the reported metrics is NOT ESTABLISHED FROM CODEBASE.

**Gradient flow.**
- α is a constant (built from `arange`, with no `requires_grad`), so it has no learnable parameters.
- ∂s̃_{ij}/∂s_{ij} = α_{ij}. The gradients that reach q_i and k_j through pair (i,j) are scaled by α_{ij}, so distant pairs contribute weaker learning signal to the Q/K projections.
- The softmax Jacobian is otherwise unchanged.
- The model could in principle compensate by growing ‖q‖‖k‖, but α multiplies every pair at a given distance equally, and without PE the queries and keys carry no explicit index information. The convolutional token embedding with circular padding and the time features carry some implicit information.

### C2. Introduced operation: removal of sinusoidal PE from the embedding sum

Code: `PRE/models/embed.py:106-112`, `DataEmbedding.forward`.

  X_emb = Dropout( TokenConv(X) + Linear_time(X_mark) )

The vanilla-like reference has `+ self.position_embedding(x)` in the sum (`git show 00073ab:Informer2020-original/models/embed.py`, line 107, `DataEmbedding.forward`).
- The change acts on the **embeddings** of both the encoder and the decoder: `enc_embedding` and `dec_embedding` are both `DataEmbedding` (`model.py:23-24`).
- No parameters are added or removed, because the PE is a buffer.

### C3. Plumbing (not math): `decay_a`

- `FullAttention.__init__(…, decay_a=1.0)` stores `self.decay_a` (`attn.py:11,17`).
- `Informer.__init__(…, device, decay_a=1.0)` (`model.py:16`) passes `decay_a=decay_a` **explicitly** to all three attention constructors (`model.py:31,50,52`), and does the same in `InformerStack` (`model.py:89,107,127,129`).
- So the value that reaches the attention is whatever `Informer` receives. The default in `attn.py` is never used. See G1 for how (or whether) the CLI value reaches `Informer`.

---

## D. Exact differences from baseline

"Baseline code" here means the `00073ab` snapshot of `Informer2020-original/models/` (attn md5 9705590c = the current on-disk `Informer2020-original/models/attn.py`; embed f5fccf8a; model 28546fe6; encoder a90d3931; decoder e2173c2e). It is the closest vanilla-like reference in the repo. Whether it equals upstream Informer2020 is NOT ESTABLISHED FROM CODEBASE. What the `Baseline` experiment actually executed is a separate question (see manifest §2).

| Kind | What | Where in the forward pass | Location |
|---|---|---|---|
| Added | `decay_a` constructor argument and `self.decay_a` in `FullAttention` | init | `PRE/models/attn.py:11,17` |
| Added | `q_idx`, `k_idx`, `dist_matrix` [L,S], `alpha` [L,S]; `scores = scores * alpha` | attention, between QKᵀ and mask/softmax | `attn.py:26-36` |
| Added | `decay_a=1.0` argument on `Informer` / `InformerStack`, passed explicitly to all 3 attention constructors | model construction | `model.py:16,31,50,52,89,107,127,129` |
| Removed | `+ self.position_embedding(x)` from the embedding sum (the object is still constructed) | embedding | `embed.py:107-110` |
| Modified (cosmetic) | `model.py`: trailing-whitespace differences only (removed trailing spaces on the signature/constructor lines). Both `PRE/models/model.py` and the `00073ab` `model.py` use CRLF line endings, so line endings are not a difference vs this reference (they do differ from the current LF `Informer2020-original/models/model.py`) | none | `model.py:12-14,31,50,52,85-86,107,127,129` |
| Modified (cosmetic) | `decoder.py` vs current `Informer2020-original/models/decoder.py`: only the trailing newline differs | none | `decoder.py:51` |
| Modified (cosmetic) | `encoder.py` vs current `Informer2020-original/models/encoder.py`: a 4-line commented-out block | none | `encoder.py:40-43` |
| Modified (cosmetic) | `embed.py` vs current `Informer2020-original/models/embed.py`: whitespace and comments. The current runner file also contains an extra class `DataEmbedding_ordering_sem`, which PRE drops; it is unused here. | none | — |
| Unchanged | `ProbAttention` (no `decay_a` argument), `AttentionLayer` (incl. `mix` transpose quirk), `TokenEmbedding`, `TimeFeatureEmbedding`, `TemporalEmbedding`, `FixedEmbedding`, `ConvLayer`, `EncoderLayer`, `Encoder`, `EncoderStack`, `DecoderLayer`, `Decoder`, projection | — | `attn.py:52-177`, `embed.py`, `encoder.py`, `decoder.py` |

`diff -u Informer2020-original/models/attn.py PRE/models/attn.py` shows three hunks (`11c11`, `16a17`, `23a25,37`) forming two semantic changes: the `decay_a` signature and storage (`:11,17`), and the decay block (`:25-37`, incl. blank/comment lines).

---

## E. Experimental rationale

1. **Documented motivation** (READMEs and comments, not proof):
   - `PRE/README-E1.md:3-7` states the aim: test index-based distance decay "without standard positional encoding", under the hypothesis that a |i−j| bias "can provide sufficient positional information … without explicit positional embeddings".
   - Script header `PRE/exp1_pre_distance.sh:10-26` describes Phase 1 as an exploration over α ∈ {0.5, 1.0, 2.0} at pl ∈ {96, 192} with a single seed, and states a decision rule for Phase 2.
   - The notebook markdown (cells 8, 11, 12) gives the author's interpretation of the results, e.g. that "too much distance decay hurts longer horizon".
2. **Inferred motivation:**
   - Pairing this experiment with `exp1_distance_post_softmax` (same files except `attn.py`) points to a deliberate design: test whether the *placement* of the same α changes the outcome.
   - Removing PE at the same time points to "D as a replacement for absolute PE" rather than "D on top of PE".
3. **Unknown:** why the multiplicative form (rather than additive, ALiBi-style) was chosen; why a was not made learnable; whether cross-attention was meant to be decayed. All NOT ESTABLISHED FROM CODEBASE.

---

## F. What it isolates

- **Controlled variables** (scripts, Namespace): dataset ETTh1 (M), seq/label lengths, architecture sizes, Full attention, timeF temporal embedding, optimizer and LR schedule, epochs and patience.
- **Changed variables relative to vanilla-like Informer:** two changes.
  1. Sinusoidal PE is removed (`embed.py:109`).
  2. Multiplicative distance decay is added in every FullAttention (`attn.py:26-36`).

  **This is not a single-factor ablation against vanilla Informer.** Any difference from a PE-ful baseline confounds "remove PE" with "add D". A "PE removed, no D" control does not exist in this folder.
- **Additional confounders and caveats:**
  - **Attention type.** `--attn full` is forced, because `ProbAttention.__init__` (`attn.py:53`) does not accept `decay_a` and `model.py:31,50` would raise a TypeError with `attn='prob'`. Vanilla Informer defaults to ProbSparse (`main_informer.py:37`). Whether the Baseline used `full` is outside this folder.
  - **Seeds are labels only.** `SEED`/`seed` are used only in `RUN_ID` and `--des` (`exp1_pre_distance.sh:68,74,128`; `exp1_pre_dist_phase2.sh:74,78,133`). `main_informer.py` has no `--seed` argument. `grep` finds no `manual_seed`, `np.random.seed` or `random.seed` anywhere in `Informer2020-original/**/*.py`. Runs are therefore not reproducible, and "seed 2021/2022/2023" means three independent unseeded runs.
  - **Effective α is not established for any executed run** (G1).
  - **The decay hits cross-attention with misaligned indices** (C1), so "distance" there is not temporal distance.
- **Legitimate conclusions from code alone:** this folder implements PE-free Informer with fixed multiplicative logit decay applied in encoder self-attention, decoder causal self-attention and decoder cross-attention. Its notebook records the MSE/MAE values in §I for the run labels shown. Conclusions about the effect of specific α values are only as good as G1 allows.

---

## G. Implementation-specific observations

**G1. How α reached the model is NOT ESTABLISHED, and the repo scripts are not the executed scripts.**
- (a) Notebook cell 3 lists the Drive copy of `exp1_pre_distance.sh` as **6344 bytes, dated Apr 5**. The repo file is **7214 bytes** and was committed 2026-08-16 (`663f97e`).
- (b) The repo scripts pass `--decay_a "$alpha"` (`exp1_pre_distance.sh:122`, `exp1_pre_dist_phase2.sh:127`). Every printed `Namespace(...)` in notebook cells 6 and 9, however, contains **no `decay_a` attribute and no `pe_mode`**. The order goes `output_attention=False, do_predict=False`, whereas the current `main_informer.py:40-42` would insert `decay_a` between them.
  - So the `main_informer.py` that ran did not define `--decay_a`.
  - With `parse_args()` (as in every committed version, `main_informer.py:69`), passing `--decay_a` would have aborted the run with "unrecognized arguments". The runs trained normally, so the executed script almost certainly did not pass `--decay_a`.
- (c) The `exp_informer.py` committed at `00073ab` (2026-04-21) calls the model with 21 positional arguments (`enc_in` … `mix`, `self.device`) ending at `self.device` and **does not pass `decay_a`**. `Informer` would then use its default `decay_a=1.0` (`model.py:16`) and pass it explicitly to every attention (`model.py:31,50,52`).
- (d) Consequence: if the executed runner was like any committed runner, then **each run labelled alpha0.5 / alpha2.0 actually ran with a = 1.0**, unless the executed script edited `model.py` (or something equivalent) in a way the repo does not record. The sibling post-softmax scripts change α by `sed` on `attn.py`'s default only (see that dossier). Under this `model.py` such an edit has no effect.
- **Conclusion: the effective α of every Phase-1 run is NOT ESTABLISHED FROM CODEBASE.** The Phase-1 "alpha sweep" may consist of three unseeded replicates of a = 1.0.

**G2. The current repo cannot reproduce this experiment as written.**
- The current `exp_informer.py:54-55` passes `pe_mode=...` and `decay_a=...` as keyword arguments.
- `PRE/models/model.py:12-16` `Informer.__init__` has no `pe_mode` parameter and no `**kwargs`.
- Running `PRE/exp1_pre_distance.sh` today would therefore raise `TypeError: __init__() got an unexpected keyword argument 'pe_mode'` in `_build_model`. This is a static reading; I did not run it.

**G3. Failed runs are reported as completed.** `if python ... 2>&1 | tee "$RUN_LOG"; then ... STATUS: COMPLETED` (`exp1_pre_distance.sh:95-136`). Without `set -o pipefail`, the `if` tests `tee`'s exit status, so a crashed run is still marked COMPLETED and is skipped on re-run (`:86-91`).

**G4. Result directories.**
- `mkdir -p "$RESULTS_DIR/${RUN_ID}"` (`:76`) creates empty folders under `$PROJECT_ROOT/results/`.
- The actual metrics and predictions are written to `Informer2020-original/results/<setting>/` (`exp_informer.py:219-228`).
- Checkpoints go to `Informer2020-original/checkpoints/<setting>/`. `setting` includes `des=RUN_ID`, so it is unique per run.

**G5. Phase 2 run count.** The notebook markdown cell 8 says "15 runs (5 pred_len × 3 seeds)", but the executed Phase 2 printed `Total runs: 12 (1 alpha × 3 seeds × 4 pred)` and ran pl ∈ {48, 96, 192, 336}.

**G6. Efficiency.** `arange`, `dist_matrix` and `alpha` are rebuilt on every forward pass of every attention layer. The cost is O(L·S) and negligible, but they could be cached as buffers. `scores * alpha` allocates a new tensor, then `masked_fill_` acts in place on it, which is safe.

**G7. Numerical edge cases.**
- a=0 gives α ≡ 0.5 (from 0**0=1).
- a<0 would give α(0)=0, which zeroes the diagonal logit.
- AMP is off (`use_amp=False`).
- float32 is used throughout.

**G8. Easy misreadings.**
- (i) The README phrase "scale is applied … after the decay multiplication" (`README-E1.md:33`) is true but irrelevant, because the two operations commute.
- (ii) "Decay suppresses distant tokens" is not what multiplicative logit decay guarantees (C1).
- (iii) The README lists `mse_mae_scores_sorted.txt` as a source (`README-E1.md:112,127`). That file was deleted from the repo in commit `d1e347c` and is not a notebook output, so I did not use it.
- (iv) `output_attention` is False for every run, so the attention maps were never saved.

---

## H. Code references

| Claim | path:line | Class/function |
|---|---|---|
| Distance matrix \|i−j\| over [L,S] | `experiments/exp1_distance_pre_softmax_decay/models/attn.py:28-30` | `FullAttention.forward` |
| α = 1/(1+d^a) | `…/attn.py:32` | `FullAttention.forward` |
| α multiplies raw logits | `…/attn.py:35` | `FullAttention.forward` |
| Mask after decay | `…/attn.py:38-42` | `FullAttention.forward` |
| Scale inside softmax, dropout after softmax | `…/attn.py:44` | `FullAttention.forward` |
| `decay_a` stored | `…/attn.py:11,17` | `FullAttention.__init__` |
| ProbAttention has no `decay_a` | `…/attn.py:53` | `ProbAttention.__init__` |
| PE constructed but not added | `…/embed.py:101,109` | `DataEmbedding.__init__/forward` |
| Temporal embedding = Linear(4→512) for timeF/h | `…/embed.py:85-94,102` | `TimeFeatureEmbedding` |
| `decay_a` passed explicitly to encoder self, decoder self, cross | `…/model.py:31,50,52` | `Informer.__init__` |
| Cross-attention always FullAttention, unmasked | `…/model.py:52` | `Informer.__init__` |
| Informer default `decay_a=1.0`, no `pe_mode` | `…/model.py:12-16` | `Informer.__init__` |
| Distil MaxPool stride 2 | `…/encoder.py:16` | `ConvLayer.__init__` |
| Causal mask = triu(diag=1) | `Informer2020-original/utils/masking.py:3-7` | `TriangularCausalMask` |
| `--decay_a` parsed (current runner) | `Informer2020-original/main_informer.py:41` | module |
| Runner passes `pe_mode=`, `decay_a=` kwargs (current) | `Informer2020-original/exp/exp_informer.py:54-55` | `Exp_Informer._build_model` |
| Runner at 00073ab passes neither | `git show 00073ab:Informer2020-original/exp/exp_informer.py` lines 32-53 | `Exp_Informer._build_model` |
| Metric print | `Informer2020-original/exp/exp_informer.py:223-224` | `Exp_Informer.test` |
| File copy | `experiments/exp1_distance_pre_softmax_decay/exp1_pre_distance.sh:53-58` | shell |
| Seed is only a label | `…/exp1_pre_distance.sh:68,74,128`; `…/exp1_pre_dist_phase2.sh:74,78,133` | shell |
| Pipeline exit status masks failures | `…/exp1_pre_distance.sh:95-136` | shell |

---

## I. Results present in repo

Source: `experiments/exp1_distance_pre_softmax_decay/exp1_phase1_pre.ipynb`. Every number below is copied from a `mse:…, mae:…` line printed in an **executed code-cell output**. Each one is identified by the preceding `>>>>>>>testing : informer_ETTh1_ftM_sl96_ll48_pl{PL}_…_atfull_…_{RUN_ID}_0` line.

The "alpha" column is the **label in the run name**. The effective α is NOT ESTABLISHED (G1). The "seed" column is a label only; no seed was set (F).

### Phase 1 (cell 6, executed 2026-04-05 07:59–08:15 UTC per printed timestamps). All single runs.

| Run name (RUN_ID) | Phase | pred_len | seed | alpha (label) | MSE | MAE | Source |
|---|---|---|---|---|---|---|---|
| exp1pre_ph1_ETTh1_alpha0.5_pred96_seed2021 | 1 | 96 | 2021 | 0.5 | 0.9024357795715332 | 0.7335947155952454 | cell 6 |
| exp1pre_ph1_ETTh1_alpha0.5_pred192_seed2021 | 1 | 192 | 2021 | 0.5 | 0.8948372602462769 | 0.7418304681777954 | cell 6 |
| exp1pre_ph1_ETTh1_alpha1.0_pred96_seed2021 | 1 | 96 | 2021 | 1.0 | 0.8682501912117004 | 0.7251123785972595 | cell 6 |
| exp1pre_ph1_ETTh1_alpha1.0_pred192_seed2021 | 1 | 192 | 2021 | 1.0 | 0.8463228344917297 | 0.7035619616508484 | cell 6 |
| exp1pre_ph1_ETTh1_alpha2.0_pred96_seed2021 | 1 | 96 | 2021 | 2.0 | 0.8784459233283997 | 0.71516352891922 | cell 6 |
| exp1pre_ph1_ETTh1_alpha2.0_pred192_seed2021 | 1 | 192 | 2021 | 2.0 | 0.957339882850647 | 0.7505829930305481 | cell 6 |

### Phase 2 (cell 9, executed 2026-04-05 08:28–09:05 UTC). All single runs.

| Run name (RUN_ID) | Phase | pred_len | seed | alpha (label) | MSE | MAE | Source |
|---|---|---|---|---|---|---|---|
| exp1pre_ph2_ETTh1_alpha1.0_pred48_seed2021 | 2 | 48 | 2021 | 1.0 | 0.76795494556427 | 0.6660597324371338 | cell 9 |
| exp1pre_ph2_ETTh1_alpha1.0_pred96_seed2021 | 2 | 96 | 2021 | 1.0 | 0.8796213865280151 | 0.7264087200164795 | cell 9 |
| exp1pre_ph2_ETTh1_alpha1.0_pred192_seed2021 | 2 | 192 | 2021 | 1.0 | 0.9375621676445007 | 0.7456021308898926 | cell 9 |
| exp1pre_ph2_ETTh1_alpha1.0_pred336_seed2021 | 2 | 336 | 2021 | 1.0 | 0.8763846755027771 | 0.71971195936203 | cell 9 |
| exp1pre_ph2_ETTh1_alpha1.0_pred48_seed2022 | 2 | 48 | 2022 | 1.0 | 0.7741725444793701 | 0.6755737662315369 | cell 9 |
| exp1pre_ph2_ETTh1_alpha1.0_pred96_seed2022 | 2 | 96 | 2022 | 1.0 | 0.8706167340278625 | 0.7242147922515869 | cell 9 |
| exp1pre_ph2_ETTh1_alpha1.0_pred192_seed2022 | 2 | 192 | 2022 | 1.0 | 0.9298452138900757 | 0.7410938739776611 | cell 9 |
| exp1pre_ph2_ETTh1_alpha1.0_pred336_seed2022 | 2 | 336 | 2022 | 1.0 | 1.1615959405899048 | 0.8367708325386047 | cell 9 |
| exp1pre_ph2_ETTh1_alpha1.0_pred48_seed2023 | 2 | 48 | 2023 | 1.0 | 0.8518491983413696 | 0.7137341499328613 | cell 9 |
| exp1pre_ph2_ETTh1_alpha1.0_pred96_seed2023 | 2 | 96 | 2023 | 1.0 | 0.8508520722389221 | 0.7028642892837524 | cell 9 |
| exp1pre_ph2_ETTh1_alpha1.0_pred192_seed2023 | 2 | 192 | 2023 | 1.0 | 0.944604754447937 | 0.7590309381484985 | cell 9 |
| exp1pre_ph2_ETTh1_alpha1.0_pred336_seed2023 | 2 | 336 | 2023 | 1.0 | 1.0724631547927856 | 0.8112102746963501 | cell 9 |

The summary tables that the scripts print in cells 6 and 9 repeat the same values.

### Computed means (by me, from the Phase 2 single runs above; n = 3 each)

| pred_len | Mean MSE (arithmetic) | Mean MAE (arithmetic) |
|---|---|---|
| 48 | (0.76795494556427 + 0.7741725444793701 + 0.8518491983413696)/3 = 0.7979922294616699 | (0.6660597324371338 + 0.6755737662315369 + 0.7137341499328613)/3 = 0.685122549533844 |
| 96 | (0.8796213865280151 + 0.8706167340278625 + 0.8508520722389221)/3 = 0.8670300642649332 | (0.7264087200164795 + 0.7242147922515869 + 0.7028642892837524)/3 = 0.7178292671839396 |
| 192 | (0.9375621676445007 + 0.9298452138900757 + 0.944604754447937)/3 = 0.9373373786608378 | (0.7456021308898926 + 0.7410938739776611 + 0.7590309381484985)/3 = 0.7485756476720175 |
| 336 | (0.8763846755027771 + 1.1615959405899048 + 1.0724631547927856)/3 = 1.0368145902951558 | (0.71971195936203 + 0.8367708325386047 + 0.8112102746963501)/3 = 0.789231022198995 |

MSE range (max − min) across the three runs: pl48 0.083894, pl96 0.028769, pl192 0.014760, pl336 0.285211.

**Absent combinations:**
- Phase 1 has no runs at pl 48, 336 or 720.
- No Phase 2 runs at α labels 0.5 or 2.0.
- No pl 720 at all.
- No runs with `--attn prob`.
- No RMSE, MAPE or MSPE printed; they are only saved to `metrics.npy`, which is not in this folder.
- No run with PE present and decay on.
- No run with PE removed and decay off.

---

## J. Open questions (NOT ESTABLISHED FROM CODEBASE)

1. The exact content of the executed `exp1_pre_distance.sh` (6344 bytes) and of the executed Phase 2 script, and how they set α.
2. The effective α in every executed run. Under every committed version of the runner plus this `model.py`, it would be 1.0 (G1).
3. The exact `main_informer.py` and `exp_informer.py` on Google Drive on 2026-04-05. They are known only to lack a `decay_a` / `pe_mode` arg in the Namespace.
4. Whether the decay of cross-attention with misaligned indices (C1) was intended.
5. Whether the `00073ab` snapshot of `Informer2020-original` equals upstream Informer2020.
6. Which code and settings the Baseline comparison used (outside this folder).
7. The GPU type, library versions, and therefore the run-to-run variance floor. With no seeding, single-run differences such as the Phase-1 α comparison cannot be separated from noise.
8. The contents of the images embedded in markdown cells 7 and 10 (not decoded; not used as evidence).
