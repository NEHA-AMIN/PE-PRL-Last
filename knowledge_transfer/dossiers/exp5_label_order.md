# Label + Order - Pre Attention (`experiments/exp5_label_order`)

All paths are relative to the repository root `/Users/nehaamin/Desktop/PRL-SHIVANSH/Dist-Abl-PRL-All-Exs-ETTH1`. Line numbers refer to the files as they are on disk now. "E5/" means `experiments/exp5_label_order/`. "IO/" means `Informer2020-original/`.

**Files I read in full:** E5/`exp5_label_order_ph1.sh`, E5/`exp5_label_order_ph2.sh`, E5/`README-E5.md`, E5/`theory.md`, every file in E5/`models/` (`__init__.py` is empty, plus `attn.py`, `decoder.py`, `embed.py`, `encoder.py`, `legendre_embedding.py`, `model.py`, `ordering_operator.py`), all code cells of E5/`Exp5_label_order.ipynb`, and that notebook's outputs (parsed with `python3 -I`; I filtered out only the `iters:`/`speed:` progress lines). I also read IO/`main_informer.py`, IO/`exp/exp_informer.py`, IO/`exp/exp_basic.py`, IO/`utils/masking.py`, the top of IO/`utils/tools.py`, and the `Dataset_ETT_hour` part of IO/`data/data_loader.py`. From git I read the first-commit (`00073ab`) versions of IO/`models/{attn,decoder,embed,encoder,model}.py` and the history of IO/`exp/exp_informer.py` and IO/`main_informer.py`.

---

## A. Identity

| Item | Value |
|---|---|
| Folder | `experiments/exp5_label_order` |
| Paper-facing name | Label + Order - Pre Attention |
| Role in the design | The Label (Legendre) and Order (ordering operator) components are both added to the input embedding, which is why it is "pre attention". Distance decay is absent. Sinusoidal PE is removed from the forward pass. |
| Notebook | E5/`Exp5_label_order.ipynb`. Cell 6 runs `!bash experiments/exp5_label_order/exp5_label_order_ph1.sh`; cell 9 runs `!bash experiments/exp5_label_order/exp5_label_order_ph2.sh`. |
| Scripts | `exp5_label_order_ph1.sh`: pred_len {96, 192}, "seed" label 2021, 2 runs. `exp5_label_order_ph2.sh`: pred_len {48, 96, 192} × "seed" labels {2021, 2022, 2023}, 9 runs. The header comment and echo say "12 runs (4 pred_len …)" (ph2.sh:12, :39) while listing only 48, 96, 192 (ph2.sh:13, :38); the loop at ph2.sh:60-61 covers only 48, 96 and 192 (9 runs). 336 appears only in the hard-coded reference tables (ph2.sh:161-184). |
| Files copied | Both scripts copy all 8 files: `__init__`, `attn`, `embed`, `encoder`, `decoder`, `model`, `legendre_embedding`, `ordering_operator` (ph1.sh:64-71, ph2.sh:46-53). |
| Model code that ran | E5/`models/*.py`, copied over IO/`models/`. |
| Shared (not copied) code that ran | IO/`main_informer.py`, IO/`exp/exp_informer.py`, IO/`exp/exp_basic.py`, IO/`data/data_loader.py`, IO/`utils/{masking,tools,metrics,timefeatures}.py`. |
| Stale-file check | `embed.py` imports `legendre_embedding` (E5/models/embed.py:109) and `ordering_operator` (embed.py:117), and both are copied. `model.py` imports `utils.masking` and `models.{encoder,decoder,attn,embed}` (model.py:5-9), all of which are copied or shared. **There is no stale-model-file risk.** |
| Files that differ from the first-commit IO models (git `00073ab`) | Only `embed.py`. E5's `attn.py`, `decoder.py`, `encoder.py` and `model.py` have the same md5 as `git show 00073ab:Informer2020-original/models/<f>.py` (I hashed them: 9705590c, e2173c2e, a90d3931, 28546fe6). The 00073ab `embed.py` (md5 f5fccf8a) is the standard Informer `DataEmbedding` (`value + position + temporal`). I call that 00073ab set the "reference Informer" below. Whether it is byte-identical to upstream zhouhaoyi/Informer2020 is **NOT ESTABLISHED FROM CODEBASE**. |
| Extra modules | `legendre_embedding.py` (md5 ffad6f01, shared with exp2) and `ordering_operator.py` (md5 fc52f80f). |

### A.1 Runner compatibility (important)

- **The runner on disk would crash with this model.** IO/exp/exp_informer.py:32-56 calls `Informer(..., self.device, pe_mode=..., decay_a=...)`. E5's `Informer.__init__` (E5/models/model.py:12-16) takes neither `pe_mode` nor `decay_a` and has no `**kwargs`, so the call would raise `TypeError`.
- **The notebook shows that a different runner was used.** Every printed `Namespace(...)` (for example the first run in cell 6) contains no `decay_a` and no `pe_mode`. On-disk IO/main_informer.py defines both (lines 41 and 66). The runs are timestamped `Sun Apr 5 ... 2026` (cell 6 output), which is earlier than the first git commit `00073ab` (2026-04-21). Even the 00073ab `main_informer.py` already defines `--decay_a`. **The exact `main_informer.py` and `exp_informer.py` that ran are NOT ESTABLISHED FROM CODEBASE.** Only the argument set printed in the Namespace is known.
- **No seed is ever set.** IO/main_informer.py has no `--seed` argument. `grep -i seed` over every `.py` under IO/ finds nothing, and the scripts pass no seed. "seed2021/2022/2023" exists only inside `--des` and the run name. The notebook supports this: Phase 1 and Phase 2 runs that are both labelled `seed2021` give different results (pred96: 0.8518801927566528 vs 0.897158682346344). Treat the "seed" labels as **repeat-run labels, not reproducible seeds.**

---

## B. Architectural reconstruction (forward pass as executed)

The arguments come from the scripts and are confirmed by the printed Namespace: `--model informer --attn full --seq_len 96 --label_len 48 --pred_len {48,96,192} --e_layers 2 --d_layers 1 --factor 5 --d_model 512 --n_heads 8 --d_ff 2048 --dropout 0.05 --embed timeF --freq h --activation gelu`. `distil=True` and `mix=True` are defaults (Namespace shows `distil=True, mix=True`). `output_attention=False`. `padding=0`.

1. **Batch construction** (IO/exp/exp_informer.py:261-289). `x_enc` is [32, 96, 7]. `x_mark_enc` is [32, 96, 4] (timeF, freq h). `x_dec` = concat(last `label_len` = 48 steps of `batch_y`, zeros of length `pred_len`), so it is [32, 48+pred_len, 7].
2. **Encoder embedding** (`DataEmbedding.forward`, E5/models/embed.py:123-154):
   - `value_emb = TokenEmbedding(x)` is a Conv1d with k=3, circular padding, 7 to 512 channels (embed.py:24-36, 135).
   - `temporal_emb = TimeFeatureEmbedding(x_mark)` is `nn.Linear(4, 512)` (embed.py:83-92, 100, 136), selected because `embed_type == 'timeF'`.
   - `legendre_pos = LegendrePositionEmbedding(x)` is [B, L, 512], constant and non-trainable (embed.py:139; legendre_embedding.py:74-97).
   - `ordering_pos = OrderingOperator(legendre_pos) / sqrt(512)` (embed.py:145, 148).
   - `x = value_emb + temporal_emb + legendre_pos + ordering_pos`, then `Dropout(0.05)` (embed.py:151, 154).
   - `self.position_embedding` (sinusoidal) is built at embed.py:99 and **never called** in `forward`. It is a buffer, not a parameter, so it is dead weight.
3. **Encoder** (E5/models/encoder.py:56-81; model.py:28-45): two `EncoderLayer`s with one `ConvLayer` (distilling) between them, then a final LayerNorm.
   - EncoderLayer (encoder.py:38-54): `new_x = AttentionLayer(x, x, x)`, then `x = x + dropout(new_x)`, `norm1`, a 1×1-conv FFN (512→2048→512, gelu), then `norm2(x + y)`. **Q, K and V all come from the same hidden state**, as in standard Informer.
   - The attention is `FullAttention(mask_flag=False)`, because `Attn = ProbAttention if attn=='prob' else FullAttention` (model.py:26) and `--attn full`. It computes `softmax(scale·QKᵀ)·V` with scale 1/sqrt(64) (attn.py:18-36).
   - ConvLayer (encoder.py:5-24): Conv1d k=3 circular, BatchNorm1d, ELU, MaxPool(k=3, s=2, p=1). Length goes 96 → 48.
   - Encoder output is [32, 48, 512].
4. **Decoder embedding.** `self.dec_embedding = DataEmbedding(...)` is the same class as the encoder (model.py:24). The decoder input therefore **also receives Legendre + ordering**, with L_dec = 48 + pred_len (96, 144 or 240).
5. **Decoder** (E5/models/decoder.py:5-51; model.py:47-62): one DecoderLayer.
   - Self-attention is `FullAttention(mask_flag=True)` with `TriangularCausalMask` (attn.py:24-28; IO/utils/masking.py:3-11) and `mix=True`.
   - Cross-attention is `FullAttention(False)` over the encoder output.
   - Then FFN and norm3, followed by the Decoder LayerNorm.
6. **Output**: `projection = nn.Linear(512, 7)` (model.py:65). The model returns `dec_out[:, -pred_len:, :]` (model.py:81).
7. **Loss/metric**: MSE loss (exp_informer.py:111-113). The test metric is `metric(preds, trues)` and is printed as `mse:..., mae:...` (exp_informer.py:223-224). Values are on the standardised scale (`inverse=False`).

Attention itself is unchanged in this experiment. **No distance term exists anywhere** in the copied files.

---

## C. Mathematical reconstruction

### C.1 Label: Legendre position embedding (`LegendrePositionEmbedding`, E5/models/legendre_embedding.py)

Code (legendre_embedding.py:52, 58-62, 69-70, 94, 97):
```python
positions = 2.0 * np.arange(seq_len) / (seq_len - 1) - 1.0      # seq_len == max_len == 5000 at __init__
for k in range(d_model): P[:, k] = legendre(k)(positions)
if self.scaling: P = P / math.sqrt(d_model)
...
legendre_emb = self.legendre_emb[:seq_len, :]                     # slice at forward time
return legendre_emb.unsqueeze(0).expand(batch_size, -1, -1)
```

The math:

- `P[i, k] = L_k(u_i) / sqrt(D)`, with D = 512 and k = 0..511.
- The grid point is `u_i = 2i/(N_max - 1) - 1`, with N_max = 5000.

The grid is the subtle part. It is computed **once for max_len = 5000** (legendre_embedding.py:31, called from `__init__` with `max_len=5000` at embed.py:110-114) and then *sliced* to the first L rows (line 94). The grid is **not** re-mapped to [-1, 1] for each sequence length.

| Sequence | Length L | u range used |
|---|---|---|
| Encoder | 96 | [-1, -0.961992] |
| Decoder, pred48 | 96 | [-1, -0.961992] |
| Decoder, pred96 | 144 | [-1, -0.942789] |
| Decoder, pred192 | 240 | [-1, -0.904381] |

(Arithmetic: 2·95/4999 − 1 = −0.961992. The other ranges use 2·143/4999 − 1 and 2·239/4999 − 1.)

Consequences:

- Low-order columns are nearly constant across positions. For example, L_1(u) = u varies only by 0.038 over the encoder window.
- The "Label" therefore lives on a small slice near u = −1 and not on the whole Legendre domain. The documented formula `x_i ∈ [-1,1]` (docstring at legendre_embedding.py:12-13; README-E5.md:26 gives `P_i = [L_0(x_i), ..., L_{d-1}(x_i)]` without stating the domain) describes the 5000-row buffer, **not the rows actually used.**

Other properties:

- **Gradients:** the embedding is a registered buffer (line 34), so it is non-trainable and carries no gradient.
- **Batch:** it does not depend on the batch. `expand` returns a view.
- **Orthogonality:** the docstring claim `⟨P_n,P_m⟩ = δ_nm` (line 15) refers to continuous orthogonality between polynomial *orders*. Nothing in the code makes the *position rows* orthogonal. Whether the rows are near-orthogonal at this sampling was not computed and is **NOT ESTABLISHED FROM CODEBASE**.
- **Numerical accuracy:** `scipy.special.legendre(k)` is evaluated for k up to 511. Whether the scipy version that ran evaluated these orders stably (for example through `eval_legendre`) or through poly1d coefficients that lose precision is **NOT ESTABLISHED FROM CODEBASE**. scipy is not installed locally, so I could not inspect it, and the version is not pinned anywhere I read.

### C.2 Order: `OrderingOperator` (E5/models/ordering_operator.py:25-52), applied to the Legendre tensor

Code:
```python
X_i = X.unsqueeze(2)            # [B, L, 1, D]
X_j = X.unsqueeze(1)            # [B, 1, L, D]
delta_x = X_i - X_j             # [B, L, L, D]
mask = torch.eye(L).bool().unsqueeze(0).unsqueeze(-1)   # [1, L, L, 1]
delta_x = delta_x.masked_fill(mask, 0.0)
O = delta_x.sum(dim=2) / (L - 1)                        # [B, L, D]
```
The call site is E5/models/embed.py:145, `ordering_pos = self.ordering_operator(legendre_pos)`. The input is **the Legendre tensor P**. It is not the value embedding.

**Literal math:** O_i = (1/(L−1)) · Σ_{j≠i} (P_i − P_j).

**Algebraic simplification (exact):**

O_i = (1/(L−1)) · (L·P_i − Σ_j P_j) = (L/(L−1)) · (P_i − P̄) = P_i − mean_{j≠i} P_j, where P̄ = (1/L) Σ_j P_j.

So **O_i = P_i − mean_{j≠i} P_j.** It is a mean-centred, rescaled copy of P.

- **The diagonal mask does nothing.** Δ_ii = P_i − P_i is already exactly 0, so `masked_fill` changes no values (ordering_operator.py:44-46). Only the 1/(L−1) normaliser matters.
- **Extra scaling** (embed.py:148): `ordering_pos / sqrt(value_emb.size(-1))` = O / sqrt(512) = O / 22.6274. P is already scaled by 1/sqrt(512) inside the Legendre module, so O carries a total factor of 1/512 relative to the raw polynomial values.
- **What the embedding actually adds.** Combining the Label and Order terms:

  P_i + O_i/√D = (1 + c_L)·P_i − c_L·P̄, with c_L = L/((L−1)√D).

  | L | c_L |
  |---|---|
  | 96 | 0.0446594 |
  | 144 | 0.0445032 |
  | 240 | 0.0443791 |

  The "Order" component is therefore a **≈4.5 % rescaling of the Legendre label plus one constant vector (−c_L·P̄) added to every position** of a sequence.
- **No directional information.** The weights are uniform (1/(L−1) for every j ≠ i), and the aggregate collapses to P_i minus a sequence-wide mean. O_i does not encode whether other positions lie before or after i, beyond what P_i already encodes. Every position-dependent part of O_i is a scalar multiple of P_i. The README/theory claims that it "Provides directionality (relative positioning)" (README-E5.md:41) and the docstring's "preserves directionality" (ordering_operator.py:14) are **not supported by the arithmetic**.
- **Redundancy.** The term −c_L·P̄ is identical for every token and does not depend on the data. It enters additively before linear maps that have biases (TokenEmbedding Conv1d and `nn.Linear` in TimeFeatureEmbedding both use PyTorch's default `bias=True`). Inferred: it is representationally equivalent to a fixed shift of those biases, though it does change the initial state. The (1 + c_L) rescaling of P is likewise a fixed scale change of a fixed signal.
- **Gradient flow:** none. The input P is a non-trainable buffer, so O is a constant tensor for each L and contributes no gradient path.
- **Shape and memory:** the operator materialises [B, L, L, D] float32. `masked_fill` (not in-place) creates a second tensor of the same size. Per call that is about:

  | L | Size of one [B, L, L, D] tensor (B = 32) |
  |---|---|
  | 96 (encoder) | 32·96·96·512·4 B = 576 MiB |
  | 144 (decoder, pred96) | 1296 MiB |
  | 240 (decoder, pred192) | 3600 MiB |

  This is computed on every forward pass even though the result is constant. Because no input requires grad, autograd does not retain the tensors, so the cost is transient. **Inefficiency:** the result could be precomputed once per L.
- **Where it sits:** in the embedding, before attention. It changes the embeddings, and through them Q, K, V and the residual stream of the encoder **and** the decoder. Nothing is added to scores or probabilities.

### C.3 Attention, FFN and distilling

These are unchanged from the reference Informer (E5 `attn.py`, `encoder.py`, `decoder.py` and `model.py` are byte-identical to the 00073ab IO versions). FullAttention: A = Dropout(softmax(QKᵀ/√64)), out = A·V (attn.py:23-31). The decoder self-attention adds the causal mask before softmax (attn.py:24-28).

---

## D. Exact differences from the reference Informer (git 00073ab IO/models)

| Category | Item | Location |
|---|---|---|
| Removed (from forward) | Sinusoidal `position_embedding(x)` term. It is still constructed. | embed.py:99 (constructed), 151 (absent from sum) |
| Added | `LegendrePositionEmbedding` buffer (encoder and decoder) | embed.py:104-114, 139 |
| Added | `OrderingOperator` applied to the Legendre tensor, divided by √512 | embed.py:117-118, 145, 148; ordering_operator.py:25-52 |
| Modified | DataEmbedding sum becomes `value + temporal + legendre + ordering/√D`, then dropout | embed.py:151-154 |
| Added side effect | `sys.path.insert(0, os.path.dirname(__file__))` inside `__init__` | embed.py:104-106 |
| Unchanged | TokenEmbedding, TimeFeatureEmbedding, attention (Full/Prob), AttentionLayer, EncoderLayer, ConvLayer, Encoder, DecoderLayer, Decoder, Informer wiring, projection | E5 attn/encoder/decoder/model.py (md5-identical to 00073ab) |

Because the same `DataEmbedding` class is used for both encoder and decoder (model.py:23-24), every change applies to **both**.

---

## E. Experimental rationale

1. **Documented motivation** (README-E5.md, theory.md, script header; these are motivation only and prove nothing about the code):
   - Test whether Label and Order "synergize" or "interfere" without distance (README-E5.md:3-7).
   - Applying O to Legendre ("positional space") rather than value embeddings is described as a "CRITICAL FIX" so that both components are positional (embed.py:127-129; theory.md:47).
   - The README links the experiment to a paper claim about "PoPE + ΔV" (README-E5.md:362-367).
2. **Inferred motivation:**
   - The script header compares against "Exp4-OrderOnly", where O was applied to value_emb (ph1.sh:17-19). That suggests exp5 was designed to isolate the effect of moving O from semantic to positional space while adding the Label.
   - Because of C.2, the positional-space O collapses to an affine function of P. The experiment therefore effectively tests "Legendre label (slightly rescaled and offset) + temporal", not a distinct order signal.
3. **Unknown:**
   - Whether the authors knew O reduces to P_i − mean_{j≠i}P_j: NOT ESTABLISHED FROM CODEBASE.
   - Why the extra 1/√d_model scaling was chosen ("matching Exp 2 approach", embed.py:147) beyond that comment: NOT ESTABLISHED FROM CODEBASE.

---

## F. What it isolates

- **Held fixed** (relative to other Label experiments that share `model/encoder/decoder/attn` md5, i.e. exp2, exp3, exp3b): attention mechanism, encoder/decoder architecture, all hyperparameters in the scripts, and the data split.
- **Changed relative to the reference Informer:** PE goes from sinusoidal to (Legendre + ordering(Legendre)/√D), in both encoder and decoder.
- **Nearest single-factor comparison:** exp3b (`E-96-3b-Label-Temporal-Controlled`, Label + Temporal). From the manifest, exp3b's `legendre_embedding.py` (a7f59f00) differs from exp5's (ffad6f01) and its `embed.py` differs too. Whether exp5 vs exp3b differs *only* by the O term is **NOT ESTABLISHED** by me; I did not read exp3b's files. **Verifier note (set-1 verification):** established from code — the two `legendre_embedding.py` files have identical numerical statements (ffad6f01 adds only docstrings, `verify_orthogonality()` and a `__main__` block); `DataEmbedding.forward` differs only by `+ ordering_pos/√512` (`E5/models/embed.py:145-151` vs `E-96-3b-Label-Temporal-Controlled/models/embed.py:134-142`); exp5 additionally constructs an unused sinusoidal `PositionalEmbedding` (no RNG, no forward effect) and imports via `sys.path`; model/encoder/decoder/attn md5 are identical; all 25 printed Namespaces of the two notebooks are identical apart from `pred_len`/`des`. So, in code, exp3b → exp5 is a single forward-pass term (subject to unseeded run noise).
- **Confounders:**
  - The executed runner version is unknown (A.1).
  - No seeding is done, so repeat-run variance is uncontrolled. The three "seeds" are three unseeded repeats.
  - The O term is nearly a rescaled copy of P, so a measured "Order effect" amounts to a ≈4.5 % scale change of P plus a constant offset.
- **Clean ablation of "Order"?** **No.** The code cannot isolate directional order information, because the operator carries none beyond P_i (C.2).
- **Conclusions you can legitimately draw:** only "Informer with Legendre label + (1+c_L)·rescale and constant offset + temporal, on ETTh1, under unseeded runs, gives the MSE/MAE in §I". Do not draw conclusions about order or directionality from this experiment.

---

## G. Implementation-specific observations

1. **O is algebraically P_i − mean_{j≠i}P_j** (C.2), with no direction and no gradient. The diagonal mask is a no-op.
2. **O(L²·D) memory/time for a constant result.** Up to ~3.5 GiB (3.52 GiB) per decoder call at pred192, plus a second tensor of the same size from `masked_fill`. The notebook's markdown (cell 8) reports epoch times of ~36-63 s.
3. **The Legendre grid is the first L of 5000 points**, not the full [-1, 1] range (C.1). Encoder and decoder see different-length prefixes of the same grid. Encoder positions 0..95 and decoder positions 0..95 get the *same* labels, even though decoder position 0 corresponds to encoder time step 48 (the start of the label window).
4. **The sinusoidal PE module is dead weight** (embed.py:99).
5. **`sys.path.insert` in every `DataEmbedding.__init__`** adds the models directory to `sys.path` twice per model build. Harmless but side-effecting.
6. **InformerStack** (model.py:84-158) uses the same embedding. It was not exercised, since `--model informer`.
7. **The scripts' header comments disagree with their loops:** ph2.sh says 12 runs / 4 pred_lens but lists and loops over only 48, 96, 192, so the loop has 9 runs. The notebook cell 0 markdown says "All 3 alphas: 0.5, 1.0, 2.0 ... 6 runs", which does not match the script (no alpha, 2 runs).
8. **theory.md and the README are internally inconsistent with the notebook.** theory.md:66-68 cites an "overall optimal MSE of 0.719" and "Exp2 ... 0.804". **Neither number appears in any output of this folder's notebook.** README-E5.md:228-266 per-run values match the notebook (rounded to 4 dp).
9. **The resume logic** (`grep -q "^mse:" $RUN_LOG`) skips a run whose earlier log already contains a result. Both notebook cells report `SKIPPED=0`.

---

## H. Code references

| Claim | path:line | Class/function |
|---|---|---|
| Scripts copy 8 model files including ordering_operator | experiments/exp5_label_order/exp5_label_order_ph1.sh:64-71; exp5_label_order_ph2.sh:46-53 | shell |
| Phase 1 loop: pred 96, 192; label seed 2021 | exp5_label_order_ph1.sh:77-81 | shell |
| Phase 2 loop: 3 × 3 = 9 runs | exp5_label_order_ph2.sh:60-63 | shell |
| CLI args (attn full, e_layers 2, …) | exp5_label_order_ph1.sh:99-128 | shell |
| No seed arg in runner | Informer2020-original/main_informer.py:7-69 | argparse |
| Runner passes pe_mode/decay_a kwargs | Informer2020-original/exp/exp_informer.py:54-55 | Exp_Informer._build_model |
| Informer.__init__ lacks those kwargs | experiments/exp5_label_order/models/model.py:12-16 | Informer.__init__ |
| Encoder and decoder both use DataEmbedding | models/model.py:23-24 | Informer.__init__ |
| Full vs Prob selection | models/model.py:26 | Informer.__init__ |
| Distil ConvLayer count e_layers−1 | models/model.py:39-43 | Informer.__init__ |
| Sum value + temporal + legendre + ordering | models/embed.py:135-154 | DataEmbedding.forward |
| Sinusoidal PE constructed, unused | models/embed.py:99, 151 | DataEmbedding |
| O applied to legendre_pos | models/embed.py:145 | DataEmbedding.forward |
| Extra 1/√d_model on O | models/embed.py:148 | DataEmbedding.forward |
| Broadcast [B,L,L,D], mask, /(L−1) | models/ordering_operator.py:39-50 | OrderingOperator.forward |
| Legendre grid built for max_len, sliced | models/legendre_embedding.py:31, 52, 94 | LegendrePositionEmbedding |
| Legendre 1/√d scaling | models/legendre_embedding.py:69-70 | _generate_legendre_embeddings |
| Legendre as buffer (non-trainable) | models/legendre_embedding.py:34 | __init__ |
| EncoderLayer Q=K=V=x | models/encoder.py:44-48 | EncoderLayer.forward |
| Encoder distil loop | models/encoder.py:63-81 | Encoder.forward |
| FullAttention softmax(scale·QKᵀ)·V | models/attn.py:18-36 | FullAttention.forward |
| Decoder self/cross attention | models/decoder.py:20-36 | DecoderLayer.forward |
| Output slice last pred_len | models/model.py:78-81 | Informer.forward |
| Metric print format | Informer2020-original/exp/exp_informer.py:223-224 | Exp_Informer.test |

(All `models/…` paths are under `experiments/exp5_label_order/`.)

---

## I. Results present in repo (notebook `experiments/exp5_label_order/Exp5_label_order.ipynb` only)

Each row is a **single run**. Each is identified by the preceding `>>>>>>>testing : informer_ETTh1_ftM_sl96_ll48_pl<P>_..._<RUN_ID>_0` line. pred_len is also confirmed by the test-shape line: (2816,48,7), (2784,96,7) or (2688,192,7). "Seed" is the label in the run name only. No seed was actually set (A.1).

| Run name (`--des`) | Phase | pred_len | Seed label | MSE | MAE | Source |
|---|---|---|---|---|---|---|
| exp5_ph1_ETTh1_label_order_pred96_seed2021 | 1 | 96 | 2021 | 0.8518801927566528 | 0.7383182644844055 | cell 6 |
| exp5_ph1_ETTh1_label_order_pred192_seed2021 | 1 | 192 | 2021 | 0.978817880153656 | 0.798043966293335 | cell 6 |
| exp5_ph2_ETTh1_label_order_pred48_seed2021 | 2 | 48 | 2021 | 0.8328215479850769 | 0.7209724187850952 | cell 9 |
| exp5_ph2_ETTh1_label_order_pred96_seed2021 | 2 | 96 | 2021 | 0.897158682346344 | 0.7471051812171936 | cell 9 |
| exp5_ph2_ETTh1_label_order_pred192_seed2021 | 2 | 192 | 2021 | 1.1154420375823975 | 0.8442847728729248 | cell 9 |
| exp5_ph2_ETTh1_label_order_pred48_seed2022 | 2 | 48 | 2022 | 0.7528513073921204 | 0.6773041486740112 | cell 9 |
| exp5_ph2_ETTh1_label_order_pred96_seed2022 | 2 | 96 | 2022 | 0.8449640274047852 | 0.7387149333953857 | cell 9 |
| exp5_ph2_ETTh1_label_order_pred192_seed2022 | 2 | 192 | 2022 | 0.8733342885971069 | 0.7359325289726257 | cell 9 |
| exp5_ph2_ETTh1_label_order_pred48_seed2023 | 2 | 48 | 2023 | 0.8447915315628052 | 0.7342928051948547 | cell 9 |
| exp5_ph2_ETTh1_label_order_pred96_seed2023 | 2 | 96 | 2023 | 0.8545036911964417 | 0.7252773642539978 | cell 9 |
| exp5_ph2_ETTh1_label_order_pred192_seed2023 | 2 | 192 | 2023 | 0.9153665900230408 | 0.7533779144287109 | cell 9 |

**Phase 2 means over the 3 seed labels.** I computed these; they are not printed in the notebook. Exact decimal arithmetic:

| pred_len | MSE sum → mean | MAE sum → mean |
|---|---|---|
| 48 | (0.8328215479850769 + 0.7528513073921204 + 0.8447915315628052) = 2.4304643869400025 → **0.8101547956466675** | (0.7209724187850952 + 0.6773041486740112 + 0.7342928051948547) = 2.1325693726539611 → **0.7108564575513204** |
| 96 | (0.897158682346344 + 0.8449640274047852 + 0.8545036911964417) = 2.5966264009475709 → **0.8655421336491903** | 2.2110974788665771 → **0.7370324929555257** |
| 192 | (1.1154420375823975 + 0.8733342885971069 + 0.9153665900230408) = 2.9041429162025452 → **0.9680476387341817** | 2.3335952162742614 → **0.7778650720914205** |

Phase 1 is a single run per pred_len; no mean is computed. Phase 1 and Phase 2 runs that share "seed2021" are *different* runs with different results, so do not pool them as the same seed.

**Absent combinations:**
- pred_len 48 in Phase 1.
- pred_len 336 and 720 in either phase.
- Any seed other than the three labels.
- Any alpha/decay (none exists).

The numbers printed in the script reference tables (Exp1-Pre, Exp3b, etc., at ph1.sh:172-181 and ph2.sh:156-184) are hard-coded `echo` text, not results of this experiment.

---

## J. Open questions (NOT ESTABLISHED FROM CODEBASE)

1. The exact `main_informer.py` and `exp_informer.py` that ran. The on-disk version is incompatible with this `model.py` (A.1).
2. Whether the effective RNG state differed between "seed" labels. No seeding code exists, so the labels are nominal.
3. The scipy version and whether `legendre(k)` for k ≤ 511 was evaluated accurately.
4. Whether the Legendre position rows are near-orthogonal at the sampled grid u ∈ [−1, −0.904].
5. ~~Whether exp5 vs exp3b is a single-factor comparison~~ — resolved by verifier: yes in code (see §F verifier note).
6. The source of the "0.719" (theory.md:66; also echoed in the exp5b script) and "0.804" figures. They are not printed in this notebook.
7. Whether the authors intended O to carry directional information distinct from P. The code does not provide it.
