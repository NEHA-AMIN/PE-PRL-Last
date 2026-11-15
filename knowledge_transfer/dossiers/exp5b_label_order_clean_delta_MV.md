# Label + Order (Decoupled Value Delta) (`experiments/exp5b_label_order_clean_delta_MV`)

All paths are relative to the repository root `/Users/nehaamin/Desktop/PRL-SHIVANSH/Dist-Abl-PRL-All-Exs-ETTH1`. Line numbers refer to the files as they are on disk now. "E5B/" means `experiments/exp5b_label_order_clean_delta_MV/`, "E5/" means `experiments/exp5_label_order/`, and "IO/" means `Informer2020-original/`.

**Files I read in full:**

- E5B/`e5b_lab_ord_clean_delta_mv_ph1.sh`, E5B/`README.md` and E5B/`theory.md`.
- Every file in E5B/`models/`: `__init__.py` (empty), `attn.py`, `decoder.py`, `embed.py`, `encoder.py`, `legendre_embedding.py` and `model.py`.
- All cells of E5B/`exp5b_label_order_clean_delta_MV.ipynb`, with outputs parsed via `python3 -I`.
- The shared runner files listed in the exp5 dossier.
- `diff` of each E5B model file against E5's files and against the first-commit (`git 00073ab`) IO/models files.

---

## A. Identity

| Item | Value |
|---|---|
| Folder | `experiments/exp5b_label_order_clean_delta_MV` |
| Paper-facing name | Label + Order (Decoupled Value Delta) |
| Role in research design | Legendre Label added to the embedding, which feeds Q, K and the residual stream. A first-difference "delta" of the value embedding is used as the **V input** of encoder self-attention only. Sinusoidal PE is removed from the forward pass. There is no distance term. |
| Notebook | E5B/`exp5b_label_order_clean_delta_MV.ipynb`. Cell 6 `rm`s two old logs. Cell 7 runs `!bash experiments/exp5b_label_order_clean_delta_MV/e5b_lab_ord_clean_delta_mv_ph1.sh`. |
| Script | `e5b_lab_ord_clean_delta_mv_ph1.sh` is the only script: pred_len {96, 192}, "seed" label 2021, 2 runs (sh:89-94). There is no phase-2 script. |
| Files copied | `__init__`, `attn`, `embed`, `encoder`, `decoder`, `model` (sh:64-69) and `legendre_embedding` (sh:74). |
| Actual model code executed | E5B/`models/*.py` copied over IO/`models/`. |
| Shared (not copied) code executed | IO/`main_informer.py`, IO/`exp/`, IO/`data/`, IO/`utils/` (same as exp5). |
| Stale-file check | `embed.py` imports only `legendre_embedding` (embed.py:108, 177), and it is copied. It does **not** import `ordering_operator`, so the `ordering_operator.py` left behind by exp5 in IO/models is not used. `model.py` imports utils.masking and models.{encoder,decoder,attn,embed} (model.py:5-9, 25). **No stale-file risk.** |
| Files that differ from the reference Informer (git 00073ab IO/models) | `attn.py` (286eeb24), `embed.py` (060a4683), `encoder.py` (0970dd8b) and `model.py` (0a477989). `decoder.py` (e2173c2e) is byte-identical to the reference and to exp5. |
| Runner compatibility | Same situation as exp5. The on-disk IO/exp/exp_informer.py:54-55 passes `pe_mode=`/`decay_a=`, but E5B `Informer.__init__` (model.py:12-16) accepts neither, so the on-disk runner would crash. The printed Namespace (cell 7) has no `decay_a`/`pe_mode`, so a different, earlier runner was used. **The executed runner is NOT ESTABLISHED FROM CODEBASE.** Runs are dated "Sun Apr 5 07:19 PM UTC 2026" (cell 7), after the exp5 runs (Apr 5, 04:32–05:32 PM). |
| Seeds | No seed is set anywhere (see exp5 dossier §A.1). "seed2021" is a label only. |

---

## B. Architectural reconstruction (forward pass as executed)

The CLI arguments are identical to exp5 (sh:113-142, confirmed by the Namespace): `--attn full --e_layers 2 --d_layers 1 --d_model 512 --n_heads 8 --d_ff 2048 --dropout 0.05 --embed timeF --freq h`, with distil=True and mix=True.

1. **Encoder embedding**: `DataEmbedding.forward` (E5B/models/embed.py:119-159) returns a **tuple**.
   - `value_emb = TokenEmbedding(x)` gives [B, 96, 512] (line 138).
   - `delta_x = value_emb − roll(value_emb, 1, dim=1)`, after which `delta_x[:, 0, :] = 0` (lines 142, 144).
   - `temporal_emb = TimeFeatureEmbedding(x_mark)` (line 147).
   - `legendre_pos = LegendrePositionEmbedding(x)` (line 150).
   - `combined_emb = Dropout(value_emb + temporal_emb + legendre_pos)` (lines 153, 156).
   - `return combined_emb, delta_x` (line 159). **delta_x is never passed through dropout.**
   - `self.position_embedding` (sinusoidal) is constructed at line 100 and never used.
2. **Model wiring** (E5B/models/model.py:69-92):
   - `enc_out, delta_enc = self.enc_embedding(...)` (line 78).
   - `self.encoder(enc_out, attn_mask=None, delta_x=delta_enc)` (line 80).
3. **Encoder** (E5B/models/encoder.py:63-98), with e_layers=2 and one ConvLayer:
   - **Layer 1** (`EncoderLayer.forward`, lines 38-61): `self.attention(x, x, x, attn_mask, delta_queries=delta_x, delta_keys=delta_x, delta_values=delta_x)`.
     - Inside `AttentionLayer.forward` (attn.py:202-244), Q = W_q·x and K = W_k·x (lines 224-225). Because `delta_values is not None`, V = W_v·delta_x (lines 229-230). `delta_queries` and `delta_keys` are accepted but never used.
     - The inner attention is `FullAttention(mask_flag=False)` (model.py:28, 33; attn.py:34-71). Its math is identical to the reference.
     - The residual is `x = x + dropout(new_x)`, followed by norm1, FFN and norm2 (encoder.py:55-61).
   - **Distil**: `x = conv_layer(x)` (encoder.py:83), and then **the same ConvLayer instance is applied to delta_x**: `delta_x = conv_layer(delta_x)` (encoder.py:85-86). Both go from length 96 to 48.
   - **Layer 2** (encoder.py:88): Q and K come from the layer-1 hidden state (distilled). **V = W_v·ConvLayer(delta_x)**. V is still derived from the embedding-level delta and *not* from the layer's hidden state.
   - The final LayerNorm (encoder.py:95-96) gives `enc_out` of shape [32, 48, 512].
4. **Decoder embedding**: `DataEmbeddingDecoder` (embed.py:162-198; model.py:25-26) computes `Dropout(value_emb + temporal_emb + legendre_pos)`. There is no delta and no ordering term, and it returns a single tensor.
5. **Decoder** (E5B/models/decoder.py, identical to exp5 and the reference):
   - Self-attention: `self.self_attention(x, x, x, attn_mask=x_mask)` (decoder.py:21-24).
   - Cross-attention: `self.cross_attention(x, cross, cross, attn_mask=cross_mask)` (decoder.py:27-30).
   - Neither call passes `delta_values`, so `AttentionLayer` takes the fallback `values = self.value_projection(values)` (attn.py:231-232). **Decoder self-attention and cross-attention are standard.** Cross-attention K and V come from `enc_out`.
6. **Projection and output**: Linear(512, 7), sliced to the last pred_len steps (model.py:85-92).

---

## C. Mathematical reconstruction

### C.1 The value delta (`DataEmbedding.forward`, E5B/models/embed.py:138-144)

```python
value_emb = self.value_embedding(x)                                # [B, L, D]
delta_x = value_emb - torch.roll(value_emb, shifts=1, dims=1)      # circular backward difference
delta_x[:, 0, :] = 0.0
```

Let v_i = TokenEmbedding(x)_i ∈ ℝ⁵¹², with i = 0..L−1 and L = 96. Then

- Δ_i = v_i − v_{i−1} for i ≥ 1, and Δ_0 = 0.
- `torch.roll` is circular, so before zeroing, Δ_0 would have been v_0 − v_{L−1}. Line 144 overwrites it.
- Δ is computed from the **value embedding (the semantic/token-conv output)**. It contains no Legendre, temporal or sinusoidal terms.
- The delta is formed **before any dropout**, and dropout is never applied to it (dropout at line 156 acts on `combined_emb` only).
- v itself comes from a k=3 Conv1d with **circular padding** (embed.py:29-30). So v_0 already mixes x_{L−1}, x_0 and x_1, and Δ_1 = v_1 − v_0 inherits that wrap-around.
- **Shape**: [B, 96, 512].
- **No scaling.** The delta is not divided by √D or by anything else.
- **Gradient**: Δ is a differentiable function of the TokenEmbedding weights. TokenEmbedding receives gradients through both the Q/K/residual path (`combined_emb`) and the V path (Δ). The in-place `delta_x[:, 0, :] = 0.0` is applied to the output of a subtraction. The subtraction's backward does not need its output, so autograd stays valid, and the gradient for position 0 of Δ is zero.
- **Direction**: Δ is a *backward* first difference, so it is asymmetric in time. This is a local (lag-1) directional signal in semantic space.

### C.2 Attention with decoupled V (`AttentionLayer.forward`, attn.py:202-244, plus `FullAttention.forward`, attn.py:34-71)

For encoder layer ℓ ∈ {1, 2}, with hidden state h^(ℓ) (h^(1) = combined_emb):

- Q = h^(ℓ) W_q + b_q and K = h^(ℓ) W_k + b_k, each [B, L_ℓ, 8, 64].
- V = Δ^(ℓ) W_v + b_v, with Δ^(1) = Δ and Δ^(2) = ConvLayer(Δ).
- A = Dropout(softmax(QKᵀ/√64)). There is no mask in the encoder (`mask_flag=False`).
- out_i = W_o · concat_heads( Σ_j A_ij V_j ).
- u = norm1( h + Dropout(out) ), then h ← norm2( u + Dropout(conv2(Dropout(act(conv1(u))))) ), the standard post-LN residual block (encoder.py:55-61; act = gelu here because `--activation gelu`).

Points to note:

- **Q/K source.** Q and K come from X + T + P (value + temporal + Legendre) at layer 1, and from the hidden state at layer 2. **The delta never enters Q or K**, so it does not affect the scores or the probabilities. It changes only the **values** being aggregated.
- **V is not the residual stream.** V at layer 2 is not computed from h^(2). The attention sub-layer therefore never moves hidden-state content between positions. It always moves (projected, distilled) embedding-level deltas, weighted by attention patterns computed from the hidden state. Cross-position mixing of hidden-state content inside the encoder happens only through the ConvLayer (kernel 3 plus max-pool). This departs from the standard Transformer, where V = h at every layer.
- **Positional content of V.** V carries no Legendre or temporal term. With uniform attention, Σ_{j} A_ij Δ_j = (1/L)(v_{L−1} − v_0) because the sum telescopes. In general A is not uniform, so no telescoping identity applies.
- **The "Order" operation in this experiment** is the lag-1 difference Δ in semantic space. **It is not the `OrderingOperator` of exp5** (which is P_i − mean_{j≠i}P_j over Legendre rows). Section F gives the full comparison.

### C.3 Distilling the delta (`Encoder.forward`, encoder.py:80-88)

```python
x, attn = attn_layer(x, attn_mask=attn_mask, delta_x=delta_x)
x = conv_layer(x)
if delta_x is not None:
    delta_x = conv_layer(delta_x)      # same module instance as for x
```

- **Length matching.** ConvLayer = Conv1d(k=3, circular) → BatchNorm1d → ELU → MaxPool(3, 2, 1) (encoder.py:5-24). This maps L=96 to 48 for both x and Δ, so lengths match at layer 2.
- **Shared weights.** The conv weights and BatchNorm affine parameters are shared between the hidden-state path and the delta path. Gradients from both paths accumulate into the same ConvLayer.
- **BatchNorm running statistics are mixed (potential bug).** In training mode, BatchNorm1d updates `running_mean`/`running_var` on every call. The default momentum is 0.1, since none is specified at encoder.py:14. Per training step the layer is called first on x and then on Δ. Each call uses its own batch statistics during training. In `eval()` mode, however (used for validation, test and the reported MSE; exp_informer.py:116, 200), both x and Δ are normalised with the *same* running estimate. Inferred from the momentum update: that estimate is an EMA blend of x-statistics and Δ-statistics, roughly 0.47 x and 0.53 Δ at stationarity, from r ← 0.81r + 0.09s_x + 0.1s_Δ. If the two distributions differ in scale, eval-time normalisation is mismatched for both paths. Whether this measurably affected the results is **NOT ESTABLISHED FROM CODEBASE**.
- **Position 0 is no longer zero after distillation.** After Conv + BN + ELU + MaxPool, the zero at Δ_0 is not preserved, and circular padding mixes Δ_{95} into position 0.

### C.4 Label (Legendre), encoder and decoder

The E5B `legendre_embedding.py` is semantically identical to exp5's (§D.2). The same caveats apply (exp5 dossier §C.1):

- The grid is the first L rows of a 5000-point grid (built at max_len=5000, legendre_embedding.py:36, 59; sliced at :101), so u ∈ [−1, −0.961992] for L=96 and u ∈ [−1, −0.904381] for L=240.
- It is a non-trainable buffer (:39), expanded over the batch (:104).
- It is scaled by 1/√512 (E5B/models/legendre_embedding.py:77).

---

## D. Exact differences

### D.1 Against the reference Informer (git 00073ab IO/models)

| File | Change | Semantic? | Location |
|---|---|---|---|
| embed.py `DataEmbedding` | Adds a Legendre buffer. Removes sinusoidal PE from the sum (still constructed). Computes Δ from value_emb. Returns `(Dropout(v+T+P), Δ)`, a tuple. | Yes | embed.py:103-115, 137-159 |
| embed.py `DataEmbeddingDecoder` | New class: `Dropout(v+T+P)`, no Δ | Yes | embed.py:162-198 |
| attn.py `AttentionLayer.forward` | New kwargs `delta_queries`, `delta_keys`, `delta_values`. V = W_v·delta_values when it is given. The first two kwargs are unused. | Yes (V source) | attn.py:202, 229-232 |
| attn.py `FullAttention`, `ProbAttention` | Docstrings and comments only. The computation is byte-equivalent apart from comment and blank lines (I checked with `diff -w` after ignoring comment and blank lines). | No | attn.py:10-176 |
| encoder.py `EncoderLayer.forward` | New `delta_x` arg, forwarded as all three delta kwargs | Yes | encoder.py:38-54 |
| encoder.py `Encoder.forward` | Threads `delta_x` to every attention layer. Applies the same ConvLayer to `delta_x` after each distil step. | Yes | encoder.py:70-93 |
| encoder.py `EncoderStack` | Unchanged; does not pass delta | No | encoder.py:100-115 |
| model.py `Informer` | Decoder uses `DataEmbeddingDecoder`. The encoder embedding tuple is unpacked and the delta passed to the encoder. | Yes | model.py:23-26, 78-80 |
| model.py `InformerStack` | Unchanged, so it is **broken** with this embed.py: `enc_embedding` returns a tuple that is fed to `EncoderStack` as a tensor. It is not used because `--model informer`. | n/a | model.py:107-108, 157-158 |
| decoder.py | Identical (e2173c2e) | No | — |

### D.2 Against exp5 (E5/models)

| File | E5 → E5B change |
|---|---|
| `embed.py` | Order goes from `OrderingOperator(P)/√D`, added to the embedding, to Δ = v_i − v_{i−1}, returned separately for V. `ordering_operator` is no longer imported. Dropout now covers only the Q/K stream and not Δ. The decoder embedding class changes from `DataEmbedding` (with O) to `DataEmbeddingDecoder` (no order term). |
| `attn.py` | V source switch (`delta_values`), plus comments. |
| `encoder.py` | Delta threading plus ConvLayer applied to Δ. |
| `model.py` | Decoder embedding class, tuple unpack, delta passed to the encoder. |
| `decoder.py` | Identical. |
| `legendre_embedding.py` | E5 ffad6f01 vs E5B d93fab8e: **cosmetic only**. The diff touches docstrings and comments, adds a trailing `# Made with Bob`, and in the `__main__` self-test changes the dummy input to `torch.randn(batch_size, seq_len, 7)` and edits a print string. `__init__`, `_generate_legendre_embeddings`, `forward` and `verify_orthogonality` have identical code. Not semantic for training. |
| `ordering_operator.py` | Present in E5 and absent in E5B. |
| Scripts | E5B: only phase 1 (pred 96, 192). Resume check is `grep "STATUS: COMPLETED"` (sh:103) instead of `"^mse:"`. A run is marked COMPLETED if the pipeline exit status is 0 (sh:144-146); because of `| tee` that is tee's status, so even a crashed python run would be marked COMPLETED. Both runs printed `mse:` lines, so this did not matter here. |

---

## E. Experimental rationale

1. **Documented motivation** (E5B/README.md, theory.md and the script header; motivation only):
   - Separate a "clean" semantic order signal from the positional label so that "NO p_i or T_i terms [are] in delta computation" (embed.py:129-130; README.md:47-50).
   - theory.md:42-44 argues that exp5's ordering was "fundamentally positional" and therefore redundant with the Label, and that a semantic delta in V would "orthogonalize" Label and Order.
   - Decision rule: proceed to phase 2 only if MSE beats the referenced exp5 / Exp1-Pre values (sh:196-205).
2. **Inferred motivation**:
   - The authors appear to have seen exp5's O as redundant with P. The code supports that: O is an affine copy of P (exp5 dossier §C.2). That would explain moving to a data-dependent, directional delta.
   - The "MV" suffix in the folder name plausibly means "delta in V" ("Value"). This is inference only.
3. **Unknown**:
   - Why the same ConvLayer instance (rather than a separate one, or simple pooling) was chosen to downsample Δ: NOT ESTABLISHED FROM CODEBASE.
   - Whether V being non-residual at layer 2 was intended: NOT ESTABLISHED FROM CODEBASE.
   - Why the decoder receives no order signal: NOT ESTABLISHED FROM CODEBASE. The docstrings only say "standard approach (no delta for decoder)" (embed.py:164).

---

## F. What it isolates

- **Held fixed vs exp5**: CLI hyperparameters, data, decoder layers, Legendre generation (semantically identical), FullAttention math, and (most likely) the runner. The printed Namespace is identical apart from `des`/`pred_len`.
- **Changed vs exp5**, all at once:
  1. The order operator formula: global mean-centring becomes a lag-1 backward difference.
  2. The operator's input space: Legendre P becomes value embedding v.
  3. The injection point: additive into the embedding (so into Q, K, V and the residual) becomes encoder-self-attention V only.
  4. The V source at *every* encoder layer: hidden state becomes the embedding-level delta (V decoupled from the residual stream).
  5. The decoder embedding: with O becomes without any order term.
  6. Dropout on the order signal: yes becomes no.
  7. Scaling: O/√D becomes Δ unscaled.
  8. The new shared-ConvLayer path, including BatchNorm statistic mixing.
  9. Number of runs: Phase 1 only (2 runs) vs 11 for exp5.
- **Is the delta "decoupled from" exp5's ordering operator?** It is **a different operation entirely**, not exp5's operator moved to V. Exp5's O_i = P_i − mean_{j≠i}P_j is non-directional, constant and non-trainable. Exp5b's Δ_i = v_i − v_{i−1} is directional, data-dependent and trainable. "Decoupled" is accurate only in the sense that Δ is routed to V separately from the Q/K stream.
- **Clean ablation?** **No.** Relative to exp5 at least 8 factors change. Relative to a "Label + Temporal" model (exp3b-like), the change is "replace V's input with Δ in encoder self-attention, plus distil Δ through the shared ConvLayer, plus a different decoder embedding class". Whether exp3b's embedding matches E5B's Q/K stream is NOT ESTABLISHED; I did not read exp3b.
- **Legitimate conclusions**: on ETTh1, with this exact architecture and one unseeded run per horizon, test MSE was 0.9004217386245728 (pred 96) and 0.9511088132858276 (pred 192). Nothing about variance across repeats can be concluded (n = 1). Any statement of the form "semantic delta is worse than positional order" is confounded by items 3–8 above.

---

## G. Implementation-specific observations

1. **Q/K/V asymmetry across layers.** At layer 2, V is not built from the hidden state (C.2). This is the most consequential structural change and is easy to miss. The README (README.md:50) says the delta goes "exclusively to the V projection in the encoder's self-attention", but does not mention that this holds at both layers and that V is then never the hidden state.
2. **BatchNorm running stats are shared between x and Δ** in the ConvLayer (C.3). This creates a possible train/eval mismatch.
3. **Δ is not dropped out**, while the Q/K stream is. Asymmetric regularisation.
4. **Δ_0 = 0 is overwritten in place.** Autograd-safe. After the ConvLayer it is no longer zero.
5. **Circular effects.** TokenEmbedding circular padding (embed.py:29-30) and ConvLayer circular padding (encoder.py:9-13) mix the last positions into the first. `torch.roll` is also circular, but its wrap value is zeroed.
6. **`delta_queries` and `delta_keys` are dead parameters** (attn.py:202, encoder.py:51-52).
7. **The `ProbAttention` V-from-delta path** exists only in comments. ProbAttention code is unchanged and was not used (`--attn full`).
8. **InformerStack is broken** with the tuple embedding (model.py:157). Unused.
9. **The sinusoidal `position_embedding` is dead weight** in both embedding classes (embed.py:100, 170).
10. **The script's reference values are placeholders.** It echoes "~0.719" (Exp5) and "~0.725" (Exp1-Pre) as references with "[CHECK YOUR LOGS]" (sh:50-55, 188-193). These do **not** match exp5's own notebook outputs (exp5 seed-2021 pred96 Phase 1 = 0.8518801927566528, pred192 = 0.978817880153656).
11. **README.md:267 misquotes exp5.** It lists "Exp5 (Phase 1, seed=2021) 0.8292 / 0.7965", and README.md:281 repeats this. **These values do not appear in exp5's notebook** (§I of the exp5 dossier). Treat them as unsupported.
12. **The notebook verdict** (cell 9 markdown) says "validation loss never improved after epoch 1". The printed epochs confirm that for both runs: best Vali Loss at epoch 1, then early stop at epoch 4. The exp5 runs show the same pattern in most runs, so this is not specific to exp5b.
13. **The notebook cell 0 markdown** ("All 3 alphas … 6 runs") is template text that does not match the script.

---

## H. Code references

| Claim | path:line | Class/function |
|---|---|---|
| Delta = v − roll(v,1) | experiments/exp5b_label_order_clean_delta_MV/models/embed.py:142 | DataEmbedding.forward |
| First position zeroed | models/embed.py:144 | DataEmbedding.forward |
| Q/K stream = Dropout(v+T+P) | models/embed.py:153-156 | DataEmbedding.forward |
| Tuple return; delta undropped | models/embed.py:159 | DataEmbedding.forward |
| Decoder embedding v+T+P, no delta | models/embed.py:162-198 | DataEmbeddingDecoder |
| Sinusoidal PE constructed, unused | models/embed.py:100, 170 | DataEmbedding / DataEmbeddingDecoder |
| Only legendre imported | models/embed.py:108, 177 | __init__ |
| Tuple unpack + delta to encoder | models/model.py:78-80 | Informer.forward |
| Decoder embedding class | models/model.py:25-26 | Informer.__init__ |
| FullAttention selected | models/model.py:28, 33 | Informer.__init__ |
| InformerStack not updated | models/model.py:107-108, 157-158 | InformerStack |
| EncoderLayer passes delta as Q/K/V kwargs | models/encoder.py:48-54 | EncoderLayer.forward |
| Delta to every encoder layer | models/encoder.py:82, 88, 92 | Encoder.forward |
| Same ConvLayer applied to delta | models/encoder.py:83-86 | Encoder.forward |
| ConvLayer includes BatchNorm1d | models/encoder.py:14, 20 | ConvLayer |
| Q,K from queries/keys; V from delta_values | models/attn.py:224-232 | AttentionLayer.forward |
| delta_queries/keys unused | models/attn.py:202-244 | AttentionLayer.forward |
| FullAttention math | models/attn.py:48-71 | FullAttention.forward |
| Decoder attn calls pass no delta | models/decoder.py:21-30 | DecoderLayer.forward |
| Legendre grid / slice / buffer | models/legendre_embedding.py:39, 59, 77, 101, 104 | LegendrePositionEmbedding |
| Script copies 7 files | experiments/exp5b_label_order_clean_delta_MV/e5b_lab_ord_clean_delta_mv_ph1.sh:64-74 | shell |
| Runs pred 96, 192; seed label 2021 | e5b_lab_ord_clean_delta_mv_ph1.sh:89-94 | shell |
| COMPLETED on pipeline exit 0 | e5b_lab_ord_clean_delta_mv_ph1.sh:113-146 | shell |
| Runner passes pe_mode/decay_a | Informer2020-original/exp/exp_informer.py:54-55 | Exp_Informer._build_model |
| eval() for vali/test | Informer2020-original/exp/exp_informer.py:116, 200 | vali / test |

(All `models/…` paths are under `experiments/exp5b_label_order_clean_delta_MV/`.)

---

## I. Results present in repo (notebook `exp5b_label_order_clean_delta_MV.ipynb`, cell 7)

Each row is a single run, identified by the preceding `>>>>>>>testing : informer_ETTh1_ftM_sl96_ll48_pl<P>_dm512_nh8_el2_dl1_df2048_atfull_fc5_ebtimeF_dtTrue_mxTrue_<RUN_ID>_0` line. The test-shape lines (2784, 96, 7) and (2688, 192, 7) confirm pred_len. Seed is a label only (no seeding code).

| Run name | Phase | pred_len | Seed label | MSE | MAE | Source |
|---|---|---|---|---|---|---|
| exp5b_ph1_ETTh1_lod_clean_pred96_seed2021 | 1 | 96 | 2021 | 0.9004217386245728 | 0.7599024176597595 | cell 7 |
| exp5b_ph1_ETTh1_lod_clean_pred192_seed2021 | 1 | 192 | 2021 | 0.9511088132858276 | 0.7929201722145081 | cell 7 |

These are single runs; no means are computed. Cell 7 reports `Total: 2 | Completed: 2 | Failed: 0 | Skipped: 0`. Cell 6 deleted the two prior run logs before execution, so no run was skipped by the resume logic.

**What was run:** exactly the two Phase-1 runs above. **Absent:** any Phase 2, pred_len 48/336/720, and any second repeat ("seed") at any horizon.

---

## J. Open questions (NOT ESTABLISHED FROM CODEBASE)

1. The exact runner (`main_informer.py`/`exp_informer.py`) that executed. The on-disk one is incompatible with this `model.py`.
2. Whether the BatchNorm running-statistic mixing between x and Δ (C.3) materially affected eval-time results.
3. Whether reusing the same ConvLayer for Δ, and leaving V non-residual at layer 2, were intended design choices.
4. Repeat-run variance of exp5b. Only one run per horizon exists, and nothing is seeded.
5. The provenance of the "0.719"/"0.725" reference values (script) and of the "0.8292/0.7965" exp5 values (README). None appear in the exp5 or exp5b notebook outputs.
6. The scipy version and the accuracy of high-order `legendre(k)` evaluation (shared with exp5).
