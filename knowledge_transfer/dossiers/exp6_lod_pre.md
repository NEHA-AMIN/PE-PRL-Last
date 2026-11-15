# Full LOD (Distance Pre-Softmax) (`experiments/exp6_lod_pre`)

All paths are relative to the repository root `/Users/nehaamin/Desktop/PRL-SHIVANSH/Dist-Abl-PRL-All-Exs-ETTH1`. Line numbers refer to the files as they are on disk now. Nothing was executed; all claims come from reading code and the saved notebook outputs (parsed with `python3 -I`).

**Files actually read in full for this dossier:** every file in `experiments/exp6_lod_pre/` (`models/__init__.py`, `models/attn.py`, `models/decoder.py`, `models/embed.py`, `models/encoder.py`, `models/legendre_embedding.py`, `models/model.py`, `exp6_lod_pre_phase1.sh`, `exp6_lod_pre_phase2_a0.5.sh`, `exp6_lod_pre_phase2_a2.0.sh` (diffed against the a0.5 script), `README-E6-Pre.md`, and all code cells and outputs of `Exp6_LOD_PRE.ipynb`, including the PNG embedded in markdown cell 6); `Informer2020-original/main_informer.py`; `Informer2020-original/exp/exp_informer.py`; `Informer2020-original/exp/exp_basic.py`; `Informer2020-original/utils/masking.py`; the relevant parts of `Informer2020-original/data/data_loader.py` (`Dataset_ETT_hour`), `Informer2020-original/models/attn.py`, `embed.py` and `model.py`; and the comparison files in `experiments/exp6_lod_post/`, `experiments/exp5b_label_order_clean_delta_MV/models/` and `experiments/exp5_label_order/models/ordering_operator.py`.

---

## A. Identity

| Item | Value |
|---|---|
| Folder | `experiments/exp6_lod_pre` |
| Paper-facing name | Full LOD (Distance Pre-Softmax) |
| Role in research design | Combines Label (Legendre polynomial embedding added to the Q/K input stream), Order (first difference of the value embedding used as the attention V input) and Distance (multiplicative index decay `alpha(i,j)=1/(1+|i-j|^a)` applied to the raw attention scores **before** the mask and softmax). It is the pre-softmax twin of `experiments/exp6_lod_post`. |
| Entry point | `Exp6_LOD_PRE.ipynb`. Cell 5 runs `exp6_lod_pre_phase1.sh`, cell 8 runs `exp6_lod_pre_phase2_a2.0.sh`, cell 10 runs `exp6_lod_pre_phase2_a0.5.sh`. Cells 0–3 do the Colab setup (mount Drive, `chdir`, download ETTh1, patch `np.Inf`). Cell 4 runs `rm -rf .../logs/exp6_lod_pre_phase1`. |
| Runner | `Informer2020-original/main_informer.py` (run from the `Informer2020-original/` directory, e.g. `exp6_lod_pre_phase1.sh:124-126`) → `exp/exp_informer.py` `Exp_Informer._build_model` → `models.model.Informer` |
| Executed model code (intended) | All seven files in `experiments/exp6_lod_pre/models/` are copied over `Informer2020-original/models/` (`exp6_lod_pre_phase1.sh:76-85`, `exp6_lod_pre_phase2_a0.5.sh:74-83`, same lines in a2.0). `legendre_embedding.py` is also copied to `Informer2020-original/legendre_embedding.py` (`phase1.sh:86`, `phase2_*.sh:84`). |
| Shared (not overwritten) | `Informer2020-original/main_informer.py`, `exp/exp_informer.py`, `exp/exp_basic.py`, `data/data_loader.py`, `utils/masking.py`, `utils/tools.py` (patched by notebook cell 3: `np.Inf`→`np.inf`), `utils/metrics.py`, `utils/timefeatures.py`. |
| After the runs | Each script runs `git checkout ./models/` and `rm -f $INFORMER_DIR/legendre_embedding.py` (`phase1.sh:176-178`; `phase2_*.sh:172-174`). The notebook prints "Updated 7 paths from the index" after each script (cells 5, 8, 10). |

**Import check (stale-file risk).** `models/model.py:5-9` imports `utils.tools.dotdict` (exists, `Informer2020-original/utils/tools.py:50`), `models.embed`, `models.attn`, `models.encoder`, `models.decoder`, all of which are copied. `models/embed.py:4` uses a **bare** `from legendre_embedding import LegendrePositionEmbedding`. Python resolves it through `sys.path[0]`, which is the directory of `main_informer.py` (`Informer2020-original/`). There it finds the root copy made at `phase1.sh:86` / `phase2_*.sh:84`. The copy in `models/` is not on `sys.path` for a bare import. Both copies come from the same source file, so the Label code that ran is this folder's `models/legendre_embedding.py`, provided that no concurrent process changed the files (see G1). `models/attn.py:8` imports `utils.masking` (shared, read). **No stale imported module.**

**CLI flags.** `--decay_a` is parsed at `main_informer.py:41` (float, default 1.0) and passed as `decay_a=getattr(self.args,'decay_a',1.0)` at `exp_informer.py:55`. `Informer.__init__` takes it (`models/model.py:16`). The notebook `Namespace(...)` lines confirm `decay_a=0.5/1.0/2.0` and `attn='full'` for every run. `pe_mode='vanilla'` is also passed (`exp_informer.py:54`) and is silently absorbed by `**kwargs` (`model.py:16`). **No `--seed` exists.** `main_informer.py:9-67` defines no seed argument, the scripts pass none (`phase1.sh:126-156`), and nothing in the Python files of `Informer2020-original/` calls a seed function (grep for "seed" found nothing). `SEED` only appears in the run name / `--des`.

---

## B. Architectural reconstruction (forward pass as executed with the script's arguments)

The configuration comes from `phase1.sh:126-156` and is confirmed by the notebook Namespace: `--model informer --attn full --seq_len 96 --label_len 48 --pred_len P --e_layers 2 --d_layers 1 --d_model 512 --n_heads 8 --d_ff 2048 --dropout 0.05 --embed timeF --freq h --activation gelu --factor 5`, with the defaults `distil=True` and `mix=True`. B=32, H=8, E=D=64.

1. **Inputs** (`exp_informer.py:261-273`): `x_enc` [B,96,7], `x_mark_enc` [B,96,4] (timeF with freq `h` gives 4 features, `embed.py:90-92`). `x_dec` = concat(last 48 encoder-window steps, zeros[P]) gives [B,48+P,7]. `x_mark_dec` [B,48+P,4]. The decoder window starts at `r_begin = s_end - label_len` (`data_loader.py:82`).
2. **Encoder embedding** `DataEmbedding.forward` (`embed.py:106-128`):
   - Value embedding: `value_emb = TokenEmbedding(x)` (`embed.py:108`), a Conv1d(7→512, k=3, circular padding=1, bias=True) (`embed.py:31-32`).
   - Order signal: `delta_x = value_emb - roll(value_emb,1,dim=1)`; `delta_x[:,0,:]=0` (`embed.py:112-113`).
   - Temporal embedding: `TimeFeatureEmbedding` = Linear(4→512) (`embed.py:86-95`, selected at `embed.py:102`).
   - Positional embedding: **sinusoidal PE is not used.** The class `PositionalEmbedding` exists (`embed.py:8-25`) but `DataEmbedding.__init__` never creates it (`embed.py:97-104`).
   - Label: `legendre_pos = LegendrePositionEmbedding(x)` (`embed.py:119`), [B,96,512].
   - `combined_emb = value_emb + temporal_emb + legendre_pos` (`embed.py:122`).
   - Returns the tuple `(dropout(combined_emb), dropout(delta_x))` (`embed.py:128`). **Dropout (p=0.05) is applied to delta_x as well.** This is the key non-distance difference from exp6_lod_post.
3. **Encoder** `Encoder.forward` (`encoder.py:63-87`) with 2 `EncoderLayer`s and 1 `ConvLayer`:
   - Layer 1 (L=96): `AttentionLayer(x, x, x, delta_values=delta_x)` (`encoder.py:43-47`). Q and K are projected from `x` (combined embedding). **V is projected from `delta_x`** (`attn.py:167-172`). The inner `FullAttention` (mask_flag=False) applies the pre-softmax decay. Then residual `x = x + dropout(new_x)` (`encoder.py:48`), LayerNorm, FFN (conv1d 512→2048→512, GELU), LayerNorm (`encoder.py:50-54`).
   - Distil: `x = ConvLayer(x)` and **`delta_x = ConvLayer(delta_x)` with the same ConvLayer module** (`encoder.py:72-74`). ConvLayer = Conv1d k3 circular → BatchNorm1d → ELU → MaxPool(k3,s2,p1) (`encoder.py:5-24`), so 96→48.
   - Layer 2 (L=48): Q/K from the layer-1 hidden state. V from the conv-transformed `delta_x` (`encoder.py:76`).
   - Final LayerNorm (`encoder.py:84-85`). `enc_out` is [B,48,512].
4. **Decoder embedding**: the same `DataEmbedding` class (`model.py:25`), so it also returns `(dropout(combined_dec), dropout(delta_dec))` (`model.py:80`). The Legendre grid is re-normalized to the decoder length 48+P (see C1).
5. **Decoder** (`decoder.py:20-38`, `d_layers=1`):
   - Self-attention: `AttentionLayer(FullAttention(mask_flag=True, decay_a **not passed** → default 1.0), mix=True)` (`model.py:52-53`). Q/K come from `dec_out`, V from `delta_dec` (`decoder.py:21-25`). Causal `TriangularCausalMask` (`attn.py:39-43`, `masking.py:3-11`).
   - Cross-attention: `AttentionLayer(FullAttention(mask_flag=False, decay_a=decay_a), mix=False)` (`model.py:54-56`). Q comes from the decoder state, K and V from `enc_out`, `delta_values=None` (`decoder.py:28-32`), so V is standard.
   - FFN plus norms (`decoder.py:34-38`), then the final LayerNorm (`decoder.py:50-51`).
   - `delta_dec` is passed unchanged to every decoder layer (`decoder.py:47-48`). Only one layer exists here.
6. **Output**: `projection = Linear(512→7)` (`model.py:68,82`); the last P steps are returned (`model.py:89`). The loss is MSE on normalized data (`exp_informer.py:112, 159`).

**Q/K source vs V source:**

| Attention | Q, K from | V from |
|---|---|---|
| Encoder self, layer 1 | dropout(value+temporal+Legendre) | dropout(delta of value_emb) |
| Encoder self, layer 2 | hidden state | ConvLayer(dropout(delta)) |
| Decoder self | dropout(value+temporal+Legendre) of the decoder | dropout(delta of decoder value_emb) |
| Cross | Q: decoder state; K: enc_out | enc_out |

---

## C. Mathematical reconstruction

### C1. Label: `LegendrePositionEmbedding` (`models/legendre_embedding.py:5-31`, 33 lines)

```python
if L == 1: positions = torch.zeros(1)
else:      positions = 2.0 * torch.arange(L) / (L - 1) - 1.0          # :15-18
P = torch.zeros(L, d_model); P[:,0]=1; P[:,1]=positions                 # :20-24
for n in range(2, d_model):
    P[:, n] = ((2*n-1)*positions*P[:, n-1] - (n-1)*P[:, n-2]) / n      # :25-26
if self.scaling: P = P / math.sqrt(self.d_model)                         # :28-29
return P.unsqueeze(0).expand(B, -1, -1)                                  # :31
```

- Math: for a sequence of length L, `x_k = 2k/(L-1) - 1`, k = 0..L-1, and `p_k[n] = P_n(x_k)/sqrt(d_model)`, n = 0..d_model-1. Here P_n is the Legendre polynomial of degree n, computed with the Bonnet recurrence `n P_n = (2n-1) x P_{n-1} - (n-1) P_{n-2}`.
- **Axes:** rows are positions (the sequence axis). The columns (feature axis) are the polynomial **degree** n = 0..511. With d_model=512 this includes degrees up to 511.
- **Evaluation points:** L equally spaced points that span the full interval [-1, 1] **for whatever L the input has**. The encoder uses L=96. The decoder uses L=48+P, so the decoder grid changes with pred_len. The same calendar time step gets a different label in the encoder and the decoder. For example, decoder k=0 is the same time step as encoder k=48 (`data_loader.py:82`), but it gets x=-1 in the decoder and x=2·48/95-1≈0.0105 in the encoder.
- **Scaling:** divided by sqrt(512)=22.627416997969522, so every entry is at most 1/sqrt(512)≈0.0442 in magnitude (|P_n(x)|≤1 on [-1,1]). Column 0 is the constant 0.0442 at every position.
- **Buffer vs parameter:** neither. `__init__` stores only `d_model` and `scaling` (`:6-9`). `max_len` is accepted and **unused**. P is rebuilt in every forward call from non-grad tensors, so it is a constant with no gradient. The return value is an `expand` view.
- **Length handling:** any L works because the grid is renormalized to L. L==1 maps to x=0.
- What it changes: it is added to the embedding that feeds Q/K **and** forms the residual stream (`encoder.py:48`), so the label also reaches the hidden state, the FFN and the next layer. It is not added to V in the self-attention layers. It does reach V in cross-attention, because `enc_out` carries it through the residual stream.
- Discrete grid observation (inferred from linear algebra, not run): an L×512 matrix has rank ≤ L, so with L=96 the 512 degree columns cannot be mutually orthogonal on the grid. Distinctness of rows is guaranteed by column 1 (`P_1(x)=x`).

### C2. Order: first difference of the value embedding (`embed.py:112-113`)

```python
delta_x = value_emb - torch.roll(value_emb, shifts=1, dims=1)
delta_x[:, 0, :] = 0.0
...
return self.dropout(combined_emb), self.dropout(delta_x)                 # :128
```

- Math: `δ_i = v_i - v_{i-1}` for i ≥ 1, and `δ_0 = 0`, where `v = TokenConv(x)` ∈ R^{L×512}. `torch.roll(v,1)[i] = v[i-1]` and `roll[0] = v[L-1]`. The wrap-around value at i=0 is overwritten.
- Exact identity: TokenConv is linear and uses circular padding with kernel 3 (`embed.py:31-32`), so `v_i = Σ_{k∈{-1,0,1}} W_k x_{i+k} + b` (indices mod L). Therefore `δ_i = Σ_k W_k (x_{i+k} - x_{i+k-1})`. **The bias cancels.** δ is the same convolution applied to the circular first difference of the raw input, minus the bias.
- Computed **before** dropout. Dropout (p=0.05) is applied to it at return (`embed.py:128`). In exp6_lod_post dropout is not applied (`exp6_lod_post/models/embed.py:127`).
- Returned as the second element of a tuple. It is **not** added to the input stream. It is injected **only** as the V input of `AttentionLayer` (`attn.py:171-172`: `values = value_projection(delta_values)`).
- Which layers get it: encoder self-attention layer 1 (raw δ); encoder self-attention layer 2 (`ConvLayer(δ)`, `encoder.py:73-74`); decoder self-attention (decoder δ, `decoder.py:24`). It is **not** used in cross-attention (`decoder.py:31`).
- Deeper layers: δ is **not** recomputed from hidden states. In layer 2 it is the embedding-level δ passed through the distilling ConvLayer (Conv→BatchNorm→ELU→MaxPool). After the ELU it is no longer a signed difference in the original sense. Consequence: **no self-attention V in this model ever carries the processed hidden state.** Hidden-state information moves through self-attention layers only via Q/K and the residual connection.
- Decoder: x_dec is zero in the last P steps, so the raw difference is 0 inside the zero block. δ there is ≈0 (exactly 0 where the whole kernel window lies in the zero block). It is non-zero near the label/zero boundary (i≈47–49) and at the last position, where the circular kernel wraps to x_dec[0]. So V for most prediction tokens equals the projection bias `b_v`.

### C3. Distance: pre-softmax multiplicative decay (`attn.py:19-49`, `FullAttention.forward`)

```python
scores = torch.einsum("blhe,bshe->bhls", queries, keys)                 # :25  raw, unscaled
q_idx = torch.arange(L).unsqueeze(1); k_idx = torch.arange(S).unsqueeze(0)
dist_matrix = torch.abs(q_idx - k_idx).float()                          # :29-31  [L,S]
alpha = 1.0 / (1.0 + dist_matrix ** self.decay_a)                       # :34
scores = scores * alpha.unsqueeze(0).unsqueeze(0)                       # :37  [B,H,L,S]*[1,1,L,S]
if self.mask_flag: ... scores.masked_fill_(attn_mask.mask, -np.inf)     # :39-43
A = self.dropout(torch.softmax(scale * scores, dim=-1))                 # :46
V = torch.einsum("bhls,bshd->blhd", A, values)                          # :49
```

- Math: `A_ij = softmax_j( α_ij · (q_i·k_j) / sqrt(E) )`, where `α_ij = 1/(1+|i-j|^a)` and E=64. Masked entries are set to -inf after the multiplication and before the softmax. Then dropout is applied, and `out_i = Σ_j A_ij v_j`.
- Order of operations: raw scores → ×α → causal mask (decoder self only) → ×scale → softmax → dropout → ·V. **No renormalization is needed or performed. Rows sum to 1 before dropout.**
- `α_ii = 1` (0^a = 0 for a>0). `α` at distance 1 is 0.5 for every a. The table is not learnable: `decay_a` is a fixed Python float and `dist_matrix` is rebuilt every call.
- **Subtle code-vs-formula point:** multiplying a logit by α ∈ (0,1] pulls it toward **0**. It does not push it toward -∞. Distant keys do not get suppressed attention. Their logits are shrunk toward 0, so their weight approaches `exp(0)/Z`, a uniform floor. A distant key with a negative raw score is **boosted** relative to its undecayed value, and a nearby key with a negative score can get less weight than a distant one. The effect is a per-pair temperature, not a proximity prior. The README wording "sharper suppression mechanism" (`README-E6-Pre.md:34`) does not match the operation exactly.
- Gradient: `∂L/∂(q_i·k_j)` is scaled by `α_ij/sqrt(E)`, so Q/K gradients from distant pairs shrink. At a=2 and distance 10 the factor is 1/101. α itself has no gradient.
- Which layers and which `a`:

| Attention instance | Constructed at | `decay_a` used | L × S | Mask |
|---|---|---|---|---|
| Encoder self, layer 1 | `model.py:32-33` | CLI `--decay_a` | 96×96 | none |
| Encoder self, layer 2 | same | CLI `--decay_a` | 48×48 (indices of the **downsampled** sequence, so one index step ≈ 2 original steps) | none |
| Decoder self | `model.py:52` | **default 1.0** (kwarg not passed) | (48+P)×(48+P) | causal |
| Cross | `model.py:54-55` | CLI `--decay_a` | (48+P)×48 | none |

- **Cross-attention with L_Q ≠ L_K:** `dist_matrix` is `|i-j|` over decoder index i ∈ [0,48+P) and encoder index j ∈ [0,48), both counted from 0. No alignment offset is applied. In encoder-window coordinates, decoder token i is time step 48+i (`data_loader.py:82`), and encoder output token j covers roughly time steps 2j..2j+2 (MaxPool stride 2). The true temporal gap is about |48+i-2j|, but the code uses |i-j|. For prediction tokens (i ≥ 48), every encoder key is at code-distance ≥ i-47. With a=2 and i=383 (P=336), α ≈ 1/(1+336²) ≈ 8.9e-6 for all keys, so the cross-attention logits collapse to ≈0 and cross-attention becomes an almost uniform average over encoder tokens (inferred from the formula).
- `ProbAttention` (`attn.py:56-143`) is unchanged vanilla code and has **no** `decay_a` parameter. `model.py:32-33` passes `decay_a=` to `Attn(...)`, so `--attn prob` would raise a TypeError for the encoder. All runs used `--attn full` (Namespace `attn='full'`), so ProbAttention is dead code here.

---

## D. Exact differences from the reference Informer code

Reference used: the FullAttention / AttentionLayer / DataEmbedding currently in `Informer2020-original/models/` (`attn.py:10-36`, `attn.py:144-163`, `embed.py:100-114`). These files are vanilla-structured. Whether the Baseline experiment ran exactly this code is NOT ESTABLISHED FROM CODEBASE (see `_manifest.md` §2).

| Kind | What | Where |
|---|---|---|
| Removed | Sinusoidal `position_embedding` term in `DataEmbedding` (reference `embed.py:113` adds it) | exp6 `embed.py:97-128` (class kept, never instantiated) |
| Added | Legendre label added to the input stream | `embed.py:103,119,122`; `legendre_embedding.py` |
| Added | δ = first difference of value_emb, with dropout, returned as tuple element 2 | `embed.py:112-113,128` |
| Modified | `AttentionLayer.forward` gains `delta_values`; V projected from it when given | `attn.py:162,171-174` |
| Modified | `FullAttention` gains `decay_a`; α applied to raw scores before mask/softmax | `attn.py:11,17,29-37` |
| Modified | `EncoderLayer`/`Encoder`/`EncoderStack` thread `delta_x`; ConvLayer applied to δ | `encoder.py:38-47,63-82,95-101` |
| Modified | `DecoderLayer`/`Decoder` thread `delta_x` into self-attention only | `decoder.py:20-32,46-48` |
| Modified | `Informer`/`InformerStack` take `decay_a`, `**kwargs`; unpack embedding tuples | `model.py:16,21,32-33,54-55,73-81,97,115-116,138-139,157-162` |
| Unchanged | TokenEmbedding, TimeFeatureEmbedding, ConvLayer, FFN, LayerNorms, mix behaviour, projection, ProbAttention, masking, data pipeline, training loop | — |

---

## E. Experimental rationale

1. **Documented motivation** (README and comments only, not proof): `README-E6-Pre.md:4-7` says it tests whether pre-softmax distance decay helps or hurts the Label+Order combination compared with no distance (Exp 5). Hypotheses A/B are at `README-E6-Pre.md:159-167`. The script decision guide (`phase1.sh:220-235`) compares against Exp5b (no distance) and Exp1-Pre (distance only). The alpha choice for Phase 2 is documented in notebook markdown cell 6 (embedded image: "no single globally optimal alpha"; α=2.0 best at 96, α=0.5 best at 192) and in `phase2_a0.5.sh:24-35` / `phase2_a2.0.sh:24-35`.
2. **Inferred motivation:** the code is exp5b's Label+Order structure (Q/K from L+T+value, V from δ) with the distance decay of exp1-pre placed inside `FullAttention`, run as the pre-softmax arm of a pre/post placement comparison with `exp6_lod_post`.
3. **Unknown:** why the decoder self-attention was left at the default a=1.0; why dropout was added to δ here but not in post; why the Legendre implementation differs from exp5b's. NOT ESTABLISHED FROM CODEBASE.

---

## F. What it isolates

- **Controlled across the alpha sweep (within this folder):** all model code, hyperparameters, data split, epochs and early stopping.
- **Changed:** `decay_a` ∈ {0.5,1.0,2.0} (Phase 1) and {2.0, 0.5} (Phase 2). It changes encoder self-attention and cross-attention only. **Decoder self-attention stays at a=1.0**, so the sweep is not a uniform change of the distance prior.
- **Confounders:**
  - No seeding at all. Same-config repeats differ: a0.5/pred192 gave 0.9074642658233643 in Phase 1 (cell 5) and 0.9711651802062988 in Phase 2 with seed label 2021 (cell 10); a2.0/pred96 gave 0.962917685508728 (cell 5) and 0.9166896939277649 (cell 8). The seed labels 2021/2022/2023 are names, not seeds. Phase 1 decisions rest on single unseeded runs.
  - Possible cross-notebook file contamination during Phase 2 (G1).
  - Relative to exp5b, several factors change at once besides distance (see `comparisons/full_lod_family.md`).
  - Relative to exp6_lod_post, dropout on δ also differs.
- **Clean ablation?** Not as a "distance added to L+O" ablation versus exp5b, because the Legendre grid, decoder Order and δ dropout also change. Within the folder it is a reasonable unseeded alpha sweep of one code version, under the caveats above.
- **Legitimate conclusions:** the printed test MSE/MAE of these specific unseeded runs (Section I), and their spread across three repeats. Causal statements about "pre-softmax placement" need the qualifications in the comparison file.

---

## G. Implementation-specific observations

1. **Concurrent runs on a shared directory (CRITICAL, not resolved; INFERENCE from timestamps).** The `date` lines printed by the scripts in `Exp6_LOD_PRE.ipynb` and `EXP_6_LOD_POST.ipynb` (each from its own Colab VM clock) give **overlapping** execution windows, and both notebooks use the identical path string `/content/drive/MyDrive/Dist-Abl-PRL-All-Exs-ETTH1`. That the two runs were truly simultaneous assumes both VM clocks were correct UTC; that they wrote into the **same physical Drive folder** (same Google account) is likely but NOT ESTABLISHED FROM CODEBASE. Both scripts copy files into `Informer2020-original/models/` and both run `git checkout ./models/` plus `rm -f legendre_embedding.py` at the end. Events (all 16 Aug 2026 UTC; copy times are the script's `Date:` header / first `Start:` line, checkout times are the last `End:` line, i.e. the checkout happened at or just after that time):

   | Time | Event |
   |---|---|
   | 08:08:58–08:42:17 | pre Phase 1 (cell 5); no overlap |
   | 08:56:19 | pre Phase 2 a2.0 copies PRE files (cell 8) |
   | 09:15:39–49 | post Phase 1 copies POST files |
   | 09:49:50 | post Phase 1 `git checkout` |
   | 09:54:19 | post Phase 2 copies POST files |
   | 10:11:54 | pre a2.0 `git checkout` |
   | 10:12:47 | pre a0.5 copies PRE files (cell 10) |
   | 10:58:20 | post Phase 2 `git checkout` |
   | 11:34:08 | pre a0.5 `git checkout` |

   If writes from one Colab VM became visible to the other, then pre a2.0 runs 6–10 and 12 (starts 09:19:09–10:02:15) would have imported POST code, pre a2.0 run 11 (09:52:35) and pre a0.5 runs 10–12 (11:05:30 onward) would have imported the git-index models, and pre a2.0 runs 1–5, pre a0.5 runs 1–9 and all of Phase 1 would have imported PRE code.

   Evidence **against** propagation: the git-index `Informer.__init__` at HEAD (`Informer2020-original/models/model.py:13-18`; HEAD is a138b0c, and this file was last changed in commit 849ad99 of 27 Jul 2026, so every commit of 16 Aug has the same version) has no `decay_a` and no `**kwargs`. `exp_informer.py:55` always passes `decay_a=`, so a run that imported the index models should have failed with a TypeError, yet every run printed `STATUS: COMPLETED`. This assumes the Drive repo's index equalled local HEAD, which is NOT ESTABLISHED FROM CODEBASE. **Whether any run used the other experiment's attention or embedding code is NOT ESTABLISHED FROM CODEBASE.** Checkpoint and result folders do not collide, because `--des` (the run ID) is part of `setting` (`main_informer.py:105-108`).
2. **Decoder self-attention ignores `--decay_a`.** `model.py:52` constructs `Attn(True, factor, attention_dropout=..., output_attention=False)` with no `decay_a`, so it uses `FullAttention`'s default 1.0 (`attn.py:11`). This applies to `InformerStack` too (`model.py:136`). The README claim that decay_a is threaded everywhere (`README-E6-Pre.md:74`) is incomplete.
3. **Pre-softmax "decay" shrinks logits toward 0**, which is not monotone suppression (C3).
4. **Cross-attention distance is index-misaligned** (C3). The encoder layer-2 distance runs over downsampled indices.
5. **Shared ConvLayer and BatchNorm for x and δ** (`encoder.py:72-74`). In training mode the BatchNorm running statistics are updated by both the hidden-state batch and the δ batch on every forward, so the eval-time statistics are a blend of two different distributions (a train/eval mismatch, inferred from BatchNorm semantics).
6. **Self-attention V never sees hidden states** (C2). Layer-2 V is a non-linear transform (ELU) of the embedding-level δ.
7. **Decoder V is mostly the bias** for prediction positions (C2).
8. **Legendre:** degrees up to 511 on a 96-point grid; the grid depends on L, so labels differ between encoder and decoder and across pred_len; rebuilt every forward in a 510-iteration Python loop, twice per forward (inefficient); `max_len` unused. The recurrence is numerically stable on [-1,1] (inferred).
9. `dist_matrix`/`alpha` are rebuilt on every attention call (minor inefficiency). `output_attention` would return A after dropout.
10. `padding = 1 if torch.__version__>='1.5.0' else 2` (`embed.py:30`) is a string comparison inherited from vanilla Informer.
11. Phase 2 run counts and choices are as documented: a=1.0 was never run in Phase 2.
12. **README result inconsistencies:** `README-E6-Pre.md:249-255` says pred=96 "uses α=2.0" as the best mean (0.9917). The α=0.5 Phase 2 mean at pred=96 is lower (0.8945718209, computed in I). At pred=192 the α=2.0 mean (0.9882509112) is lower than the α=0.5 mean (1.0015566746) that the README uses. The README's "best α per horizon" picks the higher-MSE mean in both cases. The Exp5/Exp2 reference numbers in the README are self-declared unverified (`README-E6-Pre.md:259`).

---

## H. Code references

| Claim | path:line | Class/function |
|---|---|---|
| Bare Legendre import | `experiments/exp6_lod_pre/models/embed.py:4` | module |
| Sinusoidal PE not instantiated | `experiments/exp6_lod_pre/models/embed.py:97-104` | `DataEmbedding.__init__` |
| δ computation | `experiments/exp6_lod_pre/models/embed.py:112-113` | `DataEmbedding.forward` |
| Q/K input = value+temporal+Legendre | `experiments/exp6_lod_pre/models/embed.py:122` | `DataEmbedding.forward` |
| Dropout on both outputs | `experiments/exp6_lod_pre/models/embed.py:128` | `DataEmbedding.forward` |
| TokenConv k=3 circular, bias | `experiments/exp6_lod_pre/models/embed.py:31-32` | `TokenEmbedding.__init__` |
| Legendre grid [-1,1] per L | `experiments/exp6_lod_pre/models/legendre_embedding.py:15-18` | `LegendrePositionEmbedding.forward` |
| Bonnet recurrence | `experiments/exp6_lod_pre/models/legendre_embedding.py:20-26` | same |
| 1/sqrt(d_model) scaling | `experiments/exp6_lod_pre/models/legendre_embedding.py:28-29` | same |
| No buffer/parameter; max_len unused | `experiments/exp6_lod_pre/models/legendre_embedding.py:6-9` | `__init__` |
| Raw scores | `experiments/exp6_lod_pre/models/attn.py:25` | `FullAttention.forward` |
| dist/alpha | `experiments/exp6_lod_pre/models/attn.py:29-34` | same |
| α × raw scores before mask | `experiments/exp6_lod_pre/models/attn.py:37,39-43` | same |
| softmax(scale·scores), dropout | `experiments/exp6_lod_pre/models/attn.py:46` | same |
| decay_a default 1.0 | `experiments/exp6_lod_pre/models/attn.py:11` | `FullAttention.__init__` |
| ProbAttention lacks decay_a | `experiments/exp6_lod_pre/models/attn.py:57` | `ProbAttention.__init__` |
| V from delta_values | `experiments/exp6_lod_pre/models/attn.py:171-174` | `AttentionLayer.forward` |
| Encoder layer passes δ as V | `experiments/exp6_lod_pre/models/encoder.py:43-47` | `EncoderLayer.forward` |
| ConvLayer applied to δ | `experiments/exp6_lod_pre/models/encoder.py:72-74` | `Encoder.forward` |
| ConvLayer definition (BN, ELU, MaxPool s2) | `experiments/exp6_lod_pre/models/encoder.py:5-24` | `ConvLayer` |
| Decoder self uses δ, cross does not | `experiments/exp6_lod_pre/models/decoder.py:21-32` | `DecoderLayer.forward` |
| Encoder attn gets decay_a | `experiments/exp6_lod_pre/models/model.py:32-33` | `Informer.__init__` |
| Decoder self lacks decay_a | `experiments/exp6_lod_pre/models/model.py:52` | `Informer.__init__` |
| Cross gets decay_a | `experiments/exp6_lod_pre/models/model.py:54-55` | `Informer.__init__` |
| Tuple unpacking in forward | `experiments/exp6_lod_pre/models/model.py:73-81` | `Informer.forward` |
| `--decay_a` parsed | `Informer2020-original/main_informer.py:41` | argparse |
| No seed argument | `Informer2020-original/main_informer.py:9-67` | argparse |
| Run name / testing line | `Informer2020-original/main_informer.py:105-114` | main loop |
| decay_a forwarded, pe_mode passed | `Informer2020-original/exp/exp_informer.py:54-55` | `Exp_Informer._build_model` |
| mse/mae print | `Informer2020-original/exp/exp_informer.py:223-224` | `Exp_Informer.test` |
| Decoder input construction | `Informer2020-original/exp/exp_informer.py:269-273` | `_process_one_batch` |
| Decoder window start | `Informer2020-original/data/data_loader.py:82` | `Dataset_ETT_hour.__getitem__` |
| Causal mask | `Informer2020-original/utils/masking.py:3-11` | `TriangularCausalMask` |
| Copy list | `experiments/exp6_lod_pre/exp6_lod_pre_phase1.sh:76-86` | script |
| Sweep loops | `experiments/exp6_lod_pre/exp6_lod_pre_phase1.sh:100-106` | script |
| Restore models | `experiments/exp6_lod_pre/exp6_lod_pre_phase1.sh:176-178` | script |
| Phase 2 loops / fixed a | `experiments/exp6_lod_pre/exp6_lod_pre_phase2_a0.5.sh:98-102,150` (a2.0: same lines) | script |
| HEAD index model lacks decay_a | `Informer2020-original/models/model.py:13-18` | `Informer.__init__` (shared copy) |

---

## I. Results present in repo

Source: `experiments/exp6_lod_pre/Exp6_LOD_PRE.ipynb`. Each `mse:..., mae:...` line was paired with the preceding `>>>>>>>testing : <setting>` line. Every testing setting has the form `informer_ETTh1_ftM_sl96_ll48_pl{P}_dm512_nh8_el2_dl1_df2048_atfull_fc5_ebtimeF_dtTrue_mxTrue_{RUN_ID}_0`, and the same cell's Namespace confirms pred_len and decay_a. Only the RUN_ID is shown below. Every value is a **single run**. "Seed" is a label only (no seeding, see A).

### Phase 1 (cell 5), seed label 2021

| RUN_ID | pred_len | alpha | MSE | MAE |
|---|---|---|---|---|
| exp6pre_ph1_ETTh1_lod_pre_a0.5_pred96_seed2021 | 96 | 0.5 | 0.9848689436912537 | 0.8067865371704102 |
| exp6pre_ph1_ETTh1_lod_pre_a0.5_pred192_seed2021 | 192 | 0.5 | 0.9074642658233643 | 0.7573962807655334 |
| exp6pre_ph1_ETTh1_lod_pre_a1.0_pred96_seed2021 | 96 | 1.0 | 1.0043070316314697 | 0.8226070404052734 |
| exp6pre_ph1_ETTh1_lod_pre_a1.0_pred192_seed2021 | 192 | 1.0 | 1.0571106672286987 | 0.843242883682251 |
| exp6pre_ph1_ETTh1_lod_pre_a2.0_pred96_seed2021 | 96 | 2.0 | 0.962917685508728 | 0.7838810682296753 |
| exp6pre_ph1_ETTh1_lod_pre_a2.0_pred192_seed2021 | 192 | 2.0 | 0.9779786467552185 | 0.7907344698905945 |

### Phase 2, alpha = 2.0 (cell 8; runs 6–12 fall in the overlap window described in G1: 6–10 and 12 in a POST-copy window, 11 in a git-index window)

| RUN_ID | pred_len | seed label | MSE | MAE |
|---|---|---|---|---|
| exp6pre_ph2_ETTh1_lod_pre_a2.0_pred48_seed2021 | 48 | 2021 | 0.9079546928405762 | 0.7569813132286072 |
| exp6pre_ph2_ETTh1_lod_pre_a2.0_pred48_seed2022 | 48 | 2022 | 0.864521324634552 | 0.7437335848808289 |
| exp6pre_ph2_ETTh1_lod_pre_a2.0_pred48_seed2023 | 48 | 2023 | 0.9986046552658081 | 0.8158033490180969 |
| exp6pre_ph2_ETTh1_lod_pre_a2.0_pred96_seed2021 | 96 | 2021 | 0.9166896939277649 | 0.7669988870620728 |
| exp6pre_ph2_ETTh1_lod_pre_a2.0_pred96_seed2022 | 96 | 2022 | 0.9080425500869751 | 0.7563011050224304 |
| exp6pre_ph2_ETTh1_lod_pre_a2.0_pred96_seed2023 | 96 | 2023 | 1.1502560377120972 | 0.8798839449882507 |
| exp6pre_ph2_ETTh1_lod_pre_a2.0_pred192_seed2021 | 192 | 2021 | 0.823397696018219 | 0.6995365023612976 |
| exp6pre_ph2_ETTh1_lod_pre_a2.0_pred192_seed2022 | 192 | 2022 | 1.093313217163086 | 0.8230853080749512 |
| exp6pre_ph2_ETTh1_lod_pre_a2.0_pred192_seed2023 | 192 | 2023 | 1.048041820526123 | 0.8283913731575012 |
| exp6pre_ph2_ETTh1_lod_pre_a2.0_pred336_seed2021 | 336 | 2021 | 1.0276719331741333 | 0.7901483178138733 |
| exp6pre_ph2_ETTh1_lod_pre_a2.0_pred336_seed2022 | 336 | 2022 | 1.098031759262085 | 0.8191969394683838 |
| exp6pre_ph2_ETTh1_lod_pre_a2.0_pred336_seed2023 | 336 | 2023 | 1.1569440364837646 | 0.8463030457496643 |

### Phase 2, alpha = 0.5 (cell 10; runs 10–12 fall in the overlap window described in G1)

| RUN_ID | pred_len | seed label | MSE | MAE |
|---|---|---|---|---|
| exp6pre_ph2_ETTh1_lod_pre_a0.5_pred48_seed2021 | 48 | 2021 | 0.7460262179374695 | 0.6771563291549683 |
| exp6pre_ph2_ETTh1_lod_pre_a0.5_pred48_seed2022 | 48 | 2022 | 0.7492878437042236 | 0.6808463931083679 |
| exp6pre_ph2_ETTh1_lod_pre_a0.5_pred48_seed2023 | 48 | 2023 | 0.896075963973999 | 0.7470437288284302 |
| exp6pre_ph2_ETTh1_lod_pre_a0.5_pred96_seed2021 | 96 | 2021 | 0.9299110770225525 | 0.7582659125328064 |
| exp6pre_ph2_ETTh1_lod_pre_a0.5_pred96_seed2022 | 96 | 2022 | 0.9433990716934204 | 0.7817332148551941 |
| exp6pre_ph2_ETTh1_lod_pre_a0.5_pred96_seed2023 | 96 | 2023 | 0.8104053139686584 | 0.7008529901504517 |
| exp6pre_ph2_ETTh1_lod_pre_a0.5_pred192_seed2021 | 192 | 2021 | 0.9711651802062988 | 0.7886838316917419 |
| exp6pre_ph2_ETTh1_lod_pre_a0.5_pred192_seed2022 | 192 | 2022 | 1.0376712083816528 | 0.8137487769126892 |
| exp6pre_ph2_ETTh1_lod_pre_a0.5_pred192_seed2023 | 192 | 2023 | 0.9958336353302002 | 0.8036894202232361 |
| exp6pre_ph2_ETTh1_lod_pre_a0.5_pred336_seed2021 | 336 | 2021 | 1.1499874591827393 | 0.8544692397117615 |
| exp6pre_ph2_ETTh1_lod_pre_a0.5_pred336_seed2022 | 336 | 2022 | 1.1521509885787964 | 0.8546919822692871 |
| exp6pre_ph2_ETTh1_lod_pre_a0.5_pred336_seed2023 | 336 | 2023 | 1.0370842218399048 | 0.8187065124511719 |

### Computed means over the three seed labels (computed here; the arithmetic is shown)

The script also prints population mean±std rounded to 4 dp (`phase2_*.sh:234-252`). The printed values (cells 8 and 10) agree with these means.

| alpha | pred_len | MSE: sum / 3 = mean | MAE: sum / 3 = mean | printed by script |
|---|---|---|---|---|
| 2.0 | 48 | (0.9079546928405762+0.864521324634552+0.9986046552658081)=2.771080672740936 /3 = 0.9236935576 | 2.316518247127533/3 = 0.7721727490 | 0.9237±0.0559 / 0.7722±0.0313 |
| 2.0 | 96 | (0.9166896939277649+0.9080425500869751+1.1502560377120972)=2.974988281726837 /3 = 0.9916627606 | 2.403183937072754/3 = 0.8010613124 | 0.9917±0.1122 / 0.8011±0.0559 |
| 2.0 | 192 | (0.823397696018219+1.093313217163086+1.048041820526123)=2.964752733707428 /3 = 0.9882509112 | 2.35101318359375/3 = 0.7836710612 | 0.9883±0.1180 / 0.7837±0.0595 |
| 2.0 | 336 | (1.0276719331741333+1.098031759262085+1.1569440364837646)=3.282647728919983 /3 = 1.0942159096 | 2.455648303031921/3 = 0.8185494343 | 1.0942±0.0528 / 0.8185±0.0229 |
| 0.5 | 48 | (0.7460262179374695+0.7492878437042236+0.896075963973999)=2.391390025615692 /3 = 0.7971300085 | 2.105046451091766/3 = 0.7016821504 | 0.7971±0.0700 / 0.7017±0.0321 |
| 0.5 | 96 | (0.9299110770225525+0.9433990716934204+0.8104053139686584)=2.683715462684631 /3 = 0.8945718209 | 2.240852117538452/3 = 0.7469507058 | 0.8946±0.0598 / 0.7470±0.0340 |
| 0.5 | 192 | (0.9711651802062988+1.0376712083816528+0.9958336353302002)=3.004670023918152 /3 = 1.0015566746 | 2.406122028827667/3 = 0.8020406763 | 1.0016±0.0275 / 0.8020±0.0103 |
| 0.5 | 336 | (1.1499874591827393+1.1521509885787964+1.0370842218399048)=3.33922266960144 /3 = 1.1130742232 | 2.52786773443222/3 = 0.8426225781 | 1.1131±0.0537 / 0.8426±0.0169 |

**Absent combinations:** a=1.0 at any Phase 2 pred_len; any Phase 1 run at pred_len 48 or 336; pred_len 720; any dataset other than ETTh1; multiple repeats in Phase 1. Every run printed `STATUS: COMPLETED`, and every script summary reports Failed 0 and Skipped 0.

---

## J. Open questions (NOT ESTABLISHED FROM CODEBASE)

1. Whether any Phase 2 run imported exp6_lod_post code or the git-index models because the two notebooks ran concurrently (G1). This depends on cross-VM Drive propagation, which cannot be established from the repo.
2. The exact contents of the Drive repo's git index on 16 Aug 2026, which is what `git checkout ./models/` restored.
3. The torch/CUDA versions and GPU type used (the notebook shows no version print).
4. The rationale for leaving decoder self-attention at a=1.0, for adding dropout to δ, and for the per-L Legendre grid.
5. Whether the reference numbers quoted in the scripts/README (Exp1-Pre ~0.8683/0.8463, Exp5 0.8519/0.9788, Exp2 0.8242/0.9002) are correct. They were not checked here and come from other folders.
6. The per-run log files under `logs/exp6_lod_pre_*` are not in the repo (README line 136-138), so only the notebook output is available.
