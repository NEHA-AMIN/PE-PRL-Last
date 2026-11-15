# Delta Ordering in Positional (Legendre) Space (`experiments/Formula-A-pos`)

Scope note. The only authority here is the repository. READMEs, script header comments and code docstrings are quoted only as *documented motivation*. Paper drafts and results tables were not used. "NOT ESTABLISHED FROM CODEBASE." marks claims the repo cannot settle.

Files read completely for this dossier:
- `experiments/Formula-A-pos/README.md`, `formula-A-pos-ph1.sh`, `Formula-A-pos-ph2.sh`
- `experiments/Formula-A-pos/models/{__init__,attn,decoder,embed,encoder,legendre_embedding,model}.py`
- `experiments/Formula-A-pos/Ordering_Formula_A_Pos.ipynb`: every cell's source and output, parsed with `python3 -I` (JSON).
- Shared runner: `Informer2020-original/main_informer.py`, `exp/exp_informer.py`, `exp/exp_basic.py`, `utils/masking.py`, `utils/metrics.py`, `utils/tools.py` lines 1–40, `data/data_loader.py` lines 1–100 (`Dataset_ETT_hour`), and `Informer2020-original/models/embed.py` / `model.py` (for comparison only).
- Git history of `Informer2020-original/exp/exp_informer.py` (commits `849ad99`, `b2b73f5`).

---

## A. Identity

| Item | Value |
|---|---|
| Folder | `experiments/Formula-A-pos` |
| Paper-facing name | Delta Ordering in Positional (Legendre) Space |
| Role in design | One cell of a 2×2 ordering grid: {Formula A = consecutive delta, Formula B = normalized/mean-deviation delta} × {positional, semantic}. The grid is documented in `experiments/formula-A-sem/README.md:19-26` and `formula-A-pos-ph1.sh:20-23`. This experiment is the "positional space, Formula A" cell. |
| Entry notebook | `Ordering_Formula_A_Pos.ipynb`. Cell 5 runs `!bash .../Formula-A-pos/formula-A-pos-ph1.sh`. Cell 6 runs `!bash .../Formula-A-pos/formula-A-pos-ph2.sh`. Cell 6 uses a **lower-case** `formula-A-pos-ph2.sh`, but the tracked file is `Formula-A-pos-ph2.sh` (see `git ls-files`). The banner Cell 6 printed matches `Formula-A-pos-ph2.sh:56-70`. Whether the file executed on Drive was byte-identical to the tracked one: NOT ESTABLISHED FROM CODEBASE. |
| Shell scripts | `formula-A-pos-ph1.sh` (Phase 1) and `Formula-A-pos-ph2.sh` (Phase 2) |
| pe_mode passed | `--pe_mode ordering_pos` (`formula-A-pos-ph1.sh:143`, `Formula-A-pos-ph2.sh:147`) |
| Embedding class actually used (encoder AND decoder) | `DataEmbedding_ordering_pos`, `experiments/Formula-A-pos/models/embed.py:117-183`. Selected at `models/model.py:28-30` (`Informer.__init__`). |
| Files copied over `Informer2020-original/models/` | `__init__.py, attn.py, embed.py, encoder.py, decoder.py, model.py, legendre_embedding.py`. These are all 7 model files (`formula-A-pos-ph1.sh:73-82`, `Formula-A-pos-ph2.sh:76-85`). |
| Not overwritten (shared runner) | `main_informer.py`, `exp/exp_informer.py`, `exp/exp_basic.py`, `data/data_loader.py`, `utils/*` |
| Byte-identity vs `Informer2020-original/models/` | `attn.py`, `decoder.py`, `encoder.py`, `legendre_embedding.py`: byte-identical (checked with `cmp`). `embed.py` and `model.py` differ (see D). |

**Import check (stale-file risk).** `embed.py:157-159` imports `legendre_embedding` after `sys.path.insert(0, os.path.dirname(__file__))`. At run time that directory is `Informer2020-original/models/`, and the script copies `legendre_embedding.py` there (`ph1.sh:82`, `ph2.sh:85`). `model.py:5-9` imports `utils.masking` (shared, not copied) and `models.{encoder,decoder,attn,embed}` (all copied). No imported module is left uncopied, so there is **no stale-file risk** for the model code.

**pe_mode flow.** `main_informer.py:66-67` parses `--pe_mode` (default `'vanilla'`). The notebook's printed Namespace shows `pe_mode='ordering_pos'` for all 14 runs. `exp_informer.py` passes the value to `Informer(...)`. `model.py:25-33` handles `'vanilla'` and `'ordering_pos'` and raises `ValueError` for anything else (`model.py:31-33`). There is **no silent fallback**.

**Runner-compatibility finding (important for reproduction).** The current `Informer2020-original/exp/exp_informer.py:54-55` calls `Informer(..., pe_mode=..., decay_a=...)`. `Formula-A-pos/models/model.py:13-18` (`Informer.__init__`) has no `decay_a` parameter and no `**kwargs`. With the HEAD runner, constructing the model would therefore raise `TypeError` (unexpected keyword `decay_a`). This is inferred from the signatures; nothing was executed. Git history shows the `decay_a=` keyword was added in commit `b2b73f5` (2026-08-16). The preceding version (`849ad99`, 2026-07-27) passed `self.args.pe_mode` positionally as the 22nd argument, which matches this `model.py` signature. The notebook runs are dated Aug 5 2026 UTC and completed, so the runner they used was most likely the `849ad99`-style version (inferred). **Re-running this experiment today against HEAD `exp_informer.py` will fail unless the runner or model.py is adapted.**

---

## B. Architectural reconstruction (as executed; hyperparameters from the printed Namespace)

Config: `model=informer, attn=full, features=M, seq_len=96, label_len=48, pred_len∈{48,96,192,336}, e_layers=2, d_layers=1, d_model=512, n_heads=8, d_ff=2048, dropout=0.05, embed=timeF, freq=h, activation=gelu, distil=True, mix=True, padding=0, batch_size=32, lr=1e-4, train_epochs=6, patience=3, lradj=type1, itr=1`.

1. **Data** (`data_loader.py:79-93`, `Dataset_ETT_hour.__getitem__`): `seq_x` is [96,7] of standardized ETTh1. `seq_y` is [48+pred_len, 7] and starts `label_len` steps before the end of `seq_x`. `x_mark` holds timeF features (4 dims for `freq='h'`).
2. **Decoder input** (`exp_informer.py:269-273`, `_process_one_batch`): `dec_inp = cat(batch_y[:, :48, :], zeros[B, pred_len, 7])`.
3. **Encoder embedding** (`embed.py:163-183`, `DataEmbedding_ordering_pos.forward`), with x = x_enc [B,96,7]:
   - value: `TokenEmbedding`, a circular Conv1d with 7→512 channels, kernel 3 and bias (`embed.py:26-38`). Output [B,96,512].
   - temporal: `TimeFeatureEmbedding = Linear(4→512)` (`embed.py:88-97`). It is selected because `embed_type='timeF'` (`embed.py:153-155`). Output [B,96,512].
   - Legendre label P: `LegendrePositionEmbedding(x)` (`legendre_embedding.py:70-91`). Output [B,96,512], an expanded view of a fixed buffer.
   - Order O^pos: the consecutive difference of P divided by the mean row norm of P (see C).
   - Sum `val + temp + leg + ordering`, then `Dropout(p=0.05)` (`embed.py:183`).
   - **The sinusoidal `PositionalEmbedding` is not instantiated in this class.** It exists only inside `DataEmbedding` (`embed.py:106`), which is unused here.
4. **Encoder** (`encoder.py:52-77`): an `EncoderLayer` with `AttentionLayer(FullAttention(mask_flag=False))`, then `ConvLayer` distillation (circular conv k=3 → BatchNorm → ELU → MaxPool k=3 s=2), which takes length 96→48. A second `EncoderLayer` follows, then the final `LayerNorm` (`model.py:39-55`).
5. **Decoder embedding**: the **same class** is instantiated separately (`model.py:30`) and applied to `dec_inp` [B,48+pred_len,7] (`model.py:84`). P is taken from the same grid starting at index 0, so decoder position 0 gets the same label as encoder position 0. Vanilla sinusoidal PE has the same restart convention.
6. **Decoder** (`decoder.py:5-51`, `model.py:58-75`): one `DecoderLayer`. Self-attention is `FullAttention(mask_flag=True)`. Because `attn_mask=None`, it builds a `TriangularCausalMask` (`attn.py:24-28`, `masking.py:3-11`), with `mix=True`. Cross-attention is `FullAttention(mask_flag=False)` over the encoder output [B,48,512]. A position-wise FFN follows (conv1d k=1, gelu), then the final `LayerNorm`.
7. **Projection** (`model.py:77,86`): `Linear(512→7)`. Output `dec_out[:, -pred_len:, :]` (`model.py:91`).
8. **Loss/metrics**: training uses MSE (`exp_informer.py:111-113`). Test metrics are computed on standardized values (`inverse=False`) via `utils/metrics.py:26-33`. The test loader uses `drop_last=True` (`exp_informer.py:79`), so for example 2784 of 2785 test windows are scored for pred_len=96.

**Attention is unmodified.** `attn.py` is byte-identical to `Informer2020-original/models/attn.py`. `FullAttention.forward` (`attn.py:18-36`) is `softmax(scale·QKᵀ)` plus optional causal masking and dropout, with no distance or decay term. `--decay_a 1.0` appears in the Namespace (default from `main_informer.py:41`) but is **not consumed** by this model.py.

---

## C. Mathematical reconstruction

Notation: B = batch (32), L = sequence length (L_enc = 96; L_dec = 48 + pred_len), D = d_model = 512, j = position index 0..L−1, k = embedding dimension 0..D−1.

### C1. Legendre label P (`legendre_embedding.py:25-68`, `LegendrePositionEmbedding._generate_legendre_embeddings`)
```python
positions = 2.0 * np.arange(seq_len) / (seq_len - 1) - 1.0      # seq_len = max_len = 5000
P[:, k] = legendre(k)(positions)                                  # k = 0..511
P = P / math.sqrt(d_model)                                        # scaling=True
...
legendre_emb = self.legendre_emb[:seq_len, :]                     # forward: first L rows
return legendre_emb.unsqueeze(0).expand(batch_size, -1, -1)
```
Math: t_j = 2j/4999 − 1 and P_{j,k} = L_k(t_j)/√512. Shape [B, L, D], identical across the batch.
- **Subtle point 1: the grid is fixed at max_len = 5000, not at L.** The table is built once for 5000 positions in `__init__` (`legendre_embedding.py:32`, `max_len=5000` passed from `embed.py:149,160`), and forward slices the first L rows (`:88`). An encoder with L = 96 therefore uses only t ∈ [−1, −0.96199]. The largest decoder (L = 384) reaches t = −0.84677. Only a small slice of the Legendre domain near −1 is used.
- **Subtle point 2: the docstring orthonormality claim does not hold for the rows actually used.** `legendre_embedding.py:17` claims "⟨P_n, P_m⟩ = δ_{nm}". The sampled position vectors P_j are not orthonormal. A pure-Python three-term-recurrence reconstruction gave ‖P_0‖₂ = 1.0000 exactly, because |L_k(−1)| = 1 and dividing by √512 gives a unit norm. The same reconstruction gave min ‖P_j‖₂ = 0.1315 and mean 0.1737 for L = 96. The reconstruction was my own analysis code, not a repo script. It assumes `scipy.special.legendre(k)(x)` returned accurate values at run time; the scipy version used on Colab and its high-degree numerical behaviour are NOT ESTABLISHED FROM CODEBASE.
- Gradient: P is a registered buffer (`legendre_embedding.py:35`) and receives no gradient.

### C2. Reference tensor and delta (`embed.py:171-173`)
```python
leg_d = leg.detach()
delta_p = torch.zeros_like(leg_d)                          # delta_0 = 0
delta_p[:, 1:, :] = leg_d[:, 1:, :] - leg_d[:, :-1, :]    # delta_j = P_j - P_{j-1}
```
Math: δ_0 = 0 and δ_j = P_j − P_{j−1} for j ≥ 1, taken along the sequence axis (dim 1). Shape [B,L,D].
- The reference tensor Z is **P only**. Neither X nor X+P enters the delta.
- `detach()` has no functional effect because P is already a non-trainable buffer.
- The boundary value is a true zero (`zeros_like`).

### C3. Normalization (`embed.py:179-181`)
```python
p_bar = leg_d.norm(dim=-1).mean(dim=1, keepdim=True).unsqueeze(-1)   # [B,1,1]
ordering = delta_p / (p_bar + 1e-8)
```
Math: p̄_L = (1/L)·Σ_{j=0}^{L−1} ‖P_j‖₂, with the L2 norm taken over D and the mean over the L positions of the current sequence. O^pos_j = δ_j / (p̄_L + 1e-8), with ε = 1e-8.
- The shape is [B,1,1], but every batch element has the same value because P does not depend on content. p̄ is therefore a **constant determined only by L**. It differs between encoder (L = 96) and decoder (L = 48 + pred_len), and the decoder value changes with pred_len. My recurrence reconstruction gave p̄ ≈ 0.1737 (L = 96), 0.1576 (L = 144), 0.1400 (L = 240) and 0.1260 (L = 384). The value for L = 96 also covers the pred_len = 48 decoder. [Verifier note] These four p̄ values equal the `p_bar` printed at run time by Formula-B-pos's `[FORMULA_B_POS …]` diagnostics (same `legendre_embedding.py`, same formula), which corroborates them with logged output; an independent recurrence re-computation also reproduced ‖O_1‖ = 5.625, mean 0.402, min 0.145 (L = 96) and ‖O_1‖ = 7.749 (L = 384).
- Magnitude, from the same reconstruction: ‖O_1‖₂ ≈ 5.62 for L = 96. Mean ‖O_j‖₂ over j ≥ 1 is ≈ 0.40, and the minimum ≈ 0.145 occurs at j = L−1. For L = 384, ‖O_1‖ ≈ 7.75. The **ordering term spikes at position 1**, because P_0 has norm 1 and the norms drop quickly afterwards. These values come from my own computation, not from the repo or from logs.

### C4. Final sum and dropout (`embed.py:183`)
```python
return self.dropout(val + temp + leg + ordering)
```
Math: E_{b,j} = Dropout_{p=0.05}( X_{b,j} + T_{b,j} + P_j + O^pos_j ), with X = Conv1d_circ(x) and T = W_t·x_mark + b_t.
- **The raw Legendre P_j is also added.** The "positional" variant is therefore Label + Order, not pure Order (consistent with the docstring at `embed.py:122` and README line 12).
- The sinusoidal PE is removed.
- Dropout is applied once, to the full sum, as in vanilla `DataEmbedding.forward` (`embed.py:112-114`).

### C5. Key reformulation (derived from the code, not documented)
P_j and O^pos_j depend only on (j, L). Their sum is therefore one **fixed, input-independent absolute positional table**:
  E^{(L)}_j = P_j + (P_j − P_{j−1}) / p̄_L for j ≥ 1, and E^{(L)}_0 = P_0.
The executed model is vanilla Informer with the sinusoidal table replaced by E^{(L)}. No gradient flows into E^{(L)}. The only trainable embedding parameters are TokenEmbedding and TimeFeatureEmbedding, as in vanilla. Inside this experiment the "Label" (P) and "Order" (O) contributions cannot be separated. They form one combined constant table that the network cannot rescale independently.

### C6. Decoder boundary (label_len / zero segment)
Because P is content-independent, the delta has **no** discontinuity at the label/pred boundary (j = 48 of the decoder input). The zero padding of `dec_inp` affects only X (TokenEmbedding), exactly as in vanilla.

---

## D. Exact differences from baseline

Baseline reference: no clean vanilla Informer exists in the repo (`_manifest.md` §2). The in-repo reference used here is the vanilla class `DataEmbedding` (`embed.py:100-114`). It is AST-identical, ignoring comments and docstrings, to `DataEmbedding` in `Informer2020-original/models/embed.py:100-114` and `formula-A-sem/models/embed.py:120-147`. Whether this matches the Baseline experiment's actually executed code is outside this dossier: `_manifest.md` says Baseline ran from a non-existent `Informer2020/` folder.

| Category | Item | Location |
|---|---|---|
| Removed | sinusoidal `PositionalEmbedding` from the embedding sum | `embed.py:163-183` (class has no `position_embedding`) |
| Added | `LegendrePositionEmbedding` buffer P (label), added directly | `embed.py:160,167,183`; `legendre_embedding.py:8-91` |
| Added | ordering O^pos = (P_j − P_{j−1})/(p̄_L+1e-8), δ_0 = 0 | `embed.py:171-181` |
| Modified | `model.py` embedding selection: `pe_mode=='ordering_pos'` → `DataEmbedding_ordering_pos` for enc and dec | `model.py:24-33` (also `InformerStack`, `model.py:106-115`, unused) |
| Unchanged | TokenEmbedding, TimeFeatureEmbedding, TemporalEmbedding, FixedEmbedding, PositionalEmbedding class bodies (AST-equal to the shared copies) | `embed.py:7-97` |
| Unchanged | attn.py, encoder.py, decoder.py (byte-identical to `Informer2020-original/models/`) | — |
| Unchanged | training loop, data, loss, metrics, hyperparameters | shared runner |

Diff vs `Informer2020-original/models/embed.py`: lines 1–114 are identical. The shared file's class at lines 117–172 is `DataEmbedding_ordering_sem` (normalized semantic delta, δ_0 = 0). Formula-A-pos replaces it with `DataEmbedding_ordering_pos`. `Informer2020-original/models/model.py` differs from this `model.py` only in that class name, the `'ordering_sem'` pe_mode string, and the error message (`diff -u`).

---

## E. Experimental rationale

1. **Documented motivation**
   - The script header (`formula-A-pos-ph1.sh:35-39`) states the Phase 1 goal: "Establish whether consecutive-delta ordering in positional (Legendre) space can match or exceed Exp1-Pre (alpha=1.0)". The same header records a decision rule (`:191-194`, printed in the summary). The Exp1-Pre reference MSEs 0.8683 and 0.8463 are hard-coded in the script (`:187-189`) and were not verified here.
   - Phase 2 (`Formula-A-pos-ph2.sh:35-39`): "Multi-seed robustness check … Confirm that Phase 1 results hold across seeds and extended horizons."
   - The docstring (`embed.py:138-145`) lists the intended properties: content-independent, scale-invariant, translation-invariant, locally order-sensitive, and no new learnable parameters.
   - The contrast with Formula-B-pos (`ph1.sh:20-23`) is "Formula A: delta_i = P_i − P_{i−1}; Formula B: delta_i = mu_p − P_i".
2. **Inferred motivation**: the experiment tests whether adding an explicit consecutive-difference ("Order") signal on top of the Legendre "Label" improves on Label-only or distance-based variants, while keeping the signal content-free.
3. **Unknown**
   - Why the normalizer p̄ was chosen.
   - Why the Legendre grid uses max_len = 5000 rather than L.
   - Why P is kept in the sum. The paper-facing name says "Delta Ordering", but the code is Label + Order.

   All three: NOT ESTABLISHED FROM CODEBASE.

---

## F. What it isolates

- **Controlled**: every CLI hyperparameter. The pos and sem scripts' `python main_informer.py …` blocks differ only in `--pe_mode` (checked with `diff`). Attention, encoder, decoder, data, loss and training loop are also unchanged.
- **Changed vs vanilla**: the sinusoidal table is replaced by the fixed table E^{(L)} = P + O^pos (C5).
- **Confounders**
  1. Label (P) and Order (O) are introduced together, so this run alone cannot attribute any effect to the Order term. Isolating O needs a Label-only comparator with the identical `legendre_embedding.py` (`1edee49d`) and the same pipeline. Candidate in-repo comparators (`exp3_label_only`, `E-96-3b-Label-Temporal-Controlled`) were not verified in this dossier.
  2. **No seeding.** `grep -rn seed` over `Informer2020-original/**/*.py` returns nothing, and the scripts' "seed" values only appear in `--des`, the run name. The README itself notes "`main_informer.py` does not accept a `--seed` flag" (`README.md:140-141`, documented). The Phase 1 and Phase 2 runs labelled `seed2021`, pred_len = 96, therefore produced different MSEs (0.8909913301467896 vs 0.8045598864555359). The "3 seeds" are three unseeded replicates.
  3. The decoder normalizer p̄ depends on pred_len, so the effective O scale in the decoder changes across horizons.
  4. Early stopping (patience 3, 6 epochs) selected the epoch-1 checkpoint in all 14 runs except one. In the pred_len = 336 "seed2023" run, validation loss bottomed at epoch 2 (1.2774073); that run trained 5 epochs. Test MSE equals the best-validation epoch's Test Loss.
- **Clean ablation?** It is clean with respect to attention and training. It is **not** a clean single-factor test of "Order", because Label and Order are confounded and the Order term itself is a fixed table.
- **Legitimate conclusions**: you may conclude how adding the fixed table P + (ΔP)/p̄ in place of sinusoidal PE changes ETTh1 test MSE/MAE under this pipeline, with variability across 3 unseeded replicates. You may not attribute any effect to "ordering" separately from "label".

---

## G. Implementation-specific observations

1. **Runner incompatibility at HEAD**: the `decay_a=` keyword in `exp_informer.py:55` would raise `TypeError` with this `model.py`. See A.
2. **Dead code in executed files**:
   - `DataEmbedding` (vanilla), `PositionalEmbedding`, `TemporalEmbedding` and `FixedEmbedding` are not instantiated (`embed='timeF'`, `pe_mode='ordering_pos'`).
   - `InformerStack` is unused (`--model informer`).
   - `ProbAttention` is unused (`--attn full`).
   - `EncoderStack` is unused.
   - The `seq_len > max_len` regeneration branch (`legendre_embedding.py:83-86`) is never hit (L ≤ 384).
   - The `seq_len`, `label_len` and `device` args of `Informer.__init__` are unused.
3. **Init cost**: two `LegendrePositionEmbedding` instances (encoder and decoder) each evaluate 512 scipy Legendre polynomials on 5000 points at construction. This is a one-off cost.
4. **ε = 1e-8** is irrelevant numerically, because p̄ ≥ ~0.126 (C3).
5. **The boundary spike at j = 1** (‖O_1‖ ≈ 5.6–7.7 vs mean ≈ 0.2–0.4) means the first two encoder and decoder positions carry a much larger positional vector than the rest. These values come from my own computation and assume accurate scipy evaluation.
6. **Relative scale**: P and O norms are mostly ~0.1–0.4, while TokenEmbedding outputs are much larger. The formula-A-sem notebook logs encoder `val_norm` ≈ 27–33 for the same `TokenEmbedding` class on the same data, but that was a different model and run. The ratio in *this* experiment was not logged: NOT ESTABLISHED FROM CODEBASE.
7. **Easy misunderstandings**
   - "Positional" means the delta is computed on P, but P itself is also added, so the variant is Label + Order.
   - The normalization **is present** in Formula A pos. `formula-A-sem/README.md:475-477` (A-pos row at :475) shows Formula-A-pos as `X_i + Δ(P_i) + T_i` (no P, no normalization) and implies normalization belongs to Formula B. That table is wrong for this code.
   - `formula-A-sem/README.md:131` also wrongly lists this experiment's pe_mode as `delta_pos`. The real value is `ordering_pos`.
8. **Concurrency on shared Drive**: the formula-A-sem Phase 2 notebook ran from 12:32:57 to 13:05:53 UTC, overlapping this Phase 2 (12:46:16–13:24:35). Both copy into the same `Informer2020-original/models/`. Formula-A-sem Phase 2 copied only at its start (12:32:57), before this script's copy, so this experiment's 12 Phase 2 runs were not exposed to a later sem copy. Only this repo's A-pos `model.py` accepts `'ordering_pos'` (repo-wide grep), and all 14 runs completed without `ValueError`. Both facts are consistent with the A-pos `model.py` having been executed. Exact bytes executed: NOT ESTABLISHED FROM CODEBASE. [Verifier addition] The Formula-B-sem notebook also printed banners at 13:06:57 (ph1, `Order_Forumla_B_sem.ipynb` cell 5) and 13:14:40 UTC (ph2, cell 6), i.e. inside this Phase 2 window; this experiment's runs 9–12 (seed2023, started 13:11:14–13:18:56) began after those B-sem copies, yet all completed with `pe_mode='ordering_pos'` and no `ValueError` (B-sem's `model.py` rejects that value). All overlap statements here are inferred from `date` output printed in separate notebooks; that the sessions wrote to the same physical Drive folder (same Google account, no caching) is NOT ESTABLISHED FROM CODEBASE, and the absence of any cross-contamination suggests they effectively did not.
9. The scripts also `mkdir -p $RESULTS_DIR/$RUN_ID` under the project root, which `main_informer` never writes into. Metrics go to `Informer2020-original/results/<setting>/` (`exp_informer.py:219-228`).

---

## H. Code references

| Claim | path:line | class/function |
|---|---|---|
| pe_mode parsed, default vanilla | `Informer2020-original/main_informer.py:66-67` | argparse |
| pe_mode passed to model (HEAD, keyword + decay_a) | `Informer2020-original/exp/exp_informer.py:54-55` | `Exp_Informer._build_model` |
| pe_mode passed positionally (commit 849ad99) | `git show 849ad99:Informer2020-original/exp/exp_informer.py` lines ~53-54 | `Exp_Informer._build_model` |
| No decay_a in model signature | `experiments/Formula-A-pos/models/model.py:13-18` | `Informer.__init__` |
| Embedding selection / ValueError | `experiments/Formula-A-pos/models/model.py:25-33` | `Informer.__init__` |
| Enc/dec embedding calls | `experiments/Formula-A-pos/models/model.py:81,84` | `Informer.forward` |
| Legendre import via sys.path | `experiments/Formula-A-pos/models/embed.py:157-160` | `DataEmbedding_ordering_pos.__init__` |
| P computed on 5000-point grid, /√d | `experiments/Formula-A-pos/models/legendre_embedding.py:47-68` | `_generate_legendre_embeddings` |
| P sliced & expanded | `experiments/Formula-A-pos/models/legendre_embedding.py:80-91` | `LegendrePositionEmbedding.forward` |
| P is a buffer | `experiments/Formula-A-pos/models/legendre_embedding.py:35` | `__init__` |
| delta δ_0=0, δ_j=P_j−P_{j−1} | `experiments/Formula-A-pos/models/embed.py:171-173` | `DataEmbedding_ordering_pos.forward` |
| p̄ over L, shape [B,1,1], ε=1e-8 | `experiments/Formula-A-pos/models/embed.py:179-181` | same |
| Sum val+temp+leg+ordering, dropout | `experiments/Formula-A-pos/models/embed.py:183` | same |
| TokenEmbedding circular conv k=3 | `experiments/Formula-A-pos/models/embed.py:26-38` | `TokenEmbedding` |
| timeF linear 4→512 | `experiments/Formula-A-pos/models/embed.py:88-97` | `TimeFeatureEmbedding` |
| Full attention, no distance | `experiments/Formula-A-pos/models/attn.py:18-36` | `FullAttention.forward` |
| Causal mask default | `Informer2020-original/utils/masking.py:3-11` | `TriangularCausalMask` |
| Decoder input = label + zeros | `Informer2020-original/exp/exp_informer.py:269-273` | `_process_one_batch` |
| Metrics printed | `Informer2020-original/exp/exp_informer.py:223-224` | `test` |
| Copy list incl. legendre | `experiments/Formula-A-pos/formula-A-pos-ph1.sh:73-82`; `Formula-A-pos-ph2.sh:76-85` | — |
| Phase loops | `formula-A-pos-ph1.sh:93-98`; `Formula-A-pos-ph2.sh:98-102` | — |
| No seeding anywhere | `grep -rn seed Informer2020-original --include='*.py'` → no hits | — |

---

## I. Results present in repo

Source: `experiments/Formula-A-pos/Ordering_Formula_A_Pos.ipynb`. Cell 5 is Phase 1 and Cell 6 is Phase 2 (0-based cell indices). Each row pairs a `mse:…, mae:…` line with the preceding `>>>>>>>testing : <setting>` line. Run name = `--des` (setting = `informer_ETTh1_ftM_sl96_ll48_pl<P>_dm512_nh8_el2_dl1_df2048_atfull_fc5_ebtimeF_dtTrue_mxTrue_<des>_0`). Every row is a **single run**. "Seed" is a label only (see F).

| Run name (des) | Phase | pred_len | "seed" | MSE | MAE | Source |
|---|---|---|---|---|---|---|
| formula_a_pos_ph1_ETTh1_pred96_seed2021 | 1 | 96 | 2021 | 0.8909913301467896 | 0.7516491413116455 | cell 5 |
| formula_a_pos_ph1_ETTh1_pred192_seed2021 | 1 | 192 | 2021 | 0.8714473843574524 | 0.74016934633255 | cell 5 |
| formula_a_pos_ph2_ETTh1_pred48_seed2021 | 2 | 48 | 2021 | 0.8837067484855652 | 0.742670476436615 | cell 6 |
| formula_a_pos_ph2_ETTh1_pred96_seed2021 | 2 | 96 | 2021 | 0.8045598864555359 | 0.7026992440223694 | cell 6 |
| formula_a_pos_ph2_ETTh1_pred192_seed2021 | 2 | 192 | 2021 | 0.9127898812294006 | 0.7710499167442322 | cell 6 |
| formula_a_pos_ph2_ETTh1_pred336_seed2021 | 2 | 336 | 2021 | 1.0232146978378296 | 0.8233616948127747 | cell 6 |
| formula_a_pos_ph2_ETTh1_pred48_seed2022 | 2 | 48 | 2022 | 0.8641096353530884 | 0.7387957572937012 | cell 6 |
| formula_a_pos_ph2_ETTh1_pred96_seed2022 | 2 | 96 | 2022 | 0.8698857426643372 | 0.7494027614593506 | cell 6 |
| formula_a_pos_ph2_ETTh1_pred192_seed2022 | 2 | 192 | 2022 | 0.8873394131660461 | 0.7371362447738647 | cell 6 |
| formula_a_pos_ph2_ETTh1_pred336_seed2022 | 2 | 336 | 2022 | 1.200138807296753 | 0.8784056305885315 | cell 6 |
| formula_a_pos_ph2_ETTh1_pred48_seed2023 | 2 | 48 | 2023 | 0.8290919661521912 | 0.7213220596313477 | cell 6 |
| formula_a_pos_ph2_ETTh1_pred96_seed2023 | 2 | 96 | 2023 | 0.7605789303779602 | 0.6719040870666504 | cell 6 |
| formula_a_pos_ph2_ETTh1_pred192_seed2023 | 2 | 192 | 2023 | 0.9974824786186218 | 0.7885332703590393 | cell 6 |
| formula_a_pos_ph2_ETTh1_pred336_seed2023 | 2 | 336 | 2023 | 1.1193406581878662 | 0.8653407692909241 | cell 6 |

**Computed means (Phase 2, 3 unseeded replicates; exact decimal arithmetic, rounded to 16 d.p.)**
- pred 48 MSE: (0.8837067484855652 + 0.8641096353530884 + 0.8290919661521912)/3 = 2.5769083499908448/3 = **0.8589694499969483**. MAE: (0.742670476436615 + 0.7387957572937012 + 0.7213220596313477)/3 = 2.2027882933616639/3 = **0.7342627644538880**
- pred 96 MSE: (0.8045598864555359 + 0.8698857426643372 + 0.7605789303779602)/3 = 2.4350245594978333/3 = **0.8116748531659444**. MAE: (0.7026992440223694 + 0.7494027614593506 + 0.6719040870666504)/3 = 2.1240060925483704/3 = **0.7080020308494568**
- pred 192 MSE: (0.9127898812294006 + 0.8873394131660461 + 0.9974824786186218)/3 = 2.7976117730140685/3 = **0.9325372576713562**. MAE: (0.7710499167442322 + 0.7371362447738647 + 0.7885332703590393)/3 = 2.2967194318771362/3 = **0.7655731439590454**
- pred 336 MSE: (1.0232146978378296 + 1.200138807296753 + 1.1193406581878662)/3 = 3.3426941633224488/3 = **1.1142313877741496**. MAE: (0.8233616948127747 + 0.8784056305885315 + 0.8653407692909241)/3 = 2.5671080946922303/3 = **0.8557026982307434**

Phase 1 runs are not included in these means because they are a separate, earlier run. The Phase 1 and Phase 2 "seed2021" pred-96 runs differ (0.8909913301467896 vs 0.8045598864555359), which shows that the runs are not deterministic.

**Absent combinations**
- Phase 1 has no pred_len 48 or 336, and no seed 2022/2023 (by design: `ph1.sh:95`).
- No pred_len 24 or 720 anywhere.
- No `itr > 1`.
- No logs under `logs/Formula-A-pos-phase{1,2}/` exist in the repo. The notebook is the only local record.

---

## J. Open questions (NOT ESTABLISHED FROM CODEBASE)

1. The exact `exp_informer.py` executed on Drive on Aug 5, 2026. It is inferred to be `849ad99`-style (positional `pe_mode`).
2. Whether the Drive file invoked as `formula-A-pos-ph2.sh` (lower case) was byte-identical to the tracked `Formula-A-pos-ph2.sh`.
3. The scipy version on Colab, and whether `scipy.special.legendre(k)` for k up to 511 evaluated accurately. My magnitude figures assume it did.
4. The relative norm of X vs P vs O in this experiment's runs (not logged).
5. Why the grid uses max_len = 5000, why p̄ was the normalizer, and why P is kept in the sum (motivation).
6. Whether any other experiment's notebook wrote into the same physical `Informer2020-original/models/` during these runs. Printed timestamps show formula-A-sem ph2 and Formula-B-sem ph1/ph2 overlapping this Phase 2 (G8); whether they shared one Drive is not established.
7. Which in-repo experiment is the correct Label-only comparator (same Legendre bytes, same pipeline) for isolating the Order term.
