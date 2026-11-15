# Normalized Delta Ordering in Positional (Legendre) Space (`experiments/Formula-B-pos`)

All paths are relative to the repo root `/Users/nehaamin/Desktop/PRL-SHIVANSH/Dist-Abl-PRL-All-Exs-ETTH1`. Line numbers refer to the files as they are on disk now. "AST-identical" means I parsed both files with Python `ast`, removed docstrings, and compared the dumps, so comments and whitespace are ignored.

**Files I read in full:** `experiments/Formula-B-pos/{README.md, formula-B-pos-ph1.sh, formula-B-pos-ph2.sh, models/__init__.py (0 bytes), models/attn.py, models/decoder.py, models/embed.py, models/encoder.py, models/legendre_embedding.py, models/model.py}`. I also read every code cell and output of `Order_formula_b_pos (1).ipynb`, parsed with `python3 -I`. Shared runner: `Informer2020-original/main_informer.py` and `Informer2020-original/exp/{exp_informer.py, exp_basic.py}`, both in full. I read only the relevant parts of `Informer2020-original/data/data_loader.py`, `utils/timefeatures.py` and `utils/metrics.py`. For comparison only: `experiments/Formula-A-pos/models/{embed.py, model.py}` (the ordering class and dispatch), and the git history of the runner files.

---

## A. Identity

| Item | Value |
|---|---|
| Folder | `experiments/Formula-B-pos` |
| Paper-facing name | Normalized Delta Ordering in Positional (Legendre) Space |
| Role in design | Positional-space member of the "Formula A / Formula B × positional / semantic" ordering family. The comparison file is `knowledge_transfer/comparisons/formula_B.md`. |
| Entry points | Notebook `Order_formula_b_pos (1).ipynb`: cell 5 runs `formula-B-pos-ph1.sh` and cell 6 runs `formula-B-pos-ph2.sh`. Cells 0–4 mount Drive, `chdir`, download ETTh1 and patch `np.Inf`. Cell 7 is empty. |
| Flag | `--pe_mode formula_b_pos` (`formula-B-pos-ph1.sh:145`, `formula-B-pos-ph2.sh:149`) |
| Files copied over `Informer2020-original/models/` | `__init__.py, attn.py, embed.py, encoder.py, decoder.py, model.py, legendre_embedding.py` (ph1 `:75-84`, ph2 `:78-87`). All 7 files in `models/` are copied. |
| Executed embedding class | `DataEmbedding_formula_b_pos` for **both** the encoder and the decoder (`models/model.py:28-30`) |
| Executed attention | `FullAttention` everywhere, because `--attn full` gives `Attn = FullAttention` at `model.py:36`. Decoder cross-attention is always `FullAttention` (`model.py:64`). |
| Model class | `Informer` (`--model informer`; `exp_informer.py:26-32`). `InformerStack` is never used. |
| Files that differ from the shared runner tree | `embed.py` (adds `DataEmbedding_formula_b_pos`; no longer has `DataEmbedding_ordering_sem`, which `Informer2020-original/models/embed.py` contains) and `model.py` (dispatch). `attn.py`, `encoder.py` and `decoder.py` differ in bytes but are **AST-identical** to `Informer2020-original/models/`: they only remove comments and reformat whitespace. `legendre_embedding.py` is byte-identical: md5 `1edee49d…` matches both `Informer2020-original/models/legendre_embedding.py` and `Formula-A-pos/models/legendre_embedding.py`. |
| Shared dependencies (not copied) | `Informer2020-original/main_informer.py`, `exp/exp_informer.py`, `exp/exp_basic.py`, `data/data_loader.py`, `utils/{masking,metrics,timefeatures,tools}.py` |

**Import check (stale-file risk).** `model.py:5-9` imports `utils.masking` (shared, not copied), `models.encoder`, `models.decoder`, `models.attn` and `models.embed`. The last four are all copied. `embed.py:181-183` puts `os.path.dirname(__file__)` on `sys.path` and runs `from legendre_embedding import LegendrePositionEmbedding`. At run time `__file__` is `Informer2020-original/models/embed.py`, so the import resolves to `Informer2020-original/models/legendre_embedding.py`, which the script has just overwritten with this folder's copy. **No uncopied model module is imported.** Assuming no other process overwrote the shared directory between the `cp` and the Python import, the executed Legendre code is this folder's `legendre_embedding.py` (see G.9 for a concurrency caveat).

**Flag plumbing.**
- `main_informer.py:66-67` parses `--pe_mode` (default `'vanilla'`). The notebook's `Namespace(...)` printouts show `pe_mode='formula_b_pos'` in all 14 runs.
- At run time, `exp_informer.py` passed `pe_mode` to `Informer`. The current file passes it by keyword together with `decay_a=getattr(...)` (`exp_informer.py:54-55`). **However, `Formula-B-pos/models/model.py:13-18` has no `decay_a` parameter and no `**kwargs`.** With the current runner, building the model would raise `TypeError` (unexpected keyword argument `decay_a`).
- Git history explains why the logged runs still worked. At commits `fc48916` (2026-08-05, "ordering cleaned and 4 of them implemented") and `c107b25` (2026-08-11), `exp_informer.py:54` was `self.args.pe_mode,`, passed positionally into the `pe_mode` slot. [Verifier note] `git log -- Informer2020-original/exp/exp_informer.py` lists only `00073ab`, `849ad99` (2026-07-27) and `b2b73f5`, so the file at `fc48916`/`c107b25` is the unchanged `849ad99` content; `fc48916` itself was committed 2026-08-05 20:05 +0530 (14:35 UTC), after the Aug 5 phase-1 runs, so `849ad99` is the earliest commit with this content. `decay_a` was added in commit `b2b73f5` (2026-08-16), after both Formula-B runs (Aug 5 and Aug 11 per the notebook timestamps).
- The notebook shows completed runs and `[FORMULA_B_POS …]` diagnostics. That fits the positional version and does not fit the current one. **Consequence: re-running these scripts against the current `Informer2020-original/exp/exp_informer.py` should fail.**
- Unknown values do not fall back silently: any `pe_mode` other than `'vanilla'` or `'formula_b_pos'` raises `ValueError` (`model.py:31-33`). `--decay_a` is parsed (`main_informer.py:41`, value 1.0 in every Namespace) but is never consumed by this model.

---

## B. Architectural reconstruction (as executed)

Hyperparameters come from the scripts (`ph1:117-147`, `ph2:121-151`) and the Namespace printouts: `seq_len=96, label_len=48, pred_len∈{48,96,192,336}, d_model=512, n_heads=8, e_layers=2, d_layers=1, d_ff=2048, dropout=0.05, attn=full, embed=timeF, freq=h, activation=gelu, distil=True (default), mix=True (default), batch_size=32, lr=1e-4, train_epochs=6, patience=3, itr=1, padding=0, features=M, enc_in=dec_in=c_out=7`.

1. **Inputs** (`data_loader.py:79-93`, `exp_informer.py:261-273`): `x_enc` is `[B,96,7]` and `x_mark_enc` is `[B,96,4]`. With `timeenc=1` (`exp_informer.py:76`) and freq `h`, the 4 time features are `[HourOfDay, DayOfWeek, DayOfMonth, DayOfYear]` (`utils/timefeatures.py:74`). The decoder input is `x_dec = cat(batch_y[:, :48, :], zeros[B, pred_len, 7])` (`exp_informer.py:270,273`), shape `[B, 48+pred_len, 7]`. `x_mark_dec` holds the real timestamps of all `48+pred_len` steps (`data_loader.py:91`).
2. **Value embedding V**: `TokenEmbedding` is a Conv1d with in=7, out=512, k=3, circular padding=1, the default `bias=True`, and Kaiming init (`embed.py:26-39`, used at `:177,:200`).
3. **Temporal embedding T**: `TimeFeatureEmbedding`, a `Linear(4,512)` (`embed.py:89-98`), selected because `embed_type='timeF'` (`embed.py:178-180`). `TemporalEmbedding` and `FixedEmbedding` are not instantiated.
4. **Positional / Label P**: `LegendrePositionEmbedding(d_model=512, max_len=5000)` (`embed.py:184`). This is a frozen buffer: `[L,512]` sliced from a 5000-row table and expanded to `[B,L,512]` (`legendre_embedding.py:35,88,91`).
5. **Order term**: `ordering = (mean_L(P) − P_i) / (p̄ + 1e-8)` (`embed.py:206-220`; see C).
6. **Sinusoidal PE**: **removed**. `PositionalEmbedding` exists (`embed.py:7-23`) and is used only by `DataEmbedding` (`:107,:114`), which is instantiated only when `pe_mode='vanilla'`.
7. **Sum + dropout**: `dropout(V + T + P + ordering)` with p=0.05 (`embed.py:185,239`).
8. **Encoder** (`model.py:39-55`, `encoder.py`): 2 × `EncoderLayer` (`encoder.py:28-48`: unmasked FullAttention → residual → LayerNorm → 1×1-conv FFN with GELU → LayerNorm). One `ConvLayer` (`encoder.py:6-25`: circular conv, BatchNorm, ELU, MaxPool k3 s2) sits between them, so 96 → 48 tokens. A final LayerNorm follows (`model.py:54`).
9. **Decoder** (`model.py:58-75`, `decoder.py:6-31`): 1 × `DecoderLayer`. Self-attention is `FullAttention(mask_flag=True)`, so a `TriangularCausalMask` is built when `attn_mask is None` (`attn.py:25-28`), with `mix=True`. Cross-attention is `FullAttention(False)` over the encoder output. The FFN and LayerNorms follow, then a final LayerNorm.
10. **Projection / prediction**: `Linear(512,7)` (`model.py:77`). The output is `dec_out[:, -pred_len:, :]` (`model.py:91`). MSE loss (`exp_informer.py:112`) on standardized data, because `inverse=False`.
11. **Attention**: no distance/decay term anywhere (`attn.py:11-36`). `attn.py` is AST-identical to `Informer2020-original/models/attn.py`.

---

## C. Mathematical reconstruction (the introduced operations)

Code: `experiments/Formula-B-pos/models/embed.py`, `DataEmbedding_formula_b_pos.forward`.

```python
200 val  = self.value_embedding(x)          # V   [B,L,D]
201 temp = self.temporal_embedding(x_mark)  # T   [B,L,D]
202 leg  = self.legendre_embedding(x)       # P   [B,L,D]
206 leg_d = leg.detach()
209 mu_p    = leg_d.mean(dim=1, keepdim=True)                       # [B,1,D]
212 delta_p = mu_p - leg_d                                          # [B,L,D]
218 p_bar = leg_d.norm(dim=-1).mean(dim=1, keepdim=True).unsqueeze(-1)  # [B,1,1]
220 ordering = delta_p / (p_bar + 1e-8)                             # [B,L,D]
239 return self.dropout(val + temp + leg + ordering)
```

**C.1 Legendre table** (`legendre_embedding.py:37-68`). The table is built once with `seq_len = max_len = 5000`: grid `u_n = 2n/4999 − 1` for n = 0..4999 (`:51`), and `P[n,k] = L_k(u_n)/√512` for k = 0..511 (`:57-59,:65-66`, `scaling=True` by default at `:25`). `forward` returns rows `0..L−1` (`:88`) expanded over the batch (`:91`).
- **Subtle point:** because the grid is defined on 5000 points and then truncated, a length-L window does **not** span [−1,1]. It covers only `u ∈ [−1, 2(L−1)/4999 − 1]`: for L=96 that is [−1, −0.96199], for L=144 [−1, −0.94279], for L=240 [−1, −0.90438], for L=384 [−1, −0.84677].
- The docstring claim "⟨P_n,P_m⟩ = δ_nm" (`legendre_embedding.py:17`) is documented motivation only. It is not implied by this construction.
- I did not establish how numerically accurate `scipy.special.legendre(k)` is for k up to 511, since that depends on the scipy version (NOT ESTABLISHED FROM CODEBASE).

**C.2 Global mean.** Let P_i ∈ ℝ^D (D=512) be row i, i = 0..L−1:

  μ_P = (1/L) Σ_{k=0}^{L−1} P_k  — the mean over the **sequence axis (dim=1), including i itself**, not mean_{j≠i}. Shape `[B,1,D]`. Every batch row is identical because P is batch-expanded.

**C.3 Deviation:** δ_i = μ_P − P_i, sign "mean minus token" (`:212`). **This is not a consecutive delta.** No P_{i−1} appears. It is a centering of P with a flipped sign. Despite the paper-facing name "Normalized *Delta* Ordering", the code computes a sign-flipped deviation from the window mean.

**C.4 Normalizer:** p̄ = (1/L) Σ_i ‖P_i‖₂. The norm is over D (dim=−1) and the mean over L (dim=1). Shape `[B,1,1]` via `keepdim` + `unsqueeze(-1)` (`:218`). This is one scalar per sample, the same for all samples and all steps for a given L. ε = 1e-8 is added to the denominator (`:220`).

**C.5 Ordering:** O_i = (μ_P − P_i)/(p̄ + ε), with broadcasting `[B,L,D] / [B,1,1]`.

**C.6 Output:** X̃_i = Dropout(V_i + T_i + P_i + O_i). **The raw P_i is also added** (`:239`), so this is Label + Order, not pure Order.

**C.7 Algebraic collapse (key fact).** Substituting C.5 into C.6:

  X̃_i = Dropout( V_i + T_i + (1 − 1/(p̄+ε))·P_i + μ_P/(p̄+ε) )

- The "Order" term adds no new information beyond P. Together with the Label term, it amounts to a rescaling of P by the constant `1 − 1/p̄` plus a constant offset vector `μ_P/p̄` that is the same at every position.
- The logged values are p̄ = 0.1737 (L=96), 0.1576 (L=144), 0.1400 (L=240), 0.1260 (L=384). These appear in every `[FORMULA_B_POS …]` line of notebook cells 5–6. So `1 − 1/p̄` ≈ −4.757, −5.345, −6.143, −6.937: **the effective Legendre contribution is sign-flipped and amplified 4.8–6.9×.** That is my arithmetic on 4-decimal printed values.
- The logged `ordering_norm` = mean_i ‖O_i‖ is 0.7617 for L=96 (0.7660, 0.7727 and 0.7796 for decoder L=144, 240, 384). That is about 4.4× the mean ‖P_i‖ (= p̄ = 0.1737), and 2.32–2.89% of `val_norm` (26.36–32.85) in the encoder at the logged steps (logged `ordering/val` range over all encoder diagnostic lines).

**C.8 Shapes:** V, T, P, δ, O and the output are `[B,L,512]`. μ_P is `[B,1,512]` and p̄ is `[B,1,1]`. Encoder L = 96. Decoder L = 48 + pred_len ∈ {96, 144, 240, 384}.

**C.9 Complexity:** O(B·L·D) time and memory, from one mean reduction (`:209`), one norm + mean (`:218`) and element-wise ops. **No `[B,L,L,D]` or `[B,L,L]` pairwise tensor is materialized.**

**C.10 Gradient flow:** P is a registered buffer (`legendre_embedding.py:35`) and carries no gradient. `.detach()` (`embed.py:206`) is therefore redundant but harmless. O has no trainable inputs and receives no gradient. The ordering path adds **zero trainable parameters**, and gradients flow only through V (conv) and T (linear).

**C.11 Directionality / permutation behaviour:**
- O_i depends only on the index i and the window length L. It is content-independent: the logged `ordering_norm` stays exactly constant across training steps and runs for a given L.
- It is an **absolute positional code**, a reflection of P_i about the window mean. It has no predecessor/successor (consecutive or directional) structure: nothing in the formula compares i with i±1.
- Permuting the input tokens leaves P and O unchanged, because they are tied to slot indices, not content. Seen as a function of the P rows themselves, the map P ↦ O is permutation-equivariant: permuting rows of P permutes O identically, because μ_P and p̄ are permutation-invariant. So any order information comes from P's own position-dependence, not from the ordering operator.

**C.12 Where it acts:** only on the embeddings (input to encoder and decoder). Attention scores, masks and values are untouched.

---

## D. Exact differences from baseline

The "baseline" here is `DataEmbedding` in this same `embed.py:101-115` (V + sinusoidal PE + T, Zhou's original). It is selectable via `pe_mode='vanilla'` but **not used in these runs**. Whether the repository's Baseline experiment executed this exact code is outside this dossier; the manifest flags it as unresolved.

| Kind | Item | Location |
|---|---|---|
| Removed | Sinusoidal `PositionalEmbedding` term | `DataEmbedding.forward` `embed.py:114` is not used; the new class has no `position_embedding` |
| Added | `LegendrePositionEmbedding` buffer P, added directly | `embed.py:181-184, 202, 239` |
| Added | Ordering O = (μ_P − P)/(p̄+ε) | `embed.py:206-220` |
| Added | Diagnostic `print` every 100 training steps (no numerical effect) | `embed.py:188, 223-236` |
| Modified | `Informer.__init__` dispatch on `pe_mode` | `model.py:24-33` (also `InformerStack` `:106-115`, unused) |
| Unchanged (AST-identical to `Informer2020-original/models/`) | `attn.py`, `encoder.py`, `decoder.py` | — |
| Unchanged (AST-identical within embed.py vs `Informer2020-original/models/embed.py`) | `PositionalEmbedding, TokenEmbedding, FixedEmbedding, TemporalEmbedding, TimeFeatureEmbedding, DataEmbedding` | — |
| Unchanged | Runner, data, loss, optimizer (Adam), LR schedule (`lradj=type1`), early stopping | `Informer2020-original/exp/exp_informer.py` |

Versus **Formula-A-pos** (`experiments/Formula-A-pos/models/embed.py:117-183`, `DataEmbedding_ordering_pos`), the difference in executed numerics is only the δ construction:
- A: `delta_p = zeros; delta_p[:,1:] = P[:,1:] − P[:,:-1]` (`:172-173`), i.e. δ_0 = 0 and δ_i = P_i − P_{i−1}.
- B: `delta_p = mean_L(P) − P` (`embed.py:209-212`).
- `p_bar` (`A:179` ≡ `B:218`), `ordering` (`A:181` ≡ `B:220`) and the output sum (`A:183` ≡ `B:239`) are the same.
- B adds the diagnostic print. The `model.py` files differ only in the dispatch string/class name (`'ordering_pos'` vs `'formula_b_pos'`) plus whitespace.
- attn/encoder/decoder are AST-identical, and `legendre_embedding.py` is byte-identical.

---

## E. Experimental rationale

1. **Documented motivation:**
   - The embed.py docstring (`:122-171`) and scripts (`ph1:2-44`) say B replaces A's consecutive diff with a global-mean deviation in the Legendre pathway, that "the ordering computation is the ONLY thing that differs between A and B" (`embed.py:150-151`), and that B-pos is the positional counterpart of B-sem.
   - The README (`README.md:68-83`) says the signal "encodes how far each absolute position is from the centre of the Legendre basis", content-independent and deterministic.
   - Phase-1 goal (`ph1:37-41`): "match or exceed Exp1-Pre (alpha=1.0)", with hard-coded references 0.8683 and 0.8463 (`ph1:189-191`) and a decision rule (`ph1:193-196`).
   - Phase-2 goal (`ph2:37-46`): a multi-"seed" robustness check, which notes that `main_informer.py` does not accept `--seed`.
2. **Inferred motivation:** the experiment tests whether a non-local, globally referenced ordering signal works better than a local consecutive one, holding the Legendre label fixed. This is inferred from the A/B pairing and the identical normalizer.
3. **Unknown:** why the sign `μ − P_i` was chosen over `P_i − μ`; why `max_len=5000` grid truncation was kept; whether anyone knew the ordering collapses to an affine function of P (C.7). NOT ESTABLISHED FROM CODEBASE.

---

## F. What it isolates

- **Controlled:** the runner, data split, attention, encoder/decoder, V and T are shared with Formula-B-sem and Formula-A-pos. attn/encoder/decoder are AST-identical, and the shared embed sub-classes are AST-identical. Against Formula-B-sem the hyperparameters are verified: `diff` of the ph2 scripts shows only comments, names, the `pe_mode` value and the extra legendre `cp`, and the ph1 command lines match. **I did not read Formula-A-pos's shell scripts**, so hyperparameter equality with A-pos is not verified here and has to come from the A-pos dossier. [Verifier: now verified — the `python -u main_informer.py` argument blocks of all eight Formula ph1/ph2 scripts are identical apart from `--des` and `--pe_mode`.]
- **Changed vs Formula-A-pos:** only δ (consecutive diff → mean deviation). At the code level this **is a single-factor comparison**, the cleanest ablation in this family. Because both ordering terms are fixed functions of position only, A-pos vs B-pos really compares two different deterministic linear transforms of the Legendre table added on top of P:
  - A: P + D·P/p̄, with D a first-difference operator;
  - B: (1 − 1/p̄)P + μ_P/p̄.
- **Changed vs Formula-B-sem:** (i) P is added as Label, (ii) the ordering reference is P instead of V, (iii) in sem only, gradient flows through the ordering. This is **not single-factor** (see `comparisons/formula_B.md`).
- **Changed vs vanilla `DataEmbedding`:** PE removed, P added and O added: three changes at once.
- **Confounders:**
  - No RNG seeding exists anywhere (`grep` for `manual_seed|random.seed|np.random.seed|cudnn` in `Informer2020-original/` finds nothing outside README). "seed2021/2022/2023" appear only in `--des` and run names. The same configuration labelled `pred96_seed2021` gave MSE 0.8686856031417847 in phase 1 and 0.9209663271903992 in phase 2, and `pred192_seed2021` gave 0.9874743819236755 vs 1.1172220706939697. Run-to-run variance is therefore of the same order as between-variant differences.
  - Early stopping with patience 3 over 6 epochs. Best-validation epoch (from the printed Vali Loss lines): epoch 1 in 10 runs, epoch 2 in 3 runs (ph1 pred192, ph2 pred192 seed2021, ph2 pred336 seed2023), epoch 4 in 1 run (ph2 pred336 seed2021, trained 6 epochs).
- **Legitimate conclusions:** the repo's numbers support statements about this exact implementation, P-rescaled-and-offset Label + T + V (C.7), compared over 3 unseeded repeats per horizon. They do **not** support claims about "delta" or "directional" ordering, because the code computes neither.

---

## G. Implementation-specific observations

1. **Name vs code:** "Normalized Delta Ordering" is not a delta. It is O_i = (mean_L(P) − P_i)/p̄ (`embed.py:209-220`). The docstring line 129 calls it "deviation from global mean", which is accurate. The paper-facing name is not.
2. **Order term is redundant with Label:** the ordering term is an affine function of P (C.7), with effective coefficient ≈ −4.76 on P in the encoder. The README's claim of "translation-invariance" (`README.md:81`) holds for δ only, not for p̄ or for the added `+P_i`.
3. **Truncated Legendre grid:** only the first L of 5000 grid points are used, so u ∈ [−1, −0.962] for L=96 (C.1). This is shared with every experiment that uses `legendre_embedding.py` md5 `1edee49d`.
4. **Decoder:** the same class is used (`model.py:30`), and P restarts at index 0 for the decoder sequence. μ_P and p̄ are over L_dec = 48 + pred_len positions. Because P is content-independent, the zero placeholders in `x_dec` do **not** affect μ_P or p̄; only the length matters. As a result the decoder's ordering/normalizer changes with pred_len (p̄ = 0.1737/0.1576/0.1400/0.1260 for pred_len 48/96/192/336).
5. **README error:** `README.md:345` labels the decoder row for pred=48 as "L=48". From `exp_informer.py:273` the decoder length is 48+48 = 96, which is why its p̄ equals the encoder's 0.1737.
6. **README `--seed` row** (`README.md:198`): there is no `--seed` argument (`main_informer.py:9-67`). Seeds are labels only.
7. **Dead code in executed files:** `DataEmbedding`, `PositionalEmbedding`, `TemporalEmbedding`, `FixedEmbedding` (embed.py); `InformerStack` (model.py:94-174); `ProbAttention` (attn.py:39-119, since attn=full); `EncoderStack`; the `seq_len > max_len` regeneration branch (`legendre_embedding.py:83-86`, never hit because L ≤ 384).
8. **Numerics:** ε = 1e-8 is negligible against p̄ ≥ 0.126. There is no division-by-zero risk. The diagnostic `.item()` calls force a GPU sync every 100 steps (minor). `_diag_step` counts training forward calls per module instance across epochs; it does not reset.
9. **Concurrency on shared directory:**
   - This folder's phase 1 (notebook cell 5) ran Aug 5 13:40:23–13:46:31 UTC. That overlaps with Formula-B-sem phase 2 (13:14:40–13:46:54 UTC, `Order_Forumla_B_sem.ipynb` cell 6). Both copy into `Informer2020-original/models/` under the same Drive path string. (The overlap is inferred from `date` output printed in two separate notebooks; that they were the same physical Drive folder is NOT ESTABLISHED FROM CODEBASE.)
   - Each run's diagnostic tag (`[FORMULA_B_POS …]`, printed only by this embed.py) appears exactly twice at step=0 (encoder + decoder) in all 14 runs. A model.py/embed.py mismatch would raise ImportError or ValueError. So the executed embedding class is established for every run.
   - attn/encoder/decoder are AST-identical across all four Formula experiments, so mixing them would be harmless.
   - That the executed `legendre_embedding.py` was this folder's copy rests on the cp plus the constant p̄ values across Aug 5 and Aug 11 runs. Strictly, it is NOT ESTABLISHED FROM CODEBASE that no concurrent process replaced it.
10. **Reproducibility hazard:** the current `exp_informer.py:55` passes `decay_a=`, which this `model.py` cannot accept (A, flag plumbing).
11. **Script resume guards differ:** ph1 skips if the log contains "STATUS: COMPLETED" (`ph1:108`); ph2 skips if it contains `^mse:` (`ph2:114`). No run was skipped ("Skipped: 0" in both summaries).

---

## H. Code references

| Claim | path:line | Symbol |
|---|---|---|
| pe_mode parsed | `Informer2020-original/main_informer.py:66-67` | argparse |
| pe_mode passed (current: kwarg + decay_a) | `Informer2020-original/exp/exp_informer.py:54-55` | `Exp_Informer._build_model` |
| pe_mode passed positionally at run time | git `fc48916`/`c107b25`: `exp_informer.py:54` | `_build_model` |
| No `decay_a` in model signature | `experiments/Formula-B-pos/models/model.py:13-18` | `Informer.__init__` |
| Encoder/decoder embedding selection | `model.py:28-30` | `Informer.__init__` |
| Unknown pe_mode → ValueError | `model.py:31-33` | `Informer.__init__` |
| FullAttention selected | `model.py:36` | `Informer.__init__` |
| Output slice | `model.py:91` | `Informer.forward` |
| Legendre import via sys.path | `embed.py:181-184` | `DataEmbedding_formula_b_pos.__init__` |
| Temporal = TimeFeatureEmbedding for timeF | `embed.py:178-180, 89-98` | `__init__`, `TimeFeatureEmbedding` |
| μ_P over dim=1 incl. self | `embed.py:209` | `DataEmbedding_formula_b_pos.forward` |
| δ = μ_P − P | `embed.py:212` | same |
| p̄ = mean_L ‖P_i‖, `[B,1,1]` | `embed.py:218` | same |
| O = δ/(p̄+1e-8) | `embed.py:220` | same |
| Output V+T+P+O, dropout | `embed.py:239` | same |
| Diagnostics | `embed.py:223-236` | same |
| Grid on 5000 points, scaled 1/√D | `legendre_embedding.py:51, 57-59, 65-66` | `_generate_legendre_embeddings` |
| Slice first L rows, batch expand | `legendre_embedding.py:88, 91` | `LegendrePositionEmbedding.forward` |
| Decoder input = label + zeros | `exp_informer.py:270, 273` | `_process_one_batch` |
| Causal mask in decoder self-attn | `attn.py:25-28`; `model.py:61` | `FullAttention.forward` |
| Distil ConvLayer | `encoder.py:6-25`; `model.py:51-53` | `ConvLayer` |
| Metric printed | `exp_informer.py:223-224`; `utils/metrics.py:26` | `Exp_Informer.test`, `metric` |
| Time features for 'h' | `Informer2020-original/utils/timefeatures.py:74` | `time_features_from_frequency_str` |
| No RNG seeding | (absence) `main_informer.py`, `exp/`, `data/`, `utils/` | — |

---

## I. Results present in repo

Source: `experiments/Formula-B-pos/Order_formula_b_pos (1).ipynb`. Phase 1 is cell 5 (Aug 5 2026 UTC) and phase 2 is cell 6 (Aug 11 2026 UTC). Each value comes from the `mse:…, mae:…` line that follows `>>>>>>>testing : informer_ETTh1_ftM_sl96_ll48_pl{P}_…_formula_b_pos_ph{N}_ETTh1_pred{P}_seed{S}_0`. **"seed" is a label only (no RNG seeding).** Every row is a single run.

| Run name (des) | Phase | pred_len | seed label | MSE | MAE | Cell |
|---|---|---|---|---|---|---|
| formula_b_pos_ph1_ETTh1_pred96_seed2021 | 1 | 96 | 2021 | 0.8686856031417847 | 0.7318677306175232 | 5 |
| formula_b_pos_ph1_ETTh1_pred192_seed2021 | 1 | 192 | 2021 | 0.9874743819236755 | 0.7753885984420776 | 5 |
| formula_b_pos_ph2_ETTh1_pred48_seed2021 | 2 | 48 | 2021 | 0.7086886167526245 | 0.6460009217262268 | 6 |
| formula_b_pos_ph2_ETTh1_pred96_seed2021 | 2 | 96 | 2021 | 0.9209663271903992 | 0.7743777632713318 | 6 |
| formula_b_pos_ph2_ETTh1_pred192_seed2021 | 2 | 192 | 2021 | 1.1172220706939697 | 0.8468191027641296 | 6 |
| formula_b_pos_ph2_ETTh1_pred336_seed2021 | 2 | 336 | 2021 | 1.1496708393096924 | 0.8536968231201172 | 6 |
| formula_b_pos_ph2_ETTh1_pred48_seed2022 | 2 | 48 | 2022 | 0.8566449284553528 | 0.7472320199012756 | 6 |
| formula_b_pos_ph2_ETTh1_pred96_seed2022 | 2 | 96 | 2022 | 1.020186185836792 | 0.8236838579177856 | 6 |
| formula_b_pos_ph2_ETTh1_pred192_seed2022 | 2 | 192 | 2022 | 1.0320625305175781 | 0.8047327995300293 | 6 |
| formula_b_pos_ph2_ETTh1_pred336_seed2022 | 2 | 336 | 2022 | 0.9520891308784485 | 0.7916182279586792 | 6 |
| formula_b_pos_ph2_ETTh1_pred48_seed2023 | 2 | 48 | 2023 | 0.901191234588623 | 0.7550432682037354 | 6 |
| formula_b_pos_ph2_ETTh1_pred96_seed2023 | 2 | 96 | 2023 | 0.9476919770240784 | 0.7859644293785095 | 6 |
| formula_b_pos_ph2_ETTh1_pred192_seed2023 | 2 | 192 | 2023 | 0.8984142541885376 | 0.7349221110343933 | 6 |
| formula_b_pos_ph2_ETTh1_pred336_seed2023 | 2 | 336 | 2023 | 1.0577560663223267 | 0.8225201964378357 | 6 |

**Computed means: phase 2 only, 3 runs per pred_len (seed labels 2021/2022/2023). These are my arithmetic, not printed values.**
- pred48: MSE (0.7086886167526245 + 0.8566449284553528 + 0.901191234588623)/3 = 2.4665247797966003/3 = **0.8221749265988668**; MAE (0.6460009217262268 + 0.7472320199012756 + 0.7550432682037354)/3 = 2.1482762098312378/3 = **0.7160920699437459**
- pred96: MSE (0.9209663271903992 + 1.020186185836792 + 0.9476919770240784)/3 = 2.8888444900512696/3 = **0.9629481633504232**; MAE (0.7743777632713318 + 0.8236838579177856 + 0.7859644293785095)/3 = 2.3840260505676269/3 = **0.7946753501892090**
- pred192: MSE (1.1172220706939697 + 1.0320625305175781 + 0.8984142541885376)/3 = 3.0476988554000854/3 = **1.0158996184666951**; MAE (0.8468191027641296 + 0.8047327995300293 + 0.7349221110343933)/3 = 2.3864740133285522/3 = **0.7954913377761841**
- pred336: MSE (1.1496708393096924 + 0.9520891308784485 + 1.0577560663223267)/3 = 3.1595160365104676/3 = **1.0531720121701559**; MAE (0.8536968231201172 + 0.7916182279586792 + 0.8225201964378357)/3 = 2.4678352475166321/3 = **0.8226117491722107**

Phase 1 is not averaged with phase 2: it is the same configuration and label as phase-2 seed2021 but a separate unseeded run.

**Absent:** phase 1 has no pred_len 48 or 336 and no seed labels 2022/2023. No pred_len 24 or 720 runs exist. No other result files for this folder were inspected (`results/` and `logs/` are out of scope or absent).

---

## J. Open questions (NOT ESTABLISHED FROM CODEBASE)

1. Whether the Drive copy of `Informer2020-original/exp/exp_informer.py` at run time matched git commit `fc48916`/`c107b25`. The evidence is consistent, but there is no file snapshot from the Colab runtime.
2. Whether a concurrent job overwrote `Informer2020-original/models/legendre_embedding.py` between this script's `cp` and import (G.9).
3. Numerical accuracy of `scipy.special.legendre(k)` evaluation for k ≤ 511 in the Colab scipy version. The scipy and torch versions used are not recorded in the repo outputs I read.
4. Whether the effective sign flip and ≈4.8–6.9× rescaling of P (C.7) was intended.
5. The provenance of the hard-coded Exp1-Pre reference values 0.8683 / 0.8463 (`ph1:189-191`). They are not verified in this folder.
6. Why phase 2 was run despite the ph1 decision rule. The README (`README.md:313-316`) says it "wins ONE". The only documented rationale is that README statement.
