# Label only (excluding Temporal Embedding) (`experiments/exp3_label_only`)

Conventions used in this dossier
- `EXP3/` = `experiments/exp3_label_only/`; `INF/` = `Informer2020-original/`.
- "documented motivation" = README / script comments / notebook markdown / code comments (never proof).
- Every implementation claim cites `path:line` and class/function.
- Files actually inspected for this dossier: every file in `EXP3/` (`README-E3.md`, `exp3_phase1.sh`, `exp3.ipynb` code cells + outputs + markdown parsed with `python3 -I`, `models/{__init__,attn,decoder,embed,encoder,legendre_embedding,model}.py`; `.DS_Store` is a Finder file and was only hashed); `INF/main_informer.py`, `INF/exp/exp_informer.py`, `INF/exp/exp_basic.py`, `INF/models/*.py` (diffed), `INF/data/data_loader.py` (Dataset_ETT_hour), `INF/utils/timefeatures.py`, `INF/requirements.txt`; git history of these paths (`git log`, `git show 00073ab:...`).

---

## A. Identity

| Item | Value |
|---|---|
| Folder | `experiments/exp3_label_only` |
| Paper-facing name | Label only (excluding Temporal Embedding) |
| Role in research design | Single-component ablation: the "Label" (Legendre) term is the *only* positional signal; temporal embedding and sinusoidal PE are both removed from the forward pass. |
| Entry point actually executed (per notebook) | `exp3.ipynb` cell 5: `!bash experiments/exp3_label_only/exp3_label_only.sh`; cell 2 output: `-rw------- 1 root root 8665 Apr  5 12:24 experiments/exp3_label_only/exp3_label_only.sh`. **This script is not in the repository** (not in the folder, not anywhere in the tree, not in git history). |
| Script present in folder | `exp3_phase1.sh` (9543 bytes). Git: added in commit `663f97e` dated 2026-08-16 ("missing scripts corrected") — i.e. four months after the notebook run (run date printed in output: "Start: Sun Apr  5 12:29:10 PM UTC 2026"). It is a later reconstruction, **not** the executed script (different name, different size). |
| Model implementation executed | Copied over `INF/models/`: `EXP3/models/embed.py` (DataEmbedding), `EXP3/models/legendre_embedding.py` (LegendrePositionEmbedding), `EXP3/models/model.py` (Informer), `encoder.py`, `decoder.py`, `attn.py`, `__init__.py` — per the on-disk script's cp list `EXP3/exp3_phase1.sh:64-70`. Whether the *executed* `exp3_label_only.sh` copied the same list: NOT ESTABLISHED FROM CODEBASE (notebook output only prints "Copying experiment files... / Files copied successfully."). |
| Files that differ from the shared runner's (`INF/models`) current copy | `embed.py` (3dddca9b vs 07362b06), `model.py` (28546fe6 vs 55b6df41), `encoder.py` (comment-only, see D), `decoder.py` (trailing newline only). Byte-identical: `attn.py` (9705590c), `legendre_embedding.py` (1edee49d), `__init__.py`. |
| Shared dependencies executed from `INF/` | `main_informer.py`, `exp/exp_informer.py`, `exp/exp_basic.py`, `data/data_loader.py`, `utils/{masking,metrics,timefeatures,tools}.py`. The version of these at run time (2026-04-05) is NOT ESTABLISHED FROM CODEBASE — the repository's first commit (`00073ab`, 2026-04-21) postdates the run. See G1. |

Execution path (as reconstructed): notebook cell 5 → `exp3_label_only.sh` (absent) → cp models (on-disk analogue `EXP3/exp3_phase1.sh:64-70`) → `cd INF` → `python3 -u main_informer.py ...` (analogue `EXP3/exp3_phase1.sh:105-143`) → `INF/main_informer.py:110` `Exp_Informer(args)` → `INF/exp/exp_basic.py:9` `_build_model()` → `INF/exp/exp_informer.py:25` `_build_model` → `EXP3/models/model.py:12` `Informer.__init__` → `EXP3/models/model.py:23-24` `DataEmbedding` (×2) → `EXP3/models/embed.py:111` `LegendrePositionEmbedding`.

---

## B. Architectural reconstruction (forward pass)

Run configuration as **printed** in the notebook (`exp3.ipynb` cell 5, "Args in experiment: Namespace(...)"), identical for both runs except `pred_len`/`des`: `seq_len=96, label_len=48, enc_in=dec_in=c_out=7, d_model=512, n_heads=8, e_layers=2, d_layers=1, d_ff=2048, factor=5, padding=0, distil=True, dropout=0.05, attn='full', embed='timeF', activation='gelu', mix=True, itr=1, train_epochs=6, batch_size=32, patience=3, learning_rate=0.0001, loss='mse', lradj='type1', use_amp=False, inverse=False, features='M', freq='h'`. No `decay_a`, `pe_mode` or `seed` field exists in the printed Namespace.

1. **Inputs.** `batch_x` [B=32, 96, 7], `batch_x_mark` [32, 96, 4], decoder input `dec_inp` = concat(last 48 steps of `batch_y`, zeros[pred_len]) → [32, 48+pred_len, 7] (`INF/exp/exp_informer.py:268-273` `_process_one_batch`). With `embed='timeF'`, `timeenc=1` (`INF/exp/exp_informer.py:76`), so `x_mark` = [HourOfDay, DayOfWeek, DayOfMonth, DayOfYear] each in [-0.5, 0.5] (`INF/utils/timefeatures.py:28-46, 149-151`).
2. **Value embedding.** `TokenEmbedding`: Conv1d(7→512, kernel 3, circular padding), Kaiming-normal init (`EXP3/models/embed.py:24-36`). Output [B, L, 512].
3. **Temporal embedding.** Instantiated as `TimeFeatureEmbedding` = Linear(4→512) (`EXP3/models/embed.py:102`, class at `:83-92`) but **never called** in `forward` (`EXP3/models/embed.py:120-137`). `x_mark` is accepted and ignored.
4. **Sinusoidal positional embedding.** `PositionalEmbedding` instantiated (`EXP3/models/embed.py:101`) but **never called**.
5. **Label (Legendre).** `legendre_pos = self.legendre_embedding(x)` → [B, L, 512] (`EXP3/models/embed.py:131`). Frozen buffer, see C.
6. **Order / Distance.** None. No ordering or distance code exists in any `EXP3/models/*.py` file.
7. **Sum + dropout.** `x = value_emb + legendre_pos`; `return self.dropout(x)` (p=0.05) (`EXP3/models/embed.py:134, 137`). Dropout is applied once, after the sum.
8. **Encoder.** Two `EncoderLayer`s with `AttentionLayer(FullAttention(mask_flag=False))`, one distilling `ConvLayer` between them (distil=True) (`EXP3/models/model.py:28-45`; `EXP3/models/encoder.py:5-24, 26-54, 56-81`). Sequence 96 → 48 after ConvLayer (MaxPool1d stride 2, `EXP3/models/encoder.py:16`). Final LayerNorm.
9. **Decoder.** One `DecoderLayer`: masked self-attention `FullAttention(mask_flag=True)` with `mix=True`, cross-attention `FullAttention(False)` over encoder output (`EXP3/models/model.py:47-62`; `EXP3/models/decoder.py:20-36`). Causal mask = `TriangularCausalMask` created inside `FullAttention.forward` when `attn_mask is None` (`EXP3/models/attn.py:24-28`).
10. **Attention.** Plain scaled dot-product, `softmax(scores/sqrt(E))` (`EXP3/models/attn.py:18-36`). No positional or distance term.
11. **Output.** `projection` Linear(512→7) (`EXP3/models/model.py:65`), last `pred_len` steps returned (`EXP3/models/model.py:78-81`). Loss: MSE on standardized data (`INF/exp/exp_informer.py:112, 159`).

Encoder and decoder use two **separate instances of the same class** `DataEmbedding` (`EXP3/models/model.py:23-24`); each holds its own identical Legendre buffer.

---

## C. Mathematical reconstruction

### C1. Legendre label table (`EXP3/models/legendre_embedding.py`)

Code (`:32`, `:48-51`, `:54-59`, `:62`, `:65-66`, `:35`):
```python
legendre_emb = self._generate_legendre_embeddings(max_len, d_model)   # max_len = 5000
positions = 2.0 * np.arange(seq_len) / (seq_len - 1) - 1.0            # seq_len here == max_len
P = np.zeros((seq_len, d_model))
for k in range(d_model):
    L_k = legendre(k)
    P[:, k] = L_k(positions)
P = torch.FloatTensor(P)
if self.scaling: P = P / math.sqrt(d_model)
self.register_buffer('legendre_emb', legendre_emb)
```
Math: for row (position) n ∈ {0,…,4999} and column (feature dimension) k ∈ {0,…,511},

  P[n, k] = L_k(x_n) / √512,   x_n = 2n/4999 − 1,

where L_k is the degree-k Legendre polynomial (`scipy.special.legendre(k)`). **Rows index position, columns index feature dimension / polynomial degree** — P[n,k] = L_k(x_n), not L_n(x_k). Degrees run 0…511 (one degree per model dimension).

- Normalization: positions are normalized over **max_len = 5000**, not over the actual sequence length; the table is built once at construction (`:32`) with `seq_len=max_len`.
- Scaling: divide by √d_model = √512 ≈ 22.627 (`:65-66`). `scaling=True` is hard-coded by the caller (`EXP3/models/embed.py:111-115`). No multiplication by √(2k+1) or similar normalization of the polynomials.
- Learnability: `register_buffer` (`:35`) → not a parameter, never receives gradients, but persistent (saved in `state_dict`). dtype float32 (`torch.FloatTensor`, `:62`); moved to GPU with the module.
- Column 0 is L_0 ≡ 1 → a constant 1/√512 ≈ 0.04419 added to dimension 0 at every position.

### C2. Sequence-length handling (`forward`, `:70-91`)
```python
if seq_len > self.max_len: ... regenerate ...
else: legendre_emb = self.legendre_emb[:seq_len, :]
return legendre_emb.unsqueeze(0).expand(batch_size, -1, -1)
```
- The first `L` rows of the 5000-row table are **sliced**; nothing is recomputed for L ≤ 5000. Hence the encoder (L = 96) uses x ∈ [−1, −0.961992] and the decoder uses x ∈ [−1, x_{L−1}] with L = 48+pred_len: L=144 → −0.942789; L=240 → −0.904381 (arithmetic: x_{L−1} = 2(L−1)/4999 − 1). Only the leftmost ≈1.9% (encoder) of the Legendre domain is ever used. **The README/docstring claim "positions normalized to [−1, 1]" is false for the executed path.**
- Encoder position n and decoder position n receive the **same** label P[n], although decoder position 0 corresponds to the time step 48 steps after encoder position 0 (the decoder input starts at `s_end − label_len`, `INF/data/data_loader.py:81-83`). (Vanilla sinusoidal PE has the same property; noted for completeness.)
- Output is an `expand` view [B, L, 512]; identical for every sample in the batch; independent of `x` values (only `x.size(0)`, `x.size(1)` are read, `:80`).

### C3. Embedding sum (`EXP3/models/embed.py:120-137`)

  E_i = Dropout_{0.05}( Conv1d_circ(x)_i + P[i] ),  i = 0…L−1,  E ∈ ℝ^{B×L×512}.

Terms absent from the sum: temporal T_i (instantiated, unused), sinusoidal PE_i (instantiated, unused).

### C4. Magnitude of the label relative to what it replaces (derived from code, not run)
- Sinusoidal PE row norm: each of 256 (sin, cos) pairs contributes sin²+cos² = 1 (`EXP3/models/embed.py:15-16`), so ‖PE_n‖₂ = √256 = 16 for every n.
- Legendre row norm: |L_k(x)| ≤ 1 on [−1,1] (standard property of Legendre polynomials — mathematical fact, not codebase), so ‖P_n‖₂² = (1/512)Σ_k L_k(x_n)² ≤ 1, with equality at n = 0 (x = −1, |L_k(−1)| = 1).
- Hence the Label signal is at most 1/16 of the L2 norm of the sinusoidal PE it replaces. Its size relative to the value embedding is data- and training-dependent: NOT ESTABLISHED FROM CODEBASE.
- Over the used window, low-degree columns are nearly constant: by Markov's inequality |L_k'| ≤ k(k+1)/2, so across the encoder window (width 0.038008) column k varies by at most 0.038008·k(k+1)/2 (e.g. ≤ 0.228 for k = 3, before the 1/√512 scaling). Position discrimination therefore comes mainly from higher-degree columns.

### C5. Gradient flow
P is a buffer; no gradient reaches it. The only trainable parts of the embedding that are used are the Conv1d weights. The unused `temporal_embedding` Linear(4→512) parameters receive `grad=None` and are skipped by Adam (`INF/exp/exp_informer.py:108`). Because no layer consumes `x_mark`, the model has **no access to calendar information at all**; for the decoder's `pred_len` zero-padded positions, the input to the network differs between positions only through P[i] (and circular-conv boundary leakage) — inferred from `EXP3/models/embed.py:130-134` and `INF/exp/exp_informer.py:270-273`.

### C6. Attention
Unchanged: A = Dropout(softmax(QKᵀ/√64)), causal −∞ mask pre-softmax in decoder self-attention only (`EXP3/models/attn.py:21-31`). No label/distance term enters scores, probabilities, or values.

---

## D. Exact differences from baseline

"Baseline" here = the vanilla `DataEmbedding` as first committed in `INF/models/embed.py` at git `00073ab` (109 lines; forward: `x = self.value_embedding(x) + self.position_embedding(x) + self.temporal_embedding(x_mark)`, `git show 00073ab:Informer2020-original/models/embed.py` lines 106-109). What the `experiments/Baseline` folder actually executed is outside this dossier.

| Kind | What | Where |
|---|---|---|
| Added | Import of `LegendrePositionEmbedding` via `sys.path.insert(0, models dir)` inside `__init__` | `EXP3/models/embed.py:106-109` |
| Added | `self.legendre_embedding = LegendrePositionEmbedding(d_model, max_len=5000, scaling=True)` | `EXP3/models/embed.py:111-115` |
| Added | New file `legendre_embedding.py` (class `LegendrePositionEmbedding`) | `EXP3/models/legendre_embedding.py:8-91` |
| Removed from forward | `self.position_embedding(x)` (sinusoidal) | `EXP3/models/embed.py:120-137` |
| Removed from forward | `self.temporal_embedding(x_mark)` | same |
| Unchanged but dead | `self.position_embedding` (buffer), `self.temporal_embedding` (Linear params) still constructed | `EXP3/models/embed.py:101-102` |
| Unchanged | TokenEmbedding, dropout placement, model/encoder/decoder/attention | `EXP3/models/model.py` = git `00073ab:INF/models/model.py` (both md5 28546fe6); `encoder.py`/`decoder.py`/`attn.py` = git `00073ab` versions (a90d3931 / e2173c2e / 9705590c) |

Diffs against the **current** `INF/models/` (which is not vanilla, see manifest):
- `model.py`: current INF version adds a `pe_mode` argument (`'vanilla'|'ordering_sem'`) and imports `DataEmbedding_ordering_sem`; EXP3's version has neither (no `pe_mode`, no `decay_a`, no `**kwargs`) (`EXP3/models/model.py:12-16`). Otherwise semantically the same Informer. Default `attn='prob'` in both signatures; overridden to `'full'` by CLI.
- `encoder.py`: EXP3 adds four commented-out lines in `EncoderLayer.forward` (`EXP3/models/encoder.py:40-43`) — cosmetic.
- `decoder.py`: trailing newline only — cosmetic.

---

## E. Experimental rationale

1. **Documented motivation.** `README-E3.md:3-7`: "Test whether Legendre polynomial position embeddings (Label component) alone can provide meaningful positional information"; "Pure distinctiveness (orthogonal labeling) without ordering or distance decay." Script header `EXP3/exp3_phase1.sh:11-15` (reconstructed file): Phase 1 to "gauge whether Legendre-only embedding provides any useful positional signal before committing to full multi-seed / multi-horizon runs". Notebook markdown cell 8: "Decision: Skip Phase 2. Stop Exp3 here." and cell 7 attributes the failure to removal of temporal embedding.
2. **Inferred motivation.** Removing temporal embedding as well as sinusoidal PE appears intended to make the Legendre label the sole position/time cue (a "purest" Label test). This simultaneously removes two information sources, which the follow-up experiment `E-96-3b-Label-Temporal-Controlled` explicitly calls a confound (`E-96-3b-Label-Temporal-Controlled/README.md:16-21`).
3. **Unknown.** Why the Legendre table is normalized over max_len=5000 rather than the sequence length; why d_model polynomial degrees (up to 511) were chosen; why scaling 1/√d_model was chosen over another normalization: NOT ESTABLISHED FROM CODEBASE.

---

## F. What it isolates

- **Controlled (identical printed args to exp3b and exp2):** all CLI hyper-parameters (Namespace strings are identical apart from `pred_len`/`des` across the three notebooks), architecture (`model.py`, `encoder.py`, `decoder.py`, `attn.py` byte-identical across exp2/exp3/exp3b), Legendre values (see comparison file: all Legendre file versions are semantically identical), GPU type (`metadata.colab.gpuType = 'T4'`), same Colab day.
- **Changed vs vanilla:** (a) sinusoidal PE removed, (b) temporal embedding removed, (c) Legendre label added. Three factors at once relative to vanilla.
- **Confounders:** (i) no random seed is ever set — `main_informer.py` has no `--seed` argument and there is no seeding call anywhere in `INF/` (grep for "seed" in `INF/**/*.py` returns nothing; same in git `00073ab`); "seed2021" is only a label inside `--des`. (ii) n = 1 run per horizon. (iii) Run-time versions of the shared runner are not in the repo.
- **Clean ablation?** No. Versus vanilla it changes three things; versus exp3b it changes exactly one forward-pass term (temporal embedding) — that pairing is the clean one (see `comparisons/label_family.md`).
- **Legitimate conclusions:** With this configuration and a single unseeded run each, value + frozen Legendre (scaled 1/√512, sliced from a 5000-row table) without any calendar input produced the printed test MSE/MAE in section I. It does **not** establish that "Legendre is bad" (temporal removal is confounded) nor that the Label provides "orthogonal distinctiveness" (the rows used are not orthogonal; see G).

---

## G. Implementation-specific observations

1. **Executed scripts are absent; on-disk script is a post-hoc reconstruction.** Notebook ran `exp3_label_only.sh` (8665 B, Apr 5); repo has only `exp3_phase1.sh` (9543 B, added to git 2026-08-16). The printed header text matches `exp3_phase1.sh:43-56` verbatim, but the arguments do not provably match: `exp3_phase1.sh:128` passes `--distil` and `:133` passes `--mix`, and in `INF/main_informer.py:35, 43` both flags are `action='store_false'` (passing them sets `False`). The printed Namespace shows `distil=True, mix=True`. So either the executed script did not pass those flags, or the run-time `main_informer.py` differed. Running the on-disk script against the on-disk runner would therefore **not** reproduce the logged configuration (it would disable distilling and mix).
2. **On-disk shared runner is incompatible with this model.py.** Current `INF/exp/exp_informer.py:54-55` passes `pe_mode=` and `decay_a=` keyword arguments; `EXP3/models/model.py:12-16` `Informer.__init__` accepts neither → re-running today would raise `TypeError` at model construction. The git `00073ab` version of `exp_informer.py` (lines 32-54) passes positional args only and is compatible. The printed Namespace lacks even `decay_a`, which the git-`00073ab` `main_informer.py:41` defines, so the run-time runner was a version **earlier** than anything in git: NOT ESTABLISHED FROM CODEBASE which.
3. **"Positions normalized to [−1,1]" is not what executes** (C2): only x ∈ [−1, −0.962] (encoder) is used.
4. **Orthogonality claim is false for rows.** The docstring claims ⟨P_n, P_m⟩ = δ_nm (`EXP3/models/legendre_embedding.py:17`). Legendre polynomials are orthogonal as *functions* under ∫_{−1}^{1}; that does not make the position rows P_n orthonormal, and with ≤ 384 sample points clustered near x = −1 neither the rows nor the 512 columns can be mutually orthogonal (512 columns live in ℝ^L with L ≤ 384). ‖P_0‖₂ = 1 exactly but other rows have norm < 1 in general. (Mathematical argument; numerical Gram matrix not computed because nothing was run.)
5. **High-degree evaluation stability depends on SciPy.** Degrees up to 511 are evaluated via `scipy.special.legendre(k)(positions)` (`:58-59`). Whether this uses a stable recurrence or the monomial-coefficient `poly1d` (catastrophic for large k) depends on the SciPy version installed in Colab; SciPy is not pinned (`INF/requirements.txt` lists only matplotlib, numpy, pandas, scikit_learn, torch). NOT ESTABLISHED FROM CODEBASE whether high-degree columns were numerically accurate. Warnings would be suppressed by `warnings.filterwarnings('ignore')` (`INF/exp/exp_informer.py:19`), which is executed at import before model construction.
6. **Dead weight.** `position_embedding` buffer [1,5000,512] and Legendre buffer [5000,512] per DataEmbedding (×2) are persistent buffers saved in every checkpoint; `temporal_embedding` adds 2,560 unused parameters per DataEmbedding (4·512 + 512).
7. **`sys.path` mutation** in every `DataEmbedding.__init__` (`EXP3/models/embed.py:106-108`) — harmless but grows `sys.path`.
8. **Init cost.** 512 SciPy polynomial constructions per DataEmbedding instance (×2 per model) at start-up; negligible vs training.
9. **Unused regeneration path** (`:83-86`) is never hit (max L = 240 here).
10. **Easy misunderstanding:** `x_mark` *is* passed into `DataEmbedding.forward` (`EXP3/models/model.py:69,72`) but silently ignored; the setting string still says `ebtimeF`.

---

## H. Code references

| Claim | path:line | class/function |
|---|---|---|
| Notebook runs `exp3_label_only.sh` | `EXP3/exp3.ipynb` cells 2, 5 | — |
| On-disk script cp list | `EXP3/exp3_phase1.sh:64-70` | — |
| On-disk script passes `--distil`, `--mix` | `EXP3/exp3_phase1.sh:128, 133` | — |
| `--distil`/`--mix` are store_false | `INF/main_informer.py:35, 43` | argparse |
| No seed argument | `INF/main_informer.py:9-67` | argparse |
| Current runner passes `pe_mode`, `decay_a` kwargs | `INF/exp/exp_informer.py:54-55` | `Exp_Informer._build_model` |
| git-00073ab runner passes positional args only | `git show 00073ab:Informer2020-original/exp/exp_informer.py` lines 32-54 | `Exp_Informer._build_model` |
| Informer signature without pe_mode/decay_a | `EXP3/models/model.py:12-16` | `Informer.__init__` |
| Two separate DataEmbedding instances | `EXP3/models/model.py:23-24` | `Informer.__init__` |
| Encoder uses FullAttention(False), distil ConvLayer | `EXP3/models/model.py:26-45` | `Informer.__init__` |
| Decoder masked self-attn mix=True, cross FullAttention | `EXP3/models/model.py:47-62` | `Informer.__init__` |
| Plain softmax attention | `EXP3/models/attn.py:18-36` | `FullAttention.forward` |
| Legendre table built over max_len | `EXP3/models/legendre_embedding.py:32` | `LegendrePositionEmbedding.__init__` |
| Positions x_n = 2n/(N−1) − 1 | `EXP3/models/legendre_embedding.py:48-51` | `_generate_legendre_embeddings` |
| P[n,k] = L_k(x_n) | `EXP3/models/legendre_embedding.py:54-59` | `_generate_legendre_embeddings` |
| Scale 1/√d_model | `EXP3/models/legendre_embedding.py:65-66` | `_generate_legendre_embeddings` |
| Buffer, not parameter | `EXP3/models/legendre_embedding.py:35` | `__init__` |
| Slice `[:seq_len]`, expand over batch | `EXP3/models/legendre_embedding.py:83-91` | `forward` |
| Row-orthogonality docstring claim | `EXP3/models/legendre_embedding.py:14-17` | class docstring |
| Temporal + sinusoidal instantiated | `EXP3/models/embed.py:101-102` | `DataEmbedding.__init__` |
| `scaling=True` hard-coded | `EXP3/models/embed.py:111-115` | `DataEmbedding.__init__` |
| Forward = value + Legendre, dropout after | `EXP3/models/embed.py:130-137` | `DataEmbedding.forward` |
| Sinusoidal PE norm (sin/cos pairs) | `EXP3/models/embed.py:15-16` | `PositionalEmbedding.__init__` |
| Value embedding Conv1d circular k=3 | `EXP3/models/embed.py:24-36` | `TokenEmbedding` |
| Vanilla embed forward | `git show 00073ab:Informer2020-original/models/embed.py` line 107 | `DataEmbedding.forward` |
| Decoder input construction | `INF/exp/exp_informer.py:268-273` | `_process_one_batch` |
| timeF → 4 time features in [−0.5,0.5] | `INF/exp/exp_informer.py:76`; `INF/utils/timefeatures.py:28-46, 149-151` | `time_features` |
| Metric print format | `INF/exp/exp_informer.py:224` | `Exp_Informer.test` |
| Warnings suppressed | `INF/exp/exp_informer.py:19` | module |

---

## I. Results present in repo

Source: `experiments/exp3_label_only/exp3.ipynb`, cell 5 output (only cell with run output). Both are **single runs** (one run per configuration; no mean computed). "seed" is a label only (no seeding in code, see F).

| Run name (`>>>>>>>testing :` line) | Phase | pred_len | seed label | MSE | MAE | Source |
|---|---|---|---|---|---|---|
| `informer_ETTh1_ftM_sl96_ll48_pl96_dm512_nh8_el2_dl1_df2048_atfull_fc5_ebtimeF_dtTrue_mxTrue_exp3_ph1_ETTh1_legendre_pred96_seed2021_0` | 1 | 96 | 2021 | 1.0988761186599731 | 0.8541321158409119 | exp3.ipynb cell 5 |
| `informer_ETTh1_ftM_sl96_ll48_pl192_dm512_nh8_el2_dl1_df2048_atfull_fc5_ebtimeF_dtTrue_mxTrue_exp3_ph1_ETTh1_legendre_pred192_seed2021_0` | 1 | 192 | 2021 | 1.4843775033950806 | 0.9972559213638306 | exp3.ipynb cell 5 |

Both runs early-stopped after epoch 4 with best validation at epoch 1 (cell 5 output: "Validation loss decreased (inf --> 1.221484)" then counters 1–3; same pattern for pred 192).

Absent combinations: pred_len 48, 336, 720; any seed other than the label 2021; any Phase 2. The notebook markdown (cell 8) records the decision to skip Phase 2. No alpha dimension applies.

---

## J. Open questions

- Content of the executed `exp3_label_only.sh` (args passed, files copied, whether `git checkout ./models/` ran): NOT ESTABLISHED FROM CODEBASE.
- Exact version of `INF/main_informer.py`, `INF/exp/exp_informer.py`, `INF/data/*`, `INF/utils/*` on Drive at 2026-04-05 (the printed Namespace proves it lacked `--decay_a`, i.e. it predates git `00073ab`): NOT ESTABLISHED FROM CODEBASE.
- Whether the on-disk `EXP3/models/*.py` (mtime 2026-03-20; committed 2026-04-21) are byte-identical to what was copied on 2026-04-05: NOT ESTABLISHED FROM CODEBASE (mtimes predating the run are weak supporting evidence only).
- SciPy / PyTorch versions in Colab, hence numerical accuracy of degree-up-to-511 Legendre columns: NOT ESTABLISHED FROM CODEBASE.
- Actual numerical Gram matrix / row norms of the sliced table: not computed (no code was run).
- Why max_len-normalization was used instead of seq_len-normalization (intentional or not): NOT ESTABLISHED FROM CODEBASE.
