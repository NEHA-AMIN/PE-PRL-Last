# Full LOD family: `exp6_lod_pre` vs `exp6_lod_post`, their relation to `exp5b_label_order_clean_delta_MV`, and whether L, O and D are all present

All paths are relative to the repository root. The per-experiment detail is in `knowledge_transfer/dossiers/exp6_lod_pre.md` and `knowledge_transfer/dossiers/exp6_lod_post.md`. Read for this file: all `models/*.py` of both exp6 folders; `experiments/exp5b_label_order_clean_delta_MV/models/{embed,encoder,attn,model,decoder,legendre_embedding}.py`; `experiments/exp5_label_order/models/ordering_operator.py` plus the lines of `exp5_label_order/models/embed.py` that call it; and the shared runner (`Informer2020-original/main_informer.py`, `exp/exp_informer.py`). Nothing was executed.

---

## 1. Pre vs post side by side

| Aspect | exp6_lod_pre | exp6_lod_post | Same? |
|---|---|---|---|
| Distance placement | `scores *= α` on **raw** scores (`pre attn.py:37`), then mask (`:39-43`), then `softmax(scale·scores)` and dropout (`:46`) | mask (`post attn.py:27-31`), then `softmax(scale·scores)` and dropout (`:34`), then `A *= α` (`:46`) | **No (intended factor)** |
| Normalization after decay | rows sum to 1 (softmax after decay) | **no renormalization**; row sum `r_i = Σ_j α_ij Â_ij < 1` | No |
| Dropout vs α | dropout after softmax; α inside the logits | dropout **before** α | No |
| α formula | `1/(1+|i-j|^a)` (`pre attn.py:29-34`) | same (`post attn.py:38-43`) | Yes |
| α at distance 0 / 1 | 1 / 0.5 for every a | 1 / 0.5 for every a | Yes |
| What α changes | logit magnitude, pulled toward 0, which acts like a per-pair temperature. Distant keys move toward a uniform floor and are **not** pushed to zero. | probability mass is scaled down; distant keys are pushed toward zero weight, and the attention output and `r_i·b_v` bias term shrink | — |
| Layers with α = `--decay_a` | encoder self-attention (both layers), cross-attention | same | Yes |
| Decoder self-attention α | **default a=1.0** (`model.py:52` passes no `decay_a`) | **default a=1.0** (same line) | Yes, and in both arms it ignores the sweep |
| Cross-attention L_Q≠L_K | `|i-j|` over decoder [0,48+P) and encoder [0,48), with no alignment | same | Yes |
| Label | `legendre_embedding.py` with per-L grid, `math.sqrt` | same algorithm, `** 0.5` | Yes (cosmetic difference only; `math.sqrt(512)==512**0.5`) |
| Order δ | `value_emb - roll(value_emb,1)`, δ₀=0 (`embed.py:112-113`) | same | Yes |
| **Dropout on δ** | **yes**: `self.dropout(delta_x)` (`pre embed.py:128`) | **no**: `delta_x` returned raw (`post embed.py:127`) | **No (confounder)** |
| Q/K source / V source | combined L+T+value / δ | same | Yes |
| encoder.py | md5 fe92dbaf | md5 fe92dbaf | Byte-identical |
| decoder.py, model.py, `__init__.py` | — | comment/whitespace only | Cosmetic |
| Scripts | same hyperparameters (`--attn full`, seq 96, label 48, e2/d1, d_model 512, dropout 0.05, 6 epochs, patience 3) | same | Yes |
| Phase 1 sweep | a ∈ {0.5,1,2} × P ∈ {96,192}, seed label 2021 | same | Yes |
| Phase 2 | a=2.0 **and** a=0.5, each P ∈ {48,96,192,336} × 3 seed labels | a=0.5 only | No |
| Seeding | none (no `--seed`; `main_informer.py:9-67`) | none | Yes (both unseeded) |

**Is pre vs post a single-factor comparison? No.** Two semantic differences exist in the code:
1. The intended difference: α placement. This also changes normalization, because post rows no longer sum to 1, and the order of dropout and α.
2. **Dropout (p=0.05) on δ in pre only.** It acts only in training mode, but it changes the training regularization of every self-attention V path.

On top of that:
- runs are unseeded, so the "seed" repeats are uncontrolled restarts;
- Phase 1 rests on single runs;
- the two notebooks' printed timestamps overlap, so they very probably ran **concurrently** against the same `Informer2020-original/models/` path (timeline below). This is an inference: it assumes both Colab VM clocks were correct and that the identical path string `/content/drive/MyDrive/...` was the same physical Drive folder, which is NOT ESTABLISHED FROM CODEBASE. Whether one arm's runs imported the other arm's code is NOT ESTABLISHED FROM CODEBASE.

### Concurrency timeline (16 Aug 2026, UTC; from the notebook `Date:`/`Start:`/`End:` and "Updated 7 paths from the index" lines)

| Window | Folder copied into `Informer2020-original/models/` | Affected runs (if cross-VM propagation happened) |
|---|---|---|
| 08:08:58–08:42:17 | PRE (pre Phase 1, then checkout) | pre Phase 1 all 6: PRE (no overlap) |
| 08:56:19 | PRE (pre Phase 2 a2.0) | pre a2.0 runs 1–5 (starts up to 09:14:19): PRE |
| 09:15:39 | POST (post Phase 1) | pre a2.0 runs 6–10 (09:19:09–09:43:05): POST; post Phase 1 all 6: POST |
| 09:49:50 | git index (post Phase 1 checkout; root `legendre_embedding.py` removed) | pre a2.0 run 11 (09:52:35): index |
| 09:54:19 | POST (post Phase 2) | pre a2.0 run 12 (10:02:15): POST; post Phase 2 runs 1–4: POST |
| 10:11:54 | git index (pre a2.0 checkout) | post Phase 2 run 5 (10:12:25): index |
| 10:12:47 | PRE (pre Phase 2 a0.5) | post Phase 2 runs 6–12 (10:17:08–10:52:03): PRE; pre a0.5 runs 1–9: PRE |
| 10:58:20 | git index (post Phase 2 checkout) | pre a0.5 runs 10–12 (11:05:30–11:24:38): index |

Evidence against propagation: the index model at local HEAD (`Informer2020-original/models/model.py:13-18`) has no `decay_a` and no `**kwargs`, while `exp_informer.py:55` always passes `decay_a=`. Any "index" run should therefore have crashed, yet all runs completed. This rests on the Drive repo's index holding the committed `models/model.py` (local HEAD is a138b0c; the file was last changed in 849ad99, 27 Jul 2026), which is NOT ESTABLISHED. **Runs that would be uncontaminated under every assumption:** pre Phase 1 (6), pre a2.0 runs 1–5, pre a0.5 runs 1–9, post Phase 1 (6), post Phase 2 runs 1–4.

### Side-by-side printed results at matching settings (single runs; full precision in the dossiers)

Phase 1 (seed label 2021):

| a | P | pre MSE / MAE | post MSE / MAE |
|---|---|---|---|
| 0.5 | 96 | 0.9848689436912537 / 0.8067865371704102 | 0.79213947057724 / 0.6940954327583313 |
| 0.5 | 192 | 0.9074642658233643 / 0.7573962807655334 | 0.8021528720855713 / 0.6937472224235535 |
| 1.0 | 96 | 1.0043070316314697 / 0.8226070404052734 | 0.9164600372314453 / 0.7008794546127319 |
| 1.0 | 192 | 1.0571106672286987 / 0.843242883682251 | 1.1427932977676392 / 0.8031872510910034 |
| 2.0 | 96 | 0.962917685508728 / 0.7838810682296753 | 1.0846896171569824 / 0.7789736986160278 |
| 2.0 | 192 | 0.9779786467552185 / 0.7907344698905945 | 1.1892716884613037 / 0.8282927870750427 |

Phase 2 at a=0.5, means over 3 seed labels (computed in the dossiers with the arithmetic shown):

| P | pre mean MSE / MAE | post mean MSE / MAE |
|---|---|---|
| 48 | 0.7971300085 / 0.7016821504 | 0.7285490831 / 0.6647904317 |
| 96 | 0.8945718209 / 0.7469507058 | 0.7883129915 / 0.6957834760 |
| 192 | 1.0015566746 / 0.8020406763 | 0.8381954432 / 0.7138887246 |
| 336 | 1.1130742232 / 0.8426225781 | 0.9607454538 / 0.7681394815 |

Pre a=2.0 Phase 2 means: 0.9236935576, 0.9916627606, 0.9882509112, 1.0942159096 for P = 48/96/192/336. No post a=2.0 Phase 2 exists.

What may be stated: in these printed numbers, the post arm has lower mean MSE than the pre arm at a=0.5 for every P. Attributing that to "placement alone" is **not** supported, because of δ dropout, the absence of seeding, the possible concurrency contamination of pre a0.5 runs 10–12 and post runs 5–12, and the normalization change that comes bundled with post placement.

---

## 2. Is exp6 = exp5b + distance decay?

**No. exp6 shares exp5b's core L+O encoder mechanism but changes three or four other things besides adding distance.**

Shared with exp5b (checked by code-only diff, comments and docstrings stripped):
- δ formula: `value_emb - roll(value_emb,1)`, `δ[:,0]=0` (exp5b `embed.py:142-144`; exp6 `embed.py:112-113`).
- Combined Q/K input = value + temporal + Legendre, with dropout on it (exp5b `embed.py:153-156`; exp6 `embed.py:122,127/128`).
- Sinusoidal PE not added. exp5b still instantiates `position_embedding` (`exp5b embed.py:100`) but never uses it.
- `AttentionLayer`: V projected from `delta_values` when given (exp5b `attn.py:229-232`; exp6 `attn.py:171-174`). exp5b's extra `delta_queries` / `delta_keys` arguments (`exp5b attn.py:202`, passed at `exp5b encoder.py:51-52`) are **accepted and ignored**, so the encoder behaviour is identical.
- Encoder: ConvLayer applied to δ (exp5b `encoder.py:84-86`; exp6 `encoder.py:72-74`).
- FullAttention without distance is otherwise identical.

Differences:

| # | Item | exp5b | exp6 (pre and post) | Semantic? |
|---|---|---|---|---|
| 1 | Distance decay | none (`exp5b attn.py:27,53-66`) | α in every FullAttention (pre/post placement) | Yes (the intended addition) |
| 2 | **Legendre implementation and grid** | precomputed buffer for `max_len=5000` points on `x_k=2k/4999-1` (`exp5b legendre_embedding.py:36-39,56-59`), using `scipy.special.legendre` (`:4,65-69`), then **sliced to the first L rows** (`:101`). For L=96 the positions are x ∈ [-1, -0.96199], a narrow sliver near -1. | recomputed each forward on a grid spanning the full [-1,1] for the current L (`exp6 legendre_embedding.py:15-18`), with the recurrence | **Yes**: a different Label signal |
| 3 | Decoder embedding / decoder Order | `DataEmbeddingDecoder` returns only the combined embedding (`exp5b embed.py:162-198`, `model.py:25-26`). The decoder self-attention V is the standard combined state (`exp5b decoder.py:20-30`). | decoder uses the same `DataEmbedding` and δ as decoder self-attention V (`exp6 model.py:25,80-81`, `decoder.py:21-25`) | **Yes**: Order added to the decoder |
| 4 | Dropout on δ | none (`exp5b embed.py:159`) | pre: yes (`:128`); post: none (`:127`) | Yes for pre; post matches exp5b |
| 5 | Model signature | no `decay_a`, **no `**kwargs`** (`exp5b model.py:12-16`) | `decay_a=1.0, **kwargs` (`exp6 model.py:16`) | Plumbing. With the current runner (`exp_informer.py:54-55` passes `pe_mode=` and `decay_a=`), exp5b's `Informer.__init__` would raise a TypeError, so exp5b must have run with a different runner version. Which one is NOT ESTABLISHED here; see the exp5b dossier. |
| 6 | `EncoderStack` | does not thread δ (`exp5b encoder.py:106-111`) | threads δ (`exp6 encoder.py:95-101`) | Only for `--model informerstack`, which is not used |

So exp6_lod_post ≈ exp5b + post-softmax distance + **a different Legendre grid** + **δ-V in decoder self-attention**. exp6_lod_pre additionally has dropout on δ. A difference between exp5b and exp6 results cannot be attributed to distance alone.

---

## 3. Are Label, Order and Distance all present in the exp6 code?

**Yes, all three operations exist and execute in both exp6 folders**, with the qualifications below.

- **Label:** present. Legendre values are added to the embedding that feeds Q/K (`embed.py:119,122`). Because the same tensor is the residual stream (`encoder.py:48`), the label also enters the hidden state and reaches cross-attention V through `enc_out`. It is not in self-attention V. The grid is per-sequence-length, so encoder and decoder labels for the same timestamp differ.
- **Order:** present, as δ in V for encoder self-attention (layer 1 raw; layer 2 after the shared ConvLayer) and decoder self-attention. Not present in cross-attention.
- **Distance:** present in all four FullAttention instances. The CLI `--decay_a` reaches encoder self-attention and cross-attention only. **Decoder self-attention always uses a=1.0.** Cross-attention distances are computed on unaligned index pairs.

### Is exp6's "Order" the same operation as exp5's `OrderingOperator`? **No. They are different operations.**

| | exp5_label_order (`models/ordering_operator.py:25-52`, called at `exp5_label_order/models/embed.py:145-151`) | exp6 (pre and post) |
|---|---|---|
| Formula | `O_i = (1/(L-1)) Σ_{j≠i} (X_i - X_j) = (L/(L-1))·(X_i - mean_j X_j)`, a mean-field signed displacement over **all** positions | `δ_i = v_i - v_{i-1}`, a **local first difference** with the previous step only (δ₀=0) |
| Applied to | the **Legendre** label tensor (`exp5 embed.py:145`), scaled by 1/sqrt(d) (`:148`) | the **value embedding** (TokenConv output) |
| Where injected | **added** to the input embedding `value + temporal + legendre + ordering` (`exp5 embed.py:151`), so it affects Q, K and V | **not added** to the input; used **only** as the V projection input |
| Data-dependence | depends only on positions, not on the data, because it is a function of the fixed Legendre table | depends on the data (adjacent-step change in content) |

The word "Order" therefore refers to two unrelated mechanisms in exp5 and exp6. exp6's Order follows exp5b ("clean delta"), not exp5.

---

## 4. Open items (NOT ESTABLISHED FROM CODEBASE)

1. Whether cross-VM Drive propagation contaminated any exp6 run (Section 1 timeline).
2. The runner version exp5b was executed with (its model signature is incompatible with the current `exp_informer.py`).
3. Why the decoder self-attention was left at the default a=1.0, why δ dropout differs between the arms, and why the Legendre grid was changed relative to exp5b. No documented rationale was found in either exp6 folder.
4. Seed control. The repo contains no seeding code, so the reproducibility of any number in this family is not established.
