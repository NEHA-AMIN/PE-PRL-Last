# Label with Temporal Embedding (`experiments/E-96-3b-Label-Temporal-Controlled`)

Conventions
- `E3B/` = `experiments/E-96-3b-Label-Temporal-Controlled/`; `EXP3/` = `experiments/exp3_label_only/`; `INF/` = `Informer2020-original/`.
- Files inspected: every file in `E3B/` (`README.md`, `exp3b_phase1.sh`, `exp3b_phase2.sh`, `exp3b.ipynb` code cells + outputs + markdown parsed with `python3 -I`, `models/{__init__,attn,decoder,embed,encoder,legendre_embedding,model}.py`); `diff -u` against `EXP3/models/*` and `INF/models/*`; shared runner files listed in the exp3 dossier; git history of `E3B/`.
- Shared material (model.py, encoder/decoder/attn, Legendre math, runner incompatibility, no seeding) is identical to the exp3 dossier (`knowledge_transfer/dossiers/exp3_label_only.md`); it is restated here only where needed.

---

## A. Identity

| Item | Value |
|---|---|
| Folder | `experiments/E-96-3b-Label-Temporal-Controlled` |
| Paper-facing name | Label with Temporal Embedding |
| Role | Controlled follow-up to exp3: restores the temporal embedding while keeping the Legendre label and keeping sinusoidal PE removed. |
| Entry points actually executed (per notebook) | `exp3b.ipynb` cell 6: `!bash experiments/E-96-3b-Label-Temporal-Controlled/exp3b.sh` (cell 3 output: `-rw------- 1 root root 9272 Apr  5 12:52 .../exp3b.sh`); cell 9: `!bash experiments/E-96-3b-Label-Temporal-Controlled/exp3b_phase2.sh`. |
| Scripts present | `exp3b_phase1.sh` (8413 B) and `exp3b_phase2.sh` (8609 B). Both were **added to git in commit `095579f` on 2026-08-16** ("script for exp3b gen"), four months after the runs (printed start times: Phase 1 "Sun Apr  5 12:58:39 PM UTC 2026", Phase 2 "Sun Apr  5 01:08:24 PM UTC 2026"). `exp3b.sh` (the executed Phase-1 script) is **absent** from the repo and git history. `exp3b_phase2.sh` has the executed name, but its committed content postdates the run; whether it is byte-identical to what ran is NOT ESTABLISHED FROM CODEBASE (see G1). |
| Model implementation executed | `E3B/models/embed.py` (DataEmbedding), `E3B/models/legendre_embedding.py`, `E3B/models/model.py`, `encoder.py`, `decoder.py`, `attn.py`, `__init__.py`, per on-disk cp lists `E3B/exp3b_phase1.sh:68-78`, `E3B/exp3b_phase2.sh:64-74` (also copies `legendre_embedding.py` to the `INF/` root). For the executed `exp3b.sh`, the cp list is NOT ESTABLISHED FROM CODEBASE. |
| Files differing from `INF/models` (current) | `embed.py` (06e97f3e), `legendre_embedding.py` (a7f59f00, cosmetic difference only — see D), `model.py` (28546fe6), `encoder.py`/`decoder.py` (cosmetic). Byte-identical: `attn.py`, `__init__.py`. |
| Shared dependencies | `INF/main_informer.py`, `INF/exp/*`, `INF/data/*`, `INF/utils/*` (run-time version NOT ESTABLISHED; see exp3 dossier G2). |

Execution path: notebook → `exp3b.sh` (absent) / `exp3b_phase2.sh` → cp models (`E3B/exp3b_phase2.sh:64-74`) → `cd INF`; `PYTHONPATH="$INFORMER_DIR/models:$INFORMER_DIR:$PYTHONPATH" python -u main_informer.py ...` (`E3B/exp3b_phase2.sh:110-149`) → `Exp_Informer._build_model` → `E3B/models/model.py:12` `Informer` → `:23-24` `DataEmbedding` → `E3B/models/embed.py:5` module-level `from legendre_embedding import LegendrePositionEmbedding`.

---

## B. Architectural reconstruction

Printed Namespace (`exp3b.ipynb` cells 6 and 9, all 14 runs): identical to exp3/exp2 apart from `pred_len`/`des` (`distil=True, mix=True, attn='full', embed='timeF'`, `d_model=512`, `seq_len=96`, `label_len=48`, `train_epochs=6`, `patience=3`, `lr=1e-4`, `batch_size=32`, `dropout=0.05`; no `seed`, `decay_a`, `pe_mode` fields).

1. Inputs as in exp3 (x [32,96,7]; x_mark [32,96,4] = Hour/DayOfWeek/DayOfMonth/DayOfYear in [−0.5,0.5]; decoder input [32,48+pred_len,7]).
2. Value embedding: `TokenEmbedding` Conv1d(7→512,k=3,circular) (`E3B/models/embed.py:27-39`).
3. **Temporal embedding: used.** `TimeFeatureEmbedding` = Linear(4→512) (`E3B/models/embed.py:89-98`, instantiated `:108`, called `:135`).
4. Sinusoidal PE: **not instantiated** (`E3B/models/embed.py:119-120`; class `PositionalEmbedding` still defined at `:8-24` but unused).
5. Label: `self.legendre_embedding(x)` (`:136`), frozen buffer identical in value to exp3 (C1).
6. Order / distance: none.
7. Sum + dropout: `x = value_emb + temporal_emb + legendre_pos`; `return self.dropout(x)` (`:139, :142`).
8–11. Encoder (2 layers + 1 distil ConvLayer), decoder (1 layer, masked self-attn mix=True, cross-attn), plain FullAttention, Linear(512→7) projection — identical code to exp3 (`E3B/models/model.py`, `encoder.py`, `decoder.py`, `attn.py` are byte-identical to `EXP3/models/` counterparts; md5 28546fe6 / a90d3931 / e2173c2e / 9705590c).

---

## C. Mathematical reconstruction

### C1. Legendre label
Identical computation to exp3 (`E3B/models/legendre_embedding.py:32, 48-51, 54-59, 62, 65-66, 35, 83-91`):

  P[n,k] = L_k(x_n)/√512, x_n = 2n/4999 − 1, n = 0…4999, k = 0…511; frozen buffer; forward returns rows `[:L]` expanded over the batch.

- Rows = positions, columns = polynomial degree / feature dimension.
- Encoder L = 96 → x ∈ [−1, −0.961992]. Decoder L = 48 + pred_len: 96 → −0.961992; 144 → −0.942789; 240 → −0.904381; 384 → −0.846769 (x_{L−1} = 2(L−1)/4999 − 1).
- ‖P_n‖₂ ≤ 1 (since |L_k| ≤ 1 on [−1,1]); ‖PE_n^{sin}‖₂ = 16 for the sinusoidal PE it replaces (from `E3B/models/embed.py:17-18`, 256 sin/cos pairs).

### C2. Temporal embedding
`T_i = W_T m_i + b_T`, W_T ∈ ℝ^{512×4}, m_i ∈ [−0.5,0.5]^4 = [hour/23−0.5, dayofweek/6−0.5, (day−1)/30−0.5, (dayofyear−1)/365−0.5] (`INF/utils/timefeatures.py:28-46`). Trainable (default `nn.Linear` init). Shape [B,L,512].

### C3. Embedding
  E_i = Dropout_{0.05}( Conv1d_circ(x)_i + W_T m_i + b_T + P[i] ).

Gradient flows into Conv1d and W_T, b_T; none into P. Applied identically (separate instances) for encoder and decoder. For decoder `pred_len` positions (zero values), calendar information now reaches the network through T_i (unlike exp3).

### C4. Attention
Unchanged plain attention (`E3B/models/attn.py:18-36`): scores = QKᵀ, causal −∞ mask pre-softmax in decoder self-attention, softmax(scale·scores), dropout, ·V. No label/distance term.

---

## D. Exact differences

### D1. vs exp3 (`diff -u EXP3/models/embed.py E3B/models/embed.py`)
| Change | Semantic? | Where |
|---|---|---|
| Import moved from inside `__init__` (`sys.path.insert` + import, `EXP3/models/embed.py:106-109`) to module top-level bare import | Mechanism only; same class loaded (requires PYTHONPATH/CWD resolution, handled by scripts) | `E3B/models/embed.py:5` |
| `self.position_embedding = PositionalEmbedding(...)` removed | Not semantic for forward (it was unused in exp3); removes a [1,5000,512] buffer from the state_dict; consumes no RNG (deterministic sin/cos) | `E3B/models/embed.py:105-108` vs `EXP3/models/embed.py:101` |
| `temporal_emb = self.temporal_embedding(x_mark)` added to the sum | **Semantic — the only forward-pass change** | `E3B/models/embed.py:135, 139` |
| Comments, blank lines, trailing "# Made with Bob" | Cosmetic | throughout |

Construction order of RNG-consuming modules is identical in both (TokenEmbedding Conv1d, then TimeFeatureEmbedding Linear), so parameter shapes/initialization procedure are the same; there is no seeding anyway.

### D2. Legendre file (`diff -u EXP3/models/legendre_embedding.py E3B/models/legendre_embedding.py`)
Only difference: two appended lines (blank + `# Made with Bob`) at `E3B/models/legendre_embedding.py:92-93`. **Cosmetic.** Values are bit-for-bit the same computation.

### D3. vs vanilla DataEmbedding (git `00073ab:Informer2020-original/models/embed.py:106-107`)
Sinusoidal `position_embedding(x)` replaced by `legendre_embedding(x)`; value and temporal terms unchanged; dropout placement unchanged. This is the single conceptual swap the README claims (`E3B/README.md:25-30`), and the code supports it for the embedding module. The Baseline folder's executed code is outside this dossier, so whether a *matched* vanilla run exists is not established here.

### D4. Script-level differences exp3 vs exp3b (on-disk files; neither is provably the executed script)
- exp3b sets `PYTHONPATH="$INFORMER_DIR/models:$INFORMER_DIR:..."` and copies `legendre_embedding.py` also to `INF/` root (`E3B/exp3b_phase1.sh:77-78, 119`); exp3 does neither.
- exp3b uses `python`, exp3 `python3`; exp3 additionally passes `--checkpoints --s_layers --loss mse` (defaults equal). (Verifier correction: `--target OT` is passed by both — `E3B/exp3b_phase1.sh:126`, `E3B/exp3b_phase2.sh:120`, `EXP3/exp3_phase1.sh:111`.)
- **Printed Namespaces are identical** (apart from pred_len/des), so none of these script differences changed parsed arguments for the executed runs.

---

## E. Experimental rationale

1. **Documented.** `E3B/README.md:5-21`: exp3 "removed BOTH sinusoidal positional encoding AND temporal embedding simultaneously … This is a confound"; `:23-30`: "exists solely to isolate the Label component by restoring temporal embedding". Notebook cell 0: "whether Exp3's failure was due to the missing temporal embedding or the Legendre component itself". Phase-2 header `E3B/exp3b_phase2.sh:11-18`: Phase 1 showed "Partial recovery … full sweep warranted".
2. **Inferred.** Phase 2 adds horizons 48 and 336 and three "seed" labels to estimate run-to-run variability.
3. **Unknown.** Whether a vanilla sinusoidal+temporal run with the identical printed configuration was executed for direct comparison: NOT ESTABLISHED FROM CODEBASE in this folder (README itself marks vanilla as "TODO: unverifiable", `E3B/README.md:45`).

---

## F. What it isolates

- **exp3 → exp3b:** exactly one forward-pass change (add T_i). All args, architecture, Legendre values identical. This is a clean single-factor comparison *in code*, subject to run-to-run noise (no seeding; exp3 has n=1).
- **vanilla → exp3b:** one conceptual swap (sinusoidal PE → Legendre label scaled 1/√512). Note the swap also changes the positional signal's magnitude by a factor ≥16 in L2 norm (C1), so "Legendre vs sinusoidal" is confounded with "small vs large positional signal".
- **exp3b → exp2:** exactly one forward-pass term added (distance_pos); see exp2 dossier.
- **Confounders:** no seeding (the "seed" is only a `--des` label); proof of nondeterminism is in the notebook itself — Phase 1 and Phase 2 runs with the same nominal config and seed label 2021 gave different results (pred 96: 0.9265166521072388 vs 0.8822944164276123; pred 192: 0.8887504935264587 vs 0.9005910754203796). Run-time runner version unknown.
- **Legitimate conclusion:** under this setup, adding the temporal embedding to value + Legendre lowered test MSE at both horizons tested in exp3 (single exp3 runs vs these runs). Claims about Legendre "orthogonality stabilising long horizons" (notebook markdown cell 11) are not supported by any mechanism in the code (rows are not orthogonal; see exp3 dossier G4) and rest on 3 unseeded runs.

---

## G. Implementation-specific observations

1. **Script provenance.** Phase-1 script executed (`exp3b.sh`, 9272 B) is missing. Both on-disk scripts pass `--distil` and `--mix` (`E3B/exp3b_phase1.sh:143, 146`; `E3B/exp3b_phase2.sh:137, 140`), which under `INF/main_informer.py:35, 43` (`store_false`) would yield `distil=False, mix=False`; the printed Namespace for all 12 Phase-2 runs shows `distil=True, mix=True`. Therefore the committed `exp3b_phase2.sh` and/or the run-time `main_informer.py` differ from what produced the logged runs. The printed header text does match `E3B/exp3b_phase2.sh:39-58`.
2. **No `--seed` passed** in either script (`E3B/exp3b_phase2.sh:114-148`); `SEED` only enters `RUN_ID` (`:90`). Same for Phase 1 (`:96`).
3. **Import resolution subtlety.** Python puts the script directory (`INF/`) at `sys.path[0]` ahead of PYTHONPATH entries, so the bare import at `E3B/models/embed.py:5` resolves to the root-level copy `INF/legendre_embedding.py` (copied at `E3B/exp3b_phase1.sh:78`), not `INF/models/legendre_embedding.py`. Both are copies of the same file, so this is harmless here; it would matter if the two copies diverged.
4. **Restore step.** `git checkout -- ./models/` and `rm -f INF/legendre_embedding.py` (`E3B/exp3b_phase2.sh:168-171`). The repo's first commit is 2026-04-21, after these runs; what (if anything) this restored on 2026-04-05 is NOT ESTABLISHED FROM CODEBASE.
5. **Summary-table grep** uses `grep -oP` (`E3B/exp3b_phase2.sh:191-192`); worked in the logged run (values printed).
6. **Stale-file risk:** none for the imports of `embed.py`/`model.py` if the cp list was as on disk; and even a stale `legendre_embedding.py` from exp3 (1edee49d) or exp2 (ffad6f01) would compute identical values (see `comparisons/label_family.md`).
7. Same latent incompatibility with the current runner as exp3 (`INF/exp/exp_informer.py:54-55` kwargs vs `E3B/models/model.py:12-16`).
8. Same "[−1,1] normalization" misstatement and SciPy high-degree dependency as exp3 (exp3 dossier G3, G5).

---

## H. Code references

| Claim | path:line | class/function |
|---|---|---|
| Notebook runs `exp3b.sh`, `exp3b_phase2.sh` | `E3B/exp3b.ipynb` cells 3, 6, 9 | — |
| Module-level bare import | `E3B/models/embed.py:5` | module |
| Temporal embedding instantiated | `E3B/models/embed.py:108` | `DataEmbedding.__init__` |
| Legendre instantiated, scaling=True | `E3B/models/embed.py:112-116` | `DataEmbedding.__init__` |
| Sinusoidal PE not instantiated | `E3B/models/embed.py:119-120` | `DataEmbedding.__init__` |
| Forward sum value+temporal+Legendre, dropout | `E3B/models/embed.py:134-142` | `DataEmbedding.forward` |
| TimeFeatureEmbedding Linear(4,512) | `E3B/models/embed.py:89-98` | `TimeFeatureEmbedding` |
| Legendre formula/buffer/slice | `E3B/models/legendre_embedding.py:32-35, 48-66, 80-91` | `LegendrePositionEmbedding` |
| Legendre cosmetic diff | `E3B/models/legendre_embedding.py:92-93` | — |
| cp list incl. root copy | `E3B/exp3b_phase2.sh:64-74` | — |
| PYTHONPATH | `E3B/exp3b_phase2.sh:113` | — |
| `--distil`, `--mix` passed | `E3B/exp3b_phase2.sh:137, 140` | — |
| Seed only in RUN_ID | `E3B/exp3b_phase2.sh:86-90` | — |
| store_false flags | `INF/main_informer.py:35, 43` | argparse |
| Model/encoder/decoder/attn identical to exp3 | md5 28546fe6/a90d3931/e2173c2e/9705590c | — |
| Time features | `INF/utils/timefeatures.py:28-46, 149-151` | `HourOfDay` … `time_features` |

---

## I. Results present in repo

Source: `exp3b.ipynb` cell 6 (Phase 1) and cell 9 (Phase 2). Run-name prefix for all rows: `informer_ETTh1_ftM_sl96_ll48_pl{P}_dm512_nh8_el2_dl1_df2048_atfull_fc5_ebtimeF_dtTrue_mxTrue_` followed by the `des` shown, then `_0`. Each row is a **single run**; "seed" is a label only.

| des (run identifier) | Phase | pred_len | seed label | MSE | MAE | Source |
|---|---|---|---|---|---|---|
| exp3b_ph1_ETTh1_leg_temporal_pred96_seed2021 | 1 | 96 | 2021 | 0.9265166521072388 | 0.7660027146339417 | cell 6 |
| exp3b_ph1_ETTh1_leg_temporal_pred192_seed2021 | 1 | 192 | 2021 | 0.8887504935264587 | 0.7347288131713867 | cell 6 |
| exp3b_ph2_ETTh1_leg_temporal_pred48_seed2021 | 2 | 48 | 2021 | 0.8705682754516602 | 0.7344111800193787 | cell 9 |
| exp3b_ph2_ETTh1_leg_temporal_pred96_seed2021 | 2 | 96 | 2021 | 0.8822944164276123 | 0.757271409034729 | cell 9 |
| exp3b_ph2_ETTh1_leg_temporal_pred192_seed2021 | 2 | 192 | 2021 | 0.9005910754203796 | 0.756352424621582 | cell 9 |
| exp3b_ph2_ETTh1_leg_temporal_pred336_seed2021 | 2 | 336 | 2021 | 0.9988928437232971 | 0.8080556392669678 | cell 9 |
| exp3b_ph2_ETTh1_leg_temporal_pred48_seed2022 | 2 | 48 | 2022 | 0.8936585783958435 | 0.7398613095283508 | cell 9 |
| exp3b_ph2_ETTh1_leg_temporal_pred96_seed2022 | 2 | 96 | 2022 | 0.8450271487236023 | 0.7372598648071289 | cell 9 |
| exp3b_ph2_ETTh1_leg_temporal_pred192_seed2022 | 2 | 192 | 2022 | 0.8846548199653625 | 0.7430450916290283 | cell 9 |
| exp3b_ph2_ETTh1_leg_temporal_pred336_seed2022 | 2 | 336 | 2022 | 0.977022647857666 | 0.7948970794677734 | cell 9 |
| exp3b_ph2_ETTh1_leg_temporal_pred48_seed2023 | 2 | 48 | 2023 | 0.9917116761207581 | 0.7958865761756897 | cell 9 |
| exp3b_ph2_ETTh1_leg_temporal_pred96_seed2023 | 2 | 96 | 2023 | 0.9301660060882568 | 0.736160397529602 | cell 9 |
| exp3b_ph2_ETTh1_leg_temporal_pred192_seed2023 | 2 | 192 | 2023 | 0.8886018991470337 | 0.7564083337783813 | cell 9 |
| exp3b_ph2_ETTh1_leg_temporal_pred336_seed2023 | 2 | 336 | 2023 | 0.924396276473999 | 0.754990816116333 | cell 9 |

**Computed means (Phase 2, 3 runs each; computed by me, not printed in the notebook):**

| pred_len | MSE arithmetic | Mean MSE | MAE arithmetic | Mean MAE |
|---|---|---|---|---|
| 48 | (0.8705682754516602 + 0.8936585783958435 + 0.9917116761207581)/3 = 2.7559385299682617/3 | 0.9186461766560873 | 2.270159065723419/3 | 0.756719688574473 |
| 96 | (0.8822944164276123 + 0.8450271487236023 + 0.9301660060882568)/3 = 2.6574875712394714/3 | 0.8858291904131571 | 2.23069167137146/3 | 0.7435638904571533 |
| 192 | (0.9005910754203796 + 0.8846548199653625 + 0.8886018991470337)/3 = 2.673847794532776/3 | 0.8912825981775919 | 2.2558058500289917/3 | 0.7519352833429972 |
| 336 | (0.9988928437232971 + 0.977022647857666 + 0.924396276473999)/3 = 2.900311768054962/3 | 0.966770589351654 | 2.357943534851074/3 | 0.7859811782836914 |

Sample std (n−1) of MSE: 48 → 0.064321; 96 → 0.042679; 192 → 0.008299; 336 → 0.038292.

Absent: Phase 1 at pred 48/336; pred 720 in any phase; any additional seeds; no alpha dimension. The Phase-1 summary block and the Phase-2 script also print reference "Exp1-Pre" numbers (`E3B/exp3b_phase2.sh:207-220`) — those are hard-coded text in this script, not results of this experiment, and are not reproduced here.

---

## J. Open questions

- Content of the executed `exp3b.sh` and whether committed `exp3b_phase2.sh` equals the executed Phase-2 script (evidence says it does not reproduce the logged `distil`/`mix`): NOT ESTABLISHED FROM CODEBASE.
- Run-time versions of `INF/main_informer.py` and `INF/exp/exp_informer.py` (printed Namespace lacks `decay_a`, so earlier than git `00073ab`): NOT ESTABLISHED FROM CODEBASE.
- Whether on-disk `E3B/models/*` (mtime 2026-03-24) equal the files copied on 2026-04-05: NOT ESTABLISHED FROM CODEBASE (mtimes are weak support).
- Matched vanilla (sinusoidal + temporal) results under the identical printed configuration: NOT ESTABLISHED FROM CODEBASE within this folder.
- SciPy version / accuracy of high-degree Legendre columns: NOT ESTABLISHED FROM CODEBASE.
