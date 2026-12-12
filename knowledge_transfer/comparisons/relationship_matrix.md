# Relationship matrix: all 14 experiments

How the 14 experiments relate to one another, judged from code and printed run configuration. Detail for the LOD and Formula families is in `lod_matrix.md` and `formula_matrix.md` (same folder). Dossiers, `config_matrix.md` and `shared_environment.md` were used as leads and spot-checked against source; citations point at source wherever a claim was re-verified, and at the knowledge-transfer file where a run-time fact comes only from parsed notebook output reported there. No result numbers appear here. Nothing was executed.

**Folder ↔ name**

| Folder (`experiments/…`) | Paper-facing name |
|---|---|
| `Baseline` | Baseline |
| `exp1_distance_pre_softmax_decay` | Distance Decay - Pre Softmax |
| `exp1_distance_post_softmax` | Distance Decay - Post Softmax |
| `exp2_full_paper` | Label, Order, and Distance |
| `exp3_label_only` | Label only (excluding Temporal Embedding) |
| `E-96-3b-Label-Temporal-Controlled` | Label with Temporal Embedding |
| `exp5_label_order` | Label + Order - Pre Attention |
| `exp5b_label_order_clean_delta_MV` | Label + Order (Decoupled Value Delta) |
| `exp6_lod_post` | Full LOD (Distance Post-Softmax) |
| `exp6_lod_pre` | Full LOD (Distance Pre-Softmax) |
| `Formula-A-pos` | Delta Ordering in Positional (Legendre) Space |
| `formula-A-sem` | Delta Ordering Semantic Space |
| `Formula-B-pos` | Normalized Delta Ordering in Positional (Legendre) Space |
| `Formula-B-sem` | Normalized Delta Ordering in Semantic Space |
| `Baseline-Matched-Full` (added 2026-12-12) | Paper-facing name: TBD (folder `Baseline-Matched-Full`) |

**Update 2026-12-12:** the matched control `Baseline-Matched-Full` (commit `8d1db0f`) was added to §1, §2, §3, §5, §6 and §8 below; source: `dossiers/Baseline-Matched-Full.md`. Elsewhere "Baseline" still means the historical `experiments/Baseline`.

Path shorthand: `<folder>/m/` = `experiments/<folder>/models/`.

---

## 1. Primitives present in code vs what the name claims

"L" = a Legendre label tensor added to the embedding. "O" = any term described as ordering. "D" = any |i−j| distance weighting. "PE" = sinusoidal positional embedding. Role is inferred from code content only (what is added or removed relative to the others), not from documented motivation.

| Experiment | Role (from code) | L in code | O in code | D in code | PE | Name claims | Name vs code |
|---|---|---|---|---|---|---|---|
| Baseline | control | NOT ESTABLISHED FROM CODEBASE (model code ran from Drive `Informer2020/`, absent from repo; `Baseline/baseline_phase1.sh:9,26`) | NOT ESTABLISHED | NOT ESTABLISHED | NOT ESTABLISHED (the candidate reference `00073ab` adds PE; `dossiers/Baseline.md` §B) | none | — |
| Distance Decay - Pre Softmax | ablation (D only) | no | no | **yes**: logits × α in all three attentions, `exp1_distance_pre_softmax_decay/m/attn.py:28-35`; `m/model.py:31,50,52` | **removed** (`m/embed.py:109`; built unused `:101`) | D | matches for D; additionally removes PE (not in name). α actually applied per run NOT ESTABLISHED (no committed runner passes a usable `decay_a`, `shared_environment.md` §4.1) |
| Distance Decay - Post Softmax | ablation (D only) | no | no | **yes**: probabilities × α, no renormalization, `exp1_distance_post_softmax/m/attn.py:34-43`; same `model.py` (byte-identical to Pre) | **removed** (same `embed.py`, md5 08c40203) | D | matches for D; removes PE. The "alpha0.5" phase-2 runs execute α = 1.0 per repo code: `sed` patches only the `attn.py` default (`exp1_remaining_ball.sh:32`), but `m/model.py:31,50,52` passes `decay_a=decay_a` explicitly from `Informer.__init__` (default 1.0, `:16`) |
| Label, Order, and Distance | combined (embedding-level) | yes, 5000-point sliced table (`exp2_full_paper/m/legendre_embedding.py:31,52,94`) | merged with D: Σ_{j≠i} α_ij w_ij (P_i − P_j)/√512 on **P** (`m/distance_operator.py:43-75`; `m/embed.py:155-159`) | merged with O, **embedding operator only**; attention unchanged (`m/attn.py` = reference 9705590c) | removed (`m/embed.py:159`) | L, O, D | O and D are one fixed, content-free table; no attention-level distance; no separate Order term |
| Label only (excluding Temporal Embedding) | ablation (L only) | yes, sliced table (`exp3_label_only/m/embed.py:131`) | no | no | removed (`m/embed.py:134`) | L, no T | matches (T module built but never called, `m/embed.py:102`) |
| Label with Temporal Embedding | ablation (L + T) | yes, sliced table (`E-96-3b-…/m/embed.py:136`) | no | no | removed (not built, `m/embed.py:119-120`) | L + T | matches |
| Label + Order - Pre Attention | ablation (L + O) | yes, sliced table | O_i = (L/(L−1))(P_i − P̄)/√512 on **P**, added pre-attention (`exp5_label_order/m/ordering_operator.py:39-50`; `m/embed.py:145-151`) | no | removed (`m/embed.py:151`) | L, O pre-attention | O is an affine copy of P (no directional information); "pre attention" = added to the input sum, which matches |
| Label + Order (Decoupled Value Delta) | alternative formulation of O | yes, sliced table, Q/K stream only (`exp5b_…/m/embed.py:153`) | δ_i = X_i − X_{i−1} on the **value embedding**, routed into encoder self-attn V only (`m/embed.py:142-144`; `m/attn.py:229-230`; `m/encoder.py:82-88`) | no | removed (built unused `m/embed.py:100`) | L, O (V delta) | matches; decoder has no O (`m/model.py:25-26`) |
| Full LOD (Distance Post-Softmax) | combined (attention-level) | yes, **per-length** grid (`exp6_lod_post/m/legendre_embedding.py:15-27`) | δ of value embedding into enc self-attn **and dec self-attn** V (`m/embed.py:112-113`; `m/decoder.py:21-25`) | post-softmax α; enc self and cross at `--decay_a`, **dec self fixed at 1.0** (`m/model.py:32-33,52,54-55`; `m/attn.py:11,46`) | removed (not built) | L, O, D | all three present; the α sweep does not reach decoder self-attention (contradicts `README-E6-POST.md:687` per `dossiers/exp6_lod_post.md:160`) |
| Full LOD (Distance Pre-Softmax) | combined (attention-level) | yes, per-length grid | same δ routing, plus dropout on δ (`exp6_lod_pre/m/embed.py:128`) | pre-softmax logits × α; dec self fixed at 1.0 (`m/model.py:52`; `m/attn.py:37`) | removed | L, O, D | same caveat as Post |
| Delta Ordering in Positional (Legendre) Space | alternative formulation of O | yes, sliced table (`Formula-A-pos/m/embed.py:167,183`) | (P_i − P_{i−1})/(p̄+ε), δ_0 = 0, fixed table (`m/embed.py:171-181`) | no | removed | O (delta, positional) | code is L + O (raw P also added) |
| Delta Ordering Semantic Space | alternative formulation of O | **no** | V_i − V_{i−1}, Δ_0 = V_0, unnormalized (`formula-A-sem/m/embed.py:248-250,267`) | no | removed | O (delta, semantic) | matches; class banner says "Delta Ordering in Positional Space" and `pe_mode` is `delta_pos` (`m/embed.py:150-152`; `m/model.py:28`) although it computes from V |
| Normalized Delta Ordering in Positional (Legendre) Space | alternative formulation of O | yes, sliced table | (μ_P − P_i)/(p̄+ε) (`Formula-B-pos/m/embed.py:209-220`) | no | removed | O (normalized delta, positional) | **no delta is computed**: mean-deviation, an affine reparameterization of P |
| Normalized Delta Ordering in Semantic Space | alternative formulation of O | **no** | (μ_V − V_i)/(x̄+ε) (`Formula-B-sem/m/embed.py:260-269`) | no | removed | O (normalized delta, semantic) | **no delta**; permutation-equivariant in V, so it adds no order information (docstring claim at `m/embed.py:204-205` is false) |
| Baseline-Matched-Full (added 2026-12-12) | matched control (vanilla Informer) | no | no | no | **kept** (`Baseline-Matched-Full/m/embed.py:106-107`; files = `00073ab` except `**kwargs` in `m/model.py:16,89`) | none | — |

## 2. Run configuration per experiment

All values are from `config_matrix.md` §1 (script lines `[S]` and printed Namespaces `[N]`), spot-checked at the lines quoted. "Seeds" are `--des` labels only; nothing is seeded (`shared_environment.md` §6; documented in `formula-A-sem/formula-A-sem-ph2.sh:34-35`).

| Experiment | Attention (enc self / dec self / cross) | seq_len / label_len | Phase 1: horizons × seed labels | Phase 2: horizons × seed labels | Other swept values | Runner key set (date) |
|---|---|---|---|---|---|---|
| Baseline | **ProbSparse** (`--attn prob`, `Baseline/baseline_phase1.sh:61`; cross-attention implementation NOT ESTABLISHED) | ph1 96/48; ph2 **96/48 (pl 24, 48), 168/168 (pl 96, 192), 336/336 (pl 336, 720)** (`baseline_phase2.sh:56-66,76-77`) | 96, 192 × {2021} | 24, 48, 96, 192, 336 × {2021, 2022, 2023}; 720 × {2021} only (720/2022 interrupted, 720/2023 not run) | — | V0 (May 16, separate folder) |
| Distance Decay - Pre Softmax | Full / Full / Full (`--attn full`) | 96/48 both phases | 96, 192 × {2021} | 48, 96, 192, 336 × {2021, 2022, 2023} | α labels 0.5/1.0/2.0 (ph1), 1.0 (ph2); effective α NOT ESTABLISHED | V0 (Apr 5) |
| Distance Decay - Post Softmax | Full / Full / Full | 96/48 | 96, 192 × {2021} | 48, 96, 192, 336 × 3 (α label 1.0); "α0.5" rerun 192, 336 × {2023} | α labels; α0.5 rerun executes α = 1.0 per repo code | V0 (Apr 5); rerun V1 (May 16) |
| Label, Order, and Distance | Full / Full / Full | 96/48 | 96, 192 × {2021} | 48, 96, 192 × 3 | a = 1.0 printed (ph1, `exp2.ipynb` cell 5); ph2 NOT ESTABLISHED | V0 |
| Label only (excluding Temporal Embedding) | Full / Full / Full | 96/48 | 96, 192 × {2021} | **none** | — | V0 |
| Label with Temporal Embedding | Full / Full / Full | 96/48 | 96, 192 × {2021} | 48, 96, 192, 336 × 3 | — | V0 |
| Label + Order - Pre Attention | Full / Full / Full | 96/48 | 96, 192 × {2021} | 48, 96, 192 × 3 | — | V0 |
| Label + Order (Decoupled Value Delta) | Full / Full / Full | 96/48 | 96, 192 × {2021} | **none** | — | V0 |
| Full LOD (Distance Post-Softmax) | Full / Full / Full | 96/48 (`exp6_lod_post_phase1.sh:143-144`) | 96, 192 × {2021} per α (`:110-113`) | 48, 96, 192, 336 × 3 (`exp6_lod_post_ph2.sh:96-97`) | α ∈ {0.5, 1.0, 2.0} ph1; 0.5 ph2 (`:148`) | V2 (Aug 16) |
| Full LOD (Distance Pre-Softmax) | Full / Full / Full | 96/48 | 96, 192 × {2021} per α | 48, 96, 192, 336 × 3, **twice** (α 2.0 and 0.5; `exp6_lod_pre_phase2_a2.0.sh:98-99,150`) | α ∈ {0.5, 1.0, 2.0} ph1 | V2 (Aug 16) |
| Delta Ordering in Positional (Legendre) Space | Full / Full / Full | 96/48 | 96, 192 × {2021} | 48, 96, 192, 336 × 3 | — | V2 (Aug 5–11) |
| Delta Ordering Semantic Space | Full / Full / Full | 96/48 | 96, 192 × {2021} | 48, 96, 192, 336 × 3 | — | V2 |
| Normalized Delta Ordering in Positional (Legendre) Space | Full / Full / Full | 96/48 | 96, 192 × {2021} | 48, 96, 192, 336 × 3 | — | V2 |
| Normalized Delta Ordering in Semantic Space | Full / Full / Full | 96/48 | 96, 192 × {2021} | 48, 96, 192, 336 × 3 | — | V2 |
| Baseline-Matched-Full (added 2026-12-12) | Full / Full / Full (`Baseline-Matched-Full/m/model.py:26,31,50,52`; Namespace `attn='full'`) | 96/48 (`baseline_matched_full.sh:127-128`) | single phase | 48, 96, 192, 336 × {2021, 2022, 2023} (`baseline_matched_full.sh:51`) | — (`decay_a=1.0`, `pe_mode='vanilla'` printed but inert) | V2 (Dec 7) |

Identical across every printed run of all 14, and of Baseline-Matched-Full (`config_matrix.md` §4): d_model 512, n_heads 8, e_layers 2, d_layers 1, d_ff 2048, dropout 0.05, timeF/h, batch 32, lr 1e-4, 6 epochs, patience 3, distil True, mix True.

## 3. Config-matched baseline and direct comparability

**Update 2026-12-12: a config-matched control now exists — `Baseline-Matched-Full`.** It runs the committed vanilla Informer files (md5-logged at run time; byte-identical to `00073ab` except `**kwargs` in `model.py`) with `--attn full` and 96/48 (`baseline_matched_full.sh:126-128`) through the shared runner. Its 12 printed Namespaces equal every ablation's printed Namespace apart from `pred_len`/`des` and the ablation's own `decay_a`/`pe_mode` knob (key-by-key check, `dossiers/Baseline-Matched-Full.md` §F). Caveats that remain for every pair: (i) the control **keeps** the sinusoidal PE while all 13 ablations remove it (§1), so control-vs-ablation = mechanism + PE removal; (ii) for the V0 ablations the runner code that ran is NOT ESTABLISHED (§5 last bullet); (iii) unseeded, 3 replicates per horizon.

Historical statement (still true of `experiments/Baseline`): the historical Baseline is not config-matched to any experiment. Every non-Baseline experiment uses `--attn full`; the Baseline uses `--attn prob` (`baseline_phase1.sh:61`, `baseline_phase2.sh:75`), changes context length in phase 2 (`baseline_phase2.sh:56-66`), and ran a model tree that is not in the repo. A vanilla-PE path under full attention exists in code (`pe_mode='vanilla'` → `DataEmbedding` with sinusoidal PE in each Formula `model.py:25-27`, e.g. `Formula-A-pos/m/embed.py:100-114`), but no script passes `--pe_mode vanilla` (repo-wide `grep` of `--pe_mode` in `.sh` files returns only the four Formula modes) and, before 2026-12-07, no notebook showed such a run. `Baseline-Matched-Full` now supplies a vanilla-PE full-attention run through its own vanilla model files (it does not pass `--pe_mode`; the printed default `'vanilla'` is inert there).

In the column "Config-matched baseline?", "yes (BMF)" = `Baseline-Matched-Full`, configuration-matched per the paragraph above; the suffix gives the horizon overlap and runner caveat. The historical Baseline is config-matched to none.

| Experiment | Config-matched baseline? | Directly comparable to (code-level single factor, see the family matrices) | Not comparable to, and why |
|---|---|---|---|
| Baseline | n/a | none | everything: code absent; ProbSparse vs Full; ph2 context 168/336; horizons 24/720 exist only here |
| Baseline-Matched-Full (added 2026-12-12) | n/a (it is the control) | every ablation at matching horizons, as a vanilla reference (not single-factor: each ablation also removes PE) | historical Baseline (attention type, context length, unknown code) |
| Distance Decay - Pre Softmax | yes (BMF); ph2 48–336 × 3; V0 runner | Distance Decay - Post Softmax (only `attn.py` differs, `distance_family.md` §1; placement bundles normalization) | any L/O experiment: these remove PE without adding L; no "PE removed, no D" control exists; Full LOD: different D wiring (dec self α = CLI here vs fixed 1.0 there) plus L, O |
| Distance Decay - Post Softmax | yes (BMF); ph2 48–336 × 3; V0 runner (α0.5 rerun V1) | Distance Decay - Pre Softmax | same as Pre |
| Label, Order, and Distance | yes (BMF); ph2 48–192 × 3; V0 runner | Label with Temporal Embedding (+ fixed O_D table); Label + Order - Pre Attention (operator swap; matching ph2 grid) | Full LOD (≥10 factors, `lod_matrix.md` §7.10); Distance Decay (D is attention-level there) |
| Label only (excluding Temporal Embedding) | yes (BMF); ph1 only, 96/192 × {2021}; V0 runner | Label with Temporal Embedding (+T) | everything else (≥2 factors); phase 1 only |
| Label with Temporal Embedding | yes (BMF); ph2 48–336 × 3; V0 runner | Label only; Label, Order, and Distance; Label + Order - Pre Attention; Label + Order (Decoupled Value Delta); in code also Delta Ordering in Positional (Legendre) Space and Normalized Delta Ordering in Positional (Legendre) Space (each = X+T+P + one fixed table on the same P values), but across runner versions (V0 vs V2) | Full LOD (different Label grid + O + D) |
| Label + Order - Pre Attention | yes (BMF); ph2 48–192 × 3; V0 runner | Label with Temporal Embedding; Label, Order, and Distance | Label + Order (Decoupled Value Delta) (≥8 factors, `lod_matrix.md` §7.6); Normalized Delta Ordering in Positional (Legendre) Space is the same term family with a different coefficient, but cross-runner |
| Label + Order (Decoupled Value Delta) | yes (BMF); ph1 only, 96/192 × {2021}; V0 runner | Label with Temporal Embedding (encoder V ← δ) | Full LOD pre/post (3–4 factors); Label + Order - Pre Attention (≥8) |
| Full LOD (Distance Post-Softmax) | yes (BMF); ph2 48–336 × 3; V2 runner | within-folder α sweep only (same code; dec self fixed at 1.0) | Full LOD (Distance Pre-Softmax) (2 factors); Label + Order (Decoupled Value Delta) (3); Label, Order, and Distance (≥10) |
| Full LOD (Distance Pre-Softmax) | yes (BMF); ph2 48–336 × 3; V2 runner | within-folder α sweep only | as Post |
| Delta Ordering in Positional (Legendre) Space | yes (BMF); ph2 48–336 × 3; V2 runner | Normalized Delta Ordering in Positional (Legendre) Space (operator only); Label with Temporal Embedding in code (cross-runner) | Delta Ordering Semantic Space (4 factors) |
| Delta Ordering Semantic Space | yes (BMF); ph2 48–336 × 3; V2 runner | none single-factor | Delta Ordering in Positional (Legendre) Space (4); Normalized Delta Ordering in Semantic Space (2) |
| Normalized Delta Ordering in Positional (Legendre) Space | yes (BMF); ph2 48–336 × 3; V2 runner | Delta Ordering in Positional (Legendre) Space; Label with Temporal Embedding in code (cross-runner) | Normalized Delta Ordering in Semantic Space (2) |
| Normalized Delta Ordering in Semantic Space | yes (BMF); ph2 48–336 × 3; V2 runner | none single-factor | Normalized Delta Ordering in Positional (Legendre) Space (2); Delta Ordering Semantic Space (2) |

## 4. Most informative comparisons

Ranked by how few code factors differ and how much run overlap exists. All are unseeded; none has a known noise floor.

1. **Label + Order - Pre Attention vs Label, Order, and Distance.** Same `model/attn/encoder/decoder` and the same `legendre_embedding.py` (ffad6f01); only the order operator's pair weights differ (`exp5_label_order/m/ordering_operator.py:50` vs `exp2_full_paper/m/distance_operator.py:47,59,62`). Same runner key set, and the phase-2 grids match exactly ({48, 96, 192} × 3). Caveat: both terms are fixed tables of P, and Phase-2 α of Label, Order, and Distance is NOT ESTABLISHED.
2. **Delta Ordering in Positional (Legendre) Space vs Normalized Delta Ordering in Positional (Legendre) Space.** One operator line differs (`Formula-A-pos/m/embed.py:172-173` vs `Formula-B-pos/m/embed.py:209-212`); same runner, same dates, same full grid ({96, 192} ph1; {48, 96, 192, 336} × 3 ph2).
3. **Label with Temporal Embedding vs Label + Order - Pre Attention** and **vs Label, Order, and Distance.** Single added term each (`lod_matrix.md` §7.2, §7.3); same runner key set; phase-2 overlap {48, 96, 192} × 3.
4. **Label only vs Label with Temporal Embedding.** Single factor (+T), same runner and date; only 2 Label-only runs exist (pred 96, 192).
5. **Label with Temporal Embedding vs Label + Order (Decoupled Value Delta).** One mechanism (encoder V ← δ, `exp5b_…/m/attn.py:229-230`); only phase-1 single runs on the δ side.
6. **Distance Decay - Pre Softmax vs Post Softmax.** One code block moves (`distance_family.md` §2); bundles normalization; effective α of every run NOT ESTABLISHED.
7. **Full LOD α sweeps (within each folder).** Same code, α from CLI (Namespace shows it); caveat: decoder self-attention stays at 1.0.

## 5. Not directly comparable (with reasons)

- **Baseline vs any experiment:** model code absent from the repo (`dossiers/Baseline.md` §A); ProbSparse vs Full attention; phase-2 context 168/168 and 336/336 vs 96/48; horizons 24 and 720 only in Baseline; PE presence in the executed Baseline is NOT ESTABLISHED. (Use `Baseline-Matched-Full` instead, added 2026-12-12.)
- **Baseline-Matched-Full vs any ablation (added 2026-12-12):** configuration-matched, but not a single-factor comparison for any mechanism: the control keeps sinusoidal PE (`Baseline-Matched-Full/m/embed.py:106-107`) while every ablation removes it (§1). Against V0 ablations it is additionally runner-confounded (see the "Any V0 (Apr 5) experiment vs any V2" bullet below: the Apr-5 runner is NOT ESTABLISHED).
- **Full LOD (Pre) vs Full LOD (Post):** placement and δ dropout differ (`exp6_lod_pre/m/embed.py:128` vs `exp6_lod_post/m/embed.py:127`); concurrent Drive runs (`full_lod_family.md` §1).
- **Label + Order (Decoupled Value Delta) vs Full LOD:** Legendre grid changes (5000-table vs per-length) and decoder δ is added, in addition to distance (`lod_matrix.md` §7.7).
- **Label + Order - Pre Attention vs Label + Order (Decoupled Value Delta):** different operator, tensor, injection site, decoder treatment, scaling and dropout.
- **Label, Order, and Distance vs Full LOD:** each primitive implemented differently (`lod_matrix.md` §8).
- **Positional vs semantic Formula variants:** the Label P is present only in the positional variants (`Formula-A-pos/m/embed.py:183`, `Formula-B-pos/m/embed.py:239` vs `formula-A-sem/m/embed.py:267`, `Formula-B-sem/m/embed.py:288`), plus boundary/normalization differences for A.
- **Distance Decay vs Full LOD:** Distance Decay applies `--decay_a` to all three attentions (`exp1_…/m/model.py:31,50,52`), Full LOD to two (`exp6_lod_post/m/model.py:52`); Full LOD adds L and O.
- **Any V0 (Apr 5) experiment vs any V2 (Aug) experiment:** the shared runner, data loader and training loop that ran on Apr 5 are NOT ESTABLISHED FROM CODEBASE (`shared_environment.md` §5, §18.1), so even code-level single-factor pairs across runner versions (e.g. Label with Temporal Embedding vs either positional Formula variant) are environment-confounded.

## 6. Cross-cutting implementation patterns

| Pattern | Evidence | Consequence |
|---|---|---|
| **Copy mechanism.** Each script copies its `models/*.py` over `Informer2020-original/models/` and runs the shared `main_informer.py`; some also copy `legendre_embedding.py` to the runner root; some finish with `git checkout ./models/`, which cannot remove untracked copies | `exp6_lod_post_phase1.sh:86-91,95-96,186,188`; `exp2_full_paper/exp2_phase1.sh:55,146`; `shared_environment.md` §12 | the executed model = copied files + whatever shared files were on Drive; leftovers (`distance_operator.py`, `ordering_operator.py`, `test_attn.py`) persist but are imported by no other experiment (`shared_environment.md` §13) |
| **Unseeded runs** | no `--seed` arg in `Informer2020-original/main_informer.py` (args at `:9-67`); no seeding calls (`shared_environment.md` §6); script comment `formula-A-sem/formula-A-sem-ph2.sh:34-35` | "seed 2021/2022/2023" are labels; repeats are unpaired restarts; no comparison across experiments is seed-matched |
| **Runner-version drift** | Namespace key sets V0/V1/V2 (`shared_environment.md` §5); `Informer2020-original/exp/exp_informer.py:54-55` passes `pe_mode=` and `decay_a=` keywords | with the current runner only the two Full LOD models (and, since 2026-12-07, the `Baseline-Matched-Full` model, via `**kwargs` at `Baseline-Matched-Full/m/model.py:16`) can be constructed: Label/Order models (`exp2_full_paper/m/model.py:12-16`) reject both keywords; Formula models reject `decay_a` (`Formula-A-pos/m/model.py:13-18`); Distance Decay models reject `pe_mode` (`exp1_distance_pre_softmax_decay/m/model.py:12-16`) |
| **Script ↔ run drift** | repo scripts for Distance Decay - Pre Softmax, Label only, Label with Temporal Embedding, Label, Order, and Distance were committed after the runs and contradict the printed runs (`config_matrix.md` §5.1-§5.3); several executed scripts are missing (`shared_environment.md` §14) | the executed CLI for those runs is known only from printed Namespaces |
| **Baseline attention / seq_len mismatch** | `Baseline/baseline_phase1.sh:61`, `baseline_phase2.sh:56-66,75-77` vs `--attn full`, 96/48 in all 13 others (e.g. `exp6_lod_post_phase1.sh:142-144`) | the historical Baseline is not a config-matched control; since 2026-12-07 `Baseline-Matched-Full` is (`baseline_matched_full.sh:126-128`; `dossiers/Baseline-Matched-Full.md` §F) |
| **Shared hash clusters** | `_manifest.md` §5: `model/attn/encoder/decoder` identical across Label, Order, and Distance; Label only; Label with Temporal Embedding; Label + Order - Pre Attention; `embed/model/encoder/decoder` identical between the two Distance Decay folders; `attn/encoder/decoder` identical between the two semantic Formula folders; `legendre_embedding.py` 1edee49d shared by Label only and both positional Formula folders (and the on-disk runner); ffad6f01 shared by Label, Order, and Distance and Label + Order - Pre Attention | these clusters are what make the single-factor pairs single-factor; the Full LOD Legendre files (4ff24932 / 4a500989) are a different algorithm, not a copy |
| **Cross-attention \|i−j\| on misaligned indices** | `exp1_distance_pre_softmax_decay/m/attn.py:28-32` with cross-attention built at `m/model.py:52`; `exp6_lod_post/m/attn.py:38-43` with `m/model.py:54-55`; queries index decoder positions [0, 48+pred_len), keys index the distilled encoder output of length 48 (`m/encoder.py:16`, MaxPool stride 2, distil True) | the distance prior in cross-attention does not correspond to time distance; encoder layer 2 also measures \|i−j\| at half resolution |
| **Decoder self-attention α inconsistency** | Distance Decay passes `decay_a` to decoder self-attention (`exp1_…/m/model.py:50`); Full LOD does not (`exp6_lod_post/m/model.py:52`, default `m/attn.py:11`) | "the same α" means different things across the two families |
| **α plumbing failures** | Distance Decay: no committed runner delivers a usable `decay_a` and the `sed` on `attn.py` is overridden by the explicit argument (`exp1_distance_post_softmax/m/model.py:16,31,50,52`; `exp1_remaining_ball.sh:32`); Label, Order, and Distance: a = 1.0 hard-coded (`exp2_full_paper/m/embed.py:122`) and only `sed`-patchable | α labels in `--des` are not proof of the α executed, except for Full LOD (Namespace prints `decay_a`, `config_matrix.md` §1) |
| **Fixed / non-learnable label and order terms** | Legendre P is a buffer (`exp3_label_only/m/legendre_embedding.py:35`) or parameter-free recomputation (`exp6_lod_post/m/legendre_embedding.py:4-32`); the order terms of Label, Order, and Distance, Label + Order - Pre Attention, and both positional Formula variants are functions of P only (`exp2_full_paper/m/embed.py:155`, `exp5_label_order/m/embed.py:145`, `Formula-A-pos/m/embed.py:171-181`, `Formula-B-pos/m/embed.py:206-220`); α is a constant in every attention variant | no experiment introduces a learnable parameter; four "order" variants are constant tables per L; data-dependent order exists only in Label + Order (Decoupled Value Delta), both Full LOD, and both semantic Formula variants (the Normalized semantic one being permutation-equivariant) |
| **Sinusoidal PE removed everywhere except (possibly) Baseline** | `exp1_…/m/embed.py:109`; LOD and Formula embeddings (`lod_matrix.md` §1; `formula_matrix.md` §2) | every comparison against the Baseline also confounds PE removal; this holds for `Baseline-Matched-Full` too, which provably keeps PE (`Baseline-Matched-Full/m/embed.py:106-107`) |
| **Unused modules built** | PE built but not added: `exp2_full_paper/m/embed.py:102`, `exp3_label_only/m/embed.py:101`, `exp5_label_order/m/embed.py:99`, `exp5b_…/m/embed.py:100,170`, `exp1_…/m/embed.py:101`; T Linear built but not called: `exp3_label_only/m/embed.py:102` | no forward effect; worth knowing when reading `state_dict`s or parameter counts |
| **Decoder zero placeholders vs value-space deltas** | decoder input = 48 real steps + zeros (`Informer2020-original/exp/exp_informer.py:269-273`); k=3 circular conv (`exp6_lod_post/m/embed.py:31-32`) | δ/Δ of the value embedding is 0 over the interior of the forecast segment (Full LOD decoder V, Delta Ordering Semantic Space decoder embedding); placeholder rows are identical before T in Normalized Delta Ordering in Semantic Space |
| **Two Legendre variants** | 5000-point table sliced `[:L]` (e.g. `exp3_label_only/m/legendre_embedding.py:51,88`) vs per-length recurrence (`exp6_lod_post/m/legendre_embedding.py:15-27`) | the 5000-table covers only x ∈ [−1, −0.962] for L = 96; Full LOD's Label is a different tensor from every other Label experiment |
| **Concurrent Drive runs** | Full LOD pre/post ran concurrently on 16 Aug (`full_lod_family.md` §1); Formula positional/semantic delta phase-2 runs overlapped on 5 Aug (`dossiers/formula-A-sem.md:207-208`, `dossiers/Formula-A-pos.md:184`); timelines come from notebook timestamps and were not re-verified in this pass | possible cross-contamination of `models/` is NOT ESTABLISHED either way |

## 7. Contradictions found between knowledge-transfer files and code

| File / claim | Code finding |
|---|---|
| `label_order_family.md` §3 (and originally `dossiers/exp5_label_order.md:192,293`, since annotated by a verifier as resolved): whether Label + Order - Pre Attention vs Label with Temporal Embedding is single-factor is "NOT ESTABLISHED" | Resolved, consistent with the verifier note: the Legendre files are semantically identical (a7f59f00 = 1edee49d + 2 trailing lines; ffad6f01 differs from 1edee49d only in comments and unused methods) and `model/attn/encoder/decoder` are byte-identical; the only forward change is + O/√512 (`lod_matrix.md` §7.3) |
| (none found) Every other spot-checked cell in `config_matrix.md`, `label_family.md`, `full_lod_family.md`, `distance_family.md`, `formula_A.md`, `formula_B.md` agreed with source at the cited lines | — |

Documentation-vs-code contradictions (READMEs/docstrings, already noted in dossiers and confirmed here): `Formula-B-sem/m/embed.py:204-205` (false order-sensitivity claim); `formula-A-sem/m/embed.py:150-152` (banner says positional space); the Full LOD READMEs claim α reaches all attention layers (`dossiers/exp6_lod_post.md:160`, `dossiers/exp6_lod_pre.md:196`), contradicted by `exp6_lod_*/m/model.py:52`.

## 8. NOT ESTABLISHED FROM CODEBASE

- Historical Baseline model code, PE presence, cross-attention type. (Not applicable to `Baseline-Matched-Full`, whose executed model files are md5-proven.)
- For `Baseline-Matched-Full`: byte-identity with upstream Informer, and identity of the Drive runner with the committed runner (`dossiers/Baseline-Matched-Full.md` §J).
- The runner used by all Apr-5 runs and the exact runner for May 16 and Aug 5.
- Effective α for both Distance Decay experiments and for phase 2 of Label, Order, and Distance.
- The executed script contents listed in `shared_environment.md` §18.3.
- Whether concurrent Drive copies affected any run.
- Run-to-run noise floor (no seeding).
