# Verification log — set 1 (Baseline, exp1_pre, exp1_post, exp2, exp3, exp3b, exp5 + distance_family, label_family, config_matrix rows)

Verifier method: read every cited source line with `sed -n`/`cat -n`; `diff`/`md5` for file-identity claims; `git log`/`git show`/`git diff`/`git grep` (read-only) for history claims; notebooks parsed with `python3 -I` (iterating code cells, reading `outputs[].text`, pairing each `mse:` line with the preceding `>>>>>>>testing :` line, and collecting `Namespace(` lines). Every mean / std / range was recomputed in Python (and with `decimal.Decimal` where the doc claims exact decimal arithmetic). No notebook, script or training was run. Only files under `knowledge_transfer/` were edited.

## Summary counts

| Verdict | Count |
|---|---|
| CONFIRMED | 167 (one of them, exp1_post C3, also received a provenance clarification) |
| CORRECTED | 11 |
| UNVERIFIABLE (kept as NOT ESTABLISHED, no change needed) | 6 |
| **Total rows in full log** | **184** |

File short names used in the log: `Baseline.md`, `exp1_pre.md` = `dossiers/exp1_distance_pre_softmax_decay.md`, `exp1_post.md` = `dossiers/exp1_distance_post_softmax.md`, `exp2.md` = `dossiers/exp2_full_paper.md`, `exp3.md` = `dossiers/exp3_label_only.md`, `exp3b.md` = `dossiers/E-96-3b-Label-Temporal-Controlled.md`, `exp5.md` = `dossiers/exp5_label_order.md`, `distance_family.md`/`label_family.md` = `comparisons/…`, `config_matrix.md` (rows for these 7 experiments only).

No correction changed a reported MSE/MAE value, a mean, a formula, or a cross-agent conclusion; all 11 corrections are citation/wording/count fixes (line endings, diff hunk counts, positional-arg count 20→21, a wrongly listed CLI flag, a README citation, a header description, one omitted provenance note, and one "not established" that is in fact establishable).

Result numbers: every MSE/MAE listed in §I of the 7 dossiers (18 Baseline, 18 exp1_pre, 18+2 exp1_post executed, 11 exp2, 2 exp3, 14 exp3b, 11 exp5 = 94 executed values ×2 metrics) was found verbatim in the cited executed code-cell output with the matching run name / pred_len / seed label / alpha label / phase / cell. The 10 exp1_post "alpha0.5" values that exist only in markdown cell 4 are correctly labelled as non-executed in the dossier. All computed means (Baseline 5, exp1_pre 4, exp1_post 4+4, exp2 3, exp3b 4, exp5 3) recompute exactly (to the printed precision). No number in any §I table comes from a README.

## Cross-agent claims (a–i)

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| a | exp1_post "alpha0.5" Phase 2 ran with decay_a=1.0: script `sed`s only the `attn.py` default; `model.py` passes `decay_a=decay_a` explicitly; Namespaces show `decay_a=1.0` | **CONFIRMED** | `exp1_alpha_0.5.sh:30,33` and `exp1_remaining_ball.sh:28,32` (`sed s/decay_a=[0-9.]*/…/g ./models/attn.py`); in `POST/models/attn.py` the pattern matches only `:11` (`:17` is `self.decay_a = decay_a`, `:40` is `** self.decay_a`); `POST/models/model.py:16,31,50,52` (`decay_a=1.0` default, passed explicitly to all three attentions); no `--decay_a` in either script (`:57-86`, `:56-85`). Executed cell 7: 2/2 Namespaces `decay_a=1.0`; pasted markdown cell 4: 11/11 `decay_a=1.0`. Runner at 00073ab/12dddbf passes 21 positional args only (no decay_a) → `Informer` default 1.0 either way. |
| b | April 5 runs' Namespaces lack `decay_a`, so the Phase-1 α sweep's effective α is not established | **CONFIRMED** | 74/74 April Namespaces (exp1_pre 18, exp1_post 18, exp2 11, exp3 2, exp3b 14, exp5 11) contain neither `decay_a` nor `pe_mode` and are identical apart from `pred_len`/`des`; key order `output_attention=False, do_predict=False`. exp1_pre G1 / exp1_post G1 / config_matrix rows 24-27 correctly mark α as NOT ESTABLISHED. |
| c | Baseline attn=prob vs ablations full; Baseline Ph2 sl/ll 168/168 (pl 96/192), 336/336 (pl 336/720) | **CONFIRMED** | Baseline nb cells 4-5: 19/19 Namespaces `attn='prob'`; run names `atprob`; Namespaces: `seq_len=168,label_len=168` ×3 for pl96 and ×3 for pl192; `336/336` ×3 pl336, ×2 pl720 (one interrupted); `96/48` for pl24/48 and phase 1. All 74 April ablation Namespaces `attn='full'`. Script: `baseline_phase2.sh:56-66,75-77`. |
| d | No RNG seeding anywhere in `Informer2020-original` | **CONFIRMED** | `grep -rnE "manual_seed\|np\.random\.seed\|random\.seed\|seed" --include='*.py' Informer2020-original` → no match; `git grep -i seed 00073ab -- 'Informer2020-original/*.py'` → no match; no `--seed` in `main_informer.py`. Also no `manual_seed`/`random.seed` in the 7 experiments' `.py`/`.sh`. |
| e | exp3/exp3b scripts pass `--distil --mix` (store_false) yet Namespaces show `distil=True, mix=True` | **CONFIRMED** | `exp3_phase1.sh:128,133`; `exp3b_phase1.sh:143,146`; `exp3b_phase2.sh:137,140`; `main_informer.py:35,43` `action='store_false'`; exp3 2/2 and exp3b 14/14 Namespaces `distil=True … mix=True`; run names `dtTrue_mxTrue`. |
| f | Legendre table P[n,k]=L_k(2n/(max_len−1)−1)/√d_model over max_len=5000, sliced to first L rows; x∈[−1,−0.961992] for L=96 (exp2/exp3/exp3b/exp5) | **CONFIRMED** | exp3/exp3b `legendre_embedding.py:32` (built with `max_len`), `:51` positions, `:54-59` `P[:, k] = L_k(positions)` (rows = position, columns = degree k), `:65-66` `/ math.sqrt(d_model)`, `:35` buffer, `:88` `self.legendre_emb[:seq_len, :]`; exp2/exp5 (ffad6f01) same statements at `:31,52,55-62,69-70,34,94`. Callers pass `max_len=5000, scaling=True` (exp2 `embed.py:114-118`, exp3 `:111-115`, exp3b `:112-116`, exp5 `:110-114`). 2·95/4999−1 = −0.961992; 143→−0.942789; 239→−0.904381; 383→−0.846769. |
| g | exp5 OrderingOperator reduces to P_i − mean_{j≠i}P_j, then scaled by 1/√d_model | **CONFIRMED** | `exp5/models/ordering_operator.py:39-50`: `delta_x = X_i − X_j`, diagonal masked (no-op), `sum(dim=2)/(L−1)` ⇒ (1/(L−1))Σ_{j≠i}(P_i−P_j) = P_i − mean_{j≠i}P_j; input is `legendre_pos` (`embed.py:145`); `/ math.sqrt(value_emb.size(-1))` = /√512 (`embed.py:148`). c_L values 0.0446594/0.0445032/0.0443791 recomputed. |
| h | Current `exp_informer.py` passes `pe_mode`/`decay_a` kwargs that these model.py files reject | **CONFIRMED** | `exp/exp_informer.py:54-55` `pe_mode=getattr(...)`, `decay_a=getattr(...)` keyword args. `exp1_pre`/`exp1_post` `model.py:12-16` end with `device=…, decay_a=1.0` (no `pe_mode`, no `**kwargs`) → TypeError on `pe_mode`. exp2/exp3/exp3b/exp5 `model.py` (28546fe6 = `00073ab` model.py) end at `device=…` (neither kwarg) → TypeError. Current `Informer2020-original/models/model.py:13-18` has `pe_mode` but no `decay_a`/`**kwargs` → TypeError (Baseline G2). |
| i | Git-history claims | **CONFIRMED** (all hashes/dates) | `00073ab` 2026-04-21; `12dddbf` 2026-05-16 (adds `test_attn.py`, `exp1_post_phase2_alpha0.5.sh`, `exp2_phase2_alpha0.5.sh`, rewrites `distance_operator.py`); `8f7ab9f` 2026-05-16 (`exp1_alpha_0.5.sh`, `exp1_remaining_ball.sh`); `663f97e` 2026-08-16 (`exp1_pre_distance.sh`, `exp1_pre_dist_phase2.sh`, `exp2_phase1.sh`, `exp3_phase1.sh`); `095579f` 2026-08-16 (`exp3b_phase1.sh`, `exp3b_phase2.sh`); `7905f5a` 2026-07-28 (`NOTE.md`); `d1e347c` deletes `mse_mae_scores_sorted.txt`; POST `model.py`/`attn.py` only in `00073ab`; no `Informer2020/*`, `exp1_post_phase{1,2}.sh`, `exp2_phase2.sh`, `exp3_label_only.sh`, `exp3b.sh` in any commit. `git diff 00073ab 12dddbf -- distance_operator.py` confirms the [B,L,L,D]→cdist/bmm rewrite. |

## Full log

| File | Location in doc | Claim | Verdict | Evidence | Change |
|---|---|---|---|---|---|
| Baseline.md | A, scripts executed | nb cells 4/5 run `Informer2020/baseline_phase{1,2}.sh`; cell 1 listing shows `baseline_phase1.sh` 5049 B, `setup_dataset.sh` 987 B, no `baseline_phase2.sh` | CONFIRMED | nb cell 1 output; `wc -c` repo files 5049/987 | — |
| Baseline.md | A, model executed | `INFORMER_DIR=$PROJECT_ROOT/Informer2020`; folder not in repo/history | CONFIRMED | `baseline_phase1.sh:9,26`; `baseline_phase2.sh:8,25`; `git log --all -- 'Informer2020/*'` empty | — |
| Baseline.md | A, files differ | Drive main_informer.py 7204 B; repo 7717 B; 00073ab 7327 B with CRLF | CONFIRMED | nb cell 1; `wc -c`; `git show 00073ab:… \| wc -c` = 7327, 114 CR lines | — |
| Baseline.md | A, CLI table | all arg line numbers for the three scripts (attn, seq/label, loops, seeds, hyperparams, des) | CONFIRMED | `baseline_phase1.sh:31-35,55-84`; `baseline_phase2.sh:32-35,56-98`; `run_phase1_baseline.sh:7-8,22,24,27-31,49-78` | — |
| Baseline.md | A, phase-2 context schedule | 96/48 if pl≤48, 168/168 if ≤192, else 336/336; run names & Namespaces confirm | CONFIRMED | `baseline_phase2.sh:56-66`; nb cell 5 run names and Namespaces | — |
| Baseline.md | A, printed defaults | distil/mix True, padding 0, lradj type1, inverse False, etc. in 19 Namespaces | CONFIRMED | nb cells 4-5 Namespace lines | — |
| Baseline.md | A, seed | seed only in des | CONFIRMED | scripts `:31,:35,:83` / `:33,:35,:97` | — |
| Baseline.md | B1 | config of executed model from Namespace | CONFIRMED | nb Namespaces | — |
| Baseline.md | B2 | log strings/dataset sizes consistent with runner; 8449 / 8377 windows | CONFIRMED | `exp_informer.py:97,183-184,213,216,224`; `tools.py:17,36,46`; `data_loader.py:50-51,96`; arithmetic | — |
| Baseline.md | B candidate ref | 00073ab embed DataEmbedding `:96-107` value+PE+temporal; attn.py md5 9705590c unchanged since 00073ab | CONFIRMED | `git show 00073ab:…/embed.py`; md5 of both = 9705590c; `git log` attn.py only 00073ab | — |
| Baseline.md | B candidate ref | encoder ProbAttention(False) mix=False, decoder self ProbAttention(True) mix=mix, cross FullAttention(False) | CONFIRMED | `git show 00073ab:…/model.py:26-53` | — |
| Baseline.md | C ProbSparse | U_part/u formulas, `torch.randint` sampling (:54), M = max − sum/L_K (:59), top-u (:60), scale (:117-119), softmax (:88), mean(V)/cumsum(V) (:72-78); u=25/20/25 | CONFIRMED | `Informer2020-original/models/attn.py:47-125`; ⌈ln96⌉=5, ⌈ln48⌉=4, ⌈ln144⌉=5 | — |
| Baseline.md | C | ProbMask pre-softmax; cross-attn FullAttention :18-36 | CONFIRMED | `utils/masking.py:13-20`; `attn.py:84-86,18-36` | — |
| Baseline.md | D | Baseline attn prob vs all others full; ph2 contexts | CONFIRMED | claim (c) | — |
| Baseline.md | G2 | empty checkpoint/results dirs dated May 16; current model.py lacks decay_a → TypeError | CONFIRMED | `ls -A` → 0 entries each; `model.py:13-18` vs `exp_informer.py:54-55` | — |
| Baseline.md | G3 | phase 2 interrupted in pl720/seed2022 epoch 3; cell 5 execution_count None | CONFIRMED | nb cell 5 tail; 19th Namespace = pl720 seed2022 | — |
| Baseline.md | G4/G5 | `\| tee` exit status; `grep -oP` at :120-122 | CONFIRMED | `baseline_phase1.sh:55-86,120-122` | — |
| Baseline.md | G6 | md cell 6 reformats values, omits pl720 row | CONFIRMED | cell 6 source (no 720 row; `1.2044571638107300`, `0.8473746776580810`) | — |
| Baseline.md | G8 | COLAB_INSTRUCTIONS torch/numpy pins; exact versions unknown | UNVERIFIABLE | only documented recommendation; kept NOT ESTABLISHED | — |
| Baseline.md | I rows 1-18 | 18 MSE/MAE values, run names, sl/ll, phase, seed | CONFIRMED | nb cells 4 (2) and 5 (16) | — |
| Baseline.md | I means | 5 means MSE/MAE | CONFIRMED | recomputed (e.g. pl24 0.5563405454, pl336 1.3798884948) | — |
| Baseline.md | J1-J3 | contents/provenance of Drive `Informer2020/` | UNVERIFIABLE | not in repo; correctly NOT ESTABLISHED | — |
| exp1_pre.md | A | notebook cells 6/9 run the two scripts; scripts in 663f97e (2026-08-16) | CONFIRMED | nb sources; `git log` | — |
| exp1_pre.md | A | copy list `exp1_pre_distance.sh:53-58`, `phase2.sh:56-61` | CONFIRMED | script lines | — |
| exp1_pre.md | A | no stale-module risk (imports `model.py:5-9`, `attn.py:8`) | CONFIRMED | file heads | — |
| exp1_pre.md | A row "files differ" | model.py differs from 00073ab "also in line endings" | **CORRECTED** | both PRE `model.py` and 00073ab `model.py` have CRLF on all 158 lines; `diff` shows only decay_a + trailing-space changes | Reworded: line endings do not differ; trailing whitespace does |
| exp1_pre.md | A | identical to POST except attn.py (md5) | CONFIRMED | md5 08c40203/9a7ce13d/a90d3931/e2173c2e | — |
| exp1_pre.md | B | config from script `:95-131` and Namespace | CONFIRMED | script; nb Namespaces | — |
| exp1_pre.md | B1-B10 | input shapes, embed lines (`embed.py:26-38,85-94,101,102,109,112`), encoder/decoder lines, decay in all 3 attentions, projection, metrics | CONFIRMED | `PRE/models/embed.py`, `encoder.py:5-24,38-54,56-81`, `decoder.py:20-36,48-49`, `model.py:26,31,50,52,65,81`, `exp_informer.py:111-113,192-193,223-224`, `metrics.py:11-15,26-33`, `data_loader.py:61-64` | — |
| exp1_pre.md | C1 code block | line-by-line code (:20-45) | CONFIRMED | `PRE/models/attn.py:19-45` | — |
| exp1_pre.md | C1 formula | s̃=α·s on raw logits, mask after, softmax(scale·s̃), dropout after softmax, then ·V | CONFIRMED | `attn.py:35,38-42,44,45` | — |
| exp1_pre.md | C1 | E=64, scale 1/8; d_keys at `attn.py:147` | CONFIRMED | `attn.py:22,147` | — |
| exp1_pre.md | C1 shapes table | 96×96, 48×48, (48+pl)², (48+pl)×48; masks | CONFIRMED | model.py, encoder MaxPool `:16` | — |
| exp1_pre.md | C1 α table | α values for a∈{0.5,1,2} at d∈{0,1,2,10,47,95,383} | CONFIRMED | recomputed | — |
| exp1_pre.md | C1 | d≥i−47 for forecast queries; ≤1/337≈0.00297 | CONFIRMED | arithmetic | — |
| exp1_pre.md | C2 | PE removed from sum (`embed.py:106-112`); 00073ab line 107 had it | CONFIRMED | diff vs 00073ab embed | — |
| exp1_pre.md | C3 | `decay_a` stored (`attn.py:11,17`); passed explicitly at `model.py:31,50,52,89,107,127,129` | CONFIRMED | file lines | — |
| exp1_pre.md | D | 00073ab md5s (embed f5fccf8a, model 28546fe6, encoder a90d3931, decoder e2173c2e, attn 9705590c) | CONFIRMED | `git show … \| md5` | — |
| exp1_pre.md | D row model.py cosmetic | "model.py uses CRLF line endings and trailing-whitespace differences" | **CORRECTED** | as above | Reworded to "trailing-whitespace only; both CRLF" |
| exp1_pre.md | D rows decoder/encoder vs current | trailing newline; 4-line comment block `encoder.py:40-43` | CONFIRMED | `diff` | — |
| exp1_pre.md | D diff summary | "exactly two hunks" | **CORRECTED** | `diff` prints 3 hunks (11c11, 16a17, 23a25,37) | Changed to "three hunks forming two semantic changes" |
| exp1_pre.md | F | ProbAttention lacks decay_a (`attn.py:53`) → TypeError with attn=prob | CONFIRMED | `attn.py:53`; `model.py:31` | — |
| exp1_pre.md | F | seed only label (`:68,74,128`; `:74,78,133`) | CONFIRMED | script lines | — |
| exp1_pre.md | G1(a) | Drive script 6344 B Apr 5; repo 7214 B | CONFIRMED | nb cell 3 `ls`; `wc -c` | — |
| exp1_pre.md | G1(b) | repo scripts pass `--decay_a` (`:122`, `:127`); Namespaces lack decay_a; order output_attention, do_predict; parse_args (:69) | CONFIRMED | claim (b); `main_informer.py:40-42,69` | — |
| exp1_pre.md | G1(c) | 00073ab exp_informer passes "20 positional arguments" | **CORRECTED** | `git show 00073ab:…/exp_informer.py:33-53` lists 21 args (enc_in…mix, device) | 20 → 21 |
| exp1_pre.md | G1(d) | effective α of Phase 1 NOT ESTABLISHED | CONFIRMED (as unestablished) | claim (b) | — |
| exp1_pre.md | G2 | current runner → TypeError (pe_mode) | CONFIRMED | claim (h) | — |
| exp1_pre.md | G3-G5 | tee masks exit; skip on `STATUS: COMPLETED` (:86-91); mkdir :76; md cell 8 "15 runs" vs printed "12 runs" | CONFIRMED | script; nb cell 8 source; cell 9 output `Total runs: 12` | — |
| exp1_pre.md | G8 | README-E1.md:33,112,127; file deleted in d1e347c | CONFIRMED | README lines; `git show --stat d1e347c` | — |
| exp1_pre.md | I Phase 1 | 6 runs, cell 6, timestamps 07:59–08:15 UTC | CONFIRMED | nb cell 6 | — |
| exp1_pre.md | I Phase 2 | 12 runs, cell 9, 08:28–09:05 UTC | CONFIRMED | nb cell 9 | — |
| exp1_pre.md | I means / ranges | 4 means MSE/MAE, ranges 0.083894/0.028769/0.014760/0.285211 | CONFIRMED | recomputed | — |
| exp1_pre.md | J | executed scripts/runner unknown | UNVERIFIABLE | not in repo | — |
| exp1_post.md | A | notebook 1 scripts absent from repo & history; cell 3 7463 B Apr 5 | CONFIRMED | nb; `git log --all` | — |
| exp1_post.md | A | notebook 2: setup_dataset.sh not in folder; md cell 4 pasted log interrupted in run 11; cell 6 "No such file"; cell 7 2 runs; cell 8 md table | CONFIRMED | nb cells 2,4,6,7,8; `find -name setup_dataset.sh` | — |
| exp1_post.md | A | `exp1_alpha_0.5.sh` ≡ `exp1_post_phase2_alpha0.5.sh` (md5 3ef9c8b1); header `:15-20` matches pasted log | CONFIRMED | md5; header text | — |
| exp1_post.md | A | `cp -r ../experiments/.../models/* ./models/` (`:22,25`) incl. test_attn.py; test_attn imported nowhere | CONFIRMED | script; grep across .py/.sh/.ipynb | — |
| exp1_post.md | B | settings; ProbAttention no decay_a (`attn.py:53`) | CONFIRMED | scripts `:57-86`; Namespaces | — |
| exp1_post.md | C1 code block | `:20-48` line map (mask :26-30, softmax+dropout :34, α :36-40, A*α :43, einsum :45) | CONFIRMED | `POST/models/attn.py:19-50` | — |
| exp1_post.md | C1 formula | Â = α ⊙ Dropout(softmax(scale·s)); no renorm; mask before softmax | CONFIRMED | `attn.py:30,34,43,45` | — |
| exp1_post.md | C1 row-sum table | 0.1608/0.2055/0.2146/0.08418/0.05012 etc. | CONFIRMED | recomputed under uniform P | — |
| exp1_post.md | C1 | ≤0.00297 at i=383; residual path `decoder.py:27-30`; `attn.py:154,177`; `encoder.py:48-50` | CONFIRMED | lines | — |
| exp1_post.md | C3 | sed only rewrites `attn.py:11`; explicit model.py arg overrides; Namespace decay_a=1.0 "in all 12 runs" | CONFIRMED with clarification | claim (a); 11 pasted (markdown) + 2 executed Namespaces | Clarified provenance (11 in markdown cell 4, 2 in executed cell 7) |
| exp1_post.md | C3 | model.py committed 2026-04-21, unchanged | CONFIRMED | `git log` | — |
| exp1_post.md | D | test_attn.py added in 12dddbf with `exp1_post_phase2_alpha0.5.sh` | CONFIRMED | `git show --stat 12dddbf` | — |
| exp1_post.md | D diff summary | "two hunks" | **CORRECTED** | `diff` prints 5 hunks (11c11,16a17,23a25,29a32,33,30a35,44) | Changed to "five hunks forming two semantic changes"; block length 12→10 lines (:35-44) |
| exp1_post.md | E | README.md:4-6, 45-48 | CONFIRMED | README lines | — |
| exp1_post.md | F | no seeding | CONFIRMED | claim (d) | — |
| exp1_post.md | G1 | April Namespaces lack decay_a/pe_mode (cells 6, 11) | CONFIRMED | 18/18 | — |
| exp1_post.md | G3 | README.md:115-118; ALPHA="0.5" `:30` | CONFIRMED | lines | — |
| exp1_post.md | G4 | `git checkout ./models/` `:106`; remaining_ball `:103` note | CONFIRMED | lines | — |
| exp1_post.md | G5 | renames logs (:44-48); renamed both pred192 and pred336 logs | CONFIRMED | cell 7 output ("Renamed old log … pred192 …", "… pred336 …") | — |
| exp1_post.md | G6 | `^mse:` check `:88-95`, resume `:50` | CONFIRMED | lines | — |
| exp1_post.md | G8 | current runner TypeError | CONFIRMED | claim (h) | — |
| exp1_post.md | I.1 | 6 Phase-1 values, cell 6, 09:43–10:01 UTC | CONFIRMED | nb cell 6 | — |
| exp1_post.md | I.2 | 12 Phase-2 values, cell 11, 10:09–10:46 UTC | CONFIRMED | nb cell 11 | — |
| exp1_post.md | I.2 means | 4 means | CONFIRMED | recomputed | — |
| exp1_post.md | I.3 executed | 2 re-run values cell 7 | CONFIRMED | nb2 cell 7 | — |
| exp1_post.md | I.3 pasted | 10 values only in markdown cell 4, correctly flagged as non-executed | CONFIRMED | md cell 4 source (10 testing/mse pairs) | — |
| exp1_post.md | I.3 mixed means | 4 mixed-provenance means | CONFIRMED | recomputed | — |
| exp1_post.md | J | missing scripts, Drive model.py on May 16 | UNVERIFIABLE | not in repo | — |
| exp2.md | A | cell 2 `ls` 7821 B Apr 5; cell 10 runs absent `exp2_phase2.sh`; on-disk phase1 7859 B, 663f97e; header mismatch (`:42-48,67-77`) | CONFIRMED | nb; `wc -c`; `git log`; printed header "Exp2 \| PHASE 1 — EXPLORATION … decay_a = 1.0 (fixed), distance = L1 … Total runs: 2" | — |
| exp2.md | A | `exp2_phase2_alpha0.5.sh` added 12dddbf, never invoked | CONFIRMED | `git log`; nb sources | — |
| exp2.md | A | cp lists `exp2_phase1.sh:55`, `alpha0.5.sh:25` | CONFIRMED | lines | — |
| exp2.md | A version caveat | distance_operator rewritten in 12dddbf; 00073ab [B,L,L,D]; others unchanged since 00073ab | CONFIRMED | `git log`/`git diff` | — |
| exp2.md | B | Namespace (11 runs) no decay_a/pe_mode | CONFIRMED | 11/11 | — |
| exp2.md | B2-B7 | embed.py lines :100,:102,:103,:145,:148,:155-156,:127,:159,:162 | CONFIRMED | `exp2/models/embed.py` | — |
| exp2.md | B8-11 | plain FullAttention; md5 shared | CONFIRMED | md5 | — |
| exp2.md | C1 | Legendre math and cited lines | CONFIRMED | claim (f) | — |
| exp2.md | C2 code/math | α, cdist L1, w=1/(1+d), W=α·w, zero diag, O = X·ΣW − WX | CONFIRMED | `distance_operator.py:40-77` | — |
| exp2.md | C2 | decay_a=1.0 hard-coded `embed.py:122`, l1 `:123` | CONFIRMED | lines | — |
| exp2.md | C2 | Laplacian form (I + L_W/√512)P; no parameters (`:25-28`); 1/√512=0.0441942 | CONFIRMED | code; arithmetic | — |
| exp2.md | C3 bounds | 6.938/7.7353/8.746 → 0.3066/0.3419/0.3865; a=0.5 → 0.8275; a=2 → 0.0933 | CONFIRMED | recomputed | — |
| exp2.md | C4 | old/new versions equivalent for l1; memory 0.60/1.36/3.77/9.66 GB | CONFIRMED | `git diff`; arithmetic (decimal GB) | — |
| exp2.md | D1 | vs exp3b: only forward difference + distance_pos | CONFIRMED | `diff` of embed.py files | — |
| exp2.md | D1 | legendre ffad6f01 extras `:99-130`, `:133-162` | CONFIRMED | file | — |
| exp2.md | E | README-E2 lines 5-12, 137, 164-168, 171-177, 221; NOTE.md:126, 202-224; NOTE.md added 2026-07-28 | CONFIRMED | lines; `git log` (7905f5a) | — |
| exp2.md | F | nondeterminism example 0.8242268562316895 vs 0.8475832939147949; 0.9002336859703064 vs 1.1407545804977417 | CONFIRMED | nb cells 5, 10 | — |
| exp2.md | G1 | Phase-2 printed header text | CONFIRMED | nb cell 10 | — |
| exp2.md | G2 | sed matches only `embed.py:122` | CONFIRMED | `grep -n decay_a embed.py` | — |
| exp2.md | G3 | exp2 scripts don't pass --distil/--mix | CONFIRMED | grep | — |
| exp2.md | G4 | epoch-1 times 47.163…/93.133… (exp2) and 23.909…/35.782… (exp3b) | CONFIRMED | nb outputs | — |
| exp2.md | G7 | `:157` "~1/d_model" vs `:117` "~1" | CONFIRMED | file lines | — |
| exp2.md | G8 | README-DEEP.md 0 bytes | CONFIRMED | `ls -la` | — |
| exp2.md | I | 11 values cells 5/10 | CONFIRMED | nb | — |
| exp2.md | I means/std/range | sums, means, std 0.112127/0.013426/0.15466, ranges | CONFIRMED | recomputed | — |
| exp2.md | J | executed script contents, Phase-2 decay_a | UNVERIFIABLE | not in repo | — |
| exp3.md | A | cell 2 `ls` 8665 B; `exp3_label_only.sh` absent from tree/history; `exp3_phase1.sh` 9543 B, 663f97e; start 12:29:10 | CONFIRMED | nb; `git log --all --name-only` | — |
| exp3.md | A | cp list `:64-70`; md5 statuses | CONFIRMED | script; md5 | — |
| exp3.md | A path | main_informer.py:110, exp_basic.py:9, exp_informer.py:25, model.py:12,23-24, embed.py:111 | CONFIRMED | lines | — |
| exp3.md | B | Namespace; embed lines `:24-36,:83-92,:101,:102,:120-137,:131,:134,:137` | CONFIRMED | `exp3/models/embed.py` | — |
| exp3.md | B | timefeatures `:28-46,149-151`; exp_informer `:76,268-273,112,159` | CONFIRMED | lines | — |
| exp3.md | C1-C2 | Legendre construction lines and slice; x ranges | CONFIRMED | claim (f) | — |
| exp3.md | C3 | E_i = Dropout(Conv(x)+P[i]) | CONFIRMED | `embed.py:130-137` | — |
| exp3.md | C4 | ‖PE‖=16; ‖P_n‖≤1; Markov bound 0.228 for k=3 | CONFIRMED | `embed.py:15-16`; arithmetic | — |
| exp3.md | C5 | Adam `exp_informer.py:108`; temporal unused | CONFIRMED | lines | — |
| exp3.md | D | 00073ab embed 109 lines; diffs vs current INF | CONFIRMED | `git show`; diff | — |
| exp3.md | F | no seed in INF or 00073ab | CONFIRMED | claim (d) | — |
| exp3.md | G1 | header matches `exp3_phase1.sh:43-56`; `--distil :128`, `--mix :133` | CONFIRMED | claim (e) | — |
| exp3.md | G2 | 00073ab exp_informer lines 32-54 positional only; 00073ab main_informer:41 defines decay_a | CONFIRMED | `git show` | — |
| exp3.md | G5 | requirements.txt pins no SciPy; `warnings.filterwarnings` `:19` | CONFIRMED | file | — |
| exp3.md | G6 | 2,560 unused params | CONFIRMED | 4·512+512 | — |
| exp3.md | I | 2 values cell 5; early stop after epoch 4, best epoch 1 | CONFIRMED | nb cell 5 | — |
| exp3.md | J | mtimes 2026-03-20 | CONFIRMED (fact) / content equality UNVERIFIABLE | `ls -la` | — |
| exp3b.md | A | cell 3 `ls` 9272 B; scripts 8413/8609 B in 095579f; start times 12:58:39 / 01:08:24 PM | CONFIRMED | nb; `wc -c`; `git log` | — |
| exp3b.md | A | cp lists `phase1:68-78`, `phase2:64-74`; root copy | CONFIRMED | lines | — |
| exp3b.md | B | Namespace 14 runs; embed lines `:5,:8-24,:27-39,:89-98,:108,:119-120,:135,:136,:139,:142` | CONFIRMED | `E3B/models/embed.py` | — |
| exp3b.md | C1 | Legendre identical; x for L=384 −0.846769 | CONFIRMED | claim (f) | — |
| exp3b.md | D1 | diff vs exp3: only forward change = + temporal | CONFIRMED | `diff` | — |
| exp3b.md | D2 | legendre diff = 2 appended lines `:92-93` | CONFIRMED | `diff` | — |
| exp3b.md | D4 | PYTHONPATH and root copy (`phase1:77-78,119`); python vs python3 | CONFIRMED | lines | — |
| exp3b.md | D4 | "exp3 additionally passes `--target OT --checkpoints --s_layers --loss mse`" | **CORRECTED** | `--target OT` is also passed by exp3b (`phase1:126`, `phase2:120`) | Removed `--target OT` from the list; added citation note |
| exp3b.md | E | README.md:5-21, 23-30, 45; phase2 header `:11-18` | CONFIRMED | lines | — |
| exp3b.md | F | nondeterminism example 0.9265…/0.8822…; 0.8887…/0.9005… | CONFIRMED | nb cells 6, 9 | — |
| exp3b.md | G1 | `--distil`/`--mix` at `phase1:143,146`, `phase2:137,140`; header matches `phase2:39-58` | CONFIRMED | claim (e); nb cell 9 header | — |
| exp3b.md | G2, G4, G5 | seed only in RUN_ID; restore `:169,:171`; `grep -oP :191-192` | CONFIRMED | lines | — |
| exp3b.md | G3 | sys.path[0] = script dir before PYTHONPATH | CONFIRMED | Python semantics | — |
| exp3b.md | I | 14 values cells 6/9 | CONFIRMED | nb | — |
| exp3b.md | I means/std | 4 means, std 0.064321/0.042679/0.008299/0.038292 | CONFIRMED | recomputed | — |
| exp3b.md | I | reference echo text `phase2.sh:207-220` | CONFIRMED | lines | — |
| exp5.md | A | cells 6/9 scripts; copy lists `ph1:64-71`, `ph2:46-53` | CONFIRMED | lines | — |
| exp5.md | A Scripts row | "header comment says 12 runs and mentions 336" | **CORRECTED** | header `ph2.sh:12-13` says "12 (4 pred_len…)" but lists only 48, 96, 192; 336 appears only in reference echo tables `:161-184` | Reworded |
| exp5.md | A | md5 equal to 00073ab for attn/decoder/encoder/model; embed f5fccf8a | CONFIRMED | md5 | — |
| exp5.md | A.1 | runner incompatibility; Namespaces lack decay_a/pe_mode; Apr 5 | CONFIRMED | claims (b), (h) | — |
| exp5.md | A.1 | seed2021 ph1 vs ph2 pred96 0.8518801927566528 vs 0.897158682346344 | CONFIRMED | nb | — |
| exp5.md | B | embed lines `:24-36,83-92,99,100,135,136,139,145,148,151,154`; legendre forward `:74-97` | CONFIRMED | file | — |
| exp5.md | C.1 | Legendre code lines `:52,58-62,69-70,94,97`, grid table | CONFIRMED | claim (f) | — |
| exp5.md | C.1 | "x_i ∈ [-1,1] (README-E5.md:26, docstring …)" | **CORRECTED** | README-E5.md:26 does not state the domain; only the docstring (`legendre_embedding.py:12-13`) does | Citation reworded |
| exp5.md | C.2 | O_i reduction; diag mask no-op; /√512; c_L table; ≈4.5 % | CONFIRMED | claim (g) | — |
| exp5.md | C.2 | memory 576/1296/3600 MiB | CONFIRMED | arithmetic | — |
| exp5.md | D | location table | CONFIRMED | `embed.py` lines | — |
| exp5.md | E | README-E5.md:3-7, 41, 362-367; theory.md:47; ph1.sh:17-19 | CONFIRMED | lines | — |
| exp5.md | F | exp5 vs exp3b single-factor "NOT ESTABLISHED by me" | **CORRECTED** (now established) | legendre numerics identical; forward differs only by `+ordering_pos/√512`; extra unused PE construction; Namespaces identical | Added verifier note; J5 marked resolved |
| exp5.md | G2 | md cell 8 reports ~36-63 s epochs | CONFIRMED | cell 8 source | — |
| exp5.md | G7 | "ph2.sh says 12 runs and mentions 336" | **CORRECTED** | as above | Reworded |
| exp5.md | G7 | md cell 0 mentions 3 alphas / 6 runs | CONFIRMED | cell 0 source | — |
| exp5.md | G8 | theory.md:66-68 0.719 / 0.804 not in outputs; README-E5 per-run table matches to 4 dp | CONFIRMED | theory.md; README-E5.md:232-266 | — |
| exp5.md | G9 | SKIPPED=0 in both cells | CONFIRMED | nb output `SKIPPED=0` | — |
| exp5.md | I | 11 values cells 6/9; test shapes (2816,48,7)/(2784,96,7)/(2688,192,7) | CONFIRMED | nb | — |
| exp5.md | I means | decimal sums and means | CONFIRMED | `decimal` recompute | — |
| exp5.md | J | runner version, SciPy version | UNVERIFIABLE | not in repo | — |
| distance_family.md | §1 | md5/line counts; test_attn inert | CONFIRMED | md5; `wc -l` 177/177 | — |
| distance_family.md | §2 | operand/position of multiply (`PRE :35,38-42,44`; `POST :43,26-30,34,45`) | CONFIRMED | `diff` | — |
| distance_family.md | §3 | math table; toy example 0.7128/0.2872, 0.5/0.04545 | CONFIRMED | recomputed | — |
| distance_family.md | §3 | ≤0.003 last row pl=336 | CONFIRMED | 1/337 | — |
| distance_family.md | §4 | confounders 1-5 (seeding, missing scripts, α, sed, pe_mode) | CONFIRMED | claims (a), (b), (d), (h) | — |
| distance_family.md | §5 | 8 means; POST ranges 0.077482/0.043861/0.076046/0.051592; PRE ranges | CONFIRMED | recomputed | — |
| label_family.md | §1 | line citations, md5s, run counts | CONFIRMED | files; nb | — |
| label_family.md | §2 | Legendre versions numerically identical | CONFIRMED | `diff` | — |
| label_family.md | §3 | single-factor pairs | CONFIRMED | diffs | — |
| label_family.md | §4 | nondeterminism values; distil/mix; timeline 11:02/11:24/12:29/12:58/13:08; T4 | CONFIRMED | nb timestamps; `metadata.colab.gpuType` | — |
| label_family.md | §5 | means and stds | CONFIRMED | recomputed | — |
| config_matrix.md | §1 rows 21-23 Baseline | arg lines, 2/16 printed runs, 720 status | CONFIRMED | scripts; nb | — |
| config_matrix.md | §1 rows 24-25 exp1_pre | line refs, 6/12 runs, sizes 6344/7214 | CONFIRMED | scripts; nb | — |
| config_matrix.md | §1 rows 26-27 exp1_post | 6/12 runs, scripts missing | CONFIRMED | nb | — |
| config_matrix.md | §1 row 28 exp1_post α0.5 | "no runs" | **CORRECTED** (omission) | md cell 4 holds a pasted (non-executed) 10-run log of this script's header, all Namespaces `decay_a=1.0` | Added provenance note |
| config_matrix.md | §1 row 29 remaining_ball | line refs; 2 runs | CONFIRMED | script; nb | — |
| config_matrix.md | §1 rows 30-32 exp2 | line refs; α0.5 script pl {192,336} at `:37` | CONFIRMED | scripts | — |
| config_matrix.md | §1 rows 33-35 exp3/exp3b | line refs; False/False as written; sizes | CONFIRMED | scripts; nb | — |
| config_matrix.md | §1 rows 36-37 exp5 | line refs; 9601 B both | CONFIRMED | nb cell 3; `wc -c` | — |
| config_matrix.md | §2 rows for the 7 experiments | every per-arg line number (14 scripts) | CONFIRMED | `grep -n` of each script | — |
| config_matrix.md | §3 | lradj/loss/padding/num_workers passing lines | CONFIRMED | grep | — |
| config_matrix.md | §5 items 1-4, 6-7 | mismatches | CONFIRMED | as above | — |

## Files edited

- `knowledge_transfer/dossiers/exp1_distance_pre_softmax_decay.md` (A row, D row, D diff summary, G1(c))
- `knowledge_transfer/dossiers/exp1_distance_post_softmax.md` (C3 provenance clarification, D diff summary)
- `knowledge_transfer/dossiers/E-96-3b-Label-Temporal-Controlled.md` (D4)
- `knowledge_transfer/dossiers/exp5_label_order.md` (A Scripts row, C.1 citation, F verifier note, G7, J5)
- `knowledge_transfer/config_matrix.md` (§1 row exp1_post α0.5)

No edits were needed in `Baseline.md`, `exp2_full_paper.md`, `exp3_label_only.md`, `comparisons/distance_family.md`, `comparisons/label_family.md`.
