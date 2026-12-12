# Configuration matrix — all 14 experiments

Companion to `knowledge_transfer/shared_environment.md` (runner semantics) and `knowledge_transfer/dossiers/Baseline.md`.

**Update 2026-12-12:** rows for the matched control `Baseline-Matched-Full` (Paper-facing name: TBD (folder `Baseline-Matched-Full`); commit `8d1db0f`, runs 2026-12-07) were added to §1, §2, §4 and §5. Its run-time evidence is the per-run log, tagged `[L <file>]` = `logs/baseline_matched_full/<file>` (printed `Namespace(...)` on line 2 of every run log; the same text is in `Baseline_revised.ipynb` cell 7). Details: `dossiers/Baseline-Matched-Full.md`.

**Source tags**
- `[S file:line]` — value passed on the command line by that script (file relative to `experiments/<folder>/`).
- `[D :line]` — not passed by the script; value is the default in `Informer2020-original/main_informer.py` at that line (current file). **Caveat:** for runs whose printed Namespace lacks `decay_a`/`pe_mode` (key set V0, see shared_environment.md §5), the `main_informer.py` that ran is not in the repo; its defaults are then taken from the printed Namespace, tagged `[N]`.
- `[N nb cell k]` — value printed at run time in the notebook (`Namespace(...)` line or `>>>>>>>testing : <setting>` run name).
- Unknown → NOT ESTABLISHED FROM CODEBASE.

The run name encodes `sl/ll/pl/dm/nh/el/dl/df/at/fc/eb/dt/mx` (`main_informer.py:105-108`); it does **not** encode dropout, lr, batch, epochs, patience, decay_a, pe_mode or seed — for those, the printed Namespace is the run-time evidence.

---

## 1. Per-experiment, per-phase matrix (the parameters that vary)

`pl` = pred_len loop; seeds are **labels in `--des` only** — no seed is ever set (shared_environment.md §6).

| Experiment (folder) | Phase / script | seq_len / label_len | pred_len | Seeds (label) | attn | decay_a (value and how set) | pe_mode | distil / mix | Notebook evidence (cells; # printed `mse:` runs) | Script ↔ run mismatch |
|---|---|---|---|---|---|---|---|---|---|---|
| **Baseline** | ph1 `baseline_phase1.sh` | 96/48 [S :62-63] | 96, 192 [S :33] | 2021 [S :31] | prob [S :61] | not an arg in executed runner (Namespace has no `decay_a`) [N cell 4] | absent [N cell 4] | True/True [D :35, :43; N cell 4] | `BaseLine_Model (1).ipynb` cell 4; 2 runs `sl96_ll48_…_atprob_…_dtTrue_mxTrue` | none (ran from Drive `Informer2020/`, not in repo) |
| Baseline | ph2 `baseline_phase2.sh` | 96/48 if pl≤48; 168/168 if pl≤192; 336/336 otherwise [S :56-66, :76-77] | 24, 48, 96, 192, 336, 720 [S :32] | 2021, 2022, 2023 [S :33] | prob [S :75] | absent [N cell 5] | absent [N cell 5] | True/True [N cell 5] | cell 5; 16 runs printed (`sl96_ll48` pl24/48 ×3; `sl168_ll168` pl96/192 ×3; `sl336_ll336` pl336 ×3, pl720 seed2021 only) | 720/2022 interrupted, 720/2023 not run |
| Baseline | ph1 `run_phase1_baseline.sh` (local) | 96/48 [S :56-57] | 96, 192 [S :29] | 2021 [S :27] | prob [S :55] | default 1.0 [D :41] would apply | 'vanilla' [D :66] | True/True [D] | no notebook; only empty checkpoint/results dirs | did not complete (see Baseline.md §G.2) |
| **exp1_distance_pre_softmax_decay** | ph1 `exp1_pre_distance.sh` | 96/48 [S :104-105] | 96, 192 [S :71] | 2021 [S :68] | full [S :119] | 0.5, 1.0, 2.0 via `--decay_a "$alpha"` [S :70, :122] | absent [N] | True/True [D; N cell 6] | `exp1_phase1_pre.ipynb` cell 6; 6 runs, des `exp1pre_ph1_ETTh1_alpha{0.5,1.0,2.0}_pred{96,192}_seed2021` | **Namespace has no `decay_a`** → the executed script could not have passed `--decay_a`; run-time script was 6344 B vs repo 7214 B (cell 3 `ls`). How α was applied: NOT ESTABLISHED FROM CODEBASE |
| exp1_pre | ph2 `exp1_pre_dist_phase2.sh` | 96/48 [S :109-110] | 48, 96, 192, 336 [S :75] | 2021, 2022, 2023 [S :74] | full [S :124] | 1.0 [S :66, :127] | absent [N] | True/True [N cell 9] | cell 9; 12 runs, des `exp1pre_ph2_ETTh1_alpha1.0_pred*_seed*` | same `--decay_a` contradiction |
| **exp1_distance_post_softmax** | ph1 (script `exp1_post_phase1.sh`, **not in repo**) | 96/48 [N cell 6] | 96, 192 [N] | 2021 [N] | full [N] | labels 0.5/1.0/2.0 in des; Namespace has no `decay_a` [N cell 6] | absent | True/True [N] | `exp1_post.ipynb` cell 6; 6 runs | script missing |
| exp1_post | ph2 (script `exp1_post_phase2.sh`, **not in repo**) | 96/48 [N cell 11] | 48, 96, 192, 336 [N] | 2021-2023 [N] | full [N] | label 1.0; no `decay_a` key [N cell 11] | absent | True/True [N] | `exp1_post.ipynb` cell 11; 12 runs | script missing |
| exp1_post | ph2 α0.5 `exp1_alpha_0.5.sh` ≡ `exp1_post_phase2_alpha0.5.sh` (byte-identical) | 96/48 [S :64-65] | 48, 96, 192, 336 [S :37] | 2021-2023 [S :36] | full [S :63] | 0.5 **via `sed` on attn.py default** [S :30, :33]; not on CLI → Namespace `decay_a=1.0` [D :41] | absent [N] | True/True [D] | `Exp1_post_alpha0_5.ipynb` cell 6 called `exp1_alpha0.5.sh` → "No such file or directory"; no executed runs. **Markdown** cell 4 holds a pasted (non-executed) log of an earlier run of a script with this header: 10 `mse:` lines (runs 1–10), run 11 interrupted, all 11 Namespaces `decay_a=1.0` | filename mismatch |
| exp1_post | ph2 α0.5 rerun `exp1_remaining_ball.sh` | 96/48 [S :63-64] | 192, 336 [S :37] | 2023 [S :29] | full [S :62] | 0.5 via `sed` [S :28, :32]; Namespace `decay_a=1.0` [N cell 7] | absent | True/True [N cell 7] | `Exp1_post_alpha0_5.ipynb` cell 7; 2 runs, des `exp1post_ph2_ETTh1_alpha0.5_pred{192,336}_seed2023` | per repo code the sed'd default is overridden by `model.py:31` explicit `decay_a=decay_a` (=1.0) — see shared_environment.md §12.3 |
| **exp2_full_paper** | ph1 `exp2_phase1.sh` | 96/48 [S :103-104] | 96, 192 [S :74] | 2021 [S :65] | full [S :102] | 0.5, 1.0, 2.0 via `sed` on embed.py [S :67, :70] | absent [N] | True/True [D; N cell 5] | `exp2.ipynb` cell 5; **2 runs**, des `exp2_lod_ph1_ETTh1_pred{96,192}_seed2021` (no α) | repo script would print 6 runs with `exp2_ph1_ETTh1_alpha{α}_…`; size 7821 B (run) vs 7859 B (repo) → not what ran; α used: NOT ESTABLISHED |
| exp2 | ph2 (notebook ran `exp2_phase2.sh`, **not in repo**) | 96/48 [N cell 10] | 48, 96, 192 [N] | 2021-2023 [N] | full [N] | no `decay_a` key; α not in des | absent | True/True [N] | cell 10; 9 runs, des `exp2_ph2_ETTh1_lod_pred{48,96,192}_seed*` | script missing |
| exp2 | ph2 α0.5 `exp2_phase2_alpha0.5.sh` | 96/48 [S :64-65] | 192, 336 [S :37] | 2021-2023 [S :36] | full [S :63] | 0.5 via `sed` embed.py [S :30, :33] | 'vanilla' [D :66] | True/True [D] | no notebook run | never run in any notebook in repo |
| **exp3_label_only** | ph1 `exp3_phase1.sh` | 96/48 [S :114-115] | 96, 192 [S :84] | 2021 [S :81] | full [S :130] | not passed | not passed | **False/False** as written (`--distil` [S :128], `--mix` [S :133] are store_false) | `exp3.ipynb` cell 5 ran `exp3_label_only.sh` (not in repo; 8665 B vs 9543 B); 2 runs printed **`dtTrue_mxTrue`** | **distil/mix mismatch**; script name mismatch |
| **E-96-3b-Label-Temporal-Controlled** | ph1 `exp3b_phase1.sh` | 96/48 [S :130-131] | 96, 192 [S :93] | 2021 [S :90] | full [S :128] | not passed | not passed | **False/False** as written [S :143, :146] | `exp3b.ipynb` cell 6 ran `exp3b.sh` (not in repo; 9272 B vs 8413 B); 2 runs **`dtTrue_mxTrue`** | distil/mix + name mismatch |
| exp3b | ph2 `exp3b_phase2.sh` | 96/48 [S :124-125] | 48, 96, 192, 336 [S :87] | 2021-2023 [S :86] | full [S :122] | not passed | not passed | **False/False** as written [S :137, :140] | cell 9; 12 runs **`dtTrue_mxTrue`** | distil/mix mismatch (repo script added `095579f`, 2026-08-16, after Apr-5 runs) |
| **exp5_label_order** | ph1 `exp5_label_order_ph1.sh` | 96/48 [S :106-107] | 96, 192 [S :79] | 2021 [S :77] | full [S :105] | not passed | absent [N] | True/True [D; N cell 6] | `Exp5_label_order.ipynb` cell 6; 2 runs | consistent (size 9601 B both) |
| exp5 | ph2 `exp5_label_order_ph2.sh` | 96/48 [S :88-89] | 48, 96, 192 [S :61] | 2021-2023 [S :60] | full [S :87] | not passed | absent [N] | True/True [N cell 9] | cell 9; 9 runs | consistent |
| **exp5b_label_order_clean_delta_MV** | ph1 `e5b_lab_ord_clean_delta_mv_ph1.sh` | 96/48 [S :120-121] | 96, 192 [S :91] | 2021 [S :89] | full [S :119] | not passed | absent [N] | True/True [N cell 7] | `exp5b_label_order_clean_delta_MV.ipynb` cell 7; 2 runs | consistent (8993 B both); no phase 2 exists |
| **exp6_lod_post** | ph1 `exp6_lod_post_phase1.sh` | 96/48 [S :143-144] | 96, 192 [S :113] | 2021 [S :110] | full [S :142] | 0.5, 1.0, 2.0 via `--decay_a "$DECAY_A"` [S :112, :164]; Namespace matches [N cell 4] | 'vanilla' [D :66; N cell 4] | True/True [N] | `EXP_6_LOD_POST.ipynb` cell 4; 6 runs | consistent |
| exp6_post | ph2 `exp6_lod_post_ph2.sh` (≡ `_phase2_a0.5.sh` except trailing newline) | 96/48 [S :127-128] | 48, 96, 192, 336 [S :96] | 2021-2023 [S :97] | full [S :126] | 0.5 [S :148]; [N cell 6] | 'vanilla' [N] | True/True [N] | cell 6; 12 runs | consistent |
| **exp6_lod_pre** | ph1 `exp6_lod_pre_phase1.sh` | 96/48 [S :133-134] | 96, 192 [S :103] | 2021 [S :100] | full [S :132] | 0.5, 1.0, 2.0 [S :102, :154]; [N cell 5] | 'vanilla' [N] | True/True [N] | `Exp6_LOD_PRE.ipynb` cell 5; 6 runs | consistent |
| exp6_pre | ph2 `exp6_lod_pre_phase2_a2.0.sh` | 96/48 [S :129-130] | 48, 96, 192, 336 [S :98] | 2021-2023 [S :99] | full [S :128] | 2.0 [S :150]; [N cell 8] | 'vanilla' [N] | True/True [N] | cell 8; 12 runs | consistent |
| exp6_pre | ph2 `exp6_lod_pre_phase2_a0.5.sh` | 96/48 [S :129-130] | 48, 96, 192, 336 [S :98] | 2021-2023 [S :99] | full [S :128] | 0.5 [S :150]; [N cell 10] | 'vanilla' [N] | True/True [N] | cell 10; 12 runs | consistent |
| **Formula-A-pos** | ph1 `formula-A-pos-ph1.sh` | 96/48 [S :122-123] | 96, 192 [S :95] | 2021 [S :93] | full [S :121] | default 1.0 [D :41; N cell 5] — not used by this model (§3) | `ordering_pos` [S :143; N cell 5] | True/True [N] | `Ordering_Formula_A_Pos.ipynb` cell 5; 2 runs | consistent (7555 B both) |
| Formula-A-pos | ph2 `Formula-A-pos-ph2.sh` | 96/48 [S :126-127] | 48, 96, 192, 336 [S :99] | 2021-2023 [S :98] | full [S :125] | default 1.0 [N cell 6] | `ordering_pos` [S :147; N cell 6] | True/True [N] | cell 6 called **`formula-A-pos-ph2.sh`** (lower-case f); 12 runs | file-name case differs from repo |
| **formula-A-sem** | ph1 `formula-A-sem-ph1.sh` | 96/48 [S :112-113] | 96, 192 [S :85] | 2021 [S :83] | full [S :111] | default 1.0 [N cell 5] | `delta_pos` [S :133; N cell 5] | True/True [N] | `Order_Formula_A_sem.ipynb` cell 5; 2 runs | consistent (6849 B both) |
| formula-A-sem | ph2 `formula-A-sem-ph2.sh` | 96/48 [S :116-117] | 48, 96, 192, 336 [S :89] | 2021-2023 [S :88] | full [S :115] | default 1.0 [N cell 6] | `delta_pos` [S :137; N cell 6] | True/True [N] | cell 6; 12 runs | consistent |
| **Formula-B-pos** | ph1 `formula-B-pos-ph1.sh` | 96/48 [S :124-125] | 96, 192 [S :97] | 2021 [S :95] | full [S :123] | default 1.0 [N cell 5] | `formula_b_pos` [S :145; N cell 5] | True/True [N] | `Order_formula_b_pos (1).ipynb` cell 5 (exec count None); 2 runs | consistent (7763 B both) |
| Formula-B-pos | ph2 `formula-B-pos-ph2.sh` | 96/48 [S :128-129] | 48, 96, 192, 336 [S :101] | 2021-2023 [S :100] | full [S :127] | default 1.0 [N cell 6] | `formula_b_pos` [S :149; N cell 6] | True/True [N] | cell 6; 12 runs | consistent |
| **Formula-B-sem** | ph1 `formula-B-sem-ph1.sh` | 96/48 [S :117-118] | 96, 192 [S :90] | 2021 [S :88] | full [S :116] | default 1.0 [N cell 5] | `formula_b_sem` [S :138; N cell 5] | True/True [N] | `Order_Forumla_B_sem.ipynb` cell 5; 2 runs | consistent (7252 B both) |
| Formula-B-sem | ph2 `formula-B-sem-ph2.sh` | 96/48 [S :121-122] | 48, 96, 192, 336 [S :94] | 2021-2023 [S :93] | full [S :120] | default 1.0 [N cell 6] | `formula_b_sem` [S :142; N cell 6] | True/True [N] | cell 6; 12 runs | consistent |
| **Baseline-Matched-Full** (added 2026-12-12) | single phase, `baseline_matched_full.sh` mode `full` (default, [S :38, :49-51]) | 96/48 [S :127-128; L all 12 logs] | 48, 96, 192, 336 [S :51] | 2021, 2022, 2023 [S :51] (labels only; nothing seeded) | full [S :126; L] | not passed → 1.0 [D :41; L]; **inert** (absorbed by `**kwargs`, `models/model.py:16`) | not passed → 'vanilla' [D :66; L]; **inert** (same) | True/True [D :35, :43; L] | `Baseline_revised.ipynb` cell 7 + `logs/baseline_matched_full/*.log`; 12 runs `sl96_ll48_…_atfull_…_dtTrue_mxTrue_baseline_matched_full_ETTh1_pred{P}_seed{S}_0` | consistent: md5 of copied model files printed (`master_run.log:13-19`) = committed files |
| Baseline-Matched-Full | smoke, same script mode `smoke` | 96/48 | 96 [S :48] | label `smoke` [S :48] | full | 1.0 (inert) | 'vanilla' (inert) | True/True | `Baseline_revised.ipynb` cell 6; 1 run, `train_epochs=1` [S :48] | pipeline check only, **not a result**; outputs relocated to `results/baseline_matched_full/smoke/` after the run |

Script file sizes "at run" come from the `!ls -la <script>` cell output in each notebook; "repo" from `wc -c`.

---

## 2. Invariant hyperparameters — value and line of every script

Every script passes the same values: **e_layers 2, d_layers 1, factor 5, d_model 512, n_heads 8, d_ff 2048, dropout 0.05, embed timeF, freq h, batch_size 32, learning_rate 0.0001, train_epochs 6, patience 3, itr 1** (also `activation gelu`, `enc_in/dec_in/c_out 7`, `features M`). The table gives the line of each argument `[S file:line]`. Every printed Namespace in all 15 notebooks shows exactly these values `[N]`.

| Script (folder/) | arg block | el | dl | fc | dm | nh | dff | drop | embed | freq | bs | lr | ep | pat | itr |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline/baseline_phase1.sh | 55-84 | 65 | 66 | 67 | 71 | 72 | 73 | 74 | 75 | 76 | 81 | 80 | 78 | 79 | 82 |
| Baseline/baseline_phase2.sh | 69-98 | 79 | 80 | 81 | 85 | 86 | 87 | 88 | 89 | 90 | 95 | 94 | 92 | 93 | 96 |
| Baseline/run_phase1_baseline.sh | 49-78 | 59 | 60 | 61 | 65 | 66 | 67 | 68 | 69 | 70 | 75 | 74 | 72 | 73 | 76 |
| exp1_distance_pre_softmax_decay/exp1_pre_distance.sh | 95-132 | 112 | 113 | 116 | 110 | 111 | 115 | 118 | 120 | 102 | 125 | 127 | 124 | 126 | 123 |
| exp1_distance_pre_softmax_decay/exp1_pre_dist_phase2.sh | 100-137 | 117 | 118 | 121 | 115 | 116 | 120 | 123 | 125 | 107 | 130 | 132 | 129 | 131 | 128 |
| exp1_distance_post_softmax/exp1_alpha_0.5.sh (≡ exp1_post_phase2_alpha0.5.sh) | 57-86 | 67 | 68 | 69 | 73 | 74 | 75 | 76 | 77 | 78 | 83 | 82 | 80 | 81 | 84 |
| exp1_distance_post_softmax/exp1_remaining_ball.sh | 56-85 | 66 | 67 | 68 | 72 | 73 | 74 | 75 | 76 | 77 | 82 | 81 | 79 | 80 | 83 |
| exp2_full_paper/exp2_phase1.sh | 96-125 | 106 | 107 | 108 | 112 | 113 | 114 | 115 | 116 | 117 | 122 | 121 | 119 | 120 | 123 |
| exp2_full_paper/exp2_phase2_alpha0.5.sh | 57-86 | 67 | 68 | 69 | 73 | 74 | 75 | 76 | 77 | 78 | 83 | 82 | 80 | 81 | 84 |
| exp3_label_only/exp3_phase1.sh | 105-143 | 122 | 123 | 126 | 120 | 121 | 125 | 129 | 131 | 112 | 136 | 138 | 135 | 137 | 134 |
| E-96-3b-…/exp3b_phase1.sh | 119-155 | 138 | 139 | 141 | 136 | 137 | 140 | 144 | 129 | 127 | 148 | 150 | 147 | 149 | 152 |
| E-96-3b-…/exp3b_phase2.sh | 113-149 | 132 | 133 | 135 | 130 | 131 | 134 | 138 | 123 | 121 | 142 | 144 | 141 | 143 | 146 |
| exp5_label_order/exp5_label_order_ph1.sh | 99-128 | 109 | 110 | 111 | 115 | 116 | 117 | 118 | 119 | 120 | 125 | 124 | 122 | 123 | 126 |
| exp5_label_order/exp5_label_order_ph2.sh | 81-110 | 91 | 92 | 93 | 97 | 98 | 99 | 100 | 101 | 102 | 107 | 106 | 104 | 105 | 108 |
| exp5b_…/e5b_lab_ord_clean_delta_mv_ph1.sh | 113-142 | 123 | 124 | 125 | 129 | 130 | 131 | 132 | 133 | 134 | 139 | 138 | 136 | 137 | 140 |
| exp6_lod_post/exp6_lod_post_phase1.sh | 136-166 | 146 | 147 | 148 | 152 | 153 | 154 | 155 | 156 | 157 | 162 | 161 | 159 | 160 | 163 |
| exp6_lod_post/exp6_lod_post_ph2.sh (≡ _phase2_a0.5.sh) | 120-150 | 130 | 131 | 132 | 136 | 137 | 138 | 139 | 140 | 141 | 146 | 145 | 143 | 144 | 147 |
| exp6_lod_pre/exp6_lod_pre_phase1.sh | 126-156 | 136 | 137 | 138 | 142 | 143 | 144 | 145 | 146 | 147 | 152 | 151 | 149 | 150 | 153 |
| exp6_lod_pre/exp6_lod_pre_phase2_a0.5.sh and _a2.0.sh | 122-152 | 132 | 133 | 134 | 138 | 139 | 140 | 141 | 142 | 143 | 148 | 147 | 145 | 146 | 149 |
| Formula-A-pos/formula-A-pos-ph1.sh | 115-145 | 125 | 126 | 127 | 131 | 132 | 133 | 134 | 135 | 136 | 141 | 140 | 138 | 139 | 142 |
| Formula-A-pos/Formula-A-pos-ph2.sh | 119-149 | 129 | 130 | 131 | 135 | 136 | 137 | 138 | 139 | 140 | 145 | 144 | 142 | 143 | 146 |
| formula-A-sem/formula-A-sem-ph1.sh | 105-135 | 115 | 116 | 117 | 121 | 122 | 123 | 124 | 125 | 126 | 131 | 130 | 128 | 129 | 132 |
| formula-A-sem/formula-A-sem-ph2.sh | 109-139 | 119 | 120 | 121 | 125 | 126 | 127 | 128 | 129 | 130 | 135 | 134 | 132 | 133 | 136 |
| Formula-B-pos/formula-B-pos-ph1.sh | 117-147 | 127 | 128 | 129 | 133 | 134 | 135 | 136 | 137 | 138 | 143 | 142 | 140 | 141 | 144 |
| Formula-B-pos/formula-B-pos-ph2.sh | 121-151 | 131 | 132 | 133 | 137 | 138 | 139 | 140 | 141 | 142 | 147 | 146 | 144 | 145 | 148 |
| Formula-B-sem/formula-B-sem-ph1.sh | 110-140 | 120 | 121 | 122 | 126 | 127 | 128 | 129 | 130 | 131 | 136 | 135 | 133 | 134 | 137 |
| Formula-B-sem/formula-B-sem-ph2.sh | 114-144 | 124 | 125 | 126 | 130 | 131 | 132 | 133 | 134 | 135 | 140 | 139 | 137 | 138 | 141 |
| Baseline-Matched-Full/baseline_matched_full.sh (added 2026-12-12) | 120-149 | 130 | 131 | 132 | 136 | 137 | 138 | 139 | 140 | 141 | 146 | 145 | 143 (`"$EPOCHS"` = 6 in mode `full`, :51; 1 in `smoke`, :48) | 144 | 147 |

Baseline-Matched-Full also passes `--attn full` (:126), `--seq_len 96` (:127), `--label_len 48` (:128), `--enc_in/--dec_in/--c_out 7` (:133-135), `--activation gelu` (:142), `--features M` (:125). All 12 printed Namespaces show exactly the invariant values above `[L]`.

For runs whose script is not in the repo (exp1_post phases 1-2 via `exp1_post_phase*.sh`; exp2 phase 2 via `exp2_phase2.sh`; exp3 via `exp3_label_only.sh`; exp3b phase 1 via `exp3b.sh`), these values are established only from the printed Namespace `[N]`; the script lines are NOT ESTABLISHED FROM CODEBASE.

---

## 3. Parameters never passed by any script (defaults)

| Param | Value in effect | Source |
|---|---|---|
| use_amp | False | [D :54]; all printed Namespaces `use_amp=False` [N] |
| lradj | 'type1' | [D :53] (explicitly passed only by exp1_pre ×2 `:130`/`:135`, exp3 `:141`, exp3b `:151`/`:145`); [N] all 'type1' |
| loss | 'mse' (and ignored: `nn.MSELoss` hard-coded, `exp/exp_informer.py:111-113`) | [D :52]; passed by exp1_pre `:129`/`:134`, exp3 `:140` |
| padding | 0 | [D :34]; passed as 0 by exp1_pre, exp3, exp3b |
| distil / mix | True / True | [D :35, :43] for all except exp3/exp3b scripts (see §1); [N] True/True in **every** notebook run |
| inverse | False | [D :55]; [N] |
| output_attention | False | [D :40]; [N] |
| num_workers | 0 | [D :45]; passed as 0 by exp1_pre, exp3, exp3b |
| s_layers | [3, 2, 1] (unused for `informer`) | [D :31]; [N] |
| decay_a (when not passed) | 1.0 | [D :41]; in V0-runner runs the key does not exist [N] |
| pe_mode (when not passed) | 'vanilla' | [D :66]; in V0/V1-runner runs the key does not exist [N] |
| seed | none — no argument, no seeding | shared_environment.md §6 |

Whether `decay_a` / `pe_mode` actually reach a model depends on the `exp_informer.py` version and the experiment's `Informer.__init__` signature (shared_environment.md §4.1). In particular: Formula-* models accept `pe_mode` but not `decay_a` (the printed `decay_a=1.0` is inert for them); exp6 models accept `decay_a` and swallow `pe_mode` via `**kwargs`; exp1_pre/exp1_post models accept `decay_a` but not `pe_mode`; exp2/3/3b/5/5b models accept neither.

---

## 4. Cross-experiment comparability summary (from §1-§3)

- **Identical across all 14 experiments' executed runs (per printed Namespaces):** features M, d_model 512, n_heads 8, e_layers 2, d_layers 1, d_ff 2048, factor 5, dropout 0.05, embed timeF, freq h, activation gelu, batch 32, lr 1e-4, epochs 6, patience 3, itr 1, lradj type1, use_amp False, distil True, mix True, padding 0.
- **Baseline differs from all 13 others:** `attn=prob` vs `full`; phase-2 context 168/168 (pl 96, 192) and 336/336 (pl 336, 720) vs 96/48; extra horizons 24 and 720; different code tree.
- **Baseline-Matched-Full (added 2026-12-12) is config-matched to all 13 ablations.** A key-by-key comparison of its 12 printed Namespaces with every printed Namespace in every ablation notebook finds, apart from `pred_len`/`des`, differences **only** in each ablation's own mechanism knob: `decay_a`/`pe_mode` absent in the V0 notebooks (exp1_pre, exp1_post main runs, exp2, exp3, exp3b, exp5, exp5b); `pe_mode` absent in the V1 exp1_post α0.5 rerun; `decay_a` = 0.5/2.0 in exp6_* runs with α ≠ 1.0; `pe_mode` = the Formula mode in Formula-*. Every other key (including `attn='full'`, `seq_len=96`, `label_len=48`, all of the invariant list above, `num_workers`, `use_gpu`, `devices`, `s_layers`, `detail_freq`) is identical. For Baseline-Matched-Full the printed `decay_a=1.0` and `pe_mode='vanilla'` are inert. It differs from the historical Baseline in `attn` (full vs prob), phase-2 context (96/48 everywhere), horizons and code tree. Not matched by configuration: runner version for V0 ablations (non-Namespace code NOT ESTABLISHED), run date/library versions, and unseeded random state. Model difference: no L/O/D **and the sinusoidal PE kept**, whereas every ablation removes PE (`comparisons/relationship_matrix.md` §1). See `dossiers/Baseline-Matched-Full.md` §F.
- **Phase-2 pred_len grids differ:** exp5 {48, 96, 192}; exp2 notebook {48, 96, 192}; exp1_pre/exp1_post/exp3b/exp6/Formula-* {48, 96, 192, 336}; exp3 and exp5b have **no phase 2**; Baseline {24, 48, 96, 192, 336, 720}; Baseline-Matched-Full {48, 96, 192, 336} × 3 (covers every ablation horizon; its pred 96/192 label-2021 runs share the phase-1 configuration too, since ablation phase-1 and phase-2 Namespaces differ only in `des`).
- **α grids:** exp1_pre/exp1_post/exp6 phase 1 use labels 0.5/1.0/2.0; phase 2 fixed α per script/des (exp1_pre 1.0, exp1_post 1.0 + a partial 0.5 rerun, exp6_post 0.5, exp6_pre 0.5 and 2.0). exp2 runs printed no α at all. Whether α took effect at run time for exp1_pre, exp1_post and exp2 is NOT ESTABLISHED FROM CODEBASE (shared_environment.md §4.1, §12.3).
- **Runner version differs by date:** V0 (Apr 5: exp1_pre, exp1_post, exp2, exp3, exp3b, exp5, exp5b), V1 (May 16: exp1_post α0.5 rerun), V2 (Aug 5–16: Formula-*, exp6; Dec 7: Baseline-Matched-Full, committed runner unchanged since `b2b73f5`). Non-Namespace runner code (data loader, training loop, metric) for V0 runs is NOT ESTABLISHED FROM CODEBASE.

---

## 5. Mismatch list (scripts vs what ran)

1. **exp3, exp3b:** repo scripts pass `--distil --mix` (store_false → False/False); all 16 printed exp3/exp3b runs are `dtTrue_mxTrue`. The repo scripts (`exp3_phase1.sh`, `exp3b_phase1.sh`, `exp3b_phase2.sh`, all added 2026-08-16) did not produce these runs.
2. **exp1_pre:** repo scripts pass `--decay_a`; printed Namespaces (Apr 5) have no `decay_a` key → argparse at run time had no such flag; repo scripts (added 2026-08-16) did not produce these runs.
3. **exp2:** printed des (`exp2_lod_ph1_…`, `exp2_ph2_ETTh1_lod_…`, phase-2 grid 48/96/192) do not match either repo script (`exp2_ph1_ETTh1_alpha{α}_…` ×6; `exp2_ph2_ETTh1_alpha0.5_pred{192,336}_…`). `exp2_phase2.sh` (run in cell 10) is absent.
4. **exp1_post:** phase-1/phase-2 scripts run by `exp1_post.ipynb` are absent; `exp1_alpha0.5.sh` call failed (repo name `exp1_alpha_0.5.sh`); α=0.5 rerun printed `decay_a=1.0` in Namespace and relies on `sed` that the repo `model.py` overrides.
5. **Formula-A-pos:** notebook calls `formula-A-pos-ph2.sh`; repo file is `Formula-A-pos-ph2.sh`.
6. **exp2_phase2_alpha0.5.sh:** present in repo, never executed in any repo notebook.
7. **Baseline:** scripts run from `Informer2020/` (not in repo); `baseline_phase2.sh` was not in that folder's listing when the notebook started.
8. **Baseline-Matched-Full (added 2026-12-12):** no script ↔ run mismatch found. Printed header, md5 list and Namespaces agree with the committed `baseline_matched_full.sh` and `models/*.py`. Only deviation from the script's own layout: smoke outputs, which the script writes into `results/baseline_matched_full/` (`:44`), sit in `results/baseline_matched_full/smoke/` in the repo (moved after the run).
