# Quality-control report for the knowledge-transfer documents

Final checks run on 2026-11-16 against the repository on disk (HEAD `a138b0c`). Nothing was executed except read-only inspection scripts.

## How the documents were produced

1. **Phase 0 — file map.** Every file in the 14 experiment folders and `Informer2020-original/` was listed and every model `.py` file md5-hashed ([`_manifest.md`](_manifest.md)).
2. **Phase 1 — dossiers.** Seven agents each read their experiments' source, scripts and notebooks in full and wrote the dossiers, family comparisons, [`shared_environment.md`](shared_environment.md) and [`config_matrix.md`](config_matrix.md).
3. **Phase 2 — verification.**
   - Two citation checkers re-opened cited source lines and re-matched every result against the notebook outputs, logging 296 checks: 254 confirmed, 32 corrected, 10 unverifiable ([`_verification_log_set1.md`](_verification_log_set1.md), [`_verification_log_set2.md`](_verification_log_set2.md)).
   - A third agent built the cross-family matrices, checking every cell against code.
4. **Phase 3 — root documents.** These were written from the verified material: [`KNOWLEDGE_TRANSFER.md`](../KNOWLEDGE_TRANSFER.md), [`EXPERIMENT_COMPARISON.md`](../EXPERIMENT_COMPARISON.md), [`CODEBASE_INDEX.md`](../CODEBASE_INDEX.md) and [`UNVERIFIED_AND_OPEN_QUESTIONS.md`](../UNVERIFIED_AND_OPEN_QUESTIONS.md).

## Section-13 checklist

| Check | Result | Evidence |
|---|---|---|
| All 14 experiments have individual dossiers | **Pass** | 14/14 files in `dossiers/`, each with sections A–J |
| Every dossier is based on actual source inspection | **Pass** | 51–135 `path:line` citations per dossier; citations re-checked by the two verifiers |
| Shared modules inspected | **Pass** | `shared_environment.md` lists the runner files read in full (`main_informer.py`, `exp/`, `data/`, `utils/`, `models/`) |
| Formulas match the implementation | **Pass** | Section-C formulas checked by the verifiers. 19 citations in `KNOWLEDGE_TRANSFER.md` were spot-checked again in this pass, and all matched |
| Experiment names exact | **Pass** | All 13 ablation names plus Baseline appear in each of the four root documents. "Exp N" appears only in instructions not to use it, or in verbatim quotes of README/code text |
| No numerical values invented | **Pass** | Every pred-96 value in `KNOWLEDGE_TRANSFER.md` §7 was recomputed directly from the raw notebook `mse:`/`mae:` outputs, grouped by the printed run name, and all matched. About 200 dossier values were matched verbatim by the verifiers |
| Code references accurate | **Pass, with fixes** | 32 corrections applied by the verifiers. In this pass, 2 more were fixed (manifest path for `Archived_experiments/`; an exp6_lod_post line range) and 2 stale items (`label_order_family.md` single-factor row; exp5 memory figure) |
| No experiment omitted | **Pass** | 14/14 in every inventory and matrix |
| Understandable without the conversation | **Pass** | No references to prior conversation; all 56 relative links in the root documents resolve |
| Independent of conversational memory | **Pass** | Paper draft, Table 4/5 and prior summaries were excluded as sources; every claim cites the repository |
| Existing repository files untouched | **Pass** | `git status` shows only new untracked files (`knowledge_transfer/` and the four root documents); no tracked file was modified |

## Known limits of this verification

- About 10 claims remain UNVERIFIABLE. They are listed in the verification logs and in `UNVERIFIED_AND_OPEN_QUESTIONS.md`.
- Concurrency claims (Full LOD on 16 Aug; Formula runs on 5 Aug) rest on overlapping notebook timestamps and are labelled inference.
- Legendre magnitudes quoted in the dossiers come from the agents' own recurrence calculations. The SciPy version and its accuracy at degree up to 511 are NOT ESTABLISHED FROM CODEBASE.

## Changelog

### 2026-12-12 — matched control `Baseline-Matched-Full` added (HEAD `8d1db0f`)

Read-only inspection only; no training, notebook or script was run. No file outside `knowledge_transfer/` was modified, and no file was renamed, moved or deleted.

**Created**
- `dossiers/Baseline-Matched-Full.md` (sections A–J). Paper-facing name: TBD (folder `Baseline-Matched-Full`).

**Changed**
- `_manifest.md`: §1 new 15th-folder table and scope exception for `logs/baseline_matched_full/` and `results/baseline_matched_full/`; §2 copy/backup/restore note; §4 file list; §5 md5 row, note, and hash-cluster additions.
- `config_matrix.md`: header note; §1 two rows (full, smoke); §2 invariant-argument line row; §4 new comparability bullet, horizon-grid and runner-version updates; §5 item 8.
- `dossiers/Baseline.md`: pointer block under the title. The historical content is unchanged.
- `comparisons/relationship_matrix.md`: folder table row and update note; §1 and §2 rows; §3 statement replaced by the matched-control paragraph, with the historical statement kept and qualified, plus the "Config-matched baseline?" column; §5 bullet; three §6 consequences; §8 items. No other `comparisons/*.md` file claimed there is no matched baseline (grep for `baseline`, `config-matched`, `not config-matched`, `U-1`).
- `_qc_report.md`: this entry.

**Verified**
- Script `experiments/Baseline-Matched-Full/baseline_matched_full.sh`, read in full:
  - It copies all six `models/*.py` files (`:87-89`) and clears `__pycache__` (`:91`).
  - It backs up `Informer2020-original/models/` and restores it through `trap … EXIT` (`:76-83`). The restore message is printed at `master_run.log:133`.
  - It has a resume guard (`:114-118`; 0 runs skipped) and checks the exit status with `PIPESTATUS` (`:150`).
  - Every passed flag is parsed by `Informer2020-original/main_informer.py`. `decay_a` and `pe_mode` are passed by `exp_informer.py:54-55`; the model absorbs them as `**kwargs` (`models/model.py:16,89`) and they are inert.
- Model files: `diff`/`md5` against `git show 00073ab:Informer2020-original/models/<f>.py`.
  - Five files are identical.
  - `model.py` differs only by `, **kwargs` on lines 16 and 89.
  - The md5s printed at run time (`master_run.log:13-19`) equal the committed files' md5s.
  - Identity with upstream GitHub is NOT ESTABLISHED.
- Runner versus `00073ab`:
  - `--pe_mode` is added (`main_informer.py:62-67`).
  - `pe_mode`/`decay_a` keywords are added (`exp_informer.py:54-55`); other changes in that file are whitespace only.
  - `np.inf` replaces `np.Inf` (`utils/tools.py:26`).
  - The runner is unchanged since `b2b73f5`.
- Seeding: grep for `seed|manual_seed|cudnn` in the runner, `models/` and the script found no seeding; labels appear only in `RUN_ID`/`--des` (`:105`, `:148`).
- Namespace: all 12 run logs carry one identical Namespace apart from `pred_len`/`des`. It was compared key by key with every printed Namespace in all other notebooks. The only differences are each ablation's `decay_a`/`pe_mode` knob, or that knob's absence in V0/V1. The historical Baseline also differs in `attn` and phase-2 `seq_len`/`label_len`.
- Results: 12 MSE/MAE pairs, taken from the run logs.
  - They are string-equal to `baseline_matched_full_runs.csv` and to nb cell 7 / `master_run.log`.
  - They are equal to every `metrics.npy` (float32, parsed without numpy).
  - Means and sample std (ddof=1) were recomputed with exact decimals and match `baseline_matched_full_summary.csv` at 6 d.p. for all 8 cells. The arithmetic is in the dossier, §I.
- Discrepancies with the README:
  - `README.md:13` claims identity with upstream GitHub: NOT ESTABLISHED.
  - `README.md:34` is accurate relative to `00073ab`, but omits that `main_informer.py` also differs (`--pe_mode`). Whether upstream has the `--decay_a` argparse line is NOT ESTABLISHED.
  - Smoke outputs: the script writes them into `results/baseline_matched_full/` (`:44`), but they are stored in `results/baseline_matched_full/smoke/` (moved after the run). The smoke log directory is absent.
  - `results/` is untracked in git.
