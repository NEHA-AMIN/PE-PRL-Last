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
