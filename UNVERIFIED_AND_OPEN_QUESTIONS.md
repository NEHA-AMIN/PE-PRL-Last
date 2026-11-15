# Unverified Claims and Open Questions

## 1. Purpose and how to use this file

### Purpose

This file lists everything that the repository does **not** establish about the 14 ETTh1 positional-encoding experiments. That covers:
- what code and configuration actually executed;
- which values (α, seeds, library versions) were really in effect;
- which comparisons are confounded;
- where READMEs and docstrings disagree with the code.

It supports the main handover document, [KNOWLEDGE_TRANSFER.md](KNOWLEDGE_TRANSFER.md), which another writer is producing at the repository root. It does not replace it.

Every item traces to a line in `knowledge_transfer/` (the dossiers, comparisons, `shared_environment.md`, `config_matrix.md` and the two verification logs) or to a repository file. Nothing here comes from running code. No notebook, script or training run was executed to write this file.

### How to use this file

- **Check here before you assert anything about provenance, configuration or intent.** Provenance covers which script, runner or model file ran. Configuration covers which α, seed, `seq_len` or attention type was used. Intent covers why a design choice was made. If a claim touches an item below, it is not a fact. Qualify it, or resolve the item first.
- Treat README text, script header comments, docstrings and notebook markdown as **documented motivation**, not evidence. Section 8 lists the places where they contradict the code.
- Treat run labels (`seed2021`, `alpha0.5`, …) as **names**, not settings, unless this file says otherwise (see U-2 and U-3).
- Status words used below:

| Tag | Meaning |
|---|---|
| **NOT ESTABLISHED** | The repository cannot settle it. Most source files spell this out as "NOT ESTABLISHED FROM CODEBASE". |
| **INFERENCE** | A reasoned reading of indirect evidence such as timestamps, file sizes or Namespace key sets. It is not proven. |
| **DISCREPANCY** | Two sources (code, README, notebook output, script) disagree. |
| **RESOLVED** | An earlier knowledge-transfer open item that a later pass settled from code. It is kept so readers don't reopen it. |

Paths are relative to the repository root. `KT/` = `knowledge_transfer/`. Experiments are named by their paper-facing names, with the folder name given where a path needs it:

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

Runner key sets V0, V1 and V2 are defined in `KT/shared_environment.md` §5:
- **V0:** Namespace has neither `decay_a` nor `pe_mode`. All April runs (7 experiments) and the Baseline.
- **V1:** `decay_a` only. The 16 May Distance Decay - Post Softmax rerun.
- **V2:** both keys. The August Formula and Full LOD runs.

---

## 2. Issues ranked by threat to the research conclusions

Severity scale:
- **Critical:** can invalidate a headline comparison.
- **High:** undermines a family of comparisons or a mechanism claim.
- **Medium:** limits precision or reproducibility.
- **Low:** a hygiene issue that is unlikely to change conclusions.

### U-1 (Critical). No config-matched baseline: the Baseline code is not in the repository, uses different attention, and uses a different phase-2 context length

- **Unknown or problematic.**
  - The Baseline ran from a Google Drive folder `Informer2020/` that is not in the repository or its git history. Its model code, positional-encoding (PE) presence, cross-attention implementation and seeding are NOT ESTABLISHED.
  - It uses ProbSparse attention (`--attn prob`). All 13 other experiments use `--attn full`.
  - In phase 2 it changes the context length to `seq_len/label_len` 168/168 for pred 96/192 and 336/336 for pred 336/720. All other experiments use 96/48.
  - No run anywhere uses vanilla sinusoidal PE with full attention at 96/48. The code path exists (`pe_mode='vanilla'` in each Formula `model.py:25-27`), but no script passes `--pe_mode vanilla`.
- **Why it matters.** Any "experiment vs Baseline" difference mixes up four things:
  - the PE change;
  - ProbSparse vs full attention;
  - unknown code differences in the unrepoed folder;
  - for phase-2 pred ≥ 96, the context length.

  No claim of the form "variant X beats standard Informer" is supported as a controlled result.
- **Evidence.**
  - `experiments/Baseline/baseline_phase1.sh:9,26` (`INFORMER_DIR=$PROJECT_ROOT/Informer2020`) and `:61` (`--attn prob`).
  - `baseline_phase2.sh:56-66,75-77`.
  - `git log --all -- 'Informer2020/*'` is empty (`KT/_verification_log_set1.md` row "Baseline.md A, model executed").
  - `BaseLine_Model (1).ipynb` cell 1 shows a `.git` and a 7204-byte `main_informer.py` that matches no committed version (`KT/dossiers/Baseline.md` §A, J1-J3).
  - All 19 Baseline Namespaces show `attn='prob'` (`KT/_verification_log_set1.md` claim c).
  - `KT/comparisons/relationship_matrix.md` §3: "No experiment has a config-matched baseline".
- **Affected.** Every comparison against the Baseline, for all 13 other experiments.
- **What would resolve it.**
  1. Recover the Drive folder `Informer2020/`, including its `.git` remote URL and commit, so the executed Baseline can be diffed against `00073ab` and against upstream.
  2. Re-run a vanilla sinusoidal-PE Informer with `--attn full`, `seq_len 96`, `label_len 48`, horizons {48, 96, 192, 336}, the same repeat count, through `Informer2020-original/`. This first needs a runner/model pair that can be constructed (see U-4).

### U-2 (Critical). No RNG seeding anywhere: seed labels are cosmetic, and same-label runs differ

- **Unknown or problematic.** Nothing in the code sets a seed:
  - there is no `--seed` argument;
  - there is no `torch.manual_seed`, `np.random.seed`, `random.seed` or `cudnn.deterministic` call in `Informer2020-original/`, in any experiment `.py`/`.sh`, or in any notebook cell;
  - "seed 2021/2022/2023" exists only inside the `--des` string.

  So same-label runs are unpaired restarts, and the run-to-run noise floor is NOT ESTABLISHED. Several cells are single runs:
  - every phase 1;
  - Label only (excluding Temporal Embedding), which has 2 runs in total;
  - Label + Order (Decoupled Value Delta), which has 2 runs in total.
- **Why it matters.** Between-variant gaps cannot be separated from noise. **DISCREPANCY** examples of same label, same config, different result (MSE quoted exactly from the sources):
  - Label, Order, and Distance, pred 192, "seed2021": `0.9002336859703064` in phase 1 vs `1.1407545804977417` in phase 2 (`KT/dossiers/exp2_full_paper.md` §F, `exp2.ipynb` cells 5 and 10).
  - Normalized Delta Ordering in Positional (Legendre) Space, pred 192, "seed2021": `0.9874743819236755` vs `1.1172220706939697` (`KT/comparisons/formula_B.md` §6).
  - Label + Order - Pre Attention, pred 96, "seed2021": `0.8518801927566528` vs `0.897158682346344` (`KT/dossiers/exp5_label_order.md` §A.1).
- **Evidence.**
  - `KT/shared_environment.md` §6.
  - `KT/_verification_log_set1.md` claim d and `KT/_verification_log_set2.md` claim h (repo-wide grep, no match).
  - Script comment `experiments/formula-A-sem/formula-A-sem-ph2.sh:34-35`: "main_informer.py does not accept a --seed flag".
- **Affected.** All 14 experiments and every comparison. `KT/comparisons/lod_matrix.md` §7.11: "No pair is seed-matched".
- **What would resolve it.** Add explicit seeding: torch (CPU and CUDA), NumPy, Python `random`, and cuDNN determinism flags. Then re-run each configuration as several seeded repeats to measure the noise floor, before ranking variants. Until then, treat every n=1 cell as anecdotal.

### U-3 (Critical). The effective α was never applied as labelled

The repository shows three separate failures.

- **(a) Distance Decay - Pre Softmax and Distance Decay - Post Softmax, all April runs.**
  - Every checked April Namespace (74 of 74) lacks `decay_a`, so the runner that ran had no `--decay_a` flag.
  - No committed `exp_informer.py` delivers a usable `decay_a` to these `model.py` files:
    - E0 omits it, so the model default of 1.0 applies;
    - E1 passes the string `'vanilla'` into that slot;
    - E2 also passes `pe_mode`, which raises `TypeError`.
  - The run labels `alpha0.5`, `alpha1.0` and `alpha2.0` may therefore be three unseeded replicates of a = 1.0 (INFERENCE).
  - Evidence:
    - `KT/shared_environment.md` §4.1 and §5;
    - `KT/dossiers/exp1_distance_pre_softmax_decay.md` G1(a)-(d);
    - `KT/dossiers/exp1_distance_post_softmax.md` G1;
    - `KT/_verification_log_set1.md` claim b.
- **(b) Distance Decay - Post Softmax, 16 May "alpha0.5" phase 2.**
  - The scripts change α with `sed "s/decay_a=[0-9.]*/…/"` on `attn.py`. That pattern matches only the constructor default at `attn.py:11`.
  - `model.py:31,50,52` passes `decay_a=decay_a` explicitly from `Informer.__init__` (default 1.0, `:16`), which overrides the edited default.
  - All 13 printed Namespaces show `decay_a=1.0`.
  - Per the repository code these runs executed **a = 1.0**. This holds provided the Drive `model.py` equalled the repo copy, which is NOT ESTABLISHED.
  - 10 of the 12 values exist only as text pasted into **markdown** cell 4 of `Exp1_post_alpha0_5.ipynb`, not as executed output.
  - Evidence:
    - `experiments/exp1_distance_post_softmax/exp1_alpha_0.5.sh:33` and `exp1_remaining_ball.sh:32`;
    - `models/model.py:16,31,50,52`;
    - `KT/_verification_log_set1.md` claim a;
    - `KT/dossiers/exp1_distance_post_softmax.md` C3 and §I.3.
- **(c) Label, Order, and Distance.**
  - α is hard-coded as `decay_a=1.0` inside the embedding (`experiments/exp2_full_paper/models/embed.py:121-124`). `--decay_a` never reaches it. Only a `sed` patch could change it.
  - Phase 1 printed "decay_a = 1.0 (fixed)".
  - The phase-2 α was never printed, and the phase-2 script `exp2_phase2.sh` is missing. So the phase-2 α is NOT ESTABLISHED. INFERENCE: it was 1.0 if the absent script did not patch `embed.py`.
  - Evidence: `KT/dossiers/exp2_full_paper.md` G1 and G2; `exp2.ipynb` cells 5 and 10.
- **Why it matters.** Every claim about α sensitivity rests on α labels that the code does not deliver:
  - in the Distance Decay family;
  - in the Distance Decay - Post Softmax "gentler α=0.5" follow-up;
  - for the Label, Order, and Distance phase 2, including the README claim that α = 0.5 was used (D-7).

  Only the Full LOD runs print the α actually received (`decay_a` in the Namespace, `KT/config_matrix.md` §1). Even there, the α does not reach decoder self-attention (U-7).
- **Affected.** Distance Decay - Pre Softmax; Distance Decay - Post Softmax; Label, Order, and Distance.
- **What would resolve it.**
  1. Recover the executed scripts from Drive:
     - `exp1_pre_distance.sh` (6344 B, dated Apr 5);
     - `exp1_post_phase1.sh` (7463 B);
     - `exp1_post_phase2.sh`;
     - `exp2_phase2.sh`.
  2. Recover the April `main_informer.py` and `exp_informer.py`.
  3. Recover the Drive `models/model.py` of `exp1_distance_post_softmax` as of 2026-05-16.
  4. Failing that, re-run the α sweeps with α passed through the CLI into a model that consumes it, and confirm each run's α from the printed Namespace.

### U-4 (Critical). Runner-version drift: the current runner is incompatible with most model.py files, and executed scripts are missing or post-dated

- **Unknown or problematic.**
  - **The shared runner changed over time.** It consists of `main_informer.py`, `exp/exp_informer.py`, `data/data_loader.py` and `utils/*`. It is never copied per experiment, and it changed between runs:
    - The 5 April runs used a V0 argparse that matches **no committed version**. Even the first commit `00073ab` (2026-04-21) already has `--decay_a`. Their data loader, training loop and metric code are NOT ESTABLISHED.
    - The 16 May and 5 August runners are only inferred, as E0 and E1 (`849ad99`).
  - **The current runner can construct only the two Full LOD models.** The current `exp_informer.py:54-55` passes `pe_mode=` and `decay_a=` as keywords. The other model signatures reject this:
    - the Label/Order `model.py` files and Label + Order (Decoupled Value Delta) accept neither keyword;
    - the Formula models reject `decay_a`;
    - the Distance Decay models reject `pe_mode`;
    - the on-disk `Informer2020-original/models/model.py` also rejects `decay_a`.
  - **Several repo scripts are not the scripts that ran.**
    - Distance Decay - Pre Softmax, Label only, Label with Temporal Embedding, and Label, Order, and Distance phase 1 have scripts committed on 2026-08-16 (commits `663f97e`, `095579f`). They contradict the printed runs:
      - sizes differ (6344 vs 7214 B; 7821 vs 7859 B; 8665 vs 9543 B; 9272 vs 8413 B);
      - the Label only and Label with Temporal Embedding scripts pass `--distil --mix` (`store_false`, so both would be False), but all 16 printed runs show `distil=True, mix=True`;
      - the Label, Order, and Distance `des` strings and run counts do not match.
    - Several executed scripts are absent altogether (M-7, M-9, M-13, M-15, M-16 in Section 3).
- **Why it matters.**
  - The repository cannot reproduce most experiments as they are written.
  - Pairs that are single-factor in code but cross runner versions are confounded by the environment. Examples: Label with Temporal Embedding (V0) vs either positional Formula variant (V2), and Label + Order - Pre Attention (V0) vs Normalized Delta Ordering in Positional (Legendre) Space (V2).
- **Evidence.**
  - `KT/shared_environment.md` §4.1, §5, §14, §18.1-18.3.
  - `KT/config_matrix.md` §5 items 1-4.
  - `KT/_verification_log_set1.md` claims e, h, i.
  - `KT/_verification_log_set2.md` claim i.
  - `KT/comparisons/relationship_matrix.md` §5 (last bullet) and §6 (rows "Runner-version drift" and "Script ↔ run drift").
- **Affected.**
  - All 13 non-Baseline experiments, because they cannot be re-run unmodified.
  - The 5 April experiments, whose runtime runner is unknown.
  - Every V0-vs-V2 comparison.
- **What would resolve it.**
  1. Use Google Drive version history to recover the Drive copies of `Informer2020-original/main_informer.py`, `exp/exp_informer.py`, `data/data_loader.py` and `utils/*` as they were on 2026-04-05, 2026-05-16, 2026-08-05 and 2026-08-16.
  2. Recover the executed scripts listed in Section 3.
  3. For future runs, print the runner's git commit hash in each log.

### U-5 (High). Concurrent notebooks may have shared the `models/` folder (INFERENCE, unresolved)

- **Unknown or problematic.** Printed `date`/`Start:`/`End:` lines from separate Colab VM clocks show overlapping windows. All notebooks used the same path string `/content/drive/MyDrive/Dist-Abl-PRL-All-Exs-ETTH1`, and every script copies into the same `Informer2020-original/models/`. Whether this was one physical Drive folder (same Google account, no caching) is NOT ESTABLISHED. So is whether writes from one VM were visible to the other.
  - **Full LOD, 16 Aug.**
    - Pre α=2.0 ran 08:56–10:11, post ran 09:15–10:58, and pre α=0.5 ran 10:12–11:34 (UTC).
    - If writes propagated:
      - pre α=2.0 runs 6–10 and 12 would have imported Full LOD (Distance Post-Softmax) code;
      - pre α=2.0 run 11, pre α=0.5 runs 10–12 and post phase-2 run 5 would have imported the git-index models;
      - post phase-2 runs 6–12 would have imported Full LOD (Distance Pre-Softmax) code.
    - Runs that are clean under every assumption:
      - pre phase 1;
      - pre α=2.0 runs 1–5;
      - pre α=0.5 runs 1–9;
      - post phase 1;
      - post phase-2 runs 1–4.
    - Evidence against propagation: an index-model run should have raised `TypeError`, because the index `model.py:13-18` has no `decay_a` and no `**kwargs`. That argument assumes the Drive index equalled local HEAD, which is NOT ESTABLISHED.
  - **Formula experiments, 5 Aug.**
    - Delta Ordering Semantic Space phase 2 (12:32:57–13:05:53) overlapped Delta Ordering in Positional (Legendre) Space phase 2 (12:46:16–13:24:35).
    - Normalized Delta Ordering in Semantic Space banners at 13:06:57 and 13:14:40 fall inside the positional delta phase 2.
    - Normalized Delta Ordering in Semantic Space phase 2 (13:14:40–13:46:54) overlapped Normalized Delta Ordering in Positional (Legendre) Space phase 1 (13:40:23–13:46:31).
    - The executed embedding class *is* established for every Formula run, by class-specific diagnostic tags and the `ValueError` on an unknown `pe_mode`. Whether the `legendre_embedding.py` of Normalized Delta Ordering in Positional (Legendre) Space was replaced is NOT ESTABLISHED.
- **Why it matters.** For the Full LOD pre-vs-post comparison and both Full LOD phase-2 α results, some runs may have executed the other arm's attention and embedding code. For the Formula experiments the risk is confined to identical-in-AST attn/encoder/decoder files, which would be harmless, and to the Legendre file.
- **Evidence.**
  - `KT/dossiers/exp6_lod_pre.md` G1 and `KT/dossiers/exp6_lod_post.md` G1.
  - `KT/comparisons/full_lod_family.md` §1 (timeline table).
  - `KT/dossiers/Formula-A-pos.md` G8; `KT/dossiers/formula-A-sem.md` G7; `KT/dossiers/Formula-B-pos.md` G.9; `KT/dossiers/Formula-B-sem.md` G9.
  - `KT/_verification_log_set2.md` claim j and the UNVERIFIABLE rows (lines 170 and 206). These relabelled the original "fact" as inference.
- **Affected.** Both Full LOD experiments (principally); all four Formula experiments (minor).
- **What would resolve it.**
  1. Confirm whether the overlapping notebooks used the same Google account and Drive.
  2. Inspect the Drive revision history of `Informer2020-original/models/*.py` and of `Informer2020-original/legendre_embedding.py` for 5 Aug and 16 Aug.
  3. Failing that, re-run serially the possibly affected runs:
     - post phase-2 runs 5–12;
     - pre α=2.0 runs 6–12;
     - pre α=0.5 runs 10–12.

### U-6 (High). The Legendre "Label" has an unexpected domain and scale, its scipy accuracy at high degree is unknown, and it exists in two different variants

- **Unknown or problematic.**
  - **The 5000-row table is sliced.** Seven experiments build the table once at `max_len=5000` on x_n = 2n/4999 − 1 and then take the first L rows:
    - Label, Order, and Distance;
    - Label only (excluding Temporal Embedding);
    - Label with Temporal Embedding;
    - Label + Order - Pre Attention;
    - Label + Order (Decoupled Value Delta);
    - Delta Ordering in Positional (Legendre) Space;
    - Normalized Delta Ordering in Positional (Legendre) Space.

    The encoder (L=96) therefore sees only x ∈ [−1, −0.962], and the largest decoder reaches only x ≤ −0.847. The docstring claim "positions normalized to [−1, 1]" is false for the executed path.
  - **The rows are not orthonormal**, despite the docstrings.
  - **The scale is much smaller than sinusoidal PE.** The rows are scaled by 1/√512, so ‖P_n‖₂ ≤ 1. The sinusoidal PE they replace has norm 16, a drop of at least 16× in positional-signal magnitude.
  - **Accuracy at high degree is unknown.** Degrees up to 511 are evaluated with `scipy.special.legendre(k)` (poly1d). Whether this was numerically accurate on the Colab SciPy version is NOT ESTABLISHED: SciPy is not pinned anywhere, and `warnings.filterwarnings('ignore')` would hide warnings.
  - **Full LOD uses a different Label.** Both Full LOD experiments use a per-length float32 recurrence over the full [−1, 1] for every L. Their "Label" is therefore a different tensor from all the others.
- **Why it matters.**
  - Claims about the Legendre Label confound the basis with a much smaller signal and a narrow slice of the domain. These include "Legendre vs sinusoidal" and "orthogonal distinctiveness".
  - Inaccurate high-degree columns would change the Label in all seven sliced-table experiments.
  - Comparisons between Label + Order (Decoupled Value Delta) and Full LOD also change the Label, not only Distance.
- **Evidence.**
  - `experiments/exp3_label_only/models/legendre_embedding.py:32,51,58-59,66,88`, and the docstring at `:17`.
  - `KT/dossiers/exp3_label_only.md` C1, C4, G3-G5.
  - `KT/comparisons/label_family.md` §2.
  - `KT/comparisons/lod_matrix.md` §2 (two variants; "NOT ESTABLISHED" at line 50).
  - `KT/comparisons/formula_matrix.md` §2 (line 59).
  - `KT/_verification_log_set1.md` claim f; `KT/_verification_log_set2.md` claim c.
  - Weak supporting evidence: the printed `p_bar` values of Normalized Delta Ordering in Positional (Legendre) Space match a recurrence reconstruction (`KT/comparisons/formula_A.md` §2.1). This is consistency only.
- **Affected.** The seven sliced-table experiments above; both Full LOD experiments, through the variant mismatch.
- **What would resolve it.**
  1. Record the Colab SciPy version.
  2. Regenerate the 5000×512 table with that version, compare it column by column against a stable evaluation (a three-term recurrence or `scipy.special.eval_legendre`), and report the maximum error per degree.
  3. Have the researcher state whether the max-len slicing was intended (V-8). If the full-domain grid was intended, re-run the sliced-table experiments.

### U-7 (High). Decoder self-attention α is fixed at 1.0 in both Full LOD experiments

- **Unknown or problematic.** In both Full LOD experiments the decoder self-attention is built without `decay_a`. It therefore always uses the `FullAttention` default of a = 1.0. The CLI `--decay_a` sweep reaches only encoder self-attention and cross-attention. By contrast, Distance Decay passes `decay_a` to all three attentions. The rationale is NOT ESTABLISHED.
- **Why it matters.**
  - "α = 0.5 / 2.0" in Full LOD is not a uniform change of the distance prior.
  - "The same α" means different things in the Distance Decay and Full LOD families.
  - The READMEs claim the opposite (D-28, D-31).
- **Evidence.**
  - `experiments/exp6_lod_post/models/model.py:52` (constructed with no `decay_a`, confirmed on disk) and default `models/attn.py:11`. Same in `exp6_lod_pre/models/model.py:52` and `InformerStack` `:136`.
  - Distance Decay passes it: `experiments/exp1_distance_post_softmax/models/model.py:31,50,52`.
  - `KT/dossiers/exp6_lod_pre.md` F, G2; `KT/dossiers/exp6_lod_post.md` F, G2; `KT/_verification_log_set2.md` claim b.
- **Affected.** Full LOD (Distance Pre-Softmax); Full LOD (Distance Post-Softmax); any Distance Decay vs Full LOD comparison.
- **What would resolve it.** The researcher confirms the intent (V-8). If it was unintended, re-run Full LOD with `decay_a=decay_a` passed at `model.py:52`, or add a control run that holds decoder α at 1.0 in the Distance Decay family.

### U-8 (High). Cross-attention distance |i−j| is computed on misaligned indices

- **Unknown or problematic.** `dist_matrix = |q_idx − k_idx|` uses raw array indices. In cross-attention:
  - queries are decoder positions [0, 48+pred_len);
  - keys are the distilled encoder output, of length 48 after MaxPool stride 2;
  - decoder position i is about time step 48+i, while encoder key j covers about steps 2j..2j+2.

  The true gap is about |48+i−2j|, but the code uses |i−j|. Every forecast query (i ≥ 48) has code-distance ≥ i−47. Encoder layer 2 also measures |i−j| at half resolution. Whether this was intended is NOT ESTABLISHED.
- **Why it matters.** The behaviour follows from the code. Its contribution to the observed horizon trends is NOT ESTABLISHED.
  - Pre-softmax: cross-attention logits for far forecast tokens collapse toward 0, so attention becomes nearly uniform over the encoder.
  - Post-softmax: cross-attention output shrinks toward zero. For pl=336 and a=1 the last row sums to ≤ 0.003.

  Any "distance hurts long horizons" reading may be driven by this artefact rather than by temporal locality.
- **Evidence.**
  - `experiments/exp1_distance_pre_softmax_decay/models/attn.py:28-32` with cross-attention at `models/model.py:52`.
  - `experiments/exp6_lod_post/models/attn.py:38-43` with `models/model.py:54-55`; encoder MaxPool at `models/encoder.py:16`.
  - `KT/dossiers/exp1_distance_pre_softmax_decay.md` C1 and J4; `KT/dossiers/exp1_distance_post_softmax.md` C1 and J7; `KT/dossiers/exp6_lod_pre.md` C3 and G4.
  - `KT/comparisons/distance_family.md` §3 ("Index alignment"); `KT/comparisons/relationship_matrix.md` §6.
- **Affected.** Distance Decay - Pre Softmax; Distance Decay - Post Softmax; Full LOD (Distance Pre-Softmax); Full LOD (Distance Post-Softmax).
- **What would resolve it.** The researcher states the intent (V-8). Then run one ablation per family with cross-attention decay either disabled or computed on time-aligned indices (offset by `seq_len − label_len`, accounting for distillation stride), and compare the long-horizon behaviour.

### U-9 (High). Several "Order" terms carry no order information (name vs code)

- **Unknown or problematic.**
  - **Label + Order - Pre Attention.** O reduces to (L/(L−1))(P_i − P̄)/√512: an affine copy of P with no direction. That is about a 4.5 % rescale of P plus a constant vector.
  - **Label, Order, and Distance.** "Order" and "Distance" are one fixed, content-free Laplacian of P. They cannot be separated from each other, and α cannot be separated from w_ij.
  - **Normalized Delta Ordering in Positional (Legendre) Space.** It computes no delta. The embedding collapses to (1 − 1/p̄)P + μ/p̄, an affine reparameterisation of P with an effective coefficient of about −4.76 on P at L=96.
  - **Normalized Delta Ordering in Semantic Space.** The operator is permutation-equivariant in V, so it adds no order information.
  - **Delta Ordering in Positional (Legendre) Space.** P + ΔP/p̄ forms one fixed table, so Label and Order cannot be separated.

  Whether the authors knew any of this is NOT ESTABLISHED.
- **Why it matters.** Conclusions about "ordering" or "directional information" drawn from these five experiments are not supported by the code. Only four experiments have a data-dependent, directional order signal:
  - Label + Order (Decoupled Value Delta);
  - Full LOD (Distance Pre-Softmax);
  - Full LOD (Distance Post-Softmax);
  - Delta Ordering Semantic Space.

  Normalized Delta Ordering in Semantic Space is data-dependent but permutation-equivariant (`KT/comparisons/relationship_matrix.md` §6).
- **Evidence.**
  - `experiments/exp5_label_order/models/ordering_operator.py:39-50` and `models/embed.py:145-151`.
  - `experiments/exp2_full_paper/models/distance_operator.py:43-75` and `models/embed.py:155-159`.
  - `experiments/Formula-B-pos/models/embed.py:209-220,239`; `experiments/Formula-B-sem/models/embed.py:260-269`.
  - `KT/_verification_log_set1.md` claim g; `KT/_verification_log_set2.md` claim e.
  - `KT/comparisons/lod_matrix.md` §8; `KT/comparisons/formula_matrix.md` §2.
- **Affected.** The five experiments named above, and any family-level "Order helps / hurts" claim.
- **What would resolve it.** Do not read these results as tests of ordering. A real test would need a control with the identical Label and pipeline and a directional term added (`KT/dossiers/Formula-A-pos.md` J7). Researcher intent is V-8.

### U-10 (High). Placement comparisons bundle a normalization change and, in Full LOD, a δ-dropout change

- **Unknown or problematic.**
  - **The placement change bundles normalization.** Moving α from the logits to the probabilities also changes whether attention rows stay stochastic. Post-softmax has no renormalization, so rows sum to less than 1 and the attention branch shrinks relative to the residual. No "post-softmax + renormalize" control exists.
  - **Full LOD bundles a dropout change.** In Full LOD, the pre arm also applies dropout to δ and the post arm does not. Why δ dropout differs is NOT ESTABLISHED.
  - **The Full LOD phase-2 α grids differ.** Pre ran α 2.0 and 0.5; post ran 0.5 only.
- **Why it matters.** "Pre vs post softmax" is not a single-factor test of placement in either family.
- **Evidence.**
  - `KT/comparisons/distance_family.md` §4.
  - `KT/comparisons/full_lod_family.md` §1: `exp6_lod_pre/models/embed.py:128` returns `self.dropout(delta_x)`; `exp6_lod_post/models/embed.py:127` returns `delta_x`.
  - `KT/comparisons/lod_matrix.md` §7.9.
- **Affected.** Distance Decay - Pre Softmax vs Post Softmax; Full LOD (Distance Pre-Softmax) vs Full LOD (Distance Post-Softmax).
- **What would resolve it.** Add a post-softmax-with-renormalization control. Align δ dropout between the Full LOD arms. Run matching α grids in phase 2.

### U-11 (Medium). BatchNorm running statistics are mixed in the shared distillation ConvLayer

- **Unknown or problematic.** The same `ConvLayer` instance, including its `BatchNorm1d`, distils both the hidden state x and the δ stream. In training, the running statistics are updated by both. In eval, which is used for validation, test and the reported MSE, both are normalised with one blended estimate. INFERENCE: the blend is about 0.47 x and 0.53 δ at stationarity. Whether this affected results is NOT ESTABLISHED (UNVERIFIABLE without running).

  In the same experiments, self-attention V never carries the processed hidden state: layer 2 V is an ELU-transformed embedding-level δ. Whether that was intended is NOT ESTABLISHED.
- **Why it matters.** A train/eval mismatch specific to the δ-V experiments could bias their scores relative to the others.
- **Evidence.**
  - `experiments/exp5b_label_order_clean_delta_MV/models/encoder.py:14,83-86`; `experiments/exp6_lod_post/models/encoder.py:14,72-74`.
  - `KT/dossiers/exp5b_label_order_clean_delta_MV.md` C.3 and J2-J3; `KT/dossiers/exp6_lod_pre.md` G5-G6.
  - `KT/_verification_log_set2.md` line 97 (UNVERIFIABLE).
- **Affected.** Label + Order (Decoupled Value Delta); Full LOD (Distance Pre-Softmax); Full LOD (Distance Post-Softmax).
- **What would resolve it.** Re-run with a separate ConvLayer, or with separate BatchNorm, for the δ path, and compare. The researcher confirms the intent (V-8).

### U-12 (Medium). Printed notebook output is the only surviving evidence, some of it has mixed provenance, and many cells are n=1

- **Unknown or problematic.**
  - No `metrics.npy`, `pred.npy`, `true.npy`, checkpoints or per-run logs are in the repository. RMSE, MAPE and MSPE were never printed.
  - Distance Decay - Post Softmax "alpha0.5": 10 of the 12 values exist only as pasted markdown text.
  - Baseline phase 2 was interrupted: pl720 seed2022 stopped mid-training, and pl720 seed2023 never ran.
  - Label only (excluding Temporal Embedding) and Label + Order (Decoupled Value Delta) have no phase 2.
- **Why it matters.** Results cannot be recomputed or re-aggregated. Mixed-provenance numbers can enter tables unnoticed.
- **Evidence.**
  - `KT/shared_environment.md` §9 and §11.
  - `KT/dossiers/exp1_distance_post_softmax.md` §I.3.
  - `KT/dossiers/Baseline.md` G3.
  - `KT/config_matrix.md` §4.
- **Affected.** All experiments.
- **What would resolve it.** Recover the Drive `logs/`, `Informer2020-original/results/` and `checkpoints/` (V-6). Cross-check every paper number against the executed cell output, not against markdown (V-10).

### U-13 (Medium). Library and hardware versions are not recorded

- **Unknown or problematic.**
  - **Library versions.** The torch, NumPy, pandas, SciPy and CUDA versions are NOT ESTABLISHED. `Informer2020-original/requirements.txt` pins `torch==1.8.0, numpy==1.19.4`, and `experiments/Baseline/COLAB_INSTRUCTIONS.md:53` recommends the same, but no notebook installs them. The `np.Inf → np.inf` patch implies NumPy ≥ 2.0 (INFERENCE).
  - **GPU type.** The GPU is a T4 only where notebook metadata says so.
  - **A torch-version branch.** Every `embed.py` contains `padding = 1 if torch.__version__>='1.5.0' else 2`, for example `experiments/exp6_lod_pre/models/embed.py:30`. This is a lexicographic string comparison, so which branch ran depends on the unrecorded torch version string. The source flags it only as inherited (`KT/dossiers/exp6_lod_pre.md` G10). Which branch executed is NOT ESTABLISHED from the repository.
- **Why it matters.** Numerical behaviour cannot be pinned for reproduction, including SciPy Legendre accuracy (U-6) and nondeterminism.
- **Evidence.**
  - `KT/shared_environment.md` §16 and §18.7.
  - `KT/dossiers/Baseline.md` G8.
  - `KT/_verification_log_set1.md` row "Baseline.md G8" (UNVERIFIABLE).
- **Affected.** All experiments.
- **What would resolve it.** Recover any Colab `pip freeze` or version print, if one exists (V-7). In future, print `torch.__version__`, `numpy.__version__`, `scipy.__version__` and the GPU name at the start of every notebook.

### U-14 (Medium). Shell status detection and resume logic can mislabel runs

- **Unknown or problematic.**
  - **Crashes can be marked COMPLETED.** `if python … | tee "$RUN_LOG"; then` tests `tee`'s exit status, not Python's. Scripts that mark COMPLETED on that status (for example `exp1_pre_distance.sh:95-136` and the Label + Order (Decoupled Value Delta) script `sh:144-146`) can label a crashed run COMPLETED.
  - **Stale logs can suppress reruns.** Resume logic skips any run whose log already contains `^mse:` or `STATUS: COMPLETED`, so a stale log from older code would silently suppress a rerun.
  - **One renamed log has no known source.** In the Distance Decay - Post Softmax rerun, the script renamed a pre-existing `…pred336_seed2023.log` whose origin is NOT ESTABLISHED.
- **Why it matters.** It limits trust in any run that was not freshly executed. Where the summaries print "SKIPPED=0" / "Skipped: 0", for example Label + Order - Pre Attention and Normalized Delta Ordering in Positional (Legendre) Space, the impact is nil.
- **Evidence.**
  - `KT/shared_environment.md` §17.
  - `KT/dossiers/exp1_distance_pre_softmax_decay.md` G3.
  - `KT/dossiers/exp5b_label_order_clean_delta_MV.md` §D.2 (Scripts row).
  - `KT/dossiers/exp1_distance_post_softmax.md` G5 and J4.
- **Affected.** Mainly the experiments whose executed scripts are missing, because their skip counts are unknown.
- **What would resolve it.** Check the Drive logs (V-6). In future, use `set -o pipefail` or `${PIPESTATUS[0]}`, as the Label with Temporal Embedding and Full LOD scripts already do.

### U-15 (Low). The dataset file is not checksum-verified

- **Unknown or problematic.** The notebooks download `ETTh1.csv` only if it is absent. The committed CSV has 17421 lines, and the `setup_dataset.sh` run printed `Lines: 17421`. Byte identity with what each notebook used is NOT ESTABLISHED.
- **Why it matters.** Unlikely to change results, but unverified.
- **Evidence.** `KT/shared_environment.md` §16 and §18.8.
- **Affected.** All experiments.
- **What would resolve it.** Checksum the Drive copy against the committed file (V-14).

### U-16 (Low). The git-checkout cleanup semantics are unknown

- **Unknown or problematic.**
  - **Cleanup depends on an unknown git state.** `git checkout ./models/` restores only tracked files, and only if the Drive project root was a git working copy. Whether it was, and what its index held at each run, is NOT ESTABLISHED.
  - **Untracked modules persist.** Copied files such as `distance_operator.py`, `ordering_operator.py` and `test_attn.py` are not removed.
  - **Evidence conflicts across dates.** `exp1_remaining_ball.sh:103` says "the directory isn't a git repo" (May). The Full LOD notebooks print "Updated 7 paths from the index" (August) (D-6).
- **Why it matters.** Mostly harmless: `KT/shared_environment.md` §13 finds no experiment imports another's leftover module. But it is the basis of the U-5 "index-model" reasoning.
- **Evidence.** `KT/shared_environment.md` §12.4, §13, §18.5-18.6.
- **Affected.** The scripts with cleanup; U-5.
- **What would resolve it.** Check the Drive git state (V-4).

---

## 3. Missing configurations and artifacts

Everything below is referenced by a notebook, script, README or runner path but is **absent from the repository**, or present in a form that is not what executed. "Where to look" points to the most plausible recovery location; none has been checked.

| # | Missing item | Referenced by (evidence) | Status | Where to look |
|---|---|---|---|---|
| M-1 | Entire Drive folder `Informer2020/`: `main_informer.py` (7204 B), `exp/`, `data/`, `models/`, `utils/`, `.git` | `experiments/Baseline/baseline_phase1.sh:9,26`; `baseline_phase2.sh:8,25`; `BaseLine_Model (1).ipynb` cell 1 listing | Not in repo or git history | Google Drive `MyDrive/Dist-Abl-PRL-All-Exs-ETTH1/Informer2020/` |
| M-2 | `.git` remote URL and commit of `Informer2020/` | nb cell 1 shows a `.git` directory | NOT ESTABLISHED | the same Drive folder (`git remote -v`, `git log -1`) |
| M-3 | `Informer2020/baseline_phase2.sh` as executed | nb cell 5 ran it; absent from the nb cell 1 listing | Content NOT ESTABLISHED (printed configs match the repo file) | Drive `Informer2020/` |
| M-4 | Upstream vanilla Informer2020 source | needed to diff `00073ab` / the Baseline against upstream | Not in repo | upstream repository (`KT/dossiers/Baseline.md` §D) |
| M-5 | Executed `exp1_pre_distance.sh` (6344 B, Apr 5) | `exp1_phase1_pre.ipynb` cell 3 `ls`; repo copy is 7214 B, added `663f97e` 2026-08-16 | Repo copy is not what ran | Drive version history of that file |
| M-6 | Executed `exp1_pre_dist_phase2.sh` | `exp1_phase1_pre.ipynb` cell 9 | Repo copy passes `--decay_a`, which the V0 argparse would reject | Drive version history |
| M-7 | `exp1_post_phase1.sh` (7463 B) and `exp1_post_phase2.sh` | `exp1_post.ipynb` cells 3, 6, 11 | Absent from repo and git history | Drive `experiments/exp1_distance_post_softmax/` |
| M-8 | `exp1_alpha0.5.sh` (no underscore) | `Exp1_post_alpha0_5.ipynb` cell 6 → "No such file or directory" | Never existed under that name; repo has `exp1_alpha_0.5.sh` | n/a (filename mismatch) |
| M-9 | `experiments/exp1_distance_post_softmax/setup_dataset.sh` | `Exp1_post_alpha0_5.ipynb` cell 2 (ran successfully) | Absent; a same-named file exists only in `experiments/Baseline/` | Drive |
| M-10 | Origin of the pre-existing `…pred336_seed2023.log` renamed by `exp1_remaining_ball.sh` | `Exp1_post_alpha0_5.ipynb` cell 7 output | NOT ESTABLISHED | Drive `logs/` |
| M-11 | Drive `exp1_distance_post_softmax/models/model.py` as of 2026-05-16 | needed to confirm the U-3(b) override | Assumed equal to repo copy (committed 2026-04-21, unchanged) | Drive version history |
| M-12 | Executed `exp2_phase1.sh` (7821 B) | `exp2.ipynb` cell 2 `ls`; repo copy 7859 B (`663f97e`) is a 6-run α sweep, but 2 runs printed | Repo copy is not what ran | Drive version history |
| M-13 | `exp2_phase2.sh` | `exp2.ipynb` cell 10 | Absent from repo and history; phase-2 α unknown | Drive |
| M-14 | Pre-`00073ab` `distance_operator.py` | Label, Order, and Distance runs (Apr 5) predate the first commit; the on-disk version was rewritten in `12dddbf` (May 16) | Which version ran: NOT ESTABLISHED (mathematically equivalent for L1) | Drive version history |
| M-15 | `exp3_label_only.sh` (8665 B) | `exp3.ipynb` cells 2, 5 | Absent; repo `exp3_phase1.sh` (9543 B, `663f97e`) contradicts the printed `distil`/`mix` | Drive |
| M-16 | `exp3b.sh` (9272 B) and the executed `exp3b_phase2.sh` | `exp3b.ipynb` cells 3, 6, 9 | `exp3b.sh` absent; the repo `exp3b_phase2.sh` (`095579f`, 2026-08-16) contradicts the printed `distil`/`mix` | Drive |
| M-17 | `formula-A-pos-ph2.sh` (lower case) | `Ordering_Formula_A_Pos.ipynb` cell 6 | Repo tracks `Formula-A-pos-ph2.sh`; the printed banner matches it, but byte identity is NOT ESTABLISHED | Drive |
| M-18 | Runner V0 (Apr 5): `main_informer.py`, `exp/exp_informer.py`, `exp/exp_basic.py`, `data/data_loader.py`, `utils/*` | Namespace key set of all April runs (`KT/shared_environment.md` §5) | Matches no committed version | Drive version history of `Informer2020-original/` |
| M-19 | Runner snapshots for 16 May (inferred E0) and 5–11 Aug (inferred E1 `849ad99`) | `KT/shared_environment.md` §18.2; Formula dossiers J1 | Inferred only | Drive version history |
| M-20 | Drive repo git state (working copy? HEAD/index) at each run | `git checkout ./models/` in many scripts; "Updated 7 paths from the index" in the Full LOD notebooks | NOT ESTABLISHED | Drive `.git` |
| M-21 | Contents of `Informer2020-original/models/` immediately before each run | `KT/shared_environment.md` §18.6 | NOT ESTABLISHED | Drive revision history |
| M-22 | Per-run log files (e.g. `logs/exp6_lod_pre_*`, `logs/exp6_lod_post_*`) | every script `tee`s to `$PROJECT_ROOT/logs/…`; `README-E6-Pre` lines 136-138 | No `logs/` in repo | Drive `logs/` |
| M-23 | `Informer2020-original/results/<setting>/{metrics,pred,true}.npy` and `checkpoints/<setting>/checkpoint.pth` | `Informer2020-original/exp/exp_informer.py:132-134,219-228` | Not in repo (only two empty Baseline checkpoint dirs) | Drive |
| M-24 | Library versions (torch, NumPy, pandas, SciPy, CUDA) | `requirements.txt` pins never installed; SciPy not pinned anywhere | NOT ESTABLISHED | Colab session logs, if any |
| M-25 | GPU type for notebooks without `metadata.colab.gpuType` | `KT/shared_environment.md` §18.7; `README-E6-POST.md:362` asserts T4 | NOT ESTABLISHED for those notebooks | notebook metadata / Colab history |
| M-26 | `mse_mae_scores_sorted.txt` | `experiments/exp1_distance_pre_softmax_decay/README-E1.md:112,127` | Deleted in commit `d1e347c`; not a notebook output | git history (`d1e347c^`) |
| M-27 | Checksum of the downloaded `ETTh1.csv` | `KT/shared_environment.md` §16 | NOT ESTABLISHED | Drive copy |
| M-28 | Sources of hard-coded reference numbers in scripts and READMEs | see D-19 to D-21, D-26, D-29, D-40 | Not found in any notebook output | researcher notes / other runs |
| M-29 | Content of `README-DEEP.md` in `exp2_full_paper` | the file exists but is 0 bytes | Empty | none |

Count: 29 items.

---

## 4. Ambiguous implementation details per experiment

These are details where the code is clear but its executed version, or the intent behind it, is not established, or where the code's behaviour is easy to misread. Items already ranked in Section 2 are cross-referenced, not repeated in full.

### 4.1 Baseline

1. Every model component is NOT ESTABLISHED as executed: PE presence, cross-attention type, ProbSparse sampling details. The `00073ab` tree is a *candidate* reference only (`KT/dossiers/Baseline.md` §B and §C).
2. Whether the Drive code seeded anything: NOT ESTABLISHED (J5).
3. Under the candidate reference, ProbSparse samples keys with `torch.randint` (`Informer2020-original/models/attn.py:54`) in both training **and test**. Whether the executed Baseline's test MSE has this stochastic component depends on unrepoed code (§C).
4. The content of the executed `baseline_phase2.sh`. Printed configs match the repo file, but the file was absent from the cell 1 listing (J4).
5. Why ProbSparse attention and why a phase-2 context-length schedule were used only here. The motivation is unknown (§E3, J7).
6. The local `run_phase1_baseline.sh` attempt left empty checkpoint and result directories dated May 16. What happened is NOT ESTABLISHED (G2, J8). With the current tree that script would raise `TypeError` (`exp_informer.py:55` vs `models/model.py:13-18`).
7. Phase 1 pred96 (sl96) and phase 2 pred96 (sl168) are different configurations, not replicates (§F).

### 4.2 Distance Decay - Pre Softmax

1. How α reached the model: U-3(a). The executed scripts are missing: M-5, M-6.
2. Multiplicative decay on the logits pulls distant logits toward **0**, not toward −∞. It acts as a per-pair temperature, and with negative logits it can give distant keys *more* weight. Whether this was the intended "locality" mechanism is NOT ESTABLISHED (`KT/dossiers/exp1_distance_pre_softmax_decay.md` §C1; `KT/comparisons/distance_family.md` §3 toy example).
3. Cross-attention decay on misaligned indices: U-8. Whether cross-attention was meant to be decayed at all is unknown (§E3, J4).
4. Encoder layer 2 measures |i−j| on half-resolution indices, so the same a decays about twice as fast per original timestep (§C1).
5. Sinusoidal PE is removed at the same time as D is added (`models/embed.py:109`). No "PE removed, no D" control exists, so the variant is not single-factor against vanilla (§F).
6. `--attn full` is forced because `ProbAttention` has no `decay_a` (`attn.py:53`). That is a structural difference from the Baseline (§F).
7. Edge cases: a=0 gives α ≡ 0.5; a<0 zeroes the diagonal. These are not exercised (G7).

### 4.3 Distance Decay - Post Softmax

1. How α was applied in the April runs (M-7), and why the May runs executed a=1.0 (U-3(b)).
2. Rows are not renormalized after α, so attention is sub-stochastic. Whether that was intended is NOT ESTABLISHED (§E3, J6).
3. Why α was changed with `sed` on a default rather than through `--decay_a` is unknown (§E3).
4. `test_attn.py` is copied into `models/` but imported nowhere. It is inert (§A).
5. `git checkout ./models/` at `exp1_alpha_0.5.sh:106` was never reached in the recorded May session, which was interrupted (G4). See D-6 for the "isn't a git repo" comment.
6. With `output_attention=True`, the returned map would be the decayed, unnormalized Â, not a probability map. It was unused in all runs (G7).
7. Cross-attention misalignment: U-8.

### 4.4 Label, Order, and Distance

1. Phase-2 α: U-3(c). Executed scripts: M-12, M-13.
2. Which `distance_operator.py` ran: the pre-`00073ab` version, the `00073ab` [B,L,L,D] version, or the on-disk `cdist` version. All are mathematically equivalent for L1, and they differ only in memory and floating point (`KT/dossiers/exp2_full_paper.md` §A "Version caveat", C4, J).
3. The operator's docstring describes X as "token embeddings" and Δx as a "feature-space displacement" (`distance_operator.py:14,17`), but the call site feeds the Legendre P (`embed.py:155`). The "feature-space weighting" w_ij is therefore a function of position only. Why the operator is applied to a constant P rather than to the data is NOT ESTABLISHED (§E3, G6).
4. "Order" and "Distance" form one inseparable operator, and α is inseparable from w_ij (§F). See U-9.
5. Only an upper bound on the size of `distance_pos` is derived (‖·‖ < 0.3066 for L=96, a=1). Its actual size is NOT ESTABLISHED (C3, J).
6. W is not row-normalized (Σ_j W_ij ≠ 1). The output is scaled by a fixed 1/√512 with no learnable scale (C2).
7. The operator adds no parameters and no gradient path (C5). The notebook's "adds representational capacity" is contradicted (D-9).
8. `distance_operator.py` exists only in this experiment. Some copy was present at run time, because all 11 runs completed, but which copy is NOT ESTABLISHED (G10).

### 4.5 Label only (excluding Temporal Embedding)

1. The executed script `exp3_label_only.sh` (M-15): its arguments, the files it copied, and whether `git checkout` ran (J).
2. The `distil`/`mix` contradiction between the repo script and the printed Namespace (U-4).
3. Why the Legendre table is normalized over `max_len=5000` rather than the sequence length, why there are 512 polynomial degrees, and why the scaling is 1/√d_model: NOT ESTABLISHED (§E3, J). See U-6.
4. Temporal embedding is constructed but never used (`models/embed.py:102`), and `x_mark` is passed in but ignored. The run name still says `ebtimeF` (G10). The model has no calendar information at all (C5).
5. Whether the on-disk `models/*.py` (mtime 2026-03-20) are byte-identical to what was copied on 2026-04-05. The mtimes are weak support only (J).
6. Encoder position n and decoder position n receive the same label P[n], although decoder position 0 is 48 steps later. This property is shared with vanilla PE (C1).

### 4.6 Label with Temporal Embedding

1. `exp3b.sh` is missing, and the committed `exp3b_phase2.sh` does not reproduce the logged `distil`/`mix` (M-16; `KT/dossiers/E-96-3b-Label-Temporal-Controlled.md` G1).
2. The bare top-level `from legendre_embedding import …` (`models/embed.py:5`) resolves to the root-level copy through `sys.path[0]`. Which Legendre file the missing phase-1 script resolved is NOT ESTABLISHED, but all sliced-table copies are semantically identical (G3; `KT/comparisons/lod_matrix.md` §2).
3. What `git checkout -- ./models/` restored on 2026-04-05, before the first commit, is NOT ESTABLISHED (G4).
4. Whether the on-disk `models/*` (mtime 2026-03-24) equal what was copied (J).
5. No matched vanilla sinusoidal+temporal run exists. The README itself marks it "TODO: unverifiable" (`README.md:45`) (§E3).

### 4.7 Label + Order - Pre Attention

1. O is algebraically (L/(L−1))(P_i − P̄): no direction and no gradient. The diagonal mask is a no-op (U-9; `KT/dossiers/exp5_label_order.md` C.2, G1). Whether the authors knew this is NOT ESTABLISHED (§E3).
2. The rationale for the extra 1/√d_model scaling goes no further than the comment "matching Exp 2 approach" (`embed.py:147`) (§E3).
3. The operator materialises [B,L,L,D] float32 every forward pass, up to about 3600 MiB per decoder call at pred192 plus a masked copy. That is an inefficiency for a constant result (C.2). The dossier text "~3.6 GiB" is a unit slip: see D-50.
4. The executed runner: U-4 (§A.1, J1).
5. Whether the Legendre rows are near-orthogonal on the sampled grid was not computed (J4).
6. **RESOLVED:** Label + Order - Pre Attention vs Label with Temporal Embedding *is* single-factor in code. The only change is `+ ordering_pos/√512` (verifier note in §F; `KT/comparisons/lod_matrix.md` §7.3).

### 4.8 Label + Order (Decoupled Value Delta)

1. BatchNorm statistic mixing in the shared ConvLayer: U-11.
2. Why the *same* ConvLayer instance distils Δ, and whether V being non-residual at layer 2 was intended: NOT ESTABLISHED (`KT/dossiers/exp5b_label_order_clean_delta_MV.md` §E3, J3).
3. Why the decoder receives no order signal. The docstring says only "standard approach (no delta for decoder)" (`embed.py:164`) (§E3).
4. Δ gets no dropout while the Q/K stream does, an asymmetric regularisation (G3).
5. After distillation Δ_0 is no longer zero, and circular padding mixes Δ_95 into position 0 (C.3, G4-G5).
6. `delta_queries` and `delta_keys` are dead parameters (`attn.py:202`). `InformerStack` is broken with the tuple embedding but unused (G6, G8).
7. The executed runner: U-4. The first commit postdates the run (`KT/_verification_log_set2.md` line 85, UNVERIFIABLE).
8. Only one run per horizon exists and there is no phase 2, so the repeat-run variance is unknown (J4).

### 4.9 Full LOD (Distance Post-Softmax)

1. Which code post phase-2 runs 5–12 imported: U-5.
2. Decoder self-attention α is fixed at 1.0: U-7.
3. Why δ dropout was removed relative to the pre arm: NOT ESTABLISHED (`KT/dossiers/exp6_lod_post.md` §E3, J4).
4. Rows do not sum to 1, because there is no renormalization. The value bias scales with the row sum (G3; U-10).
5. The Legendre grid depends on L, so encoder and decoder labels differ, and it differs from the Label + Order (Decoupled Value Delta) grid. It is rebuilt every forward pass in a 510-step Python loop (G6; U-6).
6. Decoder δ is 0 over the interior of the forecast segment, so decoder self-attention V is mostly the projection bias there (`KT/comparisons/lod_matrix.md` §3).
7. The contents of the Drive git index that `git checkout ./models/` restored (J2).

### 4.10 Full LOD (Distance Pre-Softmax)

1. Concurrency with the post notebook: U-5 (`KT/dossiers/exp6_lod_pre.md` G1, J1).
2. Decoder self-attention α is fixed at 1.0: U-7. Why dropout was added to δ here, and why the Legendre implementation differs from Label + Order (Decoupled Value Delta)'s: NOT ESTABLISHED (§E3, J4).
3. Multiplicative pre-softmax decay is a per-pair temperature, not monotone suppression (C3). This contradicts the README wording "sharper suppression mechanism" (D-27).
4. Cross-attention misalignment: U-8. Encoder layer 2 distance runs on downsampled indices (G4).
5. With a=2 and i=383 (P=336), α ≈ 8.9e-6 for all cross-attention keys, so cross-attention becomes an almost uniform average. This is inferred from the formula (C3).
6. Decoder V is mostly the bias for prediction positions (C2, G7).
7. The `padding = 1 if torch.__version__>='1.5.0' else 2` string comparison (`embed.py:30`, G10) is present in every `embed.py`. See U-13.
8. Torch, CUDA and GPU versions are not printed (J3).

### 4.11 Delta Ordering in Positional (Legendre) Space

1. The executed `exp_informer.py` is inferred to be the `849ad99` style (positional `pe_mode`). It is NOT ESTABLISHED (`KT/dossiers/Formula-A-pos.md` §A, J1).
2. Lower-case versus capital-F phase-2 script name: M-17 (J2).
3. Why the grid uses `max_len=5000`, why p̄ is the normalizer, and why P is kept in the sum when the name says "Delta Ordering": NOT ESTABLISHED (§E3, J5).
4. P + O forms one fixed, input-independent table, so Label and Order cannot be separated (C5; U-9).
5. A boundary spike at j=1 gives ‖O_1‖ ≈ 5.6–7.7 against a mean of about 0.2–0.4. These figures come from the dossier author's own computation and assume scipy was accurate (C3, G5; U-6).
6. The relative norms of X, P and O were not logged in this experiment (G6, J4).
7. Which in-repo experiment is the correct Label-only comparator, with the same Legendre bytes and the same pipeline: NOT ESTABLISHED (J7).

### 4.12 Delta Ordering Semantic Space

1. Why this experiment uses `DataEmbedding_delta_pos` (Δ_0 = X_0, unnormalized, no P) rather than the shared tree's `DataEmbedding_ordering_sem` (δ_0 = 0, normalized). The latter is the structural mirror of Delta Ordering in Positional (Legendre) Space (`KT/dossiers/formula-A-sem.md` §E2, J2; `KT/comparisons/formula_A.md` §3).
2. Why no normalization and no Label P, when the positional variant has both: NOT ESTABLISHED (§E3).
3. Boundary double-counting: E_0 = 2X_0 + T_0, which includes a doubled bias 2b. Its impact is NOT ESTABLISHED (G3, J3).
4. The decoder forecast segment gets zero ordering signal for 50 ≤ j ≤ L−2, plus a circular-wrap artefact at j = L−1 (C5, G4, J3).
5. Because Δ is linear in X, the model can largely absorb it into the TokenEmbedding weights. The effect of "ordering" therefore cannot be separated from "PE removed" (§F2).
6. Why the concurrent copy at 12:46:16 by the positional delta experiment did not affect runs 7–12 here: per-session Drive caching and separate Drives are both possible. NOT ESTABLISHED (G7, J4).
7. The class name and mode `delta_pos` describe the "positional pathway" slot, not the reference space (G1; D-38).

### 4.13 Normalized Delta Ordering in Positional (Legendre) Space

1. It computes no delta. The embedding collapses to an affine function of P (U-9). Why the sign μ − P_i was chosen, and whether the collapse was known: NOT ESTABLISHED (`KT/dossiers/Formula-B-pos.md` §E3, J4).
2. Whether the Colab-time `exp_informer.py` matched `fc48916`/`c107b25`, which carry the unchanged `849ad99` content (J1).
3. Whether a concurrent job replaced `legendre_embedding.py` between the copy and the import (G.9, J2; U-5).
4. The decoder normalizer p̄ changes with pred_len (0.1737 / 0.1576 / 0.1400 / 0.1260), so the effective ordering scale differs by horizon (G4).
5. The phase-1 and phase-2 resume guards differ: "STATUS: COMPLETED" vs `^mse:` (G11).
6. Why phase 2 was run despite the phase-1 decision rule. The README says only that it "wins ONE" (J6).

### 4.14 Normalized Delta Ordering in Semantic Space

1. O is permutation-equivariant in V and collapses to (1 − 1/x̄)V + μ/x̄. Whether this was known is NOT ESTABLISHED (`KT/dossiers/Formula-B-sem.md` C.7–C.8, J3).
2. On the decoder input, the mean includes the zero placeholders, weighted 0.50 to 0.875 by horizon, so the centring reference is mostly the conv bias. All interior placeholder rows get an identical V + O vector (C.13, G5).
3. The norm gradient would be undefined if some ‖V_k‖ = 0. That was not observed (NOT ESTABLISHED either way) (C.11).
4. How the session that overlapped with Normalized Delta Ordering in Positional (Legendre) Space interacted with this one. The executed class is established by its tags; the mechanism is not (J2; U-5).
5. Why phase 2 was run after the phase-1 rule said "stop" (`ph1:189`; J6).
6. The SciPy and torch versions (J4).

---

## 5. Potential confounders per comparison

"Code-level verdict" is taken from the family matrices. A SINGLE-FACTOR verdict is a statement about code only. **Every comparison additionally inherits U-2 (no seeding)**, so no pair has a known noise floor. That is not repeated in each row.

| # | Comparison | Code-level verdict | Code confounders | Run-level confounders | Source |
|---|---|---|---|---|---|
| C-1 | Baseline vs any experiment | MULTI | unrepoed model code; ProbSparse vs Full; PE presence in Baseline unknown; PE removed in all 13 others | phase-2 context 168/168 and 336/336 vs 96/48; horizons 24/720 only in Baseline; V0 runner of a separate folder | `KT/comparisons/relationship_matrix.md` §3, §5; U-1 |
| C-2 | Distance Decay - Pre Softmax vs Distance Decay - Post Softmax | One code block (`attn.py` only); conceptually 2 factors | placement bundled with normalization (rows stochastic vs sub-stochastic); no renormalized-post control | effective α of every run NOT ESTABLISHED; April scripts missing or post-dated; the May "alpha0.5" set is a=1.0 per code and mostly pasted markdown | `KT/comparisons/distance_family.md` §4; U-3, U-10 |
| C-3 | Distance Decay (either) vs Full LOD (either) | MULTI | Full LOD adds L and O; decoder self-attention α = CLI in Distance Decay vs fixed 1.0 in Full LOD | V0 vs V2 runner; α established only for Full LOD | `KT/comparisons/relationship_matrix.md` §5; U-7 |
| C-4 | Label only (excluding Temporal Embedding) vs Label with Temporal Embedding | SINGLE (+T) | none in code (an unused buffer is dropped; import mechanism differs) | Label only has n=1 per horizon and no phase 2; both executed scripts missing; `distil`/`mix` contradiction in both repo scripts | `KT/comparisons/label_family.md` §3; `KT/comparisons/lod_matrix.md` §7.11 |
| C-5 | Label with Temporal Embedding vs Label, Order, and Distance | SINGLE (+ fixed O_D table) | O and D inseparable; α and w_ij inseparable | phase-2 α of Label, Order, and Distance NOT ESTABLISHED; phase-2 grids differ ({48, 96, 192} vs {48, 96, 192, 336}); `distance_operator.py` version unknown | `KT/comparisons/label_family.md` §3; U-3(c) |
| C-6 | Label with Temporal Embedding vs Label + Order - Pre Attention | SINGLE (+ affine P term) | the "Order" term is about a 4.5 % rescale of P plus a constant; it isolates no order information | same V0 runner (unknown); overlap {48, 96, 192} × 3 | `KT/comparisons/lod_matrix.md` §7.3; U-9 |
| C-7 | Label + Order - Pre Attention vs Label, Order, and Distance | SINGLE (operator weights swapped) | three weight properties change together: index decay, P-space similarity, removal of the 1/(L−1) normalization; both are fixed tables of P | phase-2 α of Label, Order, and Distance NOT ESTABLISHED | `KT/comparisons/relationship_matrix.md` §4 item 1; `KT/comparisons/lod_matrix.md` §7.4 |
| C-8 | Label with Temporal Embedding vs Label + Order (Decoupled Value Delta) | SINGLE (one mechanism) | removing the hidden state from V and inserting δ happen together; BatchNorm sharing on δ | Decoupled Value Delta: phase 1 only, n=1 | `KT/comparisons/lod_matrix.md` §7.5; U-11 |
| C-9 | Label + Order - Pre Attention vs Label + Order (Decoupled Value Delta) | MULTI (≥8) | operator, input tensor (P vs X), injection site, V decoupling, decoder order, scaling, dropout, BatchNorm sharing, Q/K stream | 11 vs 2 runs; same V0 runner (unknown) | `KT/comparisons/label_order_family.md` §3; `KT/comparisons/lod_matrix.md` §7.6 |
| C-10 | Label + Order (Decoupled Value Delta) vs Full LOD (Distance Post-Softmax) | MULTI (3) | distance added; Legendre variant (sliced vs per-length); decoder self-attention V ← δ | V0 vs V2 runner; no phase 2 on the Decoupled side; U-5 on the Full LOD side | `KT/comparisons/full_lod_family.md` §2; `KT/comparisons/lod_matrix.md` §7.7 |
| C-11 | Label + Order (Decoupled Value Delta) vs Full LOD (Distance Pre-Softmax) | MULTI (4) | as C-10 plus dropout on δ | as C-10 | `KT/comparisons/lod_matrix.md` §7.8 |
| C-12 | Full LOD (Distance Pre-Softmax) vs Full LOD (Distance Post-Softmax) | MULTI (2) | placement with normalization; δ dropout in pre only | phase-2 α grids differ (pre 2.0 and 0.5, post 0.5); concurrent Drive runs (U-5); both leave decoder α at 1.0 | `KT/comparisons/full_lod_family.md` §1; `KT/comparisons/lod_matrix.md` §7.9 |
| C-13 | Label, Order, and Distance vs Full LOD (either) | MULTI (≥10) | every primitive implemented differently (Label grid, Order operator, input, injection, Distance location, w_ij, V source, dropout, distillation of δ, signature) | V0 vs V2; phase-2 grids differ; α hard-coded vs swept | `KT/comparisons/lod_matrix.md` §7.10 |
| C-14 | Delta Ordering in Positional (Legendre) Space vs Normalized Delta Ordering in Positional (Legendre) Space | SINGLE (one operator line) | the operator bundles three properties (local vs global reference, directional vs reflective, δ_0 boundary); both ordering terms are fixed linear transforms of the same P | same runner and dates; concurrency minor (U-5) | `KT/comparisons/formula_matrix.md` §3; `KT/comparisons/formula_B.md` §5 |
| C-15 | Delta Ordering in Positional (Legendre) Space vs Delta Ordering Semantic Space | MULTI (4) | reference space (P vs X); boundary (δ_0 = 0 vs Δ_0 = X_0); normalization (÷p̄ vs none); raw P added vs not | overlapping phase-2 windows (U-5) | `KT/comparisons/formula_A.md` §3; `KT/comparisons/formula_matrix.md` §3.1 |
| C-16 | Normalized Delta Ordering in Positional (Legendre) Space vs Normalized Delta Ordering in Semantic Space | MULTI (3) | P added vs not; ordering reference P vs V; gradient through the ordering only in sem | overlapping windows (U-5) | `KT/dossiers/Formula-B-pos.md` §F; `KT/comparisons/formula_B.md` |
| C-17 | Delta Ordering Semantic Space vs Normalized Delta Ordering in Semantic Space | MULTI (2+) | operator (reference and sign) plus normalization; boundary rule; directional vs permutation-equivariant | same runner | `KT/comparisons/formula_matrix.md` §3.4 |
| C-18 | Label with Temporal Embedding vs either positional Formula variant | SINGLE in code (X+T+P + one fixed table on the same P values) | — | **cross-runner** (V0 Apr 5 vs V2 Aug), so environment-confounded | `KT/comparisons/relationship_matrix.md` §3, §5; `KT/comparisons/formula_matrix.md` §4 |
| C-19 | Label + Order - Pre Attention vs Normalized Delta Ordering in Positional (Legendre) Space | Same term family, different coefficient (about +0.045 vs about −5.76 on P_i − P̄) | — | cross-runner (V0 vs V2) | `KT/comparisons/formula_matrix.md` §4 |
| C-20 | Full LOD α sweeps (within each folder) | same code, α from CLI (printed) | decoder self-attention stays at 1.0, so the sweep is not uniform | phase 1 single runs; phase 2 exposed to U-5 | `KT/comparisons/relationship_matrix.md` §4 item 7; U-7 |
| C-21 | Distance Decay α sweeps (within each folder) | same code | — | α labels not proven to be the executed α (possibly all 1.0) | U-3(a), U-3(b) |
| C-22 | Phase 1 vs phase 2 in the same folder ("seed2021" in both) | same code | Baseline only: context length changes for pred ≥ 96 | unseeded, so not replicates of each other | `KT/dossiers/Baseline.md` §F; U-2 |
| C-23 | Any V0 (Apr 5) experiment vs any V2 (Aug) experiment | — | — | the runner, data loader and training loop used on Apr 5 are NOT ESTABLISHED | `KT/comparisons/relationship_matrix.md` §5; U-4 |

Count: 23 comparisons.

---

## 6. Unresolved research questions

Everything in this section is a **question or a hypothesis, not a finding**. "HYPOTHESIS" marks a statement that appears in notebook markdown or README text, or a mechanism suggested by code reading, that no controlled evidence in the repository supports. "OPEN QUESTION" marks something the current evidence cannot answer.

| # | Question | Label | Why the current evidence cannot answer it |
|---|---|---|---|
| Q-1 | Does any positional variant beat vanilla sinusoidal PE under the same full-attention, 96/48 configuration? | OPEN QUESTION | No config-matched baseline exists (U-1). |
| Q-2 | Does the decay exponent a matter in the Distance Decay family? The notebook markdown says "too much distance decay hurts longer horizon" (`KT/dossiers/exp1_distance_pre_softmax_decay.md` §E1). | HYPOTHESIS | The effective α of the April runs is unknown and may be 1.0 throughout (U-3). |
| Q-3 | Is post-softmax decay worse than pre-softmax? The author's post-hoc reading in `exp1_post.ipynb` cells 8, 14 and 15 (`KT/dossiers/exp1_distance_post_softmax.md` §E1) says so. | HYPOTHESIS | Placement is bundled with normalization, and in Full LOD also with δ dropout (U-10). α is unverified. There is no noise floor (U-2). |
| Q-4 | Is long-horizon degradation in the distance variants caused by decay on misaligned cross-attention indices? | HYPOTHESIS (suggested by code) | The mechanism follows from the code, but its effect on the metrics is NOT ESTABLISHED (U-8). |
| Q-5 | Does the Legendre Label itself help, independently of being at least 16× smaller in norm than sinusoidal PE and confined to x ∈ [−1, −0.962]? | OPEN QUESTION | The basis is confounded with magnitude and domain. SciPy accuracy is unknown (U-6). |
| Q-6 | Does "orthogonal labelling" stabilise long horizons? The claim appears in `exp3b.ipynb` markdown cell 11 (`KT/dossiers/E-96-3b-Label-Temporal-Controlled.md` §F). | HYPOTHESIS | The rows actually used are not orthogonal, and the claim rests on 3 unseeded runs. |
| Q-7 | Was Label only's poor result caused by removing temporal embedding? `exp3.ipynb` markdown cell 7 says so. | HYPOTHESIS | The comparison with Label with Temporal Embedding is single-factor in code, but Label only has n=1 per horizon and is unseeded (C-4). |
| Q-8 | Does explicit ordering information improve forecasting? | OPEN QUESTION | Five of the "order" variants carry no directional information (U-9). The data-dependent variants bundle the order signal with V decoupling, BatchNorm sharing or other factors (C-8 to C-11). |
| Q-9 | Does semantic-space ordering differ from positional-space ordering? | OPEN QUESTION | Both positional-vs-semantic pairs are multi-factor (C-15, C-16). |
| Q-10 | Does adding Distance to Label + Order help? | OPEN QUESTION | Label + Order (Decoupled Value Delta) vs Full LOD changes 3–4 factors and crosses runner versions (C-10, C-11). |
| Q-11 | Does the decoder self-attention α matter in Full LOD? | OPEN QUESTION | It was never varied (U-7). |
| Q-12 | Did BatchNorm statistic mixing bias the δ-V experiments? | OPEN QUESTION | Cannot be checked without running (U-11). |
| Q-13 | Are any between-variant differences larger than run-to-run variation? | OPEN QUESTION | No seeding. Same-label spreads of up to about 0.24 MSE are visible in the dossiers (U-2). |
| Q-14 | Did any Full LOD phase-2 run execute the other arm's code? | OPEN QUESTION | Only VM-local timestamps exist (U-5). |
| Q-15 | Would a "PE removed, no distance" control perform like Distance Decay? | OPEN QUESTION | No such control exists (`KT/dossiers/exp1_distance_pre_softmax_decay.md` §F). |
| Q-16 | Is Normalized Delta Ordering in Semantic Space effectively "Informer with no positional encoding"? | HYPOTHESIS (suggested by code) | The operator is permutation-equivariant (`KT/dossiers/Formula-B-sem.md` §F). No run with PE simply removed exists to confirm it empirically. |
| Q-17 | Does the Full LOD per-length Legendre grid behave differently from the sliced table? | OPEN QUESTION | The grid change is never isolated. It always co-occurs with distance and decoder δ (C-10). |

Count: 17 questions.

---

## 7. Items requiring manual verification by the researcher

Only the researcher can check these. They need access to Google Drive or Colab, or knowledge of intent.

| # | What to check | Why (links) |
|---|---|---|
| V-1 | **Google Drive `Informer2020/`**: list its full contents, and record `git remote -v` and `git log -1` in it. Diff it against the repo's `00073ab` tree. | U-1; M-1 to M-3 |
| V-2 | **Google Drive version history or Trash** for the missing or post-dated scripts M-5 to M-17, especially the April versions of `exp1_pre_distance.sh`, `exp1_post_phase1.sh`, `exp1_post_phase2.sh`, `exp2_phase1.sh`, `exp2_phase2.sh`, `exp3_label_only.sh` and `exp3b.sh`. | U-3, U-4 |
| V-3 | **Drive version history** of `Informer2020-original/main_informer.py`, `exp/exp_informer.py`, `data/data_loader.py` and `utils/*` around 2026-04-05, 2026-05-16, 2026-08-05 and 2026-08-16. | U-4; M-18, M-19 |
| V-4 | Whether the Drive project root was a git working copy, and its HEAD/index on each run date. This bears on the "isn't a git repo" comment vs "Updated 7 paths from the index". | U-16; M-20; D-6 |
| V-5 | Whether the overlapping notebooks (16 Aug Full LOD pre/post; 5 Aug Formula notebooks) ran under the **same Google account and Drive**, and the Drive revision history of `Informer2020-original/models/*.py` and of the root `legendre_embedding.py` on those days. | U-5 |
| V-6 | Whether the Drive `logs/`, `Informer2020-original/results/` and `checkpoints/` still exist. Recover them if so. | U-12, U-14; M-22, M-23 |
| V-7 | **Colab library versions**: any `pip freeze`, version print or session record giving torch, NumPy, SciPy, CUDA and GPU type. Record the torch version string, which determines the `embed.py` padding branch. | U-13; M-24, M-25 |
| V-8 | **Intended behaviour** of these design choices. Each is a confirmed code fact whose intent is unknown:<br>(a) multiplicative decay on logits rather than additive (ALiBi-style), and whether "suppression" was the intent;<br>(b) sub-stochastic post-softmax rows (no renormalization);<br>(c) decaying cross-attention at all, and on raw rather than aligned indices;<br>(d) decoder self-attention fixed at a=1.0 in Full LOD;<br>(e) δ dropout in Full LOD Pre only;<br>(f) the Legendre table built at `max_len=5000` and sliced, vs a per-length grid;<br>(g) raw P kept in the sum of Delta Ordering in Positional (Legendre) Space;<br>(h) `delta_pos` (Δ_0 = X_0, unnormalized) chosen over the shared `ordering_sem` class;<br>(i) the shared ConvLayer and BatchNorm for δ, and non-residual V at layer 2;<br>(j) no order signal in the Label + Order (Decoupled Value Delta) decoder;<br>(k) ProbSparse attention and a context-length schedule only in the Baseline;<br>(l) awareness that several "order" terms collapse to affine functions of P, or are permutation-equivariant. | U-6 to U-11; Section 4 |
| V-9 | The provenance of the hard-coded reference numbers in scripts and READMEs (D-19 to D-21, D-26, D-29, D-40). | M-28 |
| V-10 | Which numbers the paper actually uses. Confirm that every table entry comes from an **executed cell output** and not from markdown cells: the Distance Decay - Post Softmax markdown cell 4, and the Baseline cell 6 table, which reformats values and omits pl720. Confirm also that it does not come from README tables or from `colab_mse_results.xlsx`. The xlsx file was out of scope for the knowledge-transfer pass (`KT/_manifest.md` §1) and was not checked. | U-12; D-44 |
| V-11 | How the paper labels the α of the Distance Decay runs and of the Label, Order, and Distance phase 2, given U-3. | U-3; D-3, D-7 |
| V-12 | The embedded images in notebook markdown cells, which were not decoded by any knowledge-transfer pass:<br>- `exp1_phase1_pre.ipynb` cells 7 and 10;<br>- `exp1_post.ipynb` cells 7, 12 and 13;<br>- `Exp6_LOD_PRE.ipynb` cell 6. | `KT/dossiers/exp1_distance_pre_softmax_decay.md` J8; `KT/dossiers/exp1_distance_post_softmax.md` J9 |
| V-13 | Whether the interrupted Baseline pl720 runs (seeds 2022, 2023) were ever completed elsewhere, and what happened to the local `run_phase1_baseline.sh` attempt. | `KT/dossiers/Baseline.md` G2, G3, J8 |
| V-14 | The checksum of the Drive `ETTh1.csv` against the committed `Informer2020-original/data/ETT/ETTh1.csv`. | U-15 |
| V-15 | Why phase 2 was run for both Normalized Delta Ordering experiments after their phase-1 decision rules said stop. | `KT/dossiers/Formula-B-pos.md` J6; `KT/dossiers/Formula-B-sem.md` J6 |

Count: 15 items.

---

## 8. Documentation discrepancies (README / docstring / comment vs code)

The "Says" column is the documentation (path:line). The "Code or evidence says" column is the code or executed output (path:line). Numbers appear only where the mismatch is numeric.

| # | Says | Code or evidence says | Source |
|---|---|---|---|
| D-1 | `experiments/exp1_distance_pre_softmax_decay/README-E1.md:112,127` cites `mse_mae_scores_sorted.txt` as a source | the file was deleted in commit `d1e347c` and is not a notebook output | `KT/dossiers/exp1_distance_pre_softmax_decay.md` G8(iii) |
| D-2 | `exp1_phase1_pre.ipynb` markdown cell 8: "15 runs (5 pred_len × 3 seeds)" | executed cell 9 printed `Total runs: 12 (1 alpha × 3 seeds × 4 pred)` | same dossier G5 |
| D-3 | `experiments/exp1_distance_post_softmax/README.md:115-118`: run `exp1_post_phase2_alpha0.5.sh` for phase 2, "despite the filename, Phase 2 was executed with alpha=1.0" | that script hard-codes `ALPHA="0.5"` (`:30`) and labels runs `alpha0.5`; the α=1.0 phase 2 came from the missing `exp1_post_phase2.sh` | `KT/dossiers/exp1_distance_post_softmax.md` G3 |
| D-4 | run names `exp1post_ph2_ETTh1_alpha0.5_…` | the Namespace prints `decay_a=1.0`; `models/model.py:31,50,52` overrides the `sed`-edited `attn.py:11` default | `KT/_verification_log_set1.md` claim a |
| D-5 | `README-E1.md:33` "scale is applied … after the decay multiplication" | true, but irrelevant: the two operations commute | `KT/dossiers/exp1_distance_pre_softmax_decay.md` G8(i) |
| D-6 | `experiments/exp1_distance_post_softmax/exp1_remaining_ball.sh:103`: "the directory isn't a git repo" | other scripts run `git checkout ./models/`, and the August Full LOD notebooks print "Updated 7 paths from the index" | `KT/dossiers/exp1_distance_post_softmax.md` G4; `KT/dossiers/exp6_lod_pre.md` §A |
| D-7 | `experiments/exp2_full_paper/README-E2.md:137,171-177,221`: phase 2 used α = 0.5 | the notebook ran `exp2_phase2.sh` with ids `exp2_ph2_ETTh1_lod_*` and no printed α; the α=0.5 ids (`exp2_phase2_alpha0.5.sh:39`) never appear | `KT/dossiers/exp2_full_paper.md` §E corrections |
| D-8 | `README-E2.md:164-168` describes a phase-1 α sweep | executed phase 1 printed "decay_a = 1.0 (fixed)", 2 runs | same |
| D-9 | `exp2.ipynb` cells 7/12: the operator "adds representational capacity" | the operator has no parameters and no gradient path (`distance_operator.py:25-28`) | same (§E, C5) |
| D-10 | `experiments/exp2_full_paper/NOTE.md:126`: "positions î are evenly spaced in [−1,1]"; its symmetry argument at `:202-224` | the executed grid covers x ∈ [−1, −0.962] for L=96, so the argument does not apply as written | same (§E corrections) |
| D-11 | `distance_operator.py:14,17` docstring: X = "token embeddings", Δx = "feature-space displacement" | the call site passes the Legendre P (`models/embed.py:155`) | same G6 |
| D-12 | `exp2_full_paper/models/legendre_embedding.py:157` (`__main__`): diagonal "should be ~1/d_model" | the method's own comment at `:117` says "~1" | same G7 |
| D-13 | `exp2_full_paper/README-DEEP.md` | 0 bytes (empty) | same G8 |
| D-14 | Legendre docstrings: positions normalized to [−1, 1] (e.g. `exp5_label_order/models/legendre_embedding.py:12-13`) | only the first L of 5000 grid points are used: x ∈ [−1, −0.962] (encoder) | `KT/dossiers/exp3_label_only.md` C1, G3; `KT/dossiers/exp5_label_order.md` C.1 |
| D-15 | Legendre docstrings: ⟨P_n, P_m⟩ = δ_nm (`exp3_label_only/models/legendre_embedding.py:17`; `Formula-A-pos/models/legendre_embedding.py:17`; `exp5_label_order/…:15`) | the sampled position rows are not orthonormal (‖P_0‖ = 1, other rows < 1) | `KT/dossiers/exp3_label_only.md` G4; `KT/dossiers/Formula-A-pos.md` C1 |
| D-16 | On-disk scripts pass `--distil --mix`: `exp3_label_only/exp3_phase1.sh:128,133`; `E-96-3b-…/exp3b_phase1.sh:143,146`; `exp3b_phase2.sh:137,140` | `store_false` (`Informer2020-original/main_informer.py:35,43`); all 16 printed runs show `distil=True, mix=True` (`dtTrue_mxTrue`) | `KT/_verification_log_set1.md` claim e |
| D-17 | `exp3b.ipynb` markdown cell 11: Legendre "orthogonality" stabilises long horizons | no such mechanism exists in the code; the rows are not orthogonal | `KT/dossiers/E-96-3b-Label-Temporal-Controlled.md` §F |
| D-18 | `experiments/exp5_label_order/exp5_label_order_ph2.sh:12,:39`: "12 runs (4 pred_len …)" | it lists 48, 96, 192 only (`:13,:38`), and the loop `:60-61` runs 9 | `KT/dossiers/exp5_label_order.md` §A, G7 (verifier-corrected) |
| D-19 | `experiments/exp5_label_order/theory.md:66-68`: "overall optimal MSE of 0.719", "Exp2 … 0.804" | neither number appears in any output of the notebook | same G8 |
| D-20 | `experiments/exp5b_label_order_clean_delta_MV/README.md:267,281`: "Exp5 (Phase 1, seed=2021) 0.8292 / 0.7965" | the notebook of Label + Order - Pre Attention does not contain these values (its phase-1 seed2021 pred96 is MSE `0.8518801927566528` / MAE `0.7383182644844055`) | `KT/comparisons/label_order_family.md` §2; `KT/dossiers/exp5b_label_order_clean_delta_MV.md` G11 |
| D-21 | `e5b_lab_ord_clean_delta_mv_ph1.sh:50-55,188-193`: references "~0.719" (Exp5) and "~0.725" (Exp1-Pre), "[CHECK YOUR LOGS]" | placeholders; they do not match the Label + Order - Pre Attention outputs (`0.8518801927566528` / `0.978817880153656` phase-1 MSE) | `KT/dossiers/exp5b_label_order_clean_delta_MV.md` G10 |
| D-22 | `Exp5_label_order.ipynb` and `exp5b_….ipynb` markdown cell 0: "All 3 alphas: 0.5, 1.0, 2.0 … 6 runs" | neither script has an α dimension; each runs 2 runs in phase 1 | `KT/dossiers/exp5_label_order.md` G7; `KT/dossiers/exp5b_label_order_clean_delta_MV.md` G13 |
| D-23 | `exp5b_label_order_clean_delta_MV/README.md:50`: the delta goes "exclusively to the V projection in the encoder's self-attention" | incomplete: it is V at **both** encoder layers, and encoder V is never the hidden state | same G1 |
| D-24 | `exp5_label_order/models/embed.py:127-129`, `theory.md:47`: applying O to Legendre is a "CRITICAL FIX" giving positional order | O reduces to an affine copy of P with no directional information | `KT/dossiers/exp5_label_order.md` §E, C.2 |
| D-25 | `exp5b_label_order_clean_delta_MV/models/embed.py:129-130` and README: Δ is "decoupled" from exp5's ordering | Δ is a different operation (lag-1 difference on X), not exp5's operator relocated | `KT/comparisons/label_order_family.md` §4 |
| D-26 | `experiments/exp6_lod_pre/README-E6-Pre.md:249-255`: pred=96 "uses α=2.0" as best mean (0.9917) | the α=0.5 phase-2 mean at pred 96 is lower (`0.8945718209`); at pred 192 the α=2.0 mean (`0.9882509112`) is lower than the α=0.5 mean (`1.0015566746`); the README's choice picks the higher-MSE mean both times. `README-E6-Pre.md:259` self-declares its Exp5/Exp2 references unverified | `KT/dossiers/exp6_lod_pre.md` G12 |
| D-27 | `README-E6-Pre.md:34`: "sharper suppression mechanism" | multiplicative logit decay pulls logits toward 0 (a per-pair temperature), not toward −∞ | `KT/dossiers/exp6_lod_pre.md` C3 |
| D-28 | `README-E6-Pre.md:74`: `decay_a` is threaded everywhere | decoder self-attention is built without it (`exp6_lod_pre/models/model.py:52`) and so uses a = 1.0 | same G2 |
| D-29 | `experiments/exp6_lod_post/README-E6-POST.md:472-475`: "Exp6-Pre (α=1.0) MSE 0.8694 / 0.9571" | `Exp6_LOD_PRE.ipynb` phase 1 at α=1.0 printed `1.0043070316314697` / `1.0571106672286987`, and α=1.0 was the worst pre α | `KT/dossiers/exp6_lod_post.md` G8 |
| D-30 | `README-E6-POST.md:683`: Legendre "Consistent with … exp5b" | Label + Order (Decoupled Value Delta) uses the 5000-point sliced grid; Full LOD uses a per-length grid | same G8; `KT/comparisons/full_lod_family.md` §2 |
| D-31 | `README-E6-POST.md:687`: "decay_a forwarded through all encoder and decoder attention layers" | not passed to decoder self-attention (`exp6_lod_post/models/model.py:52`) | same G2 |
| D-32 | `README-E6-POST.md:362`: "T4 GPU" | not established by the notebook output | same J3 |
| D-33 | `experiments/Formula-B-sem/formula-B-sem-ph1.sh:189` decision rule says stop after phase 1 | phase 2 was run anyway; `Formula-B-sem/README.md:488-491` acknowledges this and gives only "robustness confirmation" | `KT/dossiers/Formula-B-sem.md` §E3, J6 |
| D-34 | `experiments/formula-A-sem/README.md:131`: Delta Ordering in Positional (Legendre) Space uses `pe_mode delta_pos` | it uses `ordering_pos` (`Formula-A-pos/formula-A-pos-ph1.sh:143`; `models/model.py:28-30`) | `KT/dossiers/Formula-A-pos.md` G7; `KT/dossiers/formula-A-sem.md` G2 |
| D-35 | `formula-A-sem/README.md:474-477` (positional row at `:475`): the positional variant = `X_i + Δ(P_i) + T_i`, with no P and no normalization | code: `X + T + P + ΔP/p̄` (`Formula-A-pos/models/embed.py:179-183`) | same; `KT/_verification_log_set2.md` (README line corrected to 475) |
| D-36 | `formula-A-sem/README.md:188-189`: normalization is what distinguishes Formula B | Delta Ordering in Positional (Legendre) Space already normalizes (÷p̄) | `KT/dossiers/formula-A-sem.md` G2 |
| D-37 | `formula-A-sem/README.md:243-244,433-436`: "delta/val ≈ 0.31–0.39 throughout training across all runs" | holds for the encoder instance only; the decoder logs 0.2206–0.3922 | same C6 |
| D-38 | `formula-A-sem/models/embed.py:155` docstring "Delta Ordering injected into the Positional Pathway"; class `DataEmbedding_delta_pos`; mode `delta_pos` (`models/model.py:28`); banner at `models/embed.py:150-152` | the delta is computed on the TokenEmbedding output X, i.e. the semantic variant | same G1; `KT/comparisons/relationship_matrix.md` §1 |
| D-39 | `Informer2020-original/main_informer.py:62-65` help lists `vanilla \| ordering_sem \| ordering_pos` | runs pass `delta_pos`, `formula_b_pos` and `formula_b_sem`; argparse has no `choices`, so they are accepted | `KT/shared_environment.md` §2, §12.2 |
| D-40 | Hard-coded Exp1-Pre reference MSEs `0.8683` / `0.8463` in all Formula phase-1 scripts (e.g. `Formula-A-pos/formula-A-pos-ph1.sh:187-189`; `Formula-B-pos/formula-B-pos-ph1.sh:189-191`; `Formula-B-sem/formula-B-sem-ph1.sh:182-184`) | not verified against the Distance Decay - Pre Softmax notebook by any pass | Formula dossiers §E / J |
| D-41 | Name "Normalized Delta Ordering …" and `Formula-B-pos/README.md:81` ("translation-invariance") | no delta is computed: O = (μ_P − P_i)/p̄ (`models/embed.py:209-220`); translation invariance holds for δ only, not for p̄ or the added +P_i | `KT/dossiers/Formula-B-pos.md` G1, G2 |
| D-42 | `Formula-B-pos/README.md:345`: decoder row for pred=48 labelled "L=48" | decoder length is 48+48 = 96 (`exp_informer.py:273`) | same G5 |
| D-43 | `Formula-B-pos/README.md:198` and `Formula-B-sem/README.md:321` list a `--seed` row | no `--seed` argument exists (`main_informer.py:9-67`) | `KT/dossiers/Formula-B-pos.md` G6; `KT/dossiers/Formula-B-sem.md` G11 |
| D-44 | `BaseLine_Model (1).ipynb` markdown cell 6 results table | reformats values (e.g. `1.2044571638107300` vs printed `1.20445716381073`) and omits the printed pred720/seed2021 row | `KT/dossiers/Baseline.md` G6 |
| D-45 | `Formula-B-sem/models/embed.py:204-205`, `README.md:148-151`: "Order-sensitive: permuting the sequence changes every Δ_i" | μ and x̄ are permutation-invariant, so O is permutation-equivariant | `KT/dossiers/Formula-B-sem.md` G2; `KT/comparisons/formula_matrix.md` §2 |
| D-46 | `Formula-B-sem/README.md:204-211`: "Scale-invariant: Yes", "Encodes global dynamics: Yes" | O is only asymptotically scale-invariant; the output V + T + O is not | same G3 |
| D-47 | `Formula-B-sem/models/embed.py:222`: other classes "bit-for-bit identical" | true at the AST level only; attn/encoder/decoder bytes differ (docstrings added) | same G4 |
| D-48 | `experiments/Baseline/COLAB_INSTRUCTIONS.md:53` and `Informer2020-original/requirements.txt` pin `torch==1.8.0`, `numpy==1.19.4` | no notebook installs them; the `np.Inf` patch implies NumPy ≥ 2.0 (inference) | `KT/dossiers/Baseline.md` G8; `KT/shared_environment.md` §16 |
| D-49 | `experiments/Baseline/run_phase1_baseline.sh:24`: "Make sure Informer2020-original contains the ORIGINAL code!" | the on-disk `Informer2020-original/models/` is not vanilla and is not any single experiment's file set (`model.py:9,25-33` dispatches `ordering_sem`); with the current runner it cannot be constructed | `KT/shared_environment.md` §15; `KT/dossiers/Baseline.md` G2 |
| D-50 | **Inside knowledge_transfer**: `KT/dossiers/exp5_label_order.md` G2 says "~3.6 GiB" per decoder call | 32·240·240·512·4 B = 3600 MiB ≈ 3.52 GiB (3.77 GB); `KT/comparisons/label_order_family.md` §1 was corrected to "~3.5 GiB", but the dossier was not | `KT/_verification_log_set2.md` (label_order_family "Extra memory" row) |
| D-51 | **Inside knowledge_transfer**: `KT/comparisons/label_order_family.md` §3 still marks Label + Order - Pre Attention vs Label with Temporal Embedding (and Label + Order (Decoupled Value Delta) vs Label with Temporal Embedding) as "NOT ESTABLISHED (exp3b not read)"; `KT/dossiers/exp5b_label_order_clean_delta_MV.md` §F says the same | RESOLVED from code: single-factor in both cases (`KT/comparisons/lod_matrix.md` §7.3, §7.5; verifier note in `KT/dossiers/exp5_label_order.md` §F) | `KT/comparisons/relationship_matrix.md` §7 |
| D-52 | `Ordering_Formula_A_Pos.ipynb` cell 6 calls `formula-A-pos-ph2.sh` | the tracked file is `Formula-A-pos-ph2.sh`; Colab/Linux is case-sensitive | `KT/shared_environment.md` §14; `KT/config_matrix.md` §5 item 5 |

Count: 52 items.

---

## Section counts

| Section | Items |
|---|---|
| 2. Ranked issues | 16 (U-1 to U-16; 4 Critical, 6 High, 4 Medium, 2 Low) |
| 3. Missing configurations / artifacts | 29 (M-1 to M-29) |
| 4. Ambiguous implementation details | 14 subsections, 95 bullets |
| 5. Confounders per comparison | 23 (C-1 to C-23) |
| 6. Unresolved research questions | 17 (Q-1 to Q-17) |
| 7. Manual verification | 15 (V-1 to V-15) |
| 8. Documentation discrepancies | 52 (D-1 to D-52) |
