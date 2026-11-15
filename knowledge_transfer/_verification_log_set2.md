# Verification log, set 2 (exp5b, exp6 pre/post, Formula A/B)

**Scope.** I checked these files:

- 7 dossiers: `exp5b_label_order_clean_delta_MV`, `exp6_lod_pre`, `exp6_lod_post`, `Formula-A-pos`, `formula-A-sem`, `Formula-B-pos`, `Formula-B-sem`
- 4 comparisons: `label_order_family`, `full_lod_family`, `formula_A`, `formula_B`
- the rows of `config_matrix.md` for these 7 experiments

**Method.** I opened every cited source file. Diffs were plain `diff -u` plus an AST diff with docstrings stripped. Notebook outputs were parsed with `python3 -I`: for each cell, the `text` outputs, taking each `>>>>>>>testing :` line with the `mse:` line that follows it. Git checks were read-only (`git log`, `git show`). No notebook, script or training was run. Only files inside `knowledge_transfer/` were edited.

## Summary count

| Verdict | Rows |
|---|---|
| CONFIRMED | 87 |
| CORRECTED | 21 |
| UNVERIFIABLE | 4 |
| **Total** | **112** |

Many rows group several citations; well over 400 individual path:line citations and numbers were checked.

- **Real factual errors fixed:**
  - 849ad99 was called "HEAD" in 3 files. HEAD is a138b0c; 849ad99 is only the last commit that changed `model.py`.
  - The exp6_pre α=2.0 run-window heading was wrong.
  - A README line number in Formula-A-pos was wrong.
  - The Formula-B-pos val_norm percentages were wrong.
  - The decoder memory figure in label_order_family was wrong.
  - A Legendre citation in exp5b was misattached.
- **Softer fixes:** the rest of the corrections add inference labels to concurrency claims, or make wording more precise.

## Cross-agent claims (a–j)

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| a | exp5b: δ = value_emb − roll(value_emb, 1), position 0 zeroed, no dropout. δ is V in every encoder layer and V is never the hidden state. Layer 2 gets δ through the same distil ConvLayer (shared BatchNorm stats). Decoder is standard. | **CONFIRMED** | See note a below. |
| b | exp6_pre applies dropout to δ, exp6_post does not. Post-softmax decay is not renormalized. Decoder self-attention always uses a = 1.0. | **CONFIRMED** | See note b below. |
| c | The exp6 Legendre table is computed per length over [−1, 1], unlike the 5000-point sliced table of exp5b. | **CONFIRMED** | See note c below. |
| d | A-pos uses `DataEmbedding_ordering_pos`, X + T + P + (P_j − P_{j−1})/(p̄ + 1e-8) with δ_0 = 0 and P frozen. A-sem uses `DataEmbedding_delta_pos`, X + T + ΔX with Δ_0 = X_0 and no normalization. | **CONFIRMED** | See note d below. |
| e | Formula B: O_i = (mean_L Z − Z_i)/(mean_L‖Z_i‖ + 1e-8). The mean includes self. O(B·L·D) with no pairwise tensor. B-pos also adds raw P. B-sem is permutation-equivariant. | **CONFIRMED, with a qualification** | See note e below. |
| f | attn/encoder/decoder in all four Formula experiments are semantically identical to `Informer2020-original/models`. | **CONFIRMED** | AST diff with docstrings stripped; A-pos copies are byte-identical (md5). |
| g | A-pos vs B-pos differ only in the ordering lines. A-sem vs B-sem differ in several ways. | **CONFIRMED** | See note g below. |
| h | No RNG seeding anywhere. | **CONFIRMED** | No match for `manual_seed`, `random.seed`, `np.random.seed` or `cudnn.deterministic` in any .py, .sh or .ipynb under `Informer2020-original/` or the 7 experiment folders. |
| i | The on-disk runner passes `pe_mode`/`decay_a`, which these `model.py` files reject. Git hashes cited in the docs. | **CONFIRMED; hash labels CORRECTED** | See note i below. |
| j | Concurrency: exp6 pre and post ran together on 16 Aug; B-sem phase 2 overlapped B-pos phase 1. | **TIMES CONFIRMED; FACT RELABELLED AS INFERENCE** | See note j below. |

**Note a.** embed.py:142 and :144. Dropout (:156) covers `combined_emb` only, and :159 returns δ undropped. encoder.py:82 and :88 pass δ to both layers, and :85-86 run `conv_layer(delta_x)` through the same ConvLayer instance (BatchNorm at :14). attn.py:229-232 use δ for V. decoder.py:21-30 passes no delta.

**Note b.** exp6_pre embed.py:128 returns `self.dropout(delta_x)`; exp6_post embed.py:127 returns raw δ. In exp6_post, attn.py:34-49 multiplies A by α after softmax and dropout, with no renormalization. In both, model.py:52 builds decoder self-attention without `decay_a`, so the default 1.0 from attn.py:11 applies.

**Note c.** exp6 legendre_embedding.py:15-31 builds a torch Bonnet recurrence over 2k/(L−1) − 1 on every forward call. exp5b legendre_embedding.py:36, 39, 59, 101 build a scipy buffer at max_len 5000 and slice the first L rows (u ∈ [−1, −0.961992] for L = 96).

**Note d.** A-pos: embed.py:171-183; `model.py:28-30` dispatches `ordering_pos`, which ph1 :143 and ph2 :147 pass. A-sem: embed.py:248-267; dispatches `delta_pos`.

**Note e.** B-pos embed.py:209-239 uses `mean(dim=1)`. Adding raw P collapses the embedding to (1 − 1/p̄)P + μ/p̄. For B-sem, only the operator V → O is equivariant. The whole model is not, because the circular conv, T, the distil ConvLayer and the causal mask all carry position; the dossier already says so.

**Note g.** The only numeric difference between A-pos and B-pos is the δ lines. B-pos also adds a diagnostic print with no numeric effect. A-sem vs B-sem differ in reference construction, sign, normalization and boundary rule.

**Note i.** exp_informer.py:54-55 passes `pe_mode=` and `decay_a=`. The `__init__` signatures:

- exp5b model.py:12-16: no `decay_a`, no `**kwargs`.
- exp5 model.py:12-16: same.
- the four Formula model.py:13-18: same.
- exp6 model.py:16: has `decay_a` and `**kwargs`.

Git: HEAD is a138b0c; 849ad99 is 2026-07-27; b2b73f5 (2026-08-16 13:14 +0530) added `decay_a` passing. fc48916 and c107b25 carry the unchanged 849ad99 runner.

**Note j.** Printed `Date:`/`Start:`/`End:` lines show overlapping windows:

- exp6: pre α=2.0 08:56–10:11, post 09:15–10:58, pre α=0.5 10:12–11:34 (UTC, 16 Aug).
- Formula: B-sem phase 2 13:14:40–13:46:54, B-pos phase 1 13:40:23–13:46:31.

That these runs shared one physical Drive folder is inference, now labelled so in all affected files.

## Detailed log

### exp5b_label_order_clean_delta_MV.md (my own verification)

| file | location in doc | claim | verdict | evidence | what I changed |
|---|---|---|---|---|---|
| exp5b dossier | A notebook / script | Cell 6 `rm`s 2 logs; cell 7 runs ph1 .sh; only one script; pred {96,192}, label 2021 | CONFIRMED | nb cells 6, 7; sh:89-94 | — |
| exp5b dossier | A files copied | 6 files at sh:64-69, legendre at sh:74 | CONFIRMED | sh:64-74 | — |
| exp5b dossier | A stale-file check | embed imports only legendre (embed.py:108, 177); model imports at :5-9, :25 | CONFIRMED | embed.py:105-108, 174-177; model.py:5-9, 25 | — |
| exp5b dossier | A diff vs ref | 00073ab IO/models is vanilla; attn/embed/encoder/model differ; decoder e2173c2e identical | CONFIRMED | `git show 00073ab:` md5 (decoder e2173c2e); `diff` | — |
| exp5b dossier | A runner compatibility | exp_informer.py:54-55 passes pe_mode/decay_a; E5B model.py:12-16 accepts neither; Namespace has neither; Apr 5 07:19 PM UTC; exp5 Apr 5 04:32–05:32 PM | CONFIRMED | files; nb cell 7 Namespace; exp5 nb cells 6, 9 Start/End | — |
| exp5b dossier | A / J1 executed runner | Runner that actually executed | UNVERIFIABLE (already marked NOT ESTABLISHED) | First commit 00073ab (Apr 21) postdates the Apr 5 runs | — |
| exp5b dossier | A seeds | No seeding | CONFIRMED | grep (claim h) | — |
| exp5b dossier | B CLI | Args at sh:113-142, distil/mix True | CONFIRMED | sh:113-142; Namespace | — |
| exp5b dossier | B.1 | embed.py:119-159; lines 138, 142, 144, 147, 150, 153, 156, 159; PE built at :100 and unused | CONFIRMED | embed.py | — |
| exp5b dossier | B.2 | model.py:69-92, :78, :80 | CONFIRMED | model.py | — |
| exp5b dossier | B.3 | EncoderLayer :38-61 with kwargs :48-54; AttentionLayer :202-244, Q/K :224-225, V :229-230; mask_flag False (model.py:28, 33); distil :83, :85-86; layer 2 :88; norm :95-96; 96→48 | CONFIRMED | encoder.py, attn.py, model.py; MaxPool(3,2,1) arithmetic | — |
| exp5b dossier | B.4-B.6 | DataEmbeddingDecoder :162-198; decoder.py:21-30; fallback attn.py:231-232; projection model.py:85-92 | CONFIRMED | files | — |
| exp5b dossier | C.1 formula | Δ_i = v_i − v_{i−1}; Δ_0 = 0 (roll wrap overwritten); no dropout; no scaling; circular TokenEmbedding (embed.py:29-30); in-place zeroing is autograd-safe | CONFIRMED | embed.py:29-30, 138-159 | — |
| exp5b dossier | C.2 attention | Q/K from h, V = W_v·Δ^(ℓ); A = Dropout(softmax(scale·QKᵀ)), scale 1/√64; no encoder mask | CONFIRMED | attn.py:50, 53, 62, 66; model.py:33 | — |
| exp5b dossier | C.2 residual-block notation | "h ← norm2(FFN(norm1(h+Dropout(out)))+…)" | CORRECTED | encoder.py:55-61 | Rewritten as u = norm1(h + Dropout(out)); h ← norm2(u + Dropout(conv2(Dropout(act(conv1(u)))))) |
| exp5b dossier | C.2 telescoping | Uniform A gives (1/L)(v_{L−1} − v_0) | CONFIRMED | Derivation (Δ_0 = 0) | — |
| exp5b dossier | C.3 BatchNorm mixing | Default momentum (encoder.py:14); x then Δ per step; eval at exp_informer.py:116, 200; stationary blend 0.47/0.53 | CONFIRMED (stated as inference) | r = (0.09 s_x + 0.1 s_Δ)/0.19 | — |
| exp5b dossier | C.3 / J2 effect | Effect of BatchNorm mixing on the results | UNVERIFIABLE (already NOT ESTABLISHED) | Cannot be checked without running | — |
| exp5b dossier | C.4 citation | Citation ":59, 77, 101, 104" attached to the scaling bullet | CORRECTED | legendre_embedding.py:36, 39, 59, 77, 101, 104 | Grid :36, 59; slice :101; buffer :39; expand :104; scaling :77 |
| exp5b dossier | C.4 ranges | u_max −0.961992 (L=96), −0.904381 (L=240) | CONFIRMED | 2·95/4999 − 1; 2·239/4999 − 1 | — |
| exp5b dossier | D.1 attn | FullAttention/ProbAttention computation unchanged | CONFIRMED | AST diff vs 00073ab attn.py: only AttentionLayer.forward differs | — |
| exp5b dossier | D.1 encoder / model / InformerStack | Line ranges; InformerStack feeds a tuple (model.py:107-108, 157-158) | CONFIRMED | diff; model.py | — |
| exp5b dossier | D.2 legendre | E5 vs E5B cosmetic only | CONFIRMED | AST diff of class bodies identical; only docstrings and `__main__` differ | — |
| exp5b dossier | D.2 scripts | Resume grep sh:103; COMPLETED on tee's exit status (sh:113-146); no pipefail | CONFIRMED | sh; `grep pipefail` finds nothing | — |
| exp5b dossier | E | embed.py:129-130; README.md:47-50; theory.md:42-44; decision rule sh:196-205 | CONFIRMED | files | — |
| exp5b dossier | G.10 | Placeholder refs at sh:50-55, 188-193; exp5 seed2021 ph1 values 0.8518801927566528 / 0.978817880153656 | CONFIRMED | sh; exp5 nb cell 6 | — |
| exp5b dossier | G.11 | README.md:267 and :281 quote 0.8292/0.7965, which are not in the exp5 notebook | CONFIRMED | grep; exp5 nb | — |
| exp5b dossier | G.12 | Best vali at epoch 1, early stop at epoch 4 (both runs); exp5 mostly the same | CONFIRMED | nb cell 7; exp5 best epochs [1,1] ph1, [1,1,1,1,1,1,1,3,1] ph2 | — |
| exp5b dossier | G.13 | Cell 0 template text | CONFIRMED | cell 0 | — |
| exp5b dossier | H table | All rows | CONFIRMED | as above | — |
| exp5b dossier | I | pred96 0.9004217386245728 / 0.7599024176597595; pred192 0.9511088132858276 / 0.7929201722145081; test shapes; Total 2/2/0/0 | CONFIRMED | nb cell 7 | — |

### label_order_family.md and config_matrix exp5b rows (my own verification)

| file | location in doc | claim | verdict | evidence | what I changed |
|---|---|---|---|---|---|
| label_order_family | §1 citations | E5/ordering_operator.py:39-50; E5/embed.py:148, 151, 154; E5/model.py:24; E5B embed/attn/encoder/model lines | CONFIRMED | files | — |
| label_order_family | §1 order formula | O_i = (1/(L−1))Σ_{j≠i}(P_i − P_j) = (L/(L−1))(P_i − P̄) | CONFIRMED | ordering_operator.py:39-50 | — |
| label_order_family | §1 "Extra memory" | Decoder "~3.6 GiB" | CORRECTED | 32·240·240·512·4 B = 3.77 GB = 3.52 GiB | Changed to ~3.5 GiB (3.77 GB), with the arithmetic |
| label_order_family | §1 files differing vs 00073ab | exp5 embed only; exp5b embed/attn/encoder/model | CONFIRMED | md5 of 00073ab files (attn 9705590c, decoder e2173c2e, encoder a90d3931, model 28546fe6) | — |
| label_order_family | §2 results | Single runs and Phase 2 means 0.8655421336491903 / 0.7370324929555257; 0.9680476387341817 / 0.7778650720914205 | CONFIRMED | exp5 nb cell 9 (9 runs); exact-decimal sums | — |
| label_order_family | §2 / §3 | README misquote; O/√D ≈ 0.045·P (96/95/22.627 = 0.0447) | CONFIRMED | — | — |
| label_order_family | §4 runner | On-disk runner would crash with either model.py | CONFIRMED | exp5 and exp5b model.py:12-16 lack decay_a/**kwargs | — |
| config_matrix | §1 exp5b row | [S :120-121], :91, :89, :119; 8993 B both; no phase 2 | CONFIRMED | sh; `wc -c` = 8993; nb cell 3 `ls` 8993 | — |
| config_matrix | §2 exp5b row | Arg block 113-142 and per-argument lines | CONFIRMED | sh:113-142 column mapping | — |

### exp6_lod_pre.md, exp6_lod_post.md, full_lod_family.md, config_matrix exp6 rows

| file | location in doc | claim | verdict | evidence | what I changed |
|---|---|---|---|---|---|
| exp6_lod_pre | A identity / copy / restore | Cells 4/5/8/10; copy at ph1.sh:76-86 and ph2_a0.5.sh:74-84; restore at 176-178 and 170-174 | CONFIRMED | scripts; nb cells 5, 8, 10 | — |
| exp6_lod_pre | A import check | Bare `from legendre_embedding import` (embed.py:4) resolves to the copied file; dotdict at tools.py:50 | CONFIRMED | files | — |
| exp6_lod_pre | A CLI flags | `--decay_a` parsed at main_informer.py:41; passed at exp_informer.py:54-55; model.py:16 has decay_a and **kwargs | CONFIRMED | files | — |
| exp6_lod_pre | B1-B6 | embed.py:31-32, 86-128; encoder.py:5-24, 43-87; decoder.py:20-51; model.py:25-89; exp_informer.py:112, 159, 261-273; data_loader.py:82; masking.py:3-11 | CONFIRMED | files | — |
| exp6_lod_pre | C1 Legendre | Per-L grid 2k/(L−1) − 1; Bonnet recurrence; /√512; no buffer; max_len unused | CONFIRMED | legendre_embedding.py:6-31 | — |
| exp6_lod_pre | C2 delta | δ = v − roll(v, 1), δ_0 = 0, dropout applied (:128), V only, shared ConvLayer, not in cross-attention | CONFIRMED | embed.py:112-113, 128; attn.py:171-172; encoder.py:72-74; decoder.py:24, 31 | — |
| exp6_lod_pre | C3 pre-softmax | scores × α → mask → × scale → softmax → dropout → ·V; per-layer a; ProbAttention has no decay | CONFIRMED | attn.py:11, 25-49, 57; model.py:32-33, 52-55 | — |
| exp6_lod_pre | D | Reference attn.py:10-36, 144-163; embed.py:100-114 | CONFIRMED | IO/models | — |
| exp6_lod_pre | E | README-E6-Pre.md:4-7, 34, 159-167; ph1.sh:220-235; cell 6 image | CONFIRMED | files | — |
| exp6_lod_pre | F confounder numbers | 0.9074642658233643 / 0.9711651802062988; 0.962917685508728 / 0.9166896939277649 | CONFIRMED | nb cells 5, 8, 10 | — |
| exp6_lod_pre | G1 concurrency | Stated as fact | CORRECTED | Notebook Date/Start/End lines, each from a separate VM clock | Labelled INFERENCE; same physical Drive marked NOT ESTABLISHED |
| exp6_lod_pre | G1 event times | 08:08:58 … 11:34:08; run attribution | CONFIRMED | pre cells 5/8/10; post cells 4/6 | — |
| exp6_lod_pre | G1 HEAD hash | "HEAD … 849ad99" | CORRECTED | `git log`: HEAD a138b0c; model.py last changed in 849ad99 | Clarified |
| exp6_lod_pre | G1 TypeError | HEAD index model.py:13-18 lacks decay_a/**kwargs | CONFIRMED | IO/models/model.py:13-18 | — |
| exp6_lod_pre | G2, G5-G12 | Decoder a = 1.0 (model.py:52, 136); shared BatchNorm; README 249-259 | CONFIRMED | files | — |
| exp6_lod_pre | H (38 rows) | All citations | CONFIRMED | — | — |
| exp6_lod_pre | I singles | 30 runs: run, pred_len, α, seed label, MSE, MAE | CONFIRMED | nb cells 5/8/10 | — |
| exp6_lod_pre | I means | 8 means plus printed mean ± std | CONFIRMED | Recomputed with Decimal | — |
| exp6_lod_pre | I α=2.0 heading | "Runs 6-10 and 12 in the overlap window" | CORRECTED | Run 11 starts 09:52:35, inside the git-index window | Now: runs 6-12 (6-10 and 12 POST, 11 index) |
| exp6_lod_post | A | Cells; ph2 ≡ phase2_a0.5 except trailing newline; copy 86-96 / 72-82; restore 186-188 / 170-172 | CONFIRMED | diff; scripts | — |
| exp6_lod_post | B, C1, C2 | embed.py:106-127 (δ without dropout); Legendre :4-32; encoder identical to pre | CONFIRMED | files; diff | — |
| exp6_lod_post | C3 formula | mask → softmax → dropout → × α → ·V, no renormalization | CONFIRMED | attn.py:19-54 | — |
| exp6_lod_post | C3 row-sum bound | "r_i ≥ 0.093" stated without qualification | CORRECTED | Dropout can zero entries in training | Added "before dropout" |
| exp6_lod_post | D | Semantic/cosmetic classification | CONFIRMED | diff of all 7 files | — |
| exp6_lod_post | E, G2, G8 | README-E6-POST.md citations | CONFIRMED | file | — |
| exp6_lod_post | G1 concurrency | Stated as fact | CORRECTED | timestamps | Labelled INFERENCE |
| exp6_lod_post | G1 HEAD hash | "local HEAD 849ad99" | CORRECTED | git log | HEAD a138b0c / last change 849ad99 |
| exp6_lod_post | G1 attribution | Phase 2 run 5 index; runs 6-12 PRE | CONFIRMED | post cell 6; pre cells 8/10 | — |
| exp6_lod_post | H | All citations | CONFIRMED | — | — |
| exp6_lod_post | I | 18 runs and 4 means | CONFIRMED | nb cells 4/6; recomputed | — |
| full_lod_family | §1 table | Placement, dropout, α, decoder a = 1.0, Legendre, md5 | CONFIRMED | code and diffs | — |
| full_lod_family | §1 concurrency | "ran concurrently against the same Drive" | CORRECTED | timestamps | Labelled inference; same Drive NOT ESTABLISHED |
| full_lod_family | §1 timeline | Windows and affected runs | CONFIRMED | notebooks | — |
| full_lod_family | §1 HEAD hash | "local HEAD 849ad99" | CORRECTED | git log | Fixed |
| full_lod_family | §1 results | Phase 1 pairs and Phase 2 means | CONFIRMED | notebooks | — |
| full_lod_family | §2 exp5b comparison | exp5b embed/attn/encoder/model/decoder/legendre lines; x range [−1, −0.96199] | CONFIRMED | exp5b models | — |
| full_lod_family | §3 exp5 operator | ordering_operator.py:25-52; exp5 embed.py:145-151; L/(L−1) | CONFIRMED | exp5 models | — |
| config_matrix | §1 exp6 rows (5) | Line numbers, cells, run counts, pe_mode 'vanilla', distil/mix | CONFIRMED | scripts; Namespace of all 48 runs | — |
| config_matrix | §2 exp6 rows (4) | Arg-block and per-argument lines | CONFIRMED | scripts | — |
| config_matrix | §3 note | exp6 models accept decay_a and swallow pe_mode | CONFIRMED | model.py:16 | — |
| exp6 dossiers + full_lod_family | G1 / §1 | Pre and post shared one physical Drive folder | UNVERIFIABLE | Only VM-local timestamps exist | Marked NOT ESTABLISHED FROM CODEBASE |

### Formula-A-pos, formula-A-sem, Formula-B-pos, Formula-B-sem, formula_A, formula_B, config_matrix Formula rows

| file | location in doc | claim | verdict | evidence | what I changed |
|---|---|---|---|---|---|
| Formula-A-pos | A, B, H | embed.py:117-183; model.py:13-18, 25-33, 81-91; legendre 25-68, 88, 91; attn 18-36; masking 3-11; ph1 73-82, 93, 95, 143; ph2 76-85, 98-99, 147; exp_informer 54-55, 79, 111-113, 223-224, 269-273; main_informer 41, 66-67 | CONFIRMED | each file opened | — |
| Formula-A-pos | C1-C5 | t_j = 2j/4999 − 1; P/√512 buffer; δ_0 = 0; δ_j = P_j − P_{j−1}; p̄ = mean_L‖P_j‖ [B,1,1]; ε = 1e-8; dropout(val + temp + leg + ord) | CONFIRMED | embed.py:171-183 | — |
| Formula-A-pos | C3 / G5 | p̄ 0.1737 / 0.1576 / 0.1400 / 0.1260; ‖O_1‖ = 5.62; mean 0.40; min 0.145; 7.75 at L = 384 | CONFIRMED | Recomputed; matches the p_bar printed by B-pos | Added a corroboration note |
| Formula-A-pos | D | model.py differs only in class name, mode string and error message; embed.py 1-114 identical | CONFIRMED | diff | — |
| Formula-A-pos | F4, B8 | Best epoch 1 in 13 of 14 runs; pred336 seed2023 at epoch 2; 2784 of 2785 windows | CONFIRMED | cell 6 | — |
| Formula-A-pos | G7 | README:476-477 | CORRECTED | The A-pos row is at README:475 | Changed to 475-477 |
| Formula-A-pos | G8, J6 | Other concurrent notebooks: NOT ESTABLISHED | CORRECTED | B-sem banners at 13:06:57 and 13:14:40 fall inside A-pos Phase 2 (12:46:16–13:24:35) | Added, labelled inference |
| Formula-A-pos | I | 14 values, 8 means | CONFIRMED | cells 5, 6; exact decimals | — |
| formula-A-sem | A-H | embed 154-267, 248-250, 253-262, 267, 30-47, 103-113, 187; model 25-35, 79, 82; attn 21-38; encoder 29-78; decoder 6-32; scripts; README 131, 474-477, 243, 310-312 | CONFIRMED | each file opened | — |
| formula-A-sem | C2-C5 | Δ_0 = X_0; not detached; no normalization; 4-tap algebra; decoder boundary | CONFIRMED | re-derived from embed.py:248-267 | — |
| formula-A-sem | C6 / A | 308 DELTA_POS lines (22 per run); ranges; epoch 1 everywhere | CONFIRMED | parsed outputs | — |
| formula-A-sem | G7 | Concurrency | CORRECTED | — | Labelled inferred; shared Drive NOT ESTABLISHED |
| formula-A-sem | I | 14 values, 8 means | CONFIRMED | cells 5, 6 | — |
| Formula-B-pos | A-H | embed 26-39, 89-98, 177-185, 200-239; model 28-36, 54-94; attn 11-119; encoder; decoder; scripts; timefeatures 74; data_loader 91; README | CONFIRMED | each file opened | — |
| Formula-B-pos | C.1-C.11 | μ includes self; δ = μ − P; collapse (1 − 1/p̄)P + μ/p̄; coefficients −4.757 … −6.937; ordering_norm 0.7617–0.7796; O(B·L·D) | CONFIRMED | embed.py:209-239; logs; recomputed | — |
| Formula-B-pos | C.7 | ordering_norm "2.4–2.7 % of val_norm (28–32)" | CORRECTED | Logged 2.32–2.89 % of val_norm 26.36–32.85 | Figures fixed |
| Formula-B-pos | F | "Most runs pick epoch 1 or 2" | CORRECTED | Epoch 1 ×10, 2 ×3, 4 ×1 (ph2 pred336 seed2021) | Made precise |
| Formula-B-pos | F | Hyperparameter match with A-pos | CONFIRMED | All 8 Formula script arg blocks match except `--des`/`--pe_mode` | Note added |
| Formula-B-pos | A | fc48916 / c107b25 were the run-time runners | CORRECTED | exp_informer.py unchanged 849ad99 → b2b73f5; fc48916 committed after the Aug 5 runs | Clarified |
| Formula-B-pos | G9 | Overlap with B-sem phase 2 | CORRECTED | Timestamps overlap; shared Drive not shown | Labelled inference |
| Formula-B-pos | I | 14 values, 8 means | CONFIRMED | cells 5, 6 | — |
| Formula-B-sem | A-H | embed 229-288, 260-269, 204-205, 222, 30-47, 120-147; model 28-38, 60-93; scripts; README | CONFIRMED | each file opened | — |
| Formula-B-sem | C | Collapse; x̄ ranges; ordering/val 0.0176–0.0268 (enc), 0.0572–0.1571 (dec); gradient; equivariance of the operator only | CONFIRMED | logs plus derivation | — |
| Formula-B-sem | A, G9 | fc48916 dating; concurrency | CORRECTED | — | Commit note; inference label |
| Formula-B-sem | I | 14 values, 8 means | CONFIRMED | cells 5, 6 | — |
| formula_A | §1-§4 | Dispatch; equations; 14-item difference table; results | CONFIRMED | as above | — |
| formula_A | §2.1, §5 | p̄ depends on scipy accuracy; concurrency | CORRECTED | — | Added B-pos log corroboration and B-sem overlap (inference) |
| formula_B | §1-§6 | Equations, shapes, permutation behaviour, A-vs-B diff, means | CONFIRMED | — | — |
| formula_B | §5, §7, §8 | "Hyperparameters not verified"; "ran concurrently"; fc48916 | CORRECTED | — | Marked verified; inference label; commit note |
| config_matrix | §1 rows, §2 rows, §3 note (Formula) | Line numbers; script sizes 7555 / 6849 / 7763 / 7252; B-pos cell 5 exec count None; pe_mode values | CONFIRMED | scripts; cell 2 `ls` | — |
| Formula dossiers + comparisons | G (concurrency) | Formula notebooks shared one physical Drive folder | UNVERIFIABLE | Only VM-local timestamps exist | Marked NOT ESTABLISHED FROM CODEBASE |

## Counting note

The CONFIRMED and CORRECTED rows above total 108. exp5b / label_order / config: 35 CONFIRMED, 3 CORRECTED, 2 UNVERIFIABLE. exp6 set: 32 CONFIRMED, 8 CORRECTED, 1 UNVERIFIABLE. Formula set: 20 CONFIRMED, 10 CORRECTED, 1 UNVERIFIABLE. Grand total: 112 rows.

Where a row mixes a confirmed formula with a corrected detail, it is split, or it is counted as CORRECTED.
