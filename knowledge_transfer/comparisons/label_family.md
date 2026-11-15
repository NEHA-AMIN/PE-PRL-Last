# Label family comparison: exp3 vs exp3b vs exp2

Experiments compared
- **exp3** = `experiments/exp3_label_only` — paper-facing "Label only (excluding Temporal Embedding)"
- **exp3b** = `experiments/E-96-3b-Label-Temporal-Controlled` — "Label with Temporal Embedding"
- **exp2** = `experiments/exp2_full_paper` — "Label, Order, and Distance"

Detailed evidence and line citations: `knowledge_transfer/dossiers/exp3_label_only.md`, `.../E-96-3b-Label-Temporal-Controlled.md`, `.../exp2_full_paper.md`. Only claims re-verified from code are repeated here.

---

## 1. Side-by-side

| Aspect | exp3 | exp3b | exp2 |
|---|---|---|---|
| Embedding forward (`DataEmbedding.forward`) | value + P | value + T + P | value + T + P + (L_W P)/√512 |
| Code | `exp3_label_only/models/embed.py:130-137` | `E-96-3b-.../models/embed.py:134-142` | `exp2_full_paper/models/embed.py:142-162` |
| Value embedding | Conv1d(7→512,k=3,circular) | same | same |
| Temporal embedding T (timeF Linear 4→512) | instantiated, **not used** (`:102`) | **used** (`:108, :135`) | **used** (`:103, :145`) |
| Sinusoidal PE | instantiated, not used (`:101`) | not instantiated (`:119-120`) | instantiated, not used (`:102`) |
| Label P | P[n,k] = L_k(2n/4999 − 1)/√512, buffer, rows sliced `[:L]` | identical | identical |
| Order term | none | none | no separate term; signed P_i − P_j inside the distance operator |
| Distance term | none | none | α_ij = 1/(1+|i−j|^a), a=1.0 hard-coded (`embed.py:122`); w_ij = 1/(1+‖P_i−P_j‖₁); applied as Laplacian to P |
| Injection point | embedding sum, before encoder/decoder | same | same (attention untouched) |
| Attention | plain FullAttention (`attn.py` 9705590c) | same file | same file |
| model.py / encoder.py / decoder.py | 28546fe6 / a90d3931 / e2173c2e | identical | identical |
| Legendre file md5 | 1edee49d | a7f59f00 | ffad6f01 |
| Legendre scaling | 1/√d_model, `scaling=True` hard-coded | same | same |
| Extra scaling | — | — | distance_pos × 1/√512 (`embed.py:127,156`) |
| Trainable params added vs vanilla | none (Legendre is a buffer) | none | none (operator parameter-free) |
| Dropout | once, after the sum (p=0.05) | same | same |
| Encoder vs decoder embedding | two instances of the same class | same | same |
| Printed run config (Namespace) | identical across all three except `pred_len`/`des` | | |
| Executed scripts in repo? | No (`exp3_label_only.sh` absent; `exp3_phase1.sh` added 2026-08-16) | Phase 1 `exp3b.sh` absent; `exp3b_phase2.sh` present but committed 2026-08-16 | `exp2_phase2.sh` absent; on-disk `exp2_phase1.sh` content contradicts the printed run |
| Runs in notebook | 2 (ph1: 96, 192) | 2 (ph1: 96, 192) + 12 (ph2: 48/96/192/336 × 3 labels) | 2 (ph1: 96, 192) + 9 (ph2: 48/96/192 × 3 labels) |

## 2. Legendre file versions (`diff -u`)

- `exp3/legendre_embedding.py` (1edee49d) is byte-identical to the current `Informer2020-original/models/legendre_embedding.py`.
- exp3 → exp3b (a7f59f00): only two lines appended (blank + `# Made with Bob`). **Cosmetic.**
- exp3 → exp2 (ffad6f01): rewritten comments/docstrings, an added `verify_orthogonality()` method and an `if __name__ == "__main__":` test block. Neither is called during training. Position mapping, polynomial loop, `FloatTensor`, `/√d_model`, `register_buffer`, slicing and `expand` are the same statements. **Not semantic for training.**
- Consequence: the Label tensor is computed identically in all three; even a stale copy left in `Informer2020-original/models/` by another of these three experiments would not change values.

Common properties of the Label (all three): rows = positions, columns = degree/feature dimension (P[n,k] = L_k(x_n)); table normalized over max_len = 5000, so the encoder sees only x ∈ [−1, −0.961992] and the decoder at most x ≤ −0.904381 (pred 192) or −0.846769 (pred 336); ‖P_n‖₂ ≤ 1 vs 16 for the sinusoidal PE it replaces; rows are not orthonormal despite the docstrings.

## 3. Which comparisons isolate a single factor

| Pair | Forward-pass terms changed | Single factor? | Notes |
|---|---|---|---|
| exp3 → exp3b | + T (temporal embedding) | **Yes** (in code) | Also drops an unused sinusoidal buffer (no forward effect) and changes the import mechanism (no effect). exp3 has n = 1 per horizon. |
| exp3b → exp2 | + (L_W P)/√512 | **Yes** (in code), but the added factor bundles "Order" and "Distance" (and α with w_ij) into one inseparable constant term | Also instantiates an unused sinusoidal buffer. Phase-2 decay_a not printed. |
| exp3 → exp2 | + T and + (L_W P)/√512 | No (two factors) | |
| vanilla → exp3b | sinusoidal PE → Legendre P | One conceptual swap, but confounded with a ≥16× drop in positional-signal L2 norm | Matched vanilla run under the identical printed config is not in these folders. |
| vanilla → exp3 | − sinusoidal, − temporal, + Legendre | No (three factors) | Documented as a confound by `E-96-3b-.../README.md:16-21`. |
| vanilla → exp2 | sinusoidal → P + (L_W P)/√512 | Effectively "replace PE by a different fixed PE" | The combined positional term is (I + L_W/√512)P, a constant. |

## 4. Cross-cutting caveats

1. **No seeding anywhere** in `Informer2020-original/` (no `--seed` argument in `main_informer.py`, no seeding calls); "seed2021/2022/2023" are only `--des` labels. Same-label reruns differ inside the notebooks: exp3b pred 96 seed-label 2021: 0.9265166521072388 (ph1) vs 0.8822944164276123 (ph2); exp2 pred 192 seed-label 2021: 0.9002336859703064 (ph1) vs 1.1407545804977417 (ph2).
2. **Run-time shared runner unknown.** All three notebooks print a Namespace without `decay_a`/`pe_mode`, so the runner predates every committed version. The current `Informer2020-original/exp/exp_informer.py:54-55` passes `pe_mode`/`decay_a` keyword arguments that the shared `model.py` (28546fe6, `Informer.__init__` at `:12-16`) does not accept, so none of the three can be re-run unmodified today.
3. **On-disk exp3/exp3b scripts pass `--distil` and `--mix`**, which are `store_false` in `Informer2020-original/main_informer.py:35,43`; the logged runs show `distil=True, mix=True`. The on-disk scripts are therefore not faithful replays of the logged runs. On-disk exp2 scripts do not pass these flags.
4. All runs happened on 2026-04-05 on a Colab T4 (notebook metadata), in the order exp2 ph1 (11:02) → exp2 ph2 (11:24) → exp3 (12:29) → exp3b ph1 (12:58) → exp3b ph2 (13:08), per printed `date` lines.

## 5. Numbers side by side (single runs unless marked; full values in the dossiers)

| pred_len | exp3 (ph1, n=1) MSE | exp3b ph1 (n=1) MSE | exp3b ph2 mean (n=3) MSE | exp2 ph1 (n=1) MSE | exp2 ph2 mean (n=3) MSE |
|---|---|---|---|---|---|
| 48 | — | — | 0.9186461766560873 | — | 0.8955947160720825 |
| 96 | 1.0988761186599731 | 0.9265166521072388 | 0.8858291904131571 | 0.8242268562316895 | 0.8534360726674398 |
| 192 | 1.4843775033950806 | 0.8887504935264587 | 0.8912825981775919 | 0.9002336859703064 | 0.9624701738357544 |
| 336 | — | — | 0.966770589351654 | — | — |

Means are my arithmetic over the three printed Phase-2 runs (sums shown in the dossiers). Phase-2 MSE sample std (n−1): exp3b 0.064321 / 0.042679 / 0.008299 / 0.038292 (48/96/192/336); exp2 0.112127 / 0.013426 / 0.15466 (48/96/192). Differences between exp3b and exp2 means are smaller than these spreads at 48 and 192.

## 6. Not established
Executed script contents (all three), run-time runner version, exp2 Phase-2 decay_a, executed `distance_operator.py` version (mathematically equivalent either way), SciPy version (accuracy of degree ≤ 511 Legendre columns), matched vanilla baseline: NOT ESTABLISHED FROM CODEBASE.
