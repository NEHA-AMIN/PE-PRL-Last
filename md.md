# Experiment Table

ETTh1, `pred_len = 96`, `seq_len = 96`, `seed = 2021`, Phase 1. All 13 ablations run `--attn full`.

| Experiment | PE Category | Injection Point | Key Mathematical Change | MSE<sub>96</sub> | MAE<sub>96</sub> |
|---|---|---|---|---:|---:|
| *0: Baseline (Vanilla Informer)* <sup>†</sup> | Absolute (APE) | Input Embeddings | $X'_i = X_i + T_i + PE_i$; sinusoidal $PE$ | *0.7658* | *0.6792* |
| **1: distance_decay_pre_softmax** ($a=1.0$) | Relative / Bias | Attention Logits | $S'_{ij} = S_{ij}\,\alpha(i,j)$; $\alpha(i,j) = \frac{1}{1+\lvert i-j\rvert^a}$; $A = \operatorname{softmax}(c\,S')$ | 0.8683 | 0.7251 |
| **1: distance_decay_post_softmax** ($a=1.0$) | Relative / Bias | Attention Probabilities | $A'_{ij} = A_{ij}\,\alpha(i,j)$; $\sum_j A'_{ij} \neq 1$ | 0.8992 | 0.7045 |
| **2: label_order_distance_full** | Hybrid | Input Embeddings | $X'_i = X_i + T_i + P_i + O_i$; $O_i = \frac{1}{\sqrt{d}}\sum_{j\neq i}\alpha(i,j)\,w_{ij}\,(P_i-P_j)$; $w_{ij} = \frac{1}{1+\lVert P_i-P_j\rVert_1}$ | 0.8242 | 0.7279 |
| **3: label_component_only** | Absolute | Input Embeddings | $X'_i = X_i + P_i$; $P_i = \frac{1}{\sqrt{d}}[L_0(x_i),\ldots,L_{d-1}(x_i)]$; $x_i = \frac{2i}{M-1}-1$, $M=5000$ <sup>‡</sup> | 1.0989 | 0.8541 |
| **3b: label_temporal_embedding** | Absolute | Input Embeddings | $X'_i = X_i + T_i + P_i$ | 0.9265 | 0.7660 |
| **ordering_only_semantic** (Formula A, sem.) | Relative | Input Embeddings | $X'_i = X_i + T_i + \Delta_i$; $\Delta_i = X_i - X_{i-1}$, $\Delta_0 = X_0$ (unnormalised) | 0.8535 | 0.7283 |
| **ordering_only_positional** (Formula A, pos.) | Relative + Absolute | Input Embeddings | $X'_i = X_i + T_i + P_i + O_i$; $O_i = \frac{P_i - P_{i-1}}{\bar{p}+\epsilon}$, $O_0 = 0$; $\bar{p} = \operatorname{mean}_i\lVert P_i\rVert_2$ | 0.8910 | 0.7516 |
| **ordering_global_mean_deviation (s)** (Formula B, sem.) | Relative | Input Embeddings | $X'_i = X_i + T_i + O_i$; $O_i = \frac{\mu - X_i}{\bar{x}+\epsilon}$; $\mu = \frac{1}{L}\sum_k X_k$; $\bar{x} = \operatorname{mean}_i\lVert X_i\rVert_2$ | 0.8911 | 0.7641 |
| **ordering_global_mean_deviation (p)** (Formula B, pos.) | Relative + Absolute | Input Embeddings | $X'_i = X_i + T_i + P_i + O_i$; $O_i = \frac{\mu_P - P_i}{\bar{p}+\epsilon}$; $\mu_P = \frac{1}{L}\sum_k P_k$ | 0.8687 | 0.7319 |
| **5: label_order_combined** | Hybrid | Input Embeddings | $X'_i = X_i + T_i + P_i + O_i$; $O_i = \frac{1}{\sqrt{d}}\left(P_i-\operatorname{mean}_{j\neq i}P_j\right)$ | 0.8519 | 0.7383 |
| **5b: label_order_decoupled** | Hybrid | Embed. + Attn. Values | $Q_i, K_i$ from $X'_i = X_i + T_i + P_i$; $V_i = W_v\Delta x_i$, $\Delta x_i = X_i - X_{i-1}$, $\Delta x_0 = 0$ | 0.9004 | 0.7599 |
| **6: label_order_distance_pre** ($a=2.0$) | Hybrid | Embed. + Values + Logits | $S'_{ij} = S_{ij}\,\alpha(i,j)$; $\operatorname{Out}_i = \sum_j A'_{ij}\,(W_v\Delta x_j)$ | 0.9629 | 0.7839 |
| **6: label_order_distance_post** ($a=0.5$) | Hybrid | Embed. + Values + Attn. Prob. | $A'_{ij} = A_{ij}\,\alpha(i,j)$; $\operatorname{Out}_i = \sum_j A'_{ij}\,(W_v\Delta x_j)$ | 0.7921 | 0.6941 |

$d = d_{\text{model}} = 512$; $L$ = sequence length; $c$ = Informer's $1/\sqrt{E}$ scale; $\epsilon = 10^{-8}$.

<sup>†</sup> Reference row, not one of the 13 ablations. **Not a matched control:** the baseline runs `--attn prob` (ProbSparse) while every ablation runs `--attn full`, and it also differs in temporal embedding and `d_ff`. Cross-row comparison against it is confounded.

<sup>‡</sup> The Legendre domain is precomputed over `max_len = 5000` and then sliced to $L$, so a 96-step sequence occupies $x_i \in [-1.000, -0.962]$ — 1.9% of the intended $[-1,1]$. Adjacent mid-sequence position vectors have cosine similarity 0.963, so the intended orthogonal distinctiveness is largely absent. Affects every Legendre row (2, 3, 3b, Formula A/B pos., 5, 5b, 6 pre/post).

## Notes

- **Source of results:** `colab_mse_results.xlsx` → sheet `Runs`, filtered to `Pred Len = 96`, `Seq Len = 96`, `Seed = 2021`, `Phase 1`.
- **Decay parameter $a$:** reported at the value each experiment carried forward to Phase 2 (per its own README). Phase 1 swept $a \in \{0.5, 1.0, 2.0\}$ for the four decay experiments.
- **Distance decay scope:** $\alpha(i,j)$ is applied in encoder self-attention *and* in decoder self- and cross-attention. In cross-attention $\lvert i-j\rvert$ spans two different index spaces (decoder vs. encoder positions), where it has no consistent meaning.
- **Best result at pred=96:** `label_order_distance_post` ($a=0.5$, 0.7921). Over the 3-seed Phase 2 average it is also best (0.7883), ahead of `ordering_only_positional` (0.8117) and `ordering_global_mean_deviation (s)` (0.8141).

### Folder mapping

| Paper name | Folder under `experiments/` |
|---|---|
| distance_decay_pre_softmax | `exp1_distance_pre_softmax_decay` |
| distance_decay_post_softmax | `exp1_distance_post_softmax` |
| label_order_distance_full | `exp2_full_paper` |
| label_component_only | `exp3_label_only` |
| label_temporal_embedding | `E-96-3b-Label-Temporal-Controlled` |
| ordering_only_semantic | `formula-A-sem` |
| ordering_only_positional | `Formula-A-pos` |
| ordering_global_mean_deviation (s) | `Formula-B-sem` |
| ordering_global_mean_deviation (p) | `Formula-B-pos` |
| label_order_combined | `exp5_label_order` |
| label_order_decoupled | `exp5b_label_order_clean_delta_MV` |
| label_order_distance_pre | `exp6_lod_pre` |
| label_order_distance_post | `exp6_lod_post` |
