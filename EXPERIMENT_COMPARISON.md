# Experiment Comparison: the 14 ETTh1 Informer positional-encoding experiments

**Purpose.** This document compares, side by side, the 14 experiments in `experiments/` of this repository: what each one actually computes, how the experiments differ architecturally and mathematically, how they were configured and run, which pairs form clean single-factor ablations, and what the implementation does and does not allow a researcher to conclude. It is a supporting document for the technical knowledge-transfer handover and is written for a reader (human or AI) with no other context. It consolidates the verified knowledge-transfer notes under `knowledge_transfer/` so that it can be read on its own; each section links to the detailed comparison and dossier files for full evidence.

**Authority.** The repository's code, scripts and notebook outputs are authoritative. This document is a summary and can be wrong. Where it disagrees with the code, the code wins. READMEs, `theory.md`, `NOTE.md`, docstrings and code comments count only as documented motivation, never as evidence of behaviour.

**Parent document.** [KNOWLEDGE_TRANSFER.md](KNOWLEDGE_TRANSFER.md) (main handover document, written separately).

**Marker.** Anything that cannot be proven from the repository is written **NOT ESTABLISHED FROM CODEBASE**.

**Evidence base.** Everything here comes from the following files, which other agents verified against the code: `knowledge_transfer/_manifest.md`, `knowledge_transfer/config_matrix.md`, `knowledge_transfer/shared_environment.md` (§5, §6 only), the nine files in `knowledge_transfer/comparisons/`, the 14 files in `knowledge_transfer/dossiers/`, and the two verification logs (`_verification_log_set1.md`, `_verification_log_set2.md`, whose corrections take precedence). The key formulas and the resolved conflicts (§9) were checked again against source for this document. Nothing was executed.

---

## 0. Conventions

### 0.1 Folder ↔ paper-facing name

| Folder (`experiments/<folder>`) | Paper-facing name |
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

In this document an experiment is named either by its paper-facing name or by its folder name in backticks. No other identifiers are used.

### 0.2 Path shorthand

`<folder>/m/` means `experiments/<folder>/models/`. `INF/` means `Informer2020-original/`. Citations have the form `path:line`.

### 0.3 How an experiment executes (one paragraph)

A Colab notebook `cd`s to the Drive copy of the repo and runs `bash experiments/<folder>/<script>.sh`. The script **copies the experiment's `models/*.py` over `INF/models/`** and runs the shared, uncopied runner `INF/main_informer.py` → `INF/exp/exp_informer.py` (`_manifest.md` §2). The code that ran is therefore "the experiment's copied files + whatever shared `INF/` files existed on Drive at run time". **Exception:** `Baseline` runs from a Drive folder `Informer2020/` that is **not in this repository** (`experiments/Baseline/baseline_phase1.sh:9,26`). Its model code is NOT ESTABLISHED FROM CODEBASE.

### 0.4 Notation used throughout

| Symbol | Meaning | Shape |
|---|---|---|
| $B$ | batch size, 32 | — |
| $L$ | sequence length seen by an embedding: encoder 96, decoder $48+\text{pred\_len}$ (96 / 144 / 240 / 384 for pred_len 48 / 96 / 192 / 336) | — |
| $D$ | $d_\text{model}=512$; $H=8$ heads; $E=D/H=64$ per head | — |
| $x$, $x^\text{mark}$ | standardized input (7 channels); timeF calendar features (4) | $[B,L,7]$, $[B,L,4]$ |
| $X=\text{TokenEmbedding}(x)$ | Conv1d 7→512, kernel 3, **circular** padding, with bias | $[B,L,D]$ |
| $T=\text{TimeFeatureEmbedding}(x^\text{mark})$ | Linear 4→512 | $[B,L,D]$ |
| $\text{PE}$ | vanilla sinusoidal positional embedding (buffer), $\lVert \text{PE}_n\rVert_2=16$ | $[1,L,D]$ |
| $P$ | Legendre label table (two different implementations, see §3.0) | $[B,L,D]$, identical across the batch |
| $s_{ij}=q_i\cdot k_j$ | raw attention logit (per batch, head) | $[B,H,L_Q,L_K]$ |
| $\alpha_{ij}(a)=1/(1+\lvert i-j\rvert^{a})$ | index-distance factor over **raw array indices** | $[L_Q,L_K]$ |
| $\text{Drop}$ | dropout, $p=0.05$ | — |
| $h^{(\ell)}$ | hidden state entering encoder layer $\ell$; $h^{(1)}$ = embedding output | — |

The decoder input is `cat(y[:, :48], zeros[B, pred_len, 7])` (`INF/exp/exp_informer.py:269-273`). Every run uses `distil=True`, so encoder layer 2 sees a length-48 sequence after a Conv–BatchNorm–ELU–MaxPool(stride 2) `ConvLayer` (`exp1_distance_pre_softmax_decay/m/encoder.py:5-24`).

---

## 1. Overview table

L = Legendre label added to the embedding; O = any term the code or name calls "ordering"; D = any $\lvert i-j\rvert$ distance weighting. "Present in code" means present in the code that executes, not in the name. Role is judged from code content.

| # | Folder | Paper-facing name | Role | L in code | O in code | D in code | Sinusoidal PE | Attention (enc self / dec self / cross) | seq_len / label_len, Phase 1 | seq_len / label_len, Phase 2 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `Baseline` | Baseline | control (reference) | NOT ESTABLISHED (code absent) | NOT ESTABLISHED | NOT ESTABLISHED | NOT ESTABLISHED (candidate reference adds it) | **ProbSparse** (`--attn prob`, `Baseline/baseline_phase1.sh:61`); cross-attention type NOT ESTABLISHED | 96 / 48 | **96/48 (pl 24, 48); 168/168 (pl 96, 192); 336/336 (pl 336, 720)** (`baseline_phase2.sh:56-66`) |
| 2 | `exp1_distance_pre_softmax_decay` | Distance Decay - Pre Softmax | ablation (D only) | no | no | **yes**: logits × α in all three attention types | **removed** | Full / Full / Full | 96 / 48 | 96 / 48 |
| 3 | `exp1_distance_post_softmax` | Distance Decay - Post Softmax | ablation (D only) | no | no | **yes**: probabilities × α, no renormalization | **removed** | Full / Full / Full | 96 / 48 | 96 / 48 |
| 4 | `exp2_full_paper` | Label, Order, and Distance | ablation (combined, embedding-level) | yes (5000-point sliced table) | merged with D into one fixed operator on P | merged with O; **embedding operator only**, attention unchanged | removed | Full / Full / Full | 96 / 48 | 96 / 48 |
| 5 | `exp3_label_only` | Label only (excluding Temporal Embedding) | ablation (L only, T removed) | yes (sliced table) | no | no | removed | Full / Full / Full | 96 / 48 | **no Phase 2** |
| 6 | `E-96-3b-Label-Temporal-Controlled` | Label with Temporal Embedding | ablation (L + T) | yes (sliced table) | no | no | removed | Full / Full / Full | 96 / 48 | 96 / 48 |
| 7 | `exp5_label_order` | Label + Order - Pre Attention | ablation (L + O) | yes (sliced table) | yes, but an **affine copy of P** (no direction, constant) | no | removed | Full / Full / Full | 96 / 48 | 96 / 48 |
| 8 | `exp5b_label_order_clean_delta_MV` | Label + Order (Decoupled Value Delta) | alternative formulation of O | yes (sliced table), Q/K/residual stream only | yes: lag-1 delta of X, used as **encoder self-attention V** | no | removed | Full / Full / Full | 96 / 48 | **no Phase 2** |
| 9 | `exp6_lod_post` | Full LOD (Distance Post-Softmax) | ablation (combined, attention-level) | yes (**per-length** grid) | yes: lag-1 delta of X as V of **encoder and decoder** self-attention | yes: probabilities × α, no renormalization | removed | Full / Full / Full | 96 / 48 | 96 / 48 |
| 10 | `exp6_lod_pre` | Full LOD (Distance Pre-Softmax) | ablation (combined, attention-level) | yes (per-length grid) | same as row 9, **plus dropout on the delta** | yes: logits × α | removed | Full / Full / Full | 96 / 48 | 96 / 48 |
| 11 | `Formula-A-pos` | Delta Ordering in Positional (Legendre) Space | alternative formulation of O | **yes** (raw P also added) | yes: normalized backward difference of P (fixed table) | no | removed | Full / Full / Full | 96 / 48 | 96 / 48 |
| 12 | `formula-A-sem` | Delta Ordering Semantic Space | alternative formulation of O | **no** | yes: unnormalized backward difference of X | no | removed | Full / Full / Full | 96 / 48 | 96 / 48 |
| 13 | `Formula-B-pos` | Normalized Delta Ordering in Positional (Legendre) Space | alternative formulation of O | **yes** (raw P also added) | nominally; **no delta is computed**: mean-deviation of P, which collapses to a rescaled, sign-flipped P | no | removed | Full / Full / Full | 96 / 48 | 96 / 48 |
| 14 | `Formula-B-sem` | Normalized Delta Ordering in Semantic Space | alternative formulation of O | **no** | nominally; **no delta**: mean-deviation of X, permutation-equivariant, carries no order information | no | removed | Full / Full / Full | 96 / 48 | 96 / 48 |

Sources: `comparisons/relationship_matrix.md` §1–§2, `config_matrix.md` §1, the dossiers' §A–§C. Attention types for rows 2–14 are from `--attn full` in every script and `atfull` in every printed run name.

---

## 2. Architectural comparison

One row per experiment. "Embedding sum" is what the encoder embedding returns (the decoder uses the same class unless the last column says otherwise). Q/K are always projections of the hidden state, which at layer 1 is the embedding output.

| Experiment | Input embedding sum (encoder) | Q/K source | V source | Where distance acts | Attention layers modified | Decoder treatment |
|---|---|---|---|---|---|---|
| Baseline | NOT ESTABLISHED. Candidate reference (`git show 00073ab:INF/models/embed.py:96-107`): $\text{Drop}(X+\text{PE}+T)$ | hidden state (candidate) | hidden state (candidate) | none (no flag requests it) | none; ProbSparse attention samples keys randomly (`INF/models/attn.py:54`, candidate) | NOT ESTABLISHED |
| Distance Decay - Pre Softmax | $\text{Drop}(X+T)$; PE built but not added (`exp1_distance_pre_softmax_decay/m/embed.py:101,109`) | hidden state | hidden state | **logits**, before mask and softmax (`m/attn.py:24-44`) | all FullAttention: enc self (both layers), dec self, cross, each with `decay_a` passed explicitly (`m/model.py:31,50,52`) | same embedding class; α also in decoder self- and cross-attention |
| Distance Decay - Post Softmax | same as Pre (byte-identical `embed.py`, md5 08c40203) | hidden state | hidden state | **probabilities**, after softmax and dropout, not renormalized (`exp1_distance_post_softmax/m/attn.py:26-45`) | same three types (byte-identical `model.py`) | same as Pre |
| Label, Order, and Distance | $\text{Drop}(X+T+P+O^D/\sqrt{D})$ (`exp2_full_paper/m/embed.py:142-162`) | hidden state | hidden state | **embedding operator** on P (`m/distance_operator.py:43-75`); attention is vanilla (`m/attn.py` md5 9705590c) | none | same class, operator recomputed over decoder $L$ |
| Label only (excluding Temporal Embedding) | $\text{Drop}(X+P)$; T Linear built but never called (`exp3_label_only/m/embed.py:102,130-137`) | hidden state | hidden state | none | none | same class |
| Label with Temporal Embedding | $\text{Drop}(X+T+P)$ (`E-96-3b-Label-Temporal-Controlled/m/embed.py:134-142`) | hidden state | hidden state | none | none | same class |
| Label + Order - Pre Attention | $\text{Drop}(X+T+P+O/\sqrt{D})$ (`exp5_label_order/m/embed.py:135-154`) | hidden state (contains O) | hidden state (contains O) | none | none | same class, so the decoder also gets O |
| Label + Order (Decoupled Value Delta) | returns $(\text{Drop}(X+T+P),\ \Delta)$, $\Delta$ **not** dropped out (`exp5b_label_order_clean_delta_MV/m/embed.py:138-159`) | hidden state; layer 1 = $\text{Drop}(X+T+P)$ | **enc self: $W_v\Delta$ (layer 1), $W_v\,\text{ConvLayer}(\Delta)$ (layer 2); never the hidden state** (`m/attn.py:229-232`, `m/encoder.py:82-88`) | none | encoder self-attention V at both encoder layers | **different class** `DataEmbeddingDecoder` = $\text{Drop}(X+T+P)$, no delta; decoder attention standard (`m/model.py:25-26,83-84`; `m/embed.py:187-198`) |
| Full LOD (Distance Post-Softmax) | returns $(\text{Drop}(X+T+P^{(L)}),\ \delta)$, $\delta$ **not** dropped out (`exp6_lod_post/m/embed.py:106-127`) | hidden state; layer 1 = $\text{Drop}(X+T+P^{(L)})$ | **enc self and dec self: $W_v\delta$**; cross: `enc_out` (`m/attn.py:171-172`, `m/decoder.py:21-32`) | **probabilities**, after softmax and dropout, not renormalized (`m/attn.py:25-49`) | all four FullAttention instances apply α; CLI `--decay_a` reaches enc self and cross (`m/model.py:32-33,54-55`); **dec self always uses $a=1.0$** (`m/model.py:52`, default `m/attn.py:11`) | same class: decoder gets $P^{(L_\text{dec})}$ in Q/K and decoder $\delta$ as self-attention V |
| Full LOD (Distance Pre-Softmax) | returns $(\text{Drop}(X+T+P^{(L)}),\ \textbf{Drop}(\delta))$ (`exp6_lod_pre/m/embed.py:106-128`) | as Post | as Post; $\delta$ dropped out in training | **logits**, before mask and softmax (`m/attn.py:25-49`) | as Post (dec self fixed at $a=1.0$, `m/model.py:52`) | as Post |
| Delta Ordering in Positional (Legendre) Space | $\text{Drop}(X+T+P+O^{A,pos})$ (`Formula-A-pos/m/embed.py:163-183`) | hidden state | hidden state | none | none (`attn/encoder/decoder.py` byte-identical to `INF/models/`) | same class (`m/model.py:28-30`) |
| Delta Ordering Semantic Space | $\text{Drop}(X+\Delta X+T)$ (`formula-A-sem/m/embed.py:240-267`) | hidden state | hidden state | none | none (AST-identical to `INF/models/`) | same class |
| Normalized Delta Ordering in Positional (Legendre) Space | $\text{Drop}(X+T+P+O^{B,pos})$ (`Formula-B-pos/m/embed.py:200-239`) | hidden state | hidden state | none | none (AST-identical) | same class |
| Normalized Delta Ordering in Semantic Space | $\text{Drop}(X+T+O^{B,sem})$ (`Formula-B-sem/m/embed.py:253-288`) | hidden state | hidden state | none | none (AST-identical) | same class |

Detail: `comparisons/lod_matrix.md` §1, §5; `comparisons/formula_matrix.md` §1–§2; `comparisons/distance_family.md` §1–§2.

---

## 3. Mathematical comparison

### 3.0 Shared building blocks

**Two different Legendre label tensors exist.** Their values differ for every $L$.

1. **5000-point sliced table** (used by Label, Order, and Distance; Label only; Label with Temporal Embedding; Label + Order - Pre Attention; Label + Order (Decoupled Value Delta); both positional Formula experiments). It is built once at construction with `max_len=5000` and then sliced to the first $L$ rows:

$$
P_{n,k}=\frac{L_k(t_n)}{\sqrt{512}},\qquad t_n=\frac{2n}{4999}-1,\qquad n=0,\dots,L-1,\ \ k=0,\dots,511
$$

   Here $L_k$ is the degree-$k$ Legendre polynomial (`scipy.special.legendre`). Rows index position and columns index degree. It is a registered buffer with no gradient. Citations: `exp3_label_only/m/legendre_embedding.py:32` (built with `max_len`), `:51` (grid), `:54-59` (polynomials), `:65-66` (÷√512), `:35` (buffer), `:88` (slice). The same statements appear in `exp2_full_paper/m/legendre_embedding.py:31,52,55-62,69-70,34,94`. **Subtlety:** the encoder ($L=96$) uses only $t\in[-1,-0.961992]$. The decoder reaches $-0.942789$ ($L=144$), $-0.904381$ ($L=240$) and $-0.846769$ ($L=384$). The docstring claim "positions normalized to [−1, 1]" is false for the rows actually used (`dossiers/exp3_label_only.md` §C2). $\lVert P_0\rVert_2=1$ and $\lVert P_n\rVert_2\le 1$, compared with 16 for the sinusoidal PE it replaces (`dossiers/exp3_label_only.md` §C4).

2. **Per-length recurrence grid** (both Full LOD experiments only). It is recomputed on every forward pass for the current $L$, in float32, with the Bonnet recurrence. There is no buffer and `max_len` is ignored:

$$
P^{(L)}_{k,n}=\frac{P_n(x_k)}{\sqrt{512}},\qquad x_k=\frac{2k}{L-1}-1\in[-1,1],\qquad nP_n=(2n-1)xP_{n-1}-(n-1)P_{n-2}
$$

   Citations: `exp6_lod_pre/m/legendre_embedding.py:15-31`, `exp6_lod_post/m/legendre_embedding.py:15-30` (`** 0.5` instead of `math.sqrt`; numerically identical). **Subtlety:** the encoder and decoder grids differ, so the same calendar step gets different labels. For example, decoder position 0 is encoder time step 48, but it gets $x=-1$ in the decoder and $x\approx 0.0105$ in the encoder (`dossiers/exp6_lod_pre.md` §C1).

Whether SciPy evaluated degrees up to 511 accurately on Colab is NOT ESTABLISHED FROM CODEBASE (no version is recorded).

**Value-embedding delta** (used by Label + Order (Decoupled Value Delta) and both Full LOD experiments):

$$
\delta_i = X_i - X_{i-1}\ (i\ge 1),\qquad \delta_0=0
$$

This is `torch.roll` followed by overwriting row 0 (`exp5b_label_order_clean_delta_MV/m/embed.py:142-144`; `exp6_lod_*/m/embed.py:112-113`). Because TokenEmbedding is a linear circular convolution, the bias cancels and $\delta_i=\sum_k W_k\,(x_{i+k}-x_{i+k-1})$. On the decoder input (48 real steps, then zeros), $\delta_j=0$ for $50\le j\le L-2$, and $\delta_{L-1}=w_2x_0$ is a circular-wrap artefact (`comparisons/lod_matrix.md` §3). So for most forecast positions the decoder self-attention V in Full LOD is only the `value_projection` bias.

### 3.1 Baseline

The executed code is NOT ESTABLISHED FROM CODEBASE. Under the candidate reference only (`INF/models/attn.py`, byte-identical to git `00073ab`): $E=\text{Drop}(X+\text{PE}+T)$, with ProbSparse attention. That means $u=\min(5\lceil\ln L_Q\rceil, L_Q)$ selected queries (25 for $L=96$), keys sampled with `torch.randint` (`attn.py:54`), and non-selected queries receiving mean(V) or cumsum(V) (`attn.py:72-78`). The random key sampling makes the forward pass stochastic at test time too (`dossiers/Baseline.md` §C).

### 3.2 Distance Decay - Pre Softmax (`exp1_distance_pre_softmax_decay/m/attn.py:24-45`)

$$
\tilde s_{bhij}=\alpha_{ij}(a)\,s_{bhij};\qquad \tilde s_{ij}=-\infty \text{ if masked};\qquad A=\text{Drop}\Big(\text{softmax}_j\big(\tilde s/\sqrt{E}\big)\Big);\qquad \text{out}_i=\sum_j A_{ij}v_j
$$

Shapes: $s,\tilde s,A$ are $[B,H,L_Q,L_K]$; α is $[L_Q,L_K]$, broadcast as $[1,1,L_Q,L_K]$. The sites are encoder layer 1 (96×96), encoder layer 2 (48×48), decoder self ($(48+\text{pl})^2$, causal) and cross ($(48+\text{pl})\times 48$). Embedding: $\text{Drop}(X+T)$ (`m/embed.py:109`).

Subtleties:
- **Multiplicative pre-softmax decay pulls logits toward 0, not toward −∞.** A distant key's weight approaches $\exp(0)/Z$, a uniform floor. If nearby logits are negative, far keys **gain** weight. Toy example (`comparisons/distance_family.md` §3): logits (−1, −1) at distances (0, 10) with $a=1$ give weights 0.2872 / 0.7128 (far key wins); logits (+1, +1) give 0.7128 / 0.2872. It acts as a per-pair temperature, not a locality penalty. Rows still sum to 1 before dropout.
- $\alpha(0)=1$ and $\alpha(1)=0.5$ for every $a>0$. If $a=0$, then $0^0=1$ and α ≡ 0.5 everywhere (`dossiers/exp1_distance_pre_softmax_decay.md` §C1, G7).
- **Cross-attention indices are not time-aligned.** $\lvert i-j\rvert$ is taken over decoder index $[0,48+\text{pl})$ against the distilled encoder index $[0,48)$. Every forecast query has $d\ge i-47$. For pl = 336 and $a=1$, α ≤ 1/337 ≈ 0.00297 in the last row, so pre-softmax cross-attention becomes nearly uniform. Encoder layer 2 measures distance at half resolution.
- α is a constant with no parameters. Gradients to $q,k$ through pair $(i,j)$ are scaled by $\alpha_{ij}$.
- `decay_a` reaches all three attention constructors explicitly (`m/model.py:16,31,50,52`), but **the effective $a$ of every executed run is NOT ESTABLISHED FROM CODEBASE** (§5, §7).

### 3.3 Distance Decay - Post Softmax (`exp1_distance_post_softmax/m/attn.py:26-45`)

$$
\hat A=\text{Drop}\Big(\text{softmax}_j\big(s/\sqrt{E}\big)\Big),\qquad A'_{ij}=\alpha_{ij}(a)\,\hat A_{ij},\qquad \text{out}_i=\sum_j A'_{ij}v_j=r_i\cdot(\text{convex combination}),\quad r_i=\sum_j\alpha_{ij}\hat A_{ij}
$$

Subtleties:
- **Rows are not renormalized.** At eval, $r_i\le\max_j\alpha_{ij}\le 1$, so attention rows are sub-stochastic. Under uniform P with $a=1$, illustrative row sums are 0.0536 (encoder row 0), 0.0929 (cross row 0) and 0.00278 (cross last row, pl = 336) (`dossiers/exp1_distance_post_softmax.md` §C1).
- Unlike Pre, this is a genuine locality bias whatever the logit sign. It also shrinks the attention branch relative to the residual. For far-horizon tokens, cross-attention output is shrunk by more than 100×.
- Dropout and α are both elementwise multiplies, so they commute.
- The only file that differs from Pre is `attn.py` (§6, pair P1).

### 3.4 Label, Order, and Distance (`exp2_full_paper/m/distance_operator.py:40-77`; `m/embed.py:121-127,155-162`)

$$
w_{ij}=\frac{1}{1+\lVert P_i-P_j\rVert_1},\qquad W_{ij}=\alpha_{ij}(a)\,w_{ij}\ (i\ne j),\ W_{ii}=0,\qquad O^D_i=\sum_{j\ne i}W_{ij}(P_i-P_j)
$$

$$
E=\text{Drop}\Big(X+T+P+\tfrac{1}{\sqrt{512}}O^D\Big)=\text{Drop}\Big(X+T+\big(I+\tfrac{1}{\sqrt{512}}\mathcal{L}_W\big)P\Big),\qquad \mathcal{L}_W=\text{Diag}(W\mathbf 1)-W
$$

Shapes: $W$ and $w$ are $[B,L,L]$ (`torch.cdist`, `:52`); $O^D$ is $[B,L,D]$ (`:71-75`). The on-disk version forms no $[B,L,L,D]$ tensor. The `00073ab` version did, and it is mathematically equivalent (`dossiers/exp2_full_paper.md` §C4).

Subtleties:
- The operator input is **P, not X** (`m/embed.py:155`). The whole "Order + Distance" term is therefore a **fixed, content-free, parameter-free linear transform of the Legendre table**, identical for every sample and recomputed every forward pass.
- $a=1.0$ is hard-coded (`m/embed.py:122`). CLI `--decay_a` is never plumbed to it; only a `sed` patch could change it. $W$ is not row-normalized.
- Bound: $\lVert O^D_i/\sqrt{512}\rVert_2<0.3066$ for $L=96$ ($a=1$) (`dossiers/exp2_full_paper.md` §C3). The actual size is NOT ESTABLISHED FROM CODEBASE.
- "Order" is only the signed $P_i-P_j$ inside the operator. $W$ is symmetric, so there is no directional weighting. Distance never touches attention.

### 3.5 Label only (excluding Temporal Embedding) (`exp3_label_only/m/embed.py:130-137`)

$$E_i=\text{Drop}(X_i+P_i)$$

T is built but not called, so the model has **no calendar input at all**. P is the sliced table (§3.0). There are no new parameters.

### 3.6 Label with Temporal Embedding (`E-96-3b-Label-Temporal-Controlled/m/embed.py:134-142`)

$$E_i=\text{Drop}(X_i+T_i+P_i)$$

This is the vanilla `DataEmbedding` with $\text{PE}\to P$. That swap also reduces the positional signal's L2 norm by a factor of at least 16 (§3.0).

### 3.7 Label + Order - Pre Attention (`exp5_label_order/m/ordering_operator.py:39-50`; `m/embed.py:145-154`)

$$
O_i=\frac{1}{L-1}\sum_{j\ne i}(P_i-P_j)=\frac{L}{L-1}\big(P_i-\bar P\big)=P_i-\operatorname{mean}_{j\ne i}P_j,\qquad \bar P=\tfrac1L\textstyle\sum_jP_j
$$

$$
E_i=\text{Drop}\Big(X_i+T_i+P_i+\tfrac{1}{\sqrt{512}}O_i\Big)=\text{Drop}\Big(X_i+T_i+(1+c_L)P_i-c_L\bar P\Big),\qquad c_L=\frac{L}{(L-1)\sqrt{512}}
$$

$c_L$ = 0.0446594 ($L=96$), 0.0445032 ($L=144$), 0.0443791 ($L=240$) (`dossiers/exp5_label_order.md` §C.2).

Subtleties:
- **The OrderingOperator reduces exactly to $P_i-\operatorname{mean}_{j\ne i}P_j$.** The "Order" term is a ≈4.5 % rescale of P plus a constant vector, with no directional information. The diagonal mask (`:44-46`) is a no-op because $P_i-P_i=0$.
- The term is a constant per $L$, has no gradient, and is the same for every sample.
- It allocates an explicit $[B,L,L,D]$ float32 tensor plus a masked copy on every call: 576 MiB at $L=96$, 3600 MiB (3.77 GB, ≈3.52 GiB) at $L=240$ (arithmetic in `dossiers/exp5_label_order.md` §C.2; see §9 on a 3.6 GiB misstatement).
- The decoder uses the same class, so it gets O too.

### 3.8 Label + Order (Decoupled Value Delta) (`exp5b_label_order_clean_delta_MV/m/embed.py:138-159`, `m/attn.py:202-244`, `m/encoder.py:80-88`)

$$
h^{(1)}=\text{Drop}(X+T+P),\qquad Q^{(\ell)}=h^{(\ell)}W_q,\ K^{(\ell)}=h^{(\ell)}W_k,\qquad V^{(1)}=\Delta W_v+b_v,\quad V^{(2)}=\text{ConvLayer}(\Delta)\,W_v+b_v
$$

$$
A^{(\ell)}=\text{Drop}\Big(\text{softmax}\big(Q^{(\ell)}K^{(\ell)\top}/\sqrt{E}\big)\Big),\qquad \Delta_i=X_i-X_{i-1},\ \Delta_0=0,\ \text{no dropout, no scaling}
$$

Shapes: $\Delta$ is $[B,96,512]$, and $\text{ConvLayer}(\Delta)$ is $[B,48,512]$.

Subtleties:
- **Encoder V is never the hidden state, at either layer.** Self-attention therefore never moves hidden-state content between positions; that happens only through the ConvLayer and the residual.
- The **same ConvLayer instance** is applied to $h$ and to $\Delta$ (`m/encoder.py:83-86`). That means shared weights, and **shared BatchNorm running statistics** that blend the two distributions at eval time (an inferred train/eval mismatch; its effect is NOT ESTABLISHED FROM CODEBASE).
- $\Delta$ is data-dependent and directional. It gets gradient through `value_projection` and TokenEmbedding. It is **not** the `OrderingOperator` of Label + Order - Pre Attention moved into V; it is a different operation on a different tensor.
- Decoder: `DataEmbeddingDecoder` computes $\text{Drop}(X+T+P)$ with no delta (`m/embed.py:187-198`). Decoder attention is standard.
- The `delta_queries` and `delta_keys` arguments are accepted and ignored (`m/attn.py:202`).

### 3.9 Full LOD (Distance Post-Softmax) (`exp6_lod_post/m/embed.py:106-127`, `m/attn.py:25-49`, `m/model.py:32-33,52,54-55`)

$$
h^{(1)}=\text{Drop}(X+T+P^{(L)}),\qquad V=\delta W_v+b_v\ \ (\text{enc self: }\delta,\ \text{ConvLayer}(\delta);\ \text{dec self: decoder }\delta),\qquad \text{cross: }V=\text{enc\_out}\,W_v+b_v
$$

$$
A'_{ij}=\alpha_{ij}(a_\text{site})\cdot\text{Drop}\Big(\text{softmax}_j\big(s_{ij}/\sqrt{E}\big)\Big),\qquad \text{out}_i=\sum_jA'_{ij}W_v\delta_j+r_i\,b_v,\quad r_i=\sum_j A'_{ij}
$$

Here $a_\text{site}$ = CLI `--decay_a` for encoder self-attention (both layers) and cross-attention, and **1.0 for decoder self-attention**.

Subtleties:
- The post-softmax rows are **not renormalized**. Because $r_i$ is position- and content-dependent, the value bias $b_v$ enters scaled by $r_i$, which is an extra positional signal that Pre does not have.
- With large $a$ and far forecast tokens, cross-attention is effectively switched off (α ≈ 8.9e-6 at $a=2$, $i=383$).
- δ is **not** dropped out (`m/embed.py:127`).
- The README claims that `decay_a` reaches every layer (`README-E6-POST.md:687`). `m/model.py:52` contradicts it.

### 3.10 Full LOD (Distance Pre-Softmax) (`exp6_lod_pre/m/embed.py:106-128`, `m/attn.py:25-49`)

The same as §3.9, except for two changes:

$$
A_{ij}=\text{Drop}\Big(\text{softmax}_j\big(\alpha_{ij}(a_\text{site})\,s_{ij}/\sqrt{E}\big)\Big)\quad(\text{rows sum to 1 before dropout}),\qquad V=\text{Drop}(\delta)\,W_v+b_v
$$

The pre-softmax logit-shrinkage subtlety of §3.2 applies here too. At large $a$ for far forecast tokens, cross-attention becomes near-uniform averaging, not zero.

### 3.11 Delta Ordering in Positional (Legendre) Space (`Formula-A-pos/m/embed.py:163-183`)

$$
\delta_0=0,\ \ \delta_j=P_j-P_{j-1};\qquad \bar p_L=\tfrac1L\textstyle\sum_j\lVert P_j\rVert_2\ \ ([B,1,1]);\qquad E_j=\text{Drop}\Big(X_j+T_j+P_j+\frac{\delta_j}{\bar p_L+10^{-8}}\Big)
$$

Subtleties:
- $P+\delta/\bar p$ depends only on $(j,L)$. It is **one fixed, input-independent table**, so Label and Order cannot be separated within this experiment.
- $\bar p_L$ = 0.1737 / 0.1576 / 0.1400 / 0.1260 for $L$ = 96 / 144 / 240 / 384. These values were printed at run time by Normalized Delta Ordering in Positional space, which uses the same formula on the byte-identical table (`dossiers/Formula-A-pos.md` §C3).
- The term spikes at $j=1$ ($\lVert O_1\rVert\approx5.62$ for $L=96$, compared with a mean of ≈0.40). That figure comes from the dossier's own recurrence reconstruction, corroborated by the verifier.
- `.detach()` (`:171`) is redundant because P is a buffer. There are no new parameters.

### 3.12 Delta Ordering Semantic Space (`formula-A-sem/m/embed.py:240-267`)

$$
\Delta_0=X_0\ (\textbf{not } 0),\quad \Delta_j=X_j-X_{j-1};\qquad E_j=\text{Drop}(X_j+\Delta_j+T_j)=\text{Drop}(2X_j-X_{j-1}+T_j),\quad E_0=\text{Drop}(2X_0+T_0)
$$

Subtleties:
- There is **no normalization, no P, and no detach**.
- For $j\ge1$: $2X_j-X_{j-1}=-w_0x_{j-2}+(2w_0-w_1)x_{j-1}+(2w_1-w_2)x_j+2w_2x_{j+1}+b$. This is a constrained **4-tap shift-equivariant convolution**, so it adds no absolute-position information. Position cues come only from the $j=0$ boundary, the circular wrap, the decoder causal mask and the calendar features T (`comparisons/formula_A.md` §2.2).
- On the decoder input, $\Delta_j=0$ for $50\le j\le L-2$, and $\Delta_{L-1}=w_2x_0$ is a wrap artefact.
- The class is named `DataEmbedding_delta_pos` and its banner says "Positional Space", even though it computes from X (`m/embed.py:150-152`).

### 3.13 Normalized Delta Ordering in Positional (Legendre) Space (`Formula-B-pos/m/embed.py:200-239`)

$$
\mu_P=\tfrac1L\textstyle\sum_kP_k\ ([B,1,D],\ \text{includes } i),\qquad O_i=\frac{\mu_P-P_i}{\bar p_L+\varepsilon},\qquad E_i=\text{Drop}(X_i+T_i+P_i+O_i)=\text{Drop}\Big(X_i+T_i+\big(1-\tfrac{1}{\bar p_L+\varepsilon}\big)P_i+\tfrac{\mu_P}{\bar p_L+\varepsilon}\Big)
$$

Subtleties:
- **Formula B is a mean-deviation, not a delta.** No $P_{i-1}$ appears.
- **Formula B-pos collapses to a rescaled, sign-flipped Label plus a constant vector.** With the logged $\bar p$, the effective coefficient on $P_i$ is ≈ −4.757 / −5.345 / −6.143 / −6.937 for $L$ = 96 / 144 / 240 / 384 (`dossiers/Formula-B-pos.md` §C.7).
- It is not directional. As a map on P rows it is permutation-equivariant. The cost is $O(B\cdot L\cdot D)$, and there are no parameters and no gradient.

### 3.14 Normalized Delta Ordering in Semantic Space (`Formula-B-sem/m/embed.py:253-288`)

$$
\mu_X=\tfrac1L\textstyle\sum_kX_k,\qquad \bar x=\tfrac1L\textstyle\sum_k\lVert X_k\rVert_2\ ([B,1,1],\ \text{per sample}),\qquad E_i=\text{Drop}\Big(\big(1-\tfrac{1}{\bar x+\varepsilon}\big)X_i+\tfrac{\mu_X}{\bar x+\varepsilon}+T_i\Big)
$$

Subtleties:
- **Permutation-equivariant:** $O(\Pi X)=\Pi\,O(X)$, so the term adds no order information. The docstring claim of order-sensitivity (`m/embed.py:204-205`) is false.
- The logged encoder $\bar x$ is 27.5283–33.2370, so the effective scale on X is ≈0.96–0.97. The model is effectively Informer with no positional code. Its only order cues are the k=3 circular conv, T, the distil ConvLayer and the decoder causal mask (`dossiers/Formula-B-sem.md` §C.7–C.8).
- X is not detached, so gradient couples all positions.
- In the decoder, interior zero-placeholder rows all receive the identical V+O vector; only T distinguishes them before attention.

### 3.15 Fixed vs learnable terms

| Term | Experiments | Learnable? | Data-dependent? |
|---|---|---|---|
| Legendre P (either variant) | all L-bearing experiments | no (buffer, or recomputed constant) | no |
| α distance factor | both Distance Decay, both Full LOD, and inside the Label, Order, and Distance operator | no (constant; $a$ is a Python float) | no |
| $w_{ij}$ L1 weight on P | Label, Order, and Distance | no | no (function of P only) |
| Order term on P | Label, Order, and Distance; Label + Order - Pre Attention; Delta Ordering in Positional (Legendre) Space; Normalized Delta Ordering in Positional (Legendre) Space | no | no: **constant table per $L$** |
| Value delta δ/Δ | Label + Order (Decoupled Value Delta); both Full LOD; Delta Ordering Semantic Space | no new parameters; gradient flows into existing TokenEmbedding/`value_projection` | yes |
| Mean-deviation of X | Normalized Delta Ordering in Semantic Space | no new parameters; gradient through $\mu_X$, $\bar x$ | yes, but permutation-equivariant |

**No experiment introduces a learnable parameter** (`comparisons/relationship_matrix.md` §6).

---

## 4. Family matrices

### 4.1 LOD family (7 experiments), condensed from `comparisons/lod_matrix.md`

| Aspect | Label, Order, and Distance | Label only (excl. Temporal) | Label with Temporal Embedding | Label + Order - Pre Attention | Label + Order (Decoupled Value Delta) | Full LOD (Post-Softmax) | Full LOD (Pre-Softmax) |
|---|---|---|---|---|---|---|---|
| Embedding (Q/K/residual stream) | X+T+P+O_D/√D | X+P | X+T+P | X+T+P+O/√D | X+T+P | X+T+P^(L) | X+T+P^(L) |
| T kept | yes | **no** (built, unused) | yes | yes | yes | yes | yes |
| Label variant | 5000-sliced (ffad6f01) | 5000-sliced (1edee49d) | 5000-sliced (a7f59f00) | 5000-sliced (ffad6f01) | 5000-sliced (d93fab8e) | **per-length** (4ff24932) | **per-length** (4a500989) |
| Order operation | merged with D: Σ α·w·(P_i−P_j) | none | none | (L/(L−1))(P_i − P̄) | δ = X_i − X_{i−1} | δ = X_i − X_{i−1} | δ = X_i − X_{i−1} |
| Order input | P | — | — | P | X | X | X |
| Order injection | input sum | — | — | input sum | **enc self V only** | **enc self V and dec self V** | same as Post |
| Order scaling / dropout | ÷√512 / yes | — | — | ÷√512 / yes | none / **no** | none / **no** | none / **yes** |
| Distance location | embedding operator | none | none | none | none | attention probabilities | attention logits |
| Distance renormalized | no (W not normalized) | — | — | — | — | **no** (rows < 1) | yes (softmax after) |
| α value set | a = 1.0 hard-coded (Ph1 printed); Ph2 NOT ESTABLISHED | — | — | — | — | CLI {0.5, 1, 2} Ph1; 0.5 Ph2; dec self fixed 1.0 | CLI {0.5, 1, 2} Ph1; 2.0 and 0.5 Ph2; dec self fixed 1.0 |
| V source (enc self) | hidden | hidden | hidden | hidden | W_v·Δ, W_v·ConvLayer(Δ) | W_v·δ, W_v·ConvLayer(δ) | W_v·Drop(δ), … |
| Decoder | same class | same | same | same (gets O) | `DataEmbeddingDecoder`, no Δ | same class, dec δ in self V | same as Post |
| Shared `model/attn/encoder/decoder` | md5-identical across these four columns (28546fe6 / 9705590c / a90d3931 / e2173c2e) | ← | ← | ← | own files | own files (encoder fe92dbaf shared with Pre) | own files |
| Added cost | cdist [B,L,L] + bmm | slice | slice | **[B,L,L,D]** tensor | O(B·L·D) | O(B·L·D) + [L,S] α + Legendre recurrence | same |

**Is the family additive? No** (`lod_matrix.md` §8). "Order" is three different operations: a fixed mean-centred copy of P, a fixed decay-weighted Laplacian of P merged with D, and a data-dependent lag-1 delta of X routed into V. "Distance" is two different operations: embedding-level weighting of P differences and attention-level α. "Label" is two different tensors. Full LOD ≠ Decoupled Value Delta + D, because Full LOD also changes the Label grid and adds the delta to decoder self-attention.

### 4.2 Formula four-way matrix, condensed from `comparisons/formula_matrix.md`

| Aspect | A-pos: Delta Ordering in Positional (Legendre) Space | A-sem: Delta Ordering Semantic Space | B-pos: Normalized Delta Ordering in Positional (Legendre) Space | B-sem: Normalized Delta Ordering in Semantic Space |
|---|---|---|---|---|
| `--pe_mode` → class | `ordering_pos` → `DataEmbedding_ordering_pos` | `delta_pos` → `DataEmbedding_delta_pos` | `formula_b_pos` → `DataEmbedding_formula_b_pos` | `formula_b_sem` → `DataEmbedding_formula_b_sem` |
| Reference tensor | P (5000-sliced, 1edee49d) | X | P (same file) | X |
| Operator | δ_j = P_j − P_{j−1} | Δ_j = X_j − X_{j−1} | μ_P − P_i (**not a delta**) | μ_X − X_i (**not a delta**) |
| Boundary | δ_0 = 0 | **Δ_0 = X_0** | none needed | none needed |
| Normalization | ÷(p̄_L + 1e-8), constant per L | **none** | ÷(p̄_L + 1e-8) | ÷(x̄ + 1e-8), per sample |
| Raw P also added | **yes** | no | **yes** | no |
| Gradient through ordering | none | yes | none | yes (global coupling) |
| Directional | yes (content-free) | yes | **no** (reflection about the mean) | **no** (permutation-equivariant) |
| Effective embedding | X+T+P+ΔP/p̄ | 2X_j − X_{j−1} + T | X+T+(1−1/p̄)P+μ_P/p̄ (coefficient ≈ −4.76 at L = 96) | (1−1/x̄)X + μ_X/x̄ + T |
| Attention / encoder / decoder | byte-identical to `INF/models/` | AST-identical | AST-identical | AST-identical (byte-identical to A-sem) |
| Diagnostics printed | none | `[DELTA_POS …]` (308 lines) | `[FORMULA_B_POS …]` (334) | `[FORMULA_B_SEM …]` (314) |
| CLI | the `main_informer.py` argument blocks of all eight Formula scripts are identical apart from `--des` and `--pe_mode` (verifier, `_verification_log_set2.md`) | ← | ← | ← |

Pairwise verdicts within the family are in §6 (P12–P15). A cross-family relation: Label + Order - Pre Attention and B-pos add **the same kind of term**, a multiple of $(P_i-\bar P)$ on the same Legendre values. The coefficients are ≈ +0.045 (Label + Order - Pre Attention) and ≈ −5.76 (B-pos) at $L=96$ (`formula_matrix.md` §4).

---

## 5. Configuration comparison

> **BASELINE MISMATCH. Read this before comparing anything with the Baseline.**
> 1. **Attention type:** the Baseline uses `--attn prob` (ProbSparse) (`experiments/Baseline/baseline_phase1.sh:61`, `baseline_phase2.sh:75`; every run name `atprob`). All 13 other experiments use `--attn full` (`atfull`).
> 2. **Context length in Phase 2:** the Baseline uses `seq_len/label_len` = **168/168 for pred_len 96 and 192**, and **336/336 for pred_len 336 and 720** (`baseline_phase2.sh:56-66,76-77`; confirmed by printed Namespaces). Only pl 24 and 48 use 96/48. Every other experiment uses 96/48 in every phase.
> 3. **Code tree:** the Baseline ran from Drive `Informer2020/`, which is not in the repo (`baseline_phase1.sh:9,26`). Its model code, PE presence and seeding are NOT ESTABLISHED FROM CODEBASE.
> 4. **Horizons:** 24 and 720 exist only in the Baseline (720 has one run; 720 with seed label 2022 was interrupted and 2023 was never run).
>
> Consequence: **no experiment has a config-matched baseline.** Only the Baseline's Phase 1 runs and its Phase 2 pl 24/48 runs share the 96/48 context, and those still differ in attention type and code tree. A vanilla-PE full-attention path exists in code (`pe_mode='vanilla'` in each Formula `model.py:25-27`), but no script passes it and no notebook shows such a run (`relationship_matrix.md` §3).

### 5.1 Per-experiment configuration (from `config_matrix.md` §1; `[S]` = script line, `[N]` = printed Namespace/run name)

| Experiment | Phase: script that ran | sl / ll | pred_len | Seed labels (in `--des` only) | attn | decay_a | pe_mode | distil/mix (printed) | Runner key set (date) | Script ↔ run mismatch |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline | Ph1 `Informer2020/baseline_phase1.sh` | 96/48 | 96, 192 | 2021 | **prob** | key absent | key absent | True/True | V0 (May 16) | runs from a non-repo folder |
| Baseline | Ph2 `baseline_phase2.sh` | **96/48; 168/168; 336/336** | 24, 48, 96, 192, 336, 720 | 2021–2023 | **prob** | absent | absent | True/True | V0 | 720/2022 interrupted; 720/2023 not run |
| Distance Decay - Pre Softmax | Ph1 / Ph2 Drive scripts (repo copies `exp1_pre_distance.sh`, `exp1_pre_dist_phase2.sh` committed later) | 96/48 | Ph1 96, 192; Ph2 48, 96, 192, 336 | Ph1 2021; Ph2 2021–2023 | full | labels 0.5/1.0/2.0 (Ph1), 1.0 (Ph2); **Namespace has no `decay_a` → effective α NOT ESTABLISHED** | absent | True/True | V0 (Apr 5) | repo script passes `--decay_a`, which the run-time argparse lacked; sizes 6344 B (run) vs 7214 B (repo) |
| Distance Decay - Post Softmax | Ph1/Ph2 `exp1_post_phase{1,2}.sh` (**not in repo**); May rerun `exp1_remaining_ball.sh` | 96/48 | Ph1 96, 192; Ph2 48, 96, 192, 336; rerun 192, 336 | Ph1 2021; Ph2 2021–2023; rerun 2023 | full | April labels: effective NOT ESTABLISHED; May "alpha0.5": Namespace `decay_a=1.0` and repo `model.py` overrides the `sed` → **ran with a = 1.0 per code** | absent | True/True | V0 (Apr 5); V1 (May 16) | scripts missing; `exp1_alpha0.5.sh` call failed (repo name `exp1_alpha_0.5.sh`) |
| Label, Order, and Distance | Ph1 Drive `exp2_phase1.sh`; Ph2 `exp2_phase2.sh` (**not in repo**) | 96/48 | Ph1 96, 192; Ph2 **48, 96, 192** | Ph1 2021; Ph2 2021–2023 | full | Ph1 printed "decay_a = 1.0 (fixed)"; Ph2 NOT ESTABLISHED | absent | True/True | V0 (Apr 5) | repo script would print 6 α-labelled runs; 2 ran; `exp2_phase2_alpha0.5.sh` never run |
| Label only (excl. Temporal) | Ph1 `exp3_label_only.sh` (**not in repo**) | 96/48 | 96, 192 | 2021 | full | — | absent | **True/True printed**; repo script would give False/False | V0 (Apr 5) | `--distil --mix` (store_false) in repo script; no Phase 2 |
| Label with Temporal Embedding | Ph1 `exp3b.sh` (**not in repo**); Ph2 `exp3b_phase2.sh` | 96/48 | Ph1 96, 192; Ph2 48, 96, 192, 336 | Ph1 2021; Ph2 2021–2023 | full | — | absent | **True/True printed**; repo scripts would give False/False | V0 (Apr 5) | repo scripts committed after the runs |
| Label + Order - Pre Attention | `exp5_label_order_ph1.sh`, `_ph2.sh` | 96/48 | Ph1 96, 192; Ph2 **48, 96, 192** | Ph1 2021; Ph2 2021–2023 | full | — | absent | True/True | V0 (Apr 5) | consistent (9601 B both) |
| Label + Order (Decoupled Value Delta) | `e5b_lab_ord_clean_delta_mv_ph1.sh` | 96/48 | 96, 192 | 2021 | full | — | absent | True/True | V0 (Apr 5) | consistent; **no Phase 2 exists** |
| Full LOD (Post-Softmax) | `exp6_lod_post_phase1.sh`; `exp6_lod_post_ph2.sh` | 96/48 | Ph1 96, 192; Ph2 48, 96, 192, 336 | Ph1 2021; Ph2 2021–2023 | full | `--decay_a` Ph1 {0.5, 1.0, 2.0}, Ph2 0.5; Namespace matches | 'vanilla' (default, swallowed by `**kwargs`) | True/True | V2 (Aug 16) | consistent |
| Full LOD (Pre-Softmax) | `exp6_lod_pre_phase1.sh`; `_phase2_a2.0.sh`; `_phase2_a0.5.sh` | 96/48 | Ph1 96, 192; Ph2 48, 96, 192, 336 (×2 α) | Ph1 2021; Ph2 2021–2023 | full | Ph1 {0.5, 1.0, 2.0}; Ph2 2.0 and 0.5 | 'vanilla' (swallowed) | True/True | V2 (Aug 16) | consistent |
| Delta Ordering in Positional (Legendre) Space | `formula-A-pos-ph1.sh`; `Formula-A-pos-ph2.sh` (notebook calls lower-case `formula-A-pos-ph2.sh`) | 96/48 | Ph1 96, 192; Ph2 48, 96, 192, 336 | Ph1 2021; Ph2 2021–2023 | full | printed 1.0, **inert** (model does not accept it) | `ordering_pos` | True/True | V2 (Aug 5–11) | file-name case only |
| Delta Ordering Semantic Space | `formula-A-sem-ph1.sh`, `-ph2.sh` | 96/48 | same | same | full | printed 1.0, inert | `delta_pos` | True/True | V2 | consistent |
| Normalized Delta Ordering in Positional (Legendre) Space | `formula-B-pos-ph1.sh`, `-ph2.sh` | 96/48 | same | same | full | printed 1.0, inert | `formula_b_pos` | True/True | V2 | consistent |
| Normalized Delta Ordering in Semantic Space | `formula-B-sem-ph1.sh`, `-ph2.sh` | 96/48 | same | same | full | printed 1.0, inert | `formula_b_sem` | True/True | V2 | consistent |

Runner key sets (`shared_environment.md` §5): **V0** = Namespace without `decay_a` and `pe_mode`, matching **no committed runner**. **V1** = has `decay_a` (`00073ab`/`12dddbf`). **V2** = has both (`849ad99`+). The runner, data loader and training loop used by every V0 run are NOT ESTABLISHED FROM CODEBASE.

### 5.2 Invariants (identical in every printed run of all 14 experiments; `config_matrix.md` §2, §4)

features M, enc_in/dec_in/c_out 7, d_model 512, n_heads 8, e_layers 2, d_layers 1, d_ff 2048, factor 5, dropout 0.05, embed timeF, freq h, activation gelu, batch 32, lr 1e-4, train_epochs 6, patience 3, itr 1, lradj type1, loss mse, use_amp False, padding 0, distil True, mix True, inverse False (metrics on the standardized scale), output_attention False.

### 5.3 Phase-2 grids differ

- {48, 96, 192}: Label, Order, and Distance; Label + Order - Pre Attention.
- {48, 96, 192, 336}: both Distance Decay; Label with Temporal Embedding; both Full LOD; all four Formula.
- No Phase 2: Label only (excl. Temporal); Label + Order (Decoupled Value Delta).
- {24, 48, 96, 192, 336, 720}: Baseline.

### 5.4 Current repo cannot re-run most experiments unmodified

`INF/exp/exp_informer.py:54-55` passes the keywords `pe_mode=` and `decay_a=`. With this runner only the two Full LOD models can be constructed. The other models reject at least one of those keywords:
- Label/Order models (`exp2_full_paper/m/model.py:12-16`) reject both.
- Formula models (`Formula-A-pos/m/model.py:13-18`) reject `decay_a`.
- Distance Decay models (`exp1_distance_pre_softmax_decay/m/model.py:12-16`) reject `pe_mode`.

(`relationship_matrix.md` §6.)

---

## 6. Ablation relationships

**No pair is seed-matched.** No RNG seeding exists anywhere: there is no `--seed` argument in `INF/main_informer.py` (arguments at `:9-67`), and a grep for `manual_seed`, `np.random.seed`, `random.seed` and `cudnn.deterministic` over `Informer2020-original/` and all experiment `.py` files returns nothing (re-checked for this document). "seed 2021/2022/2023" are `--des` labels only, so every repeat is an unpaired, unseeded restart. All verdicts below are **code-level** and say nothing about noise. A further environment confound applies to any pair that crosses runner key sets V0 (Apr 5) and V2 (Aug).

| # | Pair | Code differences (semantic unless marked) | Verdict |
|---|---|---|---|
| P1 | Distance Decay - Pre Softmax vs Distance Decay - Post Softmax | Only `attn.py` differs. α moves from logits (`PRE attn.py:35`) to probabilities after softmax and dropout (`POST attn.py:43`). This bundles a normalization change (stochastic vs sub-stochastic rows). `test_attn.py` (Post only) is imported nowhere. Effective α of every run is NOT ESTABLISHED. | **SINGLE-FACTOR** in code (one block moves), but the factor bundles placement with normalization; there is no "post + renormalize" control |
| P2 | Label only (excl. Temporal) vs Label with Temporal Embedding | + T in the sum (`exp3_label_only/m/embed.py:134` vs `E-96-3b-…/m/embed.py:135,139`). Unused PE buffer removed (cosmetic); import plumbing; Legendre file + 2 trailing lines (cosmetic). | **SINGLE-FACTOR** (+T) |
| P3 | Label with Temporal Embedding vs Label, Order, and Distance | + $O^D/\sqrt{512}$ (`exp2_full_paper/m/embed.py:121-127,155-159`). Unused PE buffer; Legendre file differs only in comments and unused methods. | **SINGLE-FACTOR**, but the single term bundles O and D (and α with $w_{ij}$) into one fixed table; it cannot separate O from D |
| P4 | Label with Temporal Embedding vs Label + Order - Pre Attention | + $O/\sqrt{512}$ with $O_i=(L/(L-1))(P_i-\bar P)$ (`exp5_label_order/m/embed.py:145-151`). Legendre files are semantically identical (the `forward` methods differ only in a warning-print string inside the never-taken `seq_len > max_len` branch; re-checked); `model/attn/encoder/decoder` md5-identical. | **SINGLE-FACTOR** (established; see §9). The factor is a ≈4.5 % rescale of P plus a constant vector, not directional order |
| P5 | Label + Order - Pre Attention vs Label, Order, and Distance | Same `model/attn/encoder/decoder` and the **same** `legendre_embedding.py` (ffad6f01). Only the pair weights change: uniform $1/(L-1)$ → $\alpha_{ij}w_{ij}$, unnormalized. Memory pattern differs (cost only). Phase-2 grids match. | **SINGLE-FACTOR** (operator swapped). Three weight properties change at once: index decay, P-space similarity, removal of $1/(L-1)$ |
| P6 | Label with Temporal Embedding vs Label + Order (Decoupled Value Delta) | Encoder self-attention V ← $W_v\Delta$ / $W_v\text{ConvLayer}(\Delta)$; shared ConvLayer/BatchNorm on Δ (inseparable); decoder embedding class renamed but computes the same X+T+P; unused `delta_queries/keys`. | **SINGLE-FACTOR (one mechanism)**. It removes the hidden state from V and inserts Δ at the same time; those two effects are inseparable (`lod_matrix.md` §7.5; `label_order_family.md` §3 still lists this row as not established, see §9) |
| P7 | Label + Order - Pre Attention vs Label + Order (Decoupled Value Delta) | Operator formula; input P vs X; injection site (input sum vs enc self V); V decoupled from residual; decoder order present vs absent; ÷√512 vs none; dropout yes vs no; shared ConvLayer on Δ; Q/K stream loses the O term; data dependence. | **MULTI-FACTOR** (≥8) |
| P8 | Label + Order (Decoupled Value Delta) vs Full LOD (Post-Softmax) | + post-softmax α (dec self fixed 1.0); Legendre variant sliced → per-length; decoder self V ← decoder δ. Plumbing: `decay_a`, `**kwargs`. Runner V0 vs V2. | **MULTI-FACTOR** (3) |
| P9 | Label + Order (Decoupled Value Delta) vs Full LOD (Pre-Softmax) | As P8, with pre-softmax α and **dropout on δ**. | **MULTI-FACTOR** (4) |
| P10 | Full LOD (Pre-Softmax) vs Full LOD (Post-Softmax) | α on logits vs probabilities, which brings the normalization change with it (`exp6_lod_pre/m/attn.py:37-46` vs `exp6_lod_post/m/attn.py:34-46`); **dropout on δ** in Pre only (`exp6_lod_pre/m/embed.py:128` vs `exp6_lod_post/m/embed.py:127`). Legendre `math.sqrt` vs `**0.5`, comments (cosmetic); `encoder.py` byte-identical. Phase-2 α: Pre 2.0 and 0.5, Post 0.5 only. | **MULTI-FACTOR** (2) |
| P11 | Label, Order, and Distance vs Full LOD (either) | Legendre variant; order operator (fixed weighted all-pairs on P vs lag-1 δ on X); order input; injection (sum vs V); distance location (embedding vs attention); distance in attention (none vs all four sites); $w_{ij}$ present vs absent; V source; dropout on order; distil on δ; model signature/runner; α hard-coded vs CLI. | **MULTI-FACTOR** (≥10) |
| P12 | Delta Ordering in Positional (Legendre) Space vs Delta Ordering Semantic Space | Reference P vs X; boundary δ_0 = 0 vs Δ_0 = X_0; normalization ÷p̄ vs none; raw P added vs not; (gradient follows). | **MULTI-FACTOR** (4) |
| P13 | Normalized Delta Ordering in Positional (Legendre) Space vs Normalized Delta Ordering in Semantic Space | Reference P vs X; raw P added vs not; (gradient and normalizer follow). | **MULTI-FACTOR** (2: reference space + Label presence) |
| P14 | Delta Ordering in Positional (Legendre) Space vs Normalized Delta Ordering in Positional (Legendre) Space | Only the δ lines: $P_i-P_{i-1}$ (δ_0 = 0) (`Formula-A-pos/m/embed.py:172-173`) vs $\mu_P-P_i$ (`Formula-B-pos/m/embed.py:209-212`). p̄, ε, raw P, T, dropout and the Legendre file are identical. Same runner, same dates, same grid. | **SINGLE-FACTOR**. It bundles local vs global reference, directional vs reflective, and boundary vs none; both terms are fixed tables of $(i,L)$ |
| P15 | Delta Ordering Semantic Space vs Normalized Delta Ordering in Semantic Space | Operator (consecutive vs mean-deviation, with a sign change); boundary Δ_0 = X_0 vs none; normalization none vs ÷x̄. `attn/encoder/decoder` byte-identical. | **MULTI-FACTOR** (operator + normalization) |
| P16 | Label with Temporal Embedding vs Delta Ordering in Positional (Legendre) Space, and vs Normalized Delta Ordering in Positional (Legendre) Space | In code each is X+T+P (same table values) + one fixed table. Cross-runner (V0 Apr 5 vs V2 Aug). | **SINGLE-FACTOR in code**, environment-confounded (the V0 runner is NOT ESTABLISHED) |
| P17 | Label + Order - Pre Attention vs Normalized Delta Ordering in Positional (Legendre) Space | Both add a multiple of $(P_i-\bar P)$ to X+T+P on the same Legendre values. Coefficient +L/((L−1)√512) ≈ +0.045 vs −1/p̄ ≈ −5.76 at L = 96. Different embedding classes and file bytes; cross-runner. | **SINGLE-FACTOR in effective formula** (coefficient only), environment-confounded |
| P18 | Distance Decay (either) vs Full LOD (same placement) | Full LOD adds L (per-length) and O (δ as V). The CLI α reaches all three attention types in Distance Decay but only enc self + cross in Full LOD (dec self fixed at 1.0). Runner V0 vs V2. | **MULTI-FACTOR** (≥4) |
| P19 | Label only (excl. Temporal) vs Label, Order, and Distance | + T and + $O^D/\sqrt{512}$. | **MULTI-FACTOR** (2) |
| P20 | Within-folder α sweep, Full LOD (Post) and Full LOD (Pre) | Same code; α from the CLI (Namespace prints it). The sweep does not reach decoder self-attention. | **SINGLE-FACTOR** (α in enc self + cross) |
| P21 | Within-folder α sweep, Distance Decay (Pre and Post) | Same code, but the α labels are not evidence: the April Namespaces lack `decay_a`, and the May "alpha0.5" runs ran at 1.0 per code. | Effective factor **NOT ESTABLISHED FROM CODEBASE**; possibly replicates of a = 1.0 |
| P22 | Baseline vs any other experiment | Model code absent; ProbSparse vs Full; Phase-2 context 168/336 vs 96/48; PE presence NOT ESTABLISHED; plus each experiment's own changes. | **NOT COMPARABLE / MULTI-FACTOR** |

Sources: `comparisons/lod_matrix.md` §7, `comparisons/formula_matrix.md` §3–§4, `comparisons/relationship_matrix.md` §3–§5, `comparisons/distance_family.md` §4, `comparisons/full_lod_family.md` §1–§2, `comparisons/label_family.md` §3, `comparisons/formula_A.md` §3, `comparisons/formula_B.md` §4–§5.

**Most informative pairs** (fewest code factors, most run overlap; `relationship_matrix.md` §4): P5 (matching Phase-2 grid, same runner); P14 (one operator line, same runner and dates); P3 and P4; P2 (but only 2 runs of Label only); P6 (only Phase-1 single runs on the Δ side); P1 (effective α unknown); P20.

---

## 7. Important differences that are easy to miss

- **Label (P) has two incompatible implementations.** One is a 5000-point table sliced to the first L rows, covering only $t\in[-1,-0.962]$ for L = 96 (`exp3_label_only/m/legendre_embedding.py:51,88`). The other is a per-length grid over the full [−1, 1] (`exp6_lod_post/m/legendre_embedding.py:15-27`). Full LOD's Label is therefore a different tensor from every other Label experiment.
- **"Order" means four different things:**
  - an affine copy of P (`exp5_label_order/m/ordering_operator.py:39-50`);
  - a fixed Laplacian of P merged with distance (`exp2_full_paper/m/distance_operator.py:43-75`);
  - a data-dependent lag-1 delta of X routed into V (`exp5b_…/m/embed.py:142-144`, `exp6_lod_*/m/embed.py:112-113`);
  - the Formula operators, two of which compute no delta at all (`Formula-B-pos/m/embed.py:209-220`, `Formula-B-sem/m/embed.py:260-269`).
- **Four "order" variants are constant tables per L,** with no data dependence and no gradient: Label, Order, and Distance; Label + Order - Pre Attention; and both positional Formula experiments (`relationship_matrix.md` §6).
- **The Normalized semantic variant is permutation-equivariant** and adds no order information (`Formula-B-sem/m/embed.py:260-269`). Its docstring claim is false (`:204-205`).
- **Normalized Delta Ordering in Positional space is a sign-flipped, ≈4.8–6.9× rescaled Label plus a constant** (`Formula-B-pos/m/embed.py:239` with `:209-220`).
- **Delta Ordering Semantic Space uses Δ_0 = X_0 and no normalization** (`formula-A-sem/m/embed.py:249,267`). Its positional twin uses δ_0 = 0, normalizes, and adds P. The unused class `DataEmbedding_ordering_sem` in `INF/models/embed.py:117-172` would have been the closer mirror (`comparisons/formula_A.md` §3).
- **The class name contradicts the content.** `DataEmbedding_delta_pos` / `pe_mode delta_pos` implements the *semantic* variant (`formula-A-sem/m/model.py:28`). `formula-A-sem/README.md:131` wrongly gives Formula-A-pos's pe_mode as `delta_pos`; it is `ordering_pos`.
- **Decoder self-attention ignores `--decay_a` in both Full LOD experiments** (`exp6_lod_*/m/model.py:52`; default $a=1.0$ at `m/attn.py:11`). In Distance Decay, by contrast, it receives `decay_a` (`exp1_*/m/model.py:50`). "The same α" means different things in the two families.
- **The Distance Decay "alpha0.5" Phase-2 runs ran with a = 1.0 per code.** The `sed` edits only the `attn.py` default (`exp1_remaining_ball.sh:32`), while `model.py:31,50,52` passes `decay_a` explicitly (default 1.0, `:16`), and the printed Namespaces show `decay_a=1.0`.
- **For every April Distance Decay run the effective α is NOT ESTABLISHED.** The Namespaces have no `decay_a` key, so the "α sweep" may be three unseeded replicates of a = 1.0 (`dossiers/exp1_distance_pre_softmax_decay.md` §G1).
- **In Label, Order, and Distance, α is hard-coded at 1.0** (`exp2_full_paper/m/embed.py:122`) and CLI-unreachable. Phase-2 α is NOT ESTABLISHED.
- **Post-softmax variants do not renormalize** (`exp1_distance_post_softmax/m/attn.py:43`; `exp6_lod_post/m/attn.py:46`). Rows sum to less than 1, and in Full LOD Post the value bias enters scaled by the row sum.
- **Pre-softmax multiplicative decay is not a locality penalty.** It shrinks logits toward 0, and far keys can gain weight (`comparisons/distance_family.md` §3).
- **Cross-attention distance uses misaligned indices.** Decoder [0, 48+pl) is compared against the distilled encoder [0, 48), and encoder layer 2 uses half-resolution indices (`exp1_distance_pre_softmax_decay/m/attn.py:28-32`; `exp6_lod_post/m/attn.py:38-43`).
- **In Decoupled Value Delta and Full LOD, self-attention V is never the hidden state,** and the distil ConvLayer (with its BatchNorm statistics) is shared between $h$ and δ (`exp5b_…/m/encoder.py:83-86`; `exp6_lod_post/m/encoder.py:72-74`).
- **Full LOD (Pre) drops out δ; Full LOD (Post) does not** (`exp6_lod_pre/m/embed.py:128` vs `exp6_lod_post/m/embed.py:127`). This is a confound in the pre-vs-post pair.
- **Decoupled Value Delta has no decoder order term** (`exp5b_…/m/model.py:25-26`). Full LOD puts δ into decoder self-attention V, where for most forecast positions it is ≈0, so V ≈ bias.
- **Label only (excl. Temporal) has no calendar input at all,** because T is built but never called (`exp3_label_only/m/embed.py:102`). Relative to vanilla Informer it changes three things at once (−PE, −T, +P). Relative to Label with Temporal Embedding the only forward-pass difference is T (P2).
- **Sinusoidal PE is removed in all 13 non-Baseline experiments,** including both Distance Decay experiments, whose name does not say so (`exp1_*/m/embed.py:109`). Any comparison with the Baseline also confounds PE removal. In several experiments the PE module is still constructed but never added (`exp2_full_paper/m/embed.py:102`, `exp5_label_order/m/embed.py:99`, `exp5b_…/m/embed.py:100,170`).
- **The repo scripts for Label only and Label with Temporal Embedding pass `--distil --mix`** (store_false → False), yet every printed run is `dtTrue_mxTrue`. The repo scripts did not produce those runs (`config_matrix.md` §5.1).
- **Several executed scripts are missing:** `exp1_post_phase{1,2}.sh`, `exp2_phase2.sh`, `exp3_label_only.sh` and `exp3b.sh`. Others in the repo were committed after the runs (`shared_environment.md` §14).
- **Concurrent notebooks.** The printed timestamps of the Full LOD Pre and Post notebooks overlap (16 Aug), and so do several Formula notebooks (5 Aug). That they shared one physical Drive `models/` folder is an **inference** and NOT ESTABLISHED FROM CODEBASE. Per-run diagnostic tags establish the executed embedding class for every Formula run. For Full LOD, Post Phase-2 runs 5–12 and Pre runs a2.0 #6–12 and a0.5 #10–12 fall in overlap windows (`comparisons/full_lod_family.md` §1).
- **Results are on the standardized scale** (`inverse=False`). Every run used `itr=1`, early stopping with patience 3 over 6 epochs, and many runs picked the epoch-1 checkpoint (for example all 14 Delta Ordering Semantic Space runs, and 13 of 14 Delta Ordering in Positional (Legendre) Space runs).

---

## 8. Research implications

### 8.1 Implementation facts (established from code)

1. The 13 non-Baseline experiments share one hyperparameter set and full attention (§5.2). The Baseline does not, and it has no config-matched counterpart (§5 callout).
2. Every non-Baseline experiment removes sinusoidal PE. None of the code introduces a learnable parameter (§3.15).
3. The positional "Order" signals in Label, Order, and Distance; Label + Order - Pre Attention; Delta Ordering in Positional (Legendre) Space; and Normalized Delta Ordering in Positional (Legendre) Space are all deterministic functions of the Legendre table. So the positional part of each model is a fixed table per L: (I + L_W/√512)P, (1+c_L)P − c_L P̄, P + ΔP/p̄, and (1−1/p̄)P + μ_P/p̄ respectively.
4. Data-dependent order signals exist only in: Label + Order (Decoupled Value Delta) (Δ into encoder V); both Full LOD (δ into encoder and decoder self-attention V); Delta Ordering Semantic Space (2X_j − X_{j−1}, a shift-equivariant reparameterization); and Normalized Delta Ordering in Semantic Space (permutation-equivariant, no order information).
5. Attention-level distance exists only in both Distance Decay experiments and both Full LOD experiments. It is constant, uses unaligned cross-attention indices, and in Full LOD does not reach decoder self-attention through the CLI.
6. Clean single-factor code pairs exist: P2, P3, P4, P5, P6, P14 and P20. P1 is single-block but bundles normalization (§6).
7. No RNG seeding exists. Every "seed" repeat is an unseeded restart.
8. The executed runner of every Apr-5 (V0) experiment, and the Baseline model code, are NOT ESTABLISHED FROM CODEBASE.

### 8.2 Observed numerical results (copied from dossier §I; MSE only; MAE and per-run values are in each dossier §I)

All values are on the standardized scale. "Ph1" = one unseeded run labelled seed 2021. "Ph2 mean" = arithmetic mean of three unseeded runs (labels 2021–2023), computed in the dossiers. α columns give labels or CLI values as each dossier states.

| Experiment (dossier §I) | Ph1 pl96 | Ph1 pl192 | Ph2 mean pl48 | Ph2 mean pl96 | Ph2 mean pl192 | Ph2 mean pl336 |
|---|---|---|---|---|---|---|
| Baseline (sl/ll **96/48** for Ph1 and pl48; **168/168** for pl96/192; **336/336** for pl336; ProbSparse) | 0.7658224105834961 | 0.9261687994003296 | 0.7748299638 | 1.1562931935 (168/168) | 1.2254241308 (168/168) | 1.3798884948 (336/336) |
| Distance Decay - Pre Softmax, α label 1.0 (Ph1 α-label 1.0 runs shown) | 0.8682501912117004 | 0.8463228344917297 | 0.7979922294616699 | 0.8670300642649332 | 0.9373373786608378 | 1.0368145902951558 |
| Distance Decay - Post Softmax, α label 1.0 (Apr) | 0.8992418050765991 | 1.0779473781585693 | 0.7892346978187561 | 0.8994967540105184 | 1.0764036575953166 | 1.1198854446411133 |
| Label, Order, and Distance | 0.8242268562316895 | 0.9002336859703064 | 0.8955947160720825 | 0.8534360726674398 | 0.9624701738357544 | — |
| Label only (excl. Temporal) | 1.0988761186599731 | 1.4843775033950806 | — | — | — | — |
| Label with Temporal Embedding | 0.9265166521072388 | 0.8887504935264587 | 0.9186461766560873 | 0.8858291904131571 | 0.8912825981775919 | 0.966770589351654 |
| Label + Order - Pre Attention | 0.8518801927566528 | 0.978817880153656 | 0.8101547956466675 | 0.8655421336491903 | 0.9680476387341817 | — |
| Label + Order (Decoupled Value Delta) | 0.9004217386245728 | 0.9511088132858276 | — | — | — | — |
| Full LOD (Post-Softmax), a = 0.5 | 0.79213947057724 | 0.8021528720855713 | 0.7285490831 | 0.7883129915 | 0.8381954432 | 0.9607454538 |
| Full LOD (Pre-Softmax), a = 0.5 | 0.9848689436912537 | 0.9074642658233643 | 0.7971300085 | 0.8945718209 | 1.0015566746 | 1.1130742232 |
| Full LOD (Pre-Softmax), a = 2.0 | 0.962917685508728 | 0.9779786467552185 | 0.9236935576 | 0.9916627606 | 0.9882509112 | 1.0942159096 |
| Delta Ordering in Positional (Legendre) Space | 0.8909913301467896 | 0.8714473843574524 | 0.8589694499969483 | 0.8116748531659444 | 0.9325372576713562 | 1.1142313877741496 |
| Delta Ordering Semantic Space | 0.853510856628418 | 0.9195334911346436 | 0.8385358850161234 | 0.8493688901265462 | 0.8862108985582987 | 0.9258222579956055 |
| Normalized Delta Ordering in Positional (Legendre) Space | 0.8686856031417847 | 0.9874743819236755 | 0.8221749265988668 | 0.9629481633504232 | 1.0158996184666951 | 1.0531720121701559 |
| Normalized Delta Ordering in Semantic Space | 0.8911137580871582 | 0.9621934294700623 | 0.9364060163497925 | 0.8141562541325887 | 0.9555517633756002 | 0.9670998056729635 |

Additional printed values (single runs, dossier §I):
- Full LOD Ph1 at a = 1.0: Post 0.9164600372314453 / 1.1427932977676392; Pre 1.0043070316314697 / 1.0571106672286987 (pl96 / pl192). At a = 2.0, Post gives 1.0846896171569824 / 1.1892716884613037.
- Distance Decay Ph1 at α labels 0.5 / 2.0: Pre 0.9024357795715332, 0.8948372602462769 / 0.8784459233283997, 0.957339882850647; Post 0.9369711875915527, 1.0284911394119263 / 0.95578932762146, 1.03753662109375 (pl96, pl192 each).
- Baseline Ph2 pl24 mean (96/48): 0.5563405454. Baseline pl720 has a single run (336/336): 1.332313895225525.
- Distance Decay - Post Softmax "alpha0.5" (May): 2 executed reruns, 1.0402499437332153 (pl192) and 1.0935609340667725 (pl336). A further 10 values exist only as text pasted into a markdown cell, not as executed output (`dossiers/exp1_distance_post_softmax.md` §I.3).

**Run-to-run spread under identical configuration and the same seed label** (evidence of nondeterminism, from the dossiers):

| Experiment | Setting | Ph1 MSE | Ph2 MSE |
|---|---|---|---|
| Label + Order - Pre Attention | pl96, "seed2021" | 0.8518801927566528 | 0.897158682346344 |
| Label with Temporal Embedding | pl96, "seed2021" | 0.9265166521072388 | 0.8822944164276123 |
| Label, Order, and Distance | pl192, "seed2021" | 0.9002336859703064 | 1.1407545804977417 |
| Delta Ordering in Positional (Legendre) Space | pl96, "seed2021" | 0.8909913301467896 | 0.8045598864555359 |
| Normalized Delta Ordering in Positional (Legendre) Space | pl192, "seed2021" | 0.9874743819236755 | 1.1172220706939697 |
| Full LOD (Post-Softmax) | a0.5 pl96, "seed2021" | 0.79213947057724 | 0.7239963412284851 |
| Full LOD (Pre-Softmax) | a0.5 pl192, "seed2021" | 0.9074642658233643 | 0.9711651802062988 |

Phase-2 MSE ranges within one experiment reach 0.285211 (Distance Decay - Pre Softmax, pl336) and 0.276416 (Label, Order, and Distance, pl192) (dossiers §I).

Purely descriptive statements that the printed numbers support:
- In these numbers, Full LOD (Post-Softmax) at a = 0.5 has a lower Phase-2 mean MSE than Full LOD (Pre-Softmax) at a = 0.5 at every pred_len (`comparisons/full_lod_family.md` §1).
- Label only (excl. Temporal) single runs have higher MSE than Label with Temporal Embedding single runs at both pl96 and pl192 (`dossiers/E-96-3b-Label-Temporal-Controlled.md` §F).
- Each experiment's numbers were produced by the code and configuration described above, with no causal attribution.

### 8.3 Interpretation (what the implementation does and does not permit concluding)

Permitted, with the stated qualifications:
- Statements of the form "this exact implementation, under these unseeded runs, produced these MSE/MAE values" for every experiment.
- For a code-level single-factor pair (P2–P6, P14, P20), a gap may be *described* as associated with that factor. It cannot be called significant: same-label repeats differ by amounts comparable to many between-experiment gaps (§8.2), and n ≤ 3.
- "Adding the temporal embedding to value + Legendre" (P2) is the cleanest within-runner contrast. It rests on single Label-only runs.

Not permitted from this codebase:
- **Any comparison with the Baseline** as a "vanilla vs ablation" effect. It is confounded by attention type, context length (Phase 2), an unrepoed code tree and PE presence.
- **Any claim about directional "order"** from Label + Order - Pre Attention, Label, Order, and Distance, or either Normalized Formula variant. Their order terms carry no directional information beyond P (positional) or none at all (semantic B).
- **Separating Order from Distance** in Label, Order, and Distance.
- **Attributing Full LOD Pre-vs-Post gaps to placement alone.** δ dropout differs, normalization changes with placement, runs are unseeded, and possible concurrent-Drive contamination is NOT ESTABLISHED either way.
- **Attributing Decoupled Value Delta → Full LOD differences to distance alone.** The Label grid and decoder order also change.
- **Positional-vs-semantic conclusions** from P12 or P13. Label presence, boundary and normalization also change.
- **Any α-dose conclusion** for Distance Decay (effective α NOT ESTABLISHED; May "0.5" ran at 1.0) or for Label, Order, and Distance Phase 2.
- **Cross-runner (V0 Apr vs V2 Aug) comparisons** treated as controlled. The V0 runner is NOT ESTABLISHED FROM CODEBASE.
- **Claims that Legendre rows are "orthogonal"** or span [−1, 1]. Neither holds for the 5000-point sliced table as used.

### 8.4 Hypotheses that need further experiments

Each of these is NOT ESTABLISHED FROM CODEBASE and would need new runs:
1. **Noise floor.** Seeded repeats (add `--seed` plus `torch.manual_seed` / `np.random.seed` / `random.seed`), with enough repeats to estimate between-run variance, before any ranking.
2. **Config-matched control.** A full-attention, 96/48, sinusoidal-PE run under the same runner (the code path `pe_mode='vanilla'` exists in Formula `model.py:25-27`), plus a "PE removed, nothing added" control.
3. **Distance placement.** A post-softmax-plus-renormalize arm to separate placement from normalization (P1, P10). A Full LOD Pre/Post pair with matched δ dropout. Full LOD with the CLI α also applied to decoder self-attention. Time-aligned cross-attention distances.
4. **Effective α for Distance Decay.** Re-run the α sweep with a runner that actually passes `decay_a` (Namespace printing it), to test whether the α labels mattered.
5. **Order vs Distance in Label, Order, and Distance.** Separate α-only and $w_{ij}$-only operators, and an operator applied to X rather than P.
6. **Legendre grid effect.** The same model with the 5000-sliced table vs the per-length grid (the only difference in P8/P9 beyond distance and decoder order).
7. **Clean semantic mirror of the positional Formula A:** X + T + P + (X_j − X_{j−1})/(x̄ + ε) with δ_0 = 0 (`comparisons/formula_A.md` §3).
8. **BatchNorm sharing** between h and δ in the distil ConvLayer (Decoupled Value Delta, Full LOD). A separate ConvLayer or pooling for δ would test whether the train/eval statistics mixing matters.
9. **Decoupled Value Delta with Phase-2 repeats.** Only two single runs exist.
10. **Cross-attention distance at long horizons.** Whether near-uniform (Pre) or near-zero (Post) cross-attention for far forecast tokens drives the horizon trends.

---

## 9. Source conflicts and how they were resolved

| # | Conflict | Resolution (code checked) |
|---|---|---|
| 1 | `comparisons/label_order_family.md` §3 marked "Label + Order - Pre Attention vs Label with Temporal Embedding is single-factor" as NOT ESTABLISHED. `comparisons/lod_matrix.md` §7.3 and the set-1 verifier said it is established. | **Established.** `exp5_label_order/m/embed.py:145-151` vs `E-96-3b-Label-Temporal-Controlled/m/embed.py:134-142` differ in the forward pass only by `+ ordering_pos/√512`. The two `legendre_embedding.py` files have AST-identical `__init__` and `_generate_legendre_embeddings`; their `forward` methods differ only in a warning-print string inside the never-taken `seq_len > max_len` branch (`exp5_label_order/m/legendre_embedding.py:87-94` vs `E-96-3b-…/m/legendre_embedding.py:83-88`). `model/attn/encoder/decoder.py` md5s are identical. **That one row of `label_order_family.md` was updated** with these citations. |
| 2 | `label_order_family.md` §3 also marks "Label + Order (Decoupled Value Delta) vs Label with Temporal Embedding" as NOT ESTABLISHED. `lod_matrix.md` §7.5 gives SINGLE-FACTOR (one mechanism). | This document follows `lod_matrix.md` §7.5. Spot check: `DataEmbeddingDecoder` computes X + T + P (`exp5b_…/m/embed.py:192-198`), the same as `E-96-3b-…/m/embed.py:134-142`. The `label_order_family.md` row was **not** edited (outside the permitted change). |
| 3 | `dossiers/exp5_label_order.md` §G2 says "~3.6 GiB" for the decoder [B,L,L,D] tensor at pred192. Its own §C.2 table and the corrected `label_order_family.md` say 3600 MiB / ≈3.5 GiB. | Arithmetic: 32·240·240·512·4 B = 3,774,873,600 B = 3600 MiB = 3.77 GB ≈ 3.52 GiB. "3.6 GiB" is a unit slip. |
| 4 | `lod_matrix.md` §7.9 says the Full LOD notebooks "ran concurrently against the same Drive `models/` directory". The set-2 verifier relabelled this as inference. | Treated as **inference**. A shared physical Drive is NOT ESTABLISHED FROM CODEBASE. |
| 5 | Some files called commit `849ad99` "HEAD". | HEAD is `a138b0c`. `849ad99` (27 Jul 2026) is the last commit that changed `INF/models/model.py` (set-2 verifier). |
| 6 | `comparisons/formula_B.md` §5/§8 said hyperparameter parity with the Formula A scripts was unverified. | Resolved by the verifier: all eight Formula `main_informer.py` argument blocks are identical apart from `--des` and `--pe_mode`. |
| 7 | Formula-B-pos `ordering_norm` percentages were stated as 2.4–2.7 % of `val_norm` 28–32. | The corrected values (2.32–2.89 % of 26.36–32.85) are used (set-2 verifier). |
| 8 | `relationship_matrix.md` §6 says Distance Decay applies `--decay_a` to "all three attentions" and Full LOD to "two". | Code check (`exp6_lod_*/m/model.py:32-33,52,54-55`; `m/attn.py:25-49`): Full LOD applies α in **all four** FullAttention instances. The CLI value reaches encoder self-attention and cross-attention, and decoder self-attention uses the default a = 1.0. This document uses that precise wording. |

No conflict found affects a reported MSE/MAE value or a mean.

---

## 10. Where to go for depth

| Topic | File |
|---|---|
| File inventory, md5 clusters, copy mechanism | `knowledge_transfer/_manifest.md` |
| Runner semantics, runner key sets, seeding, provenance of the executed scripts | `knowledge_transfer/shared_environment.md` |
| Per-run configuration, script lines, mismatches | `knowledge_transfer/config_matrix.md` |
| All-14 relationships, comparability, cross-cutting patterns | `knowledge_transfer/comparisons/relationship_matrix.md` |
| LOD family, verified cell by cell | `knowledge_transfer/comparisons/lod_matrix.md` |
| Formula family, verified cell by cell | `knowledge_transfer/comparisons/formula_matrix.md` |
| Pre vs Post distance decay | `knowledge_transfer/comparisons/distance_family.md` |
| Label only / Label with Temporal Embedding / Label, Order, and Distance | `knowledge_transfer/comparisons/label_family.md` |
| Label + Order - Pre Attention vs Decoupled Value Delta | `knowledge_transfer/comparisons/label_order_family.md` |
| Full LOD Pre vs Post, and the concurrency timeline | `knowledge_transfer/comparisons/full_lod_family.md` |
| Formula A (pos vs sem), Formula B (pos vs sem, A vs B) | `knowledge_transfer/comparisons/formula_A.md`, `formula_B.md` |
| Per-experiment evidence (§A identity … §I results, §J open questions) | `knowledge_transfer/dossiers/<folder>.md` (14 files) |
| What was checked and corrected | `knowledge_transfer/_verification_log_set1.md`, `_verification_log_set2.md` |
| Main handover | [KNOWLEDGE_TRANSFER.md](KNOWLEDGE_TRANSFER.md) |
