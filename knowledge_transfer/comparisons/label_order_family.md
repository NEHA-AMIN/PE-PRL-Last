# Label + Order family: exp5 vs exp5b

This compares `experiments/exp5_label_order` ("Label + Order - Pre Attention") with `experiments/exp5b_label_order_clean_delta_MV` ("Label + Order (Decoupled Value Delta)").

Each row is established in the per-experiment dossiers, which hold the full derivations and citations:

- `knowledge_transfer/dossiers/exp5_label_order.md`
- `knowledge_transfer/dossiers/exp5b_label_order_clean_delta_MV.md`

Paths are relative to the repo root. "E5/" is `experiments/exp5_label_order/models/` and "E5B/" is `experiments/exp5b_label_order_clean_delta_MV/models/`.

## 1. Side-by-side

| Aspect | exp5 (Label + Order - Pre Attention) | exp5b (Label + Order, Decoupled Value Delta) |
|---|---|---|
| Order formula (code) | O_i = (1/(L−1)) Σ_{j≠i}(P_i − P_j) (E5/ordering_operator.py:39-50) | Δ_i = v_i − v_{i−1}, Δ_0 = 0 (E5B/embed.py:142-144) |
| Order formula (simplified) | O_i = P_i − mean_{j≠i} P_j = (L/(L−1))(P_i − P̄), an affine copy of P | Lag-1 backward difference (no simplification) |
| Directional? | **No.** Uniform weights; everything position-dependent is a multiple of P_i. | **Yes**, locally (backward difference). |
| Data-dependent / trainable? | No. P is a buffer, so O is a constant per L with no gradient. | Yes. It is a function of the TokenEmbedding output and receives gradients via V. |
| Input space of the order op | Legendre label P (positional) | Value embedding v (semantic: TokenEmbedding conv output) |
| Diagonal mask | Present, but a no-op (Δ_ii is already 0) | n/a |
| Scaling | O / √d_model, i.e. /22.627 (E5/embed.py:148), on top of P's own 1/√d_model | None |
| Dropout on the order signal | Yes, inside the summed embedding (E5/embed.py:154) | No. Δ is returned before and outside dropout (E5B/embed.py:156-159). |
| Where it enters | Added into the input embedding: X+T+P+O/√D (E5/embed.py:151) | Only as the V input of encoder self-attention (E5B/attn.py:229-230) |
| Q/K source (encoder) | Hidden state, which at layer 1 = Dropout(X+T+P+O/√D) | Hidden state, which at layer 1 = Dropout(X+T+P) (E5B/embed.py:153-156) |
| V source (encoder) | Hidden state (standard), so it contains O | Layer 1: W_v·Δ. Layer 2: W_v·ConvLayer(Δ). **Never the hidden state.** (E5B/encoder.py:82-88) |
| Encoder layers affected | All, via the embedding and residual stream | Both encoder layers' V. Q/K are affected only indirectly via the residual. |
| Distil handling | Standard ConvLayer on x | The same ConvLayer instance is also applied to Δ (shared weights and shared BatchNorm running stats) (E5B/encoder.py:83-86) |
| Decoder embedding | Same `DataEmbedding` class, so it also gets P + O/√D (E5/model.py:24) | `DataEmbeddingDecoder`: X+T+P, no order term (E5B/model.py:25-26; embed.py:162-198) |
| Decoder self-attn / cross-attn | Standard (decoder.py e2173c2e) | Standard. The same decoder.py; no delta is passed, so the V fallback applies (E5B/attn.py:231-232). |
| Attention type | FullAttention (`--attn full`) | FullAttention (`--attn full`) |
| Distance term | None | None |
| Sinusoidal PE | Constructed, unused | Constructed, unused |
| Legendre file | ffad6f01 | d93fab8e. **Semantically identical** to exp5: only comments, docstrings and the `__main__` self-test differ. |
| Legendre grid actually used | First L rows of a 5000-point grid on [−1, 1], so u ∈ [−1, −0.962] for L=96 | Same |
| Extra memory | [B,L,L,D] tensor per call: ~576 MiB for the encoder (32·96·96·512·4 B), up to ~3.5 GiB (3.77 GB; 32·240·240·512·4 B) for the decoder at pred192, plus a masked copy | One extra [B,L,D] tensor |
| Files differing from the reference Informer (git 00073ab) | embed.py only (plus the added ordering_operator.py and legendre_embedding.py) | embed.py, attn.py, encoder.py, model.py (plus legendre_embedding.py) |
| Runs in notebook | Phase 1: pred 96, 192. Phase 2: pred 48/96/192 × 3 labels. 11 runs. | Phase 1: pred 96, 192. 2 runs. |
| Seeding | None (labels only) | None (labels only) |

## 2. Results printed in the two notebooks (single runs unless stated)

| pred_len | exp5 Phase 1 "seed2021" | exp5 Phase 2 mean of 3 labels (computed) | exp5b Phase 1 "seed2021" |
|---|---|---|---|
| 96 | MSE 0.8518801927566528 / MAE 0.7383182644844055 | MSE 0.8655421336491903 / MAE 0.7370324929555257 | MSE 0.9004217386245728 / MAE 0.7599024176597595 |
| 192 | MSE 0.978817880153656 / MAE 0.798043966293335 | MSE 0.9680476387341817 / MAE 0.7778650720914205 | MSE 0.9511088132858276 / MAE 0.7929201722145081 |

The arithmetic for the means is in the exp5 dossier §I. Because no seed is ever set, the two exp5 "seed2021" runs at pred96 differ (0.8518801927566528 in Phase 1 vs 0.897158682346344 in Phase 2). That range of repeat-run variation is comparable in size to the exp5 vs exp5b gaps. With n = 1 for exp5b, **no claim of a reliable difference between exp5 and exp5b is supported.**

The README claim (E5B README.md:267) that exp5 Phase 1 seed2021 scored 0.8292 / 0.7965 does **not** match exp5's notebook. The "~0.719" references in the exp5b script are also not found in either notebook.

## 3. What each comparison isolates

| Comparison | Factors that differ | Isolates a single factor? |
|---|---|---|
| exp5 vs exp5b | (1) operator formula; (2) operator input space (P vs v); (3) injection site (embedding vs V-only); (4) V decoupled from the residual stream at every encoder layer; (5) decoder order term present vs absent; (6) dropout on the order signal; (7) O/√D scaling vs none; (8) shared-ConvLayer distillation of Δ, with BatchNorm-stat sharing; (9) Q/K stream in exp5b lacks the O/√D term | **No.** At least 8 confounded factors. |
| exp5 vs a Label+Temporal model (exp3b) | Nominally "+O". O ≈ 0.045·P plus a constant offset. [Updated after code check] The only forward-pass difference is `+ ordering_pos/√512` (`experiments/exp5_label_order/models/embed.py:145-151` vs `experiments/E-96-3b-Label-Temporal-Controlled/models/embed.py:134-142`); the two `legendre_embedding.py` files have AST-identical `__init__`/`_generate_legendre_embeddings`, and their `forward` methods differ only in a warning-print string inside the never-taken `seq_len > max_len` branch (`exp5_label_order/models/legendre_embedding.py:87-94` vs `E-96-3b-Label-Temporal-Controlled/models/legendre_embedding.py:83-88`); `model/attn/encoder/decoder.py` are md5-identical (28546fe6/9705590c/a90d3931/e2173c2e). Agrees with `lod_matrix.md` §7.3 and the set-1 verifier note in `dossiers/exp5_label_order.md` §F. | **Yes, established (single-factor in code).** It isolates "≈4.5 % rescale of P plus a constant vector", not directional "order". |
| exp5b vs a Label+Temporal model (exp3b) | Encoder self-attn V ← Δ (both layers) plus the shared ConvLayer on Δ; the decoder embedding class is renamed but computes the same X+T+P; Legendre files semantically identical | SINGLE-FACTOR in code (one mechanism: encoder V ← δ, which removes the hidden state from V and inserts δ at once). Established later in `lod_matrix.md` §7.5 from `E5B/encoder.py:48-54,82-88`, `E5B/attn.py:229-230`, `E5B/embed.py:187-198` vs `E3B/embed.py:134-142`. |

## 4. Plain statements

- **Exp5's "Order" carries no directional order information.** It reduces exactly to P_i − mean_{j≠i}P_j, a fixed affine transform of the Legendre label. It is constant, non-trainable and identical for every sample.
- **Exp5b's delta is not exp5's ordering operator relocated to V.** It is a different operation (lag-1 difference) on a different tensor (the value embedding), placed differently (V-only, encoder only). "Decoupled" describes the routing, not a controlled change of one variable.
- **In exp5b, encoder V is never the hidden state**, at either layer. That is a structural change to the Transformer block, independent of the order/label question.
- **Both experiments share the same Legendre implementation and the same grid quirk.** Only the first L of 5000 grid points are used, so the label occupies u ∈ [−1, ≈−0.90 … −0.96].
- **The executed runner is NOT ESTABLISHED for both experiments.** The on-disk `exp_informer.py` would crash with either `model.py`, and the printed Namespace shows an earlier runner without `decay_a`/`pe_mode`.
