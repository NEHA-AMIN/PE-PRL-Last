#!/bin/bash
# =============================================================================
# Distance Decay - Post Softmax  |  SEEDED + TIME-ALIGNED PHASE 2  (Dec 2026)
#
# File: exp1_post_seeded_timealigned_ph2.sh  -> copies models from models_timealigned/
# Phase 1 (alpha sweep): exp1_post_seeded_timealigned_ph1.sh -> chose alpha 0.5 at pred 96 AND 192
# Companion (index-based, unchanged): exp1_post_seeded_ph1.sh -> copies models from models/
#
# Mechanism (models/attn.py:34-43):
#     A = dropout(softmax(scale * QK^T))
#     A = A * alpha(i,j),   alpha(i,j) = 1 / (1 + |i-j|^a)      (no renormalisation)
#   Embedding = value (conv) + temporal (timeF); NO sinusoidal PE (models/embed.py).
#
# What is different from the historical runs (exp1_post.ipynb, April 2026)
#   1. REAL SEED: --seed is passed to main_informer.py, which now seeds python /
#      numpy / torch / CUDA and enables deterministic cuDNN/cuBLAS. Historical
#      "seed2021" was only a label inside --des.
#   2. REAL ALPHA: --decay_a is passed on the command line. The old sed-on-attn.py
#      approach was overridden by model.py (decay_a=decay_a, default 1.0).
#   3. model.py accepts **kwargs (the runner passes pe_mode=, which crashed before).
#   4. Same backup/restore of the shared models/ folder as Baseline-Matched-Full
#      (no reliance on `git checkout`).
#   5. New log/results folders and run names -> old logs can never be "resumed"
#      into this run, and old results are not overwritten.
#   6. Pre-flight check builds the model on CPU and asserts every FullAttention
#      layer really carries the requested alpha.
#   7. TIME-ALIGNED DISTANCE (Dec 2026 fix): |i-j| is measured in input time steps,
#      not per-layer indices. Encoder layer 2 (after distilling) uses t = 2j;
#      cross-attention uses t_query = (seq_len - label_len) + i = 48 + i and
#      t_key = 2j. Encoder layer 1 and decoder self-attention are unchanged.
#      The index-based seeded run (exp1_post_seeded_ph1.sh, models/) writes to
#      logs/results "exp1_post_seeded_ph1"; this time-aligned version
#      (models_timealigned/) writes to "exp1_post_seeded_timealigned_ph1" (Phase 1)
#      and "exp1_post_seeded_timealigned_ph2" (this script, Phase 2),
#      so the two are never mixed and can be compared side by side.
#
# Config: identical to Baseline-Matched-Full (attn full, seq/label 96/48, d_model 512,
#   n_heads 8, e_layers 2, d_layers 1, d_ff 2048, factor 5, dropout 0.05, timeF,
#   gelu, distil/mix True, lr 1e-4 type1, batch 32, 6 epochs, patience 3, itr 1).
#
# Usage (Colab, after mounting Drive):
#   !bash .../experiments/exp1_distance_post_softmax/exp1_post_seeded_timealigned_ph2.sh
#   !SEEDS="2021 2022 2023 2024 2025" bash .../exp1_post_seeded_timealigned_ph2.sh   # 5 seeds
#
#   ph2 : alpha 0.5 x pred_len {48, 96, 192, 336} x seeds (default 2021 2022 2023) = 12 runs.
#         Optional env overrides: SEEDS="..." and PH2_ALPHA=... (default 0.5).
#         Resumable: runs whose log already has mse: are skipped, so you can add
#         seeds 2024/2025 later without re-running 2021-2023.
# =============================================================================

MODE="${1:-ph2}"
PH2_ALPHA="${PH2_ALPHA:-0.5}"
SEEDS="${SEEDS:-2021 2022 2023}"
EXP_NAME="Distance Decay - Post Softmax (TIME-ALIGNED)"
MODELS_SUBDIR="models_timealigned"

# --- PATHS ---
PROJECT_ROOT="/content/drive/MyDrive/Dist-Abl-PRL-All-Exs-ETTH1"
INFORMER_DIR="$PROJECT_ROOT/Informer2020-original"
EXP_DIR="$PROJECT_ROOT/experiments/exp1_distance_post_softmax"

if [ "$MODE" = "ph2" ]; then
    PREFIX="exp1post_seeded_timealigned_ph2"
    LOG_DIR="$PROJECT_ROOT/logs/exp1_post_seeded_timealigned_ph2"
    RESULTS_DIR="$PROJECT_ROOT/results/exp1_post_seeded_timealigned_ph2"
    EPOCHS=6
    # "alpha:pred_len:seed:repeat"
    RUNS=""
    for pl in 48 96 192 336; do for sd in $SEEDS; do RUNS="$RUNS $PH2_ALPHA:$pl:$sd:a"; done; done
else
    echo "Unknown mode '$MODE' (use: ph2)"; exit 1
fi
N_RUNS=$(echo $RUNS | wc -w)

mkdir -p "$LOG_DIR" "$RESULTS_DIR"
MASTER_LOG="$LOG_DIR/master_run.log"

# --- HEADER ---
{
echo "============================================================"
echo " $EXP_NAME — SEEDED — mode: $MODE"
echo " Date: $(date)"
echo "------------------------------------------------------------"
echo " Attention:  full (alpha applied AFTER softmax) | seq/label 96/48"
echo " Distance:   TIME-ALIGNED (enc layer 2: t=2j | cross: t_q=48+i, t_k=2j)"
echo " Runs (alpha:pred_len:seed:repeat): $RUNS"
echo " Epochs: $EPOCHS | Total runs: $N_RUNS"
echo "============================================================"
} | tee "$MASTER_LOG"

# --- BACK UP SHARED models/ AND RESTORE ON EXIT ---
BACKUP_DIR="/content/models_backup_$$"
rm -rf "$BACKUP_DIR"; cp -r "$INFORMER_DIR/models" "$BACKUP_DIR"
restore_models() {
    rm -rf "$INFORMER_DIR/models"
    cp -r "$BACKUP_DIR" "$INFORMER_DIR/models" && rm -rf "$BACKUP_DIR"
    echo "Restored original $INFORMER_DIR/models/" | tee -a "$MASTER_LOG"
}
trap restore_models EXIT

# --- FILE COPY (only the six real model files; test_attn.py is NOT copied) ---
echo "Copying model files from $EXP_DIR/$MODELS_SUBDIR/ to $INFORMER_DIR/models/ ..." | tee -a "$MASTER_LOG"
for f in __init__.py attn.py embed.py encoder.py decoder.py model.py; do
    cp "$EXP_DIR/$MODELS_SUBDIR/$f" "$INFORMER_DIR/models/$f" || { echo "ERROR copying $f" | tee -a "$MASTER_LOG"; exit 1; }
done
find "$INFORMER_DIR/models" -name "__pycache__" -type d -prune -exec rm -rf {} + 2>/dev/null
echo "md5 of copied model files:" | tee -a "$MASTER_LOG"
( cd "$INFORMER_DIR/models" && md5sum __init__.py attn.py embed.py encoder.py decoder.py model.py ) | tee -a "$MASTER_LOG"

cd "$INFORMER_DIR" || { echo "ERROR: cannot cd to $INFORMER_DIR" | tee -a "$MASTER_LOG"; exit 1; }

# --- PRE-FLIGHT: runner has --seed, model accepts runner kwargs, alpha reaches attention ---
grep -q "'--seed'" main_informer.py || { echo "ERROR: main_informer.py has no --seed flag (old runner on Drive?)" | tee -a "$MASTER_LOG"; exit 1; }
python - <<'EOF' 2>&1 | tee -a "$MASTER_LOG"
import torch
from models.model import Informer
from models.attn import FullAttention
for a in (0.5, 1.0, 2.0):
    m = Informer(7, 7, 7, 96, 48, 96, factor=5, d_model=512, n_heads=8, e_layers=2, d_layers=1,
                 d_ff=2048, dropout=0.05, attn='full', embed='timeF', freq='h', activation='gelu',
                 output_attention=False, distil=True, mix=True, device=torch.device('cpu'),
                 pe_mode='vanilla', decay_a=a)
    vals = sorted({mod.decay_a for mod in m.modules() if isinstance(mod, FullAttention)})
    n = sum(isinstance(mod, FullAttention) for mod in m.modules())
    assert vals == [a], f"alpha {a} not applied: {vals}"
    print(f"PRE-FLIGHT OK: decay_a={a} reaches all {n} FullAttention layers")
# time alignment: every layer must use a time-aligned mode, and positions must be as designed
modes = {name: mod.dist_mode for name, mod in m.named_modules() if isinstance(mod, FullAttention)}
for name, mode in modes.items():
    print(f"PRE-FLIGHT: {name:<45} dist_mode={mode}")
assert 'index' not in modes.values(), "a layer still uses index-based distance"
enc_l2 = m.encoder.attn_layers[1].attention.inner_attention
cross = m.decoder.layers[0].cross_attention.inner_attention
q, k = enc_l2.time_positions(48, 48, 'cpu')
assert q[:3].tolist() == [0.0, 2.0, 4.0] and q[-1].item() == 94.0, q
q, k = cross.time_positions(144, 48, 'cpu')
assert q[0].item() == 48.0 and q[-1].item() == 191.0 and k[:3].tolist() == [0.0, 2.0, 4.0] and k[-1].item() == 94.0, (q, k)
print("PRE-FLIGHT OK: time alignment (enc layer 2 t=0,2,..,94 | cross queries t=48..191, keys t=0,2,..,94)")
EOF
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "ERROR: pre-flight failed" | tee -a "$MASTER_LOG"; exit 1; }

# --- RUNS ---
TOTAL=0; COMPLETED=0; FAILED=0; SKIPPED=0
for spec in $RUNS; do
    IFS=: read -r ALPHA PRED_LEN SEED REP <<< "$spec"
    TOTAL=$((TOTAL + 1))
    RUN_ID="${PREFIX}_ETTh1_alpha${ALPHA}_pred${PRED_LEN}_seed${SEED}"
    [ "$MODE" = "smoke" ] && RUN_ID="${RUN_ID}_rep${REP}"
    RUN_LOG="$LOG_DIR/${RUN_ID}.log"

    echo "------------------------------------------------------------" | tee -a "$MASTER_LOG"
    echo "RUN $TOTAL/$N_RUNS: $RUN_ID" | tee -a "$MASTER_LOG"
    echo "alpha=$ALPHA | pred_len=$PRED_LEN | seed=$SEED | start: $(date)" | tee -a "$MASTER_LOG"

    # Resume guard (Colab disconnects). Smoke always re-runs.
    if [ "$MODE" != "smoke" ] && grep -q "^mse:" "$RUN_LOG" 2>/dev/null; then
        echo "SKIPPING — already completed. Delete $RUN_LOG to re-run." | tee -a "$MASTER_LOG"
        SKIPPED=$((SKIPPED + 1)); COMPLETED=$((COMPLETED + 1)); continue
    fi

    python -u main_informer.py \
        --model informer \
        --data ETTh1 \
        --root_path ./data/ETT/ \
        --data_path ETTh1.csv \
        --features M \
        --attn full \
        --seq_len 96 \
        --label_len 48 \
        --pred_len "$PRED_LEN" \
        --e_layers 2 \
        --d_layers 1 \
        --factor 5 \
        --enc_in 7 \
        --dec_in 7 \
        --c_out 7 \
        --d_model 512 \
        --n_heads 8 \
        --d_ff 2048 \
        --dropout 0.05 \
        --embed timeF \
        --freq h \
        --activation gelu \
        --train_epochs "$EPOCHS" \
        --patience 3 \
        --learning_rate 0.0001 \
        --batch_size 32 \
        --lradj type1 \
        --itr 1 \
        --decay_a "$ALPHA" \
        --seed "$SEED" \
        --des "$RUN_ID" \
        2>&1 | tee "$RUN_LOG"
    PYTHON_EXIT=${PIPESTATUS[0]}

    # Sanity: the printed Namespace must show the requested seed and alpha
    grep -q "seed=${SEED}" "$RUN_LOG" || echo "WARNING: seed=${SEED} not in printed Namespace" | tee -a "$MASTER_LOG"
    grep -q "decay_a=${ALPHA}" "$RUN_LOG" || echo "WARNING: decay_a=${ALPHA} not in printed Namespace" | tee -a "$MASTER_LOG"

    if [ "$PYTHON_EXIT" -eq 0 ] && grep -q "^mse:" "$RUN_LOG"; then
        COMPLETED=$((COMPLETED + 1))
        echo "STATUS: COMPLETED" | tee -a "$RUN_LOG" "$MASTER_LOG"
        for d in ./results/*_"${RUN_ID}"_0; do [ -d "$d" ] && cp -r "$d" "$RESULTS_DIR/"; done
    else
        FAILED=$((FAILED + 1))
        echo "STATUS: FAILED (exit $PYTHON_EXIT) — check $RUN_LOG" | tee -a "$MASTER_LOG"
    fi
    echo "End: $(date)" | tee -a "$MASTER_LOG"
done

# --- SUMMARY ---
echo "============================================================" | tee -a "$MASTER_LOG"
echo " SUMMARY — $EXP_NAME — SEEDED — mode: $MODE" | tee -a "$MASTER_LOG"
echo " Total: $TOTAL | Completed: $COMPLETED | Failed: $FAILED | Skipped: $SKIPPED" | tee -a "$MASTER_LOG"
CSV="$RESULTS_DIR/${PREFIX}_runs.csv"
echo "experiment,mode,alpha,pred_len,seed,repeat,mse,mae,train_epochs,log" > "$CSV"
for spec in $RUNS; do
    IFS=: read -r ALPHA PRED_LEN SEED REP <<< "$spec"
    RUN_ID="${PREFIX}_ETTh1_alpha${ALPHA}_pred${PRED_LEN}_seed${SEED}"
    [ "$MODE" = "smoke" ] && RUN_ID="${RUN_ID}_rep${REP}"
    RUN_LOG="$LOG_DIR/${RUN_ID}.log"
    MSE=$(grep -oP '^mse:\K[0-9.eE+-]+' "$RUN_LOG" 2>/dev/null | tail -1)
    MAE=$(grep -oP 'mae:\K[0-9.eE+-]+' "$RUN_LOG" 2>/dev/null | tail -1)
    echo "exp1_distance_post_softmax_timealigned,$MODE,$ALPHA,$PRED_LEN,$SEED,$REP,$MSE,$MAE,$EPOCHS,$RUN_LOG" >> "$CSV"
done

python - "$CSV" "$RESULTS_DIR/${PREFIX}_summary.csv" <<'EOF' | tee -a "$MASTER_LOG"
import csv, sys, statistics as st
rows = list(csv.DictReader(open(sys.argv[1])))
print(f" {'alpha':<5} | {'pred':<4} | {'seed':<4} | {'MSE':<20} | {'MAE':<20}")
for r in rows:
    print(f" {r['alpha']:<5} | {r['pred_len']:<4} | {r['seed']:<4} | {r['mse'] or 'N/A':<20} | {r['mae'] or 'N/A':<20}")
print()
print(" Mean ± sample std (ddof=1) across seeds:")
print(f" {'pred':<4} | {'n':<2} | {'MSE mean':<9} | {'MSE std':<9} | {'MAE mean':<9} | {'MAE std':<9}")
out = [["pred_len", "n", "mse_mean", "mse_std_sample", "mae_mean", "mae_std_sample"]]
for pl in dict.fromkeys(r["pred_len"] for r in rows):
    g = [r for r in rows if r["pred_len"] == pl and r["mse"]]
    mse = [float(r["mse"]) for r in g]; mae = [float(r["mae"]) for r in g]; n = len(mse)
    if n == 0:
        print(f" {pl:<4} | 0  | NO DATA"); continue
    sm = st.stdev(mse) if n > 1 else float("nan"); sa = st.stdev(mae) if n > 1 else float("nan")
    print(f" {pl:<4} | {n:<2} | {st.mean(mse):<9.4f} | {sm:<9.4f} | {st.mean(mae):<9.4f} | {sa:<9.4f}")
    out.append([pl, n, f"{st.mean(mse):.6f}", f"{sm:.6f}", f"{st.mean(mae):.6f}", f"{sa:.6f}"])
csv.writer(open(sys.argv[2], "w", newline="")).writerows(out)
EOF
echo " Logs:    $LOG_DIR" | tee -a "$MASTER_LOG"
echo " Results: $RESULTS_DIR" | tee -a "$MASTER_LOG"
echo "============================================================" | tee -a "$MASTER_LOG"
