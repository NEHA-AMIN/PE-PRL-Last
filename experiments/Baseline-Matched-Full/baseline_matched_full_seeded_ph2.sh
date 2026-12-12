#!/bin/bash
# =============================================================================
# Baseline-Matched-Full  |  SEEDED PHASE 2  (Dec 2026)
#
# Same model files and config as baseline_matched_full.sh (unmodified Zhou Informer,
# sinusoidal PE + timeF, attn full, seq/label 96/48), but with a REAL seed passed
# to main_informer.py (--seed). Produces the seed-matched reference for every
# seeded Phase-2 ablation: pred_len {48, 96, 192, 336} x seeds (default
# 2021 2022 2023) = 12 runs. Override seeds with SEEDS="..." (e.g. 5 seeds).
# Resumable: runs whose log already has mse: are skipped.
#
# The original unseeded 12-run baseline (baseline_matched_full.sh, its logs and
# results) is left untouched; this script writes to new folders.
#
# Usage (Colab, after mounting Drive):
#   !bash .../experiments/Baseline-Matched-Full/baseline_matched_full_seeded_ph2.sh
#   !SEEDS="2021 2022 2023 2024 2025" bash .../baseline_matched_full_seeded_ph2.sh   # 5 seeds
# =============================================================================

PROJECT_ROOT="/content/drive/MyDrive/Dist-Abl-PRL-All-Exs-ETTH1"
INFORMER_DIR="$PROJECT_ROOT/Informer2020-original"
EXP_DIR="$PROJECT_ROOT/experiments/Baseline-Matched-Full"
PREFIX="baseline_matched_full_seeded_ph2"
LOG_DIR="$PROJECT_ROOT/logs/$PREFIX"
RESULTS_DIR="$PROJECT_ROOT/results/$PREFIX"
PRED_LENS="48 96 192 336"; SEEDS="${SEEDS:-2021 2022 2023}"; EPOCHS=6
N_RUNS=$(( $(echo $PRED_LENS | wc -w) * $(echo $SEEDS | wc -w) ))

mkdir -p "$LOG_DIR" "$RESULTS_DIR"
MASTER_LOG="$LOG_DIR/master_run.log"
{
echo "============================================================"
echo " Baseline-Matched-Full — SEEDED Phase 2"
echo " Date: $(date)"
echo " Pred lens: $PRED_LENS | Seeds: $SEEDS (real seeds) | Epochs: $EPOCHS | Runs: $N_RUNS"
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

for f in __init__.py attn.py embed.py encoder.py decoder.py model.py; do
    cp "$EXP_DIR/models/$f" "$INFORMER_DIR/models/$f" || { echo "ERROR copying $f" | tee -a "$MASTER_LOG"; exit 1; }
done
find "$INFORMER_DIR/models" -name "__pycache__" -type d -prune -exec rm -rf {} + 2>/dev/null
echo "md5 of copied model files:" | tee -a "$MASTER_LOG"
( cd "$INFORMER_DIR/models" && md5sum __init__.py attn.py embed.py encoder.py decoder.py model.py ) | tee -a "$MASTER_LOG"

cd "$INFORMER_DIR" || { echo "ERROR: cannot cd to $INFORMER_DIR" | tee -a "$MASTER_LOG"; exit 1; }
grep -q "'--seed'" main_informer.py || { echo "ERROR: main_informer.py has no --seed flag (old runner on Drive?)" | tee -a "$MASTER_LOG"; exit 1; }

TOTAL=0; COMPLETED=0; FAILED=0; SKIPPED=0
for PRED_LEN in $PRED_LENS; do
for SEED in $SEEDS; do
    TOTAL=$((TOTAL + 1))
    RUN_ID="${PREFIX}_ETTh1_pred${PRED_LEN}_seed${SEED}"
    RUN_LOG="$LOG_DIR/${RUN_ID}.log"
    echo "------------------------------------------------------------" | tee -a "$MASTER_LOG"
    echo "RUN $TOTAL/$N_RUNS: $RUN_ID | start: $(date)" | tee -a "$MASTER_LOG"

    if grep -q "^mse:" "$RUN_LOG" 2>/dev/null; then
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
        --seed "$SEED" \
        --des "$RUN_ID" \
        2>&1 | tee "$RUN_LOG"
    PYTHON_EXIT=${PIPESTATUS[0]}
    grep -q "seed=${SEED}" "$RUN_LOG" || echo "WARNING: seed=${SEED} not in printed Namespace" | tee -a "$MASTER_LOG"

    if [ "$PYTHON_EXIT" -eq 0 ] && grep -q "^mse:" "$RUN_LOG"; then
        COMPLETED=$((COMPLETED + 1))
        echo "STATUS: COMPLETED" | tee -a "$RUN_LOG" "$MASTER_LOG"
        for d in ./results/*_"${RUN_ID}"_0; do [ -d "$d" ] && cp -r "$d" "$RESULTS_DIR/"; done
    else
        FAILED=$((FAILED + 1))
        echo "STATUS: FAILED (exit $PYTHON_EXIT) — check $RUN_LOG" | tee -a "$MASTER_LOG"
    fi
done
done

echo "============================================================" | tee -a "$MASTER_LOG"
echo " SUMMARY — Baseline-Matched-Full SEEDED Phase 2" | tee -a "$MASTER_LOG"
echo " Total: $TOTAL | Completed: $COMPLETED | Failed: $FAILED | Skipped: $SKIPPED" | tee -a "$MASTER_LOG"
CSV="$RESULTS_DIR/${PREFIX}_runs.csv"
echo "experiment,pred_len,seed,mse,mae,train_epochs,log" > "$CSV"
for PRED_LEN in $PRED_LENS; do
for SEED in $SEEDS; do
    RUN_LOG="$LOG_DIR/${PREFIX}_ETTh1_pred${PRED_LEN}_seed${SEED}.log"
    MSE=$(grep -oP '^mse:\K[0-9.eE+-]+' "$RUN_LOG" 2>/dev/null | tail -1)
    MAE=$(grep -oP 'mae:\K[0-9.eE+-]+' "$RUN_LOG" 2>/dev/null | tail -1)
    echo "Baseline-Matched-Full,$PRED_LEN,$SEED,$MSE,$MAE,$EPOCHS,$RUN_LOG" >> "$CSV"
    printf " pred %-4s | seed %-4s | MSE %-20s | MAE %s\n" "$PRED_LEN" "$SEED" "${MSE:-N/A}" "${MAE:-N/A}" | tee -a "$MASTER_LOG"
done
done
python - "$CSV" "$RESULTS_DIR/${PREFIX}_summary.csv" <<'EOF' | tee -a "$MASTER_LOG"
import csv, sys, statistics as st
rows = list(csv.DictReader(open(sys.argv[1])))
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
echo " Logs: $LOG_DIR | Results: $RESULTS_DIR" | tee -a "$MASTER_LOG"
echo "============================================================" | tee -a "$MASTER_LOG"
