#!/bin/bash
# =============================================================================
# Baseline (Matched, Full Attention) — standard Informer on ETTh1
#
# Purpose
# -------
#   Matched control for the 13 ablations. Identical to the ablations' logged
#   configuration (notebook Namespace output) except that the model is Zhou's
#   unmodified Informer: sinusoidal PositionalEmbedding + TokenEmbedding +
#   TimeFeatureEmbedding; no Label / Order / Distance component.
#
#   Differences from the historical Baseline (experiments/Baseline/):
#     --attn full   (was prob)
#     seq/label 96/48 at every horizon (Phase-2 historical baseline used 168/168, 336/336)
#     runs through the shared Informer2020-original/ runner, like the ablations
#     (historical baseline ran from a separate Informer2020/ folder not in the repo)
#
# Model files (experiments/Baseline-Matched-Full/models/)
#   Byte-identical to github.com/zhouhaoyi/Informer2020 (= repo commit 00073ab),
#   except model.py: Informer/InformerStack.__init__ accept **kwargs so the
#   pe_mode= / decay_a= keywords that the shared exp_informer.py always passes
#   are absorbed and ignored. No behavioural change.
#
# SEEDING — LIMITATION
#   "2021/2022/2023" are RUN LABELS, not seeds. main_informer.py has no --seed
#   flag and nothing calls torch/numpy/random seeding. This matches how every
#   historical ablation was run. Runs are therefore not reproducible bit-for-bit.
#
# Usage (from a Colab cell, after mounting Drive):
#   !bash /content/drive/MyDrive/Dist-Abl-PRL-All-Exs-ETTH1/experiments/Baseline-Matched-Full/baseline_matched_full.sh smoke
#   !bash /content/drive/MyDrive/Dist-Abl-PRL-All-Exs-ETTH1/experiments/Baseline-Matched-Full/baseline_matched_full.sh
#
#   smoke : 1 run, pred_len 96, train_epochs 1, separate log dir. Pipeline check
#           only — its numbers are NOT results.
#   (none): 12 runs = 4 pred_lens {48,96,192,336} x 3 run labels {2021,2022,2023}
# =============================================================================

MODE="${1:-full}"

# --- PATHS ---
PROJECT_ROOT="/content/drive/MyDrive/Dist-Abl-PRL-All-Exs-ETTH1"
INFORMER_DIR="$PROJECT_ROOT/Informer2020-original"
EXP_DIR="$PROJECT_ROOT/experiments/Baseline-Matched-Full"
RESULTS_DIR="$PROJECT_ROOT/results/baseline_matched_full"

if [ "$MODE" = "smoke" ]; then
    LOG_DIR="$PROJECT_ROOT/logs/baseline_matched_full_SMOKE"
    PRED_LENS="96"; SEEDS="smoke"; EPOCHS=1; PREFIX="baseline_matched_full_SMOKE"
elif [ "$MODE" = "full" ]; then
    LOG_DIR="$PROJECT_ROOT/logs/baseline_matched_full"
    PRED_LENS="48 96 192 336"; SEEDS="2021 2022 2023"; EPOCHS=6; PREFIX="baseline_matched_full"
else
    echo "Unknown mode '$MODE' (use: smoke | full)"; exit 1
fi
N_RUNS=$(( $(echo $PRED_LENS | wc -w) * $(echo $SEEDS | wc -w) ))

mkdir -p "$LOG_DIR" "$RESULTS_DIR"
MASTER_LOG="$LOG_DIR/master_run.log"

# --- HEADER ---
{
echo "============================================================"
echo " Baseline (Matched, Full Attention) — mode: $MODE"
echo " Date: $(date)"
echo "------------------------------------------------------------"
echo " Model:      Zhou Informer, unmodified (sinusoidal PE + timeF)"
echo " Attention:  full   | seq/label: 96/48 | d_ff 2048 | embed timeF"
echo " Pred lens:  $PRED_LENS"
echo " Run labels: $SEEDS   (labels only — NOT random seeds)"
echo " Epochs:     $EPOCHS | Total runs: $N_RUNS"
echo "============================================================"
} | tee "$MASTER_LOG"

# --- BACK UP SHARED models/ AND RESTORE ON EXIT ---
# (Drive copy may not be a git repo, so do not rely on `git checkout`.)
BACKUP_DIR="/content/models_backup_$$"
rm -rf "$BACKUP_DIR"; cp -r "$INFORMER_DIR/models" "$BACKUP_DIR"
restore_models() {
    rm -rf "$INFORMER_DIR/models"
    cp -r "$BACKUP_DIR" "$INFORMER_DIR/models" && rm -rf "$BACKUP_DIR"
    echo "Restored original $INFORMER_DIR/models/" | tee -a "$MASTER_LOG"
}
trap restore_models EXIT

# --- FILE COPY ---
echo "Copying baseline model files to $INFORMER_DIR/models/ ..." | tee -a "$MASTER_LOG"
for f in __init__.py attn.py embed.py encoder.py decoder.py model.py; do
    cp "$EXP_DIR/models/$f" "$INFORMER_DIR/models/$f" || { echo "ERROR copying $f" | tee -a "$MASTER_LOG"; exit 1; }
done
# Clear stale bytecode so the copied sources are what actually runs
find "$INFORMER_DIR/models" -name "__pycache__" -type d -prune -exec rm -rf {} + 2>/dev/null
echo "File copy complete." | tee -a "$MASTER_LOG"
echo "md5 of copied model files:" | tee -a "$MASTER_LOG"
( cd "$INFORMER_DIR/models" && md5sum __init__.py attn.py embed.py encoder.py decoder.py model.py ) | tee -a "$MASTER_LOG"

cd "$INFORMER_DIR" || { echo "ERROR: cannot cd to $INFORMER_DIR" | tee -a "$MASTER_LOG"; exit 1; }

# --- COUNTERS ---
TOTAL=0; COMPLETED=0; FAILED=0; SKIPPED=0

for pred_len in $PRED_LENS; do
for SEED in $SEEDS; do

    TOTAL=$((TOTAL + 1))
    RUN_ID="${PREFIX}_ETTh1_pred${pred_len}_seed${SEED}"
    RUN_LOG="$LOG_DIR/${RUN_ID}.log"

    echo "------------------------------------------------------------" | tee -a "$MASTER_LOG"
    echo "RUN $TOTAL/$N_RUNS: $RUN_ID" | tee -a "$MASTER_LOG"
    echo "pred_len=$pred_len | run_label=$SEED" | tee -a "$MASTER_LOG"
    echo "Start: $(date)" | tee -a "$MASTER_LOG"

    # Resume guard (Colab disconnects). Smoke always re-runs.
    if [ "$MODE" = "full" ] && grep -q "^mse:" "$RUN_LOG" 2>/dev/null; then
        echo "SKIPPING — already completed. Remove log to re-run." | tee -a "$MASTER_LOG"
        SKIPPED=$((SKIPPED + 1)); COMPLETED=$((COMPLETED + 1))
        continue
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
        --pred_len "$pred_len" \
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
        --itr 1 \
        --des "$RUN_ID" \
        2>&1 | tee "$RUN_LOG"
    PYTHON_EXIT=${PIPESTATUS[0]}

    if [ "$PYTHON_EXIT" -eq 0 ] && grep -q "^mse:" "$RUN_LOG"; then
        COMPLETED=$((COMPLETED + 1))
        echo "STATUS: COMPLETED" | tee -a "$RUN_LOG"
        echo "STATUS: COMPLETED" | tee -a "$MASTER_LOG"
        # Keep the metrics/pred/true .npy files written by exp.test()
        for d in ./results/*_"${RUN_ID}"_0; do
            [ -d "$d" ] && cp -r "$d" "$RESULTS_DIR/"
        done
    else
        FAILED=$((FAILED + 1))
        echo "STATUS: FAILED (exit $PYTHON_EXIT) — check $RUN_LOG" | tee -a "$MASTER_LOG"
    fi

    echo "End: $(date)" | tee -a "$MASTER_LOG"
    echo "" | tee -a "$MASTER_LOG"
done
done

# --- SUMMARY: per-run values, then mean ± SAMPLE std (n-1) per pred_len ---
echo "============================================================" | tee -a "$MASTER_LOG"
echo " SUMMARY — Baseline (Matched, Full Attention) — mode: $MODE" | tee -a "$MASTER_LOG"
echo " Total: $TOTAL | Completed: $COMPLETED | Failed: $FAILED | Skipped: $SKIPPED" | tee -a "$MASTER_LOG"
echo "------------------------------------------------------------" | tee -a "$MASTER_LOG"

CSV="$RESULTS_DIR/${PREFIX}_runs.csv"
echo "experiment,mode,pred_len,run_label,mse,mae,attn,seq_len,label_len,train_epochs,log" > "$CSV"
for pred_len in $PRED_LENS; do
for SEED in $SEEDS; do
    RUN_ID="${PREFIX}_ETTh1_pred${pred_len}_seed${SEED}"
    RUN_LOG="$LOG_DIR/${RUN_ID}.log"
    MSE=$(grep -oP '^mse:\K[0-9.eE+-]+' "$RUN_LOG" 2>/dev/null | tail -1)
    MAE=$(grep -oP 'mae:\K[0-9.eE+-]+' "$RUN_LOG" 2>/dev/null | tail -1)
    echo "Baseline-Matched-Full,$MODE,$pred_len,$SEED,${MSE},${MAE},full,96,48,$EPOCHS,$RUN_LOG" >> "$CSV"
done
done

python - "$CSV" "$RESULTS_DIR/${PREFIX}_summary.csv" <<'EOF' | tee -a "$MASTER_LOG"
import csv, sys, statistics as st
rows = list(csv.DictReader(open(sys.argv[1])))
print(f" {'PredLen':<7} | {'Label':<5} | {'MSE':<10} | {'MAE':<10}")
for r in rows:
    print(f" {r['pred_len']:<7} | {r['run_label']:<5} | {r['mse'] or 'N/A':<10} | {r['mae'] or 'N/A':<10}")
print()
print(" Mean ± sample std (ddof=1) across run labels:")
print(f" {'PredLen':<7} | {'n':<2} | {'MSE mean':<9} | {'MSE std':<9} | {'MAE mean':<9} | {'MAE std':<9}")
out = [["pred_len","n","mse_mean","mse_std_sample","mae_mean","mae_std_sample"]]
for pl in dict.fromkeys(r["pred_len"] for r in rows):
    g = [r for r in rows if r["pred_len"] == pl and r["mse"]]
    mse = [float(r["mse"]) for r in g]; mae = [float(r["mae"]) for r in g]
    n = len(mse)
    if n == 0:
        print(f" {pl:<7} | 0  | NO DATA"); continue
    ms, as_ = st.mean(mse), st.mean(mae)
    sd_m = st.stdev(mse) if n > 1 else float("nan")
    sd_a = st.stdev(mae) if n > 1 else float("nan")
    print(f" {pl:<7} | {n:<2} | {ms:<9.4f} | {sd_m:<9.4f} | {as_:<9.4f} | {sd_a:<9.4f}")
    out.append([pl, n, f"{ms:.6f}", f"{sd_m:.6f}", f"{as_:.6f}", f"{sd_a:.6f}"])
csv.writer(open(sys.argv[2], "w", newline="")).writerows(out)
EOF

echo "------------------------------------------------------------" | tee -a "$MASTER_LOG"
echo " Logs:    $LOG_DIR" | tee -a "$MASTER_LOG"
echo " Results: $RESULTS_DIR  (${PREFIX}_runs.csv, ${PREFIX}_summary.csv, .npy folders)" | tee -a "$MASTER_LOG"
echo " NOTE: run labels are not seeds; runs are unseeded, as in all historical ablations." | tee -a "$MASTER_LOG"
echo "============================================================" | tee -a "$MASTER_LOG"
