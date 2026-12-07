# #!/bin/bash
# #
# # run_all.sh - standard pipeline for several runs (e.g. seeds) of one experiment
# #
# # Usage (from the "evaluation" folder, so that plots/ and ../outputs/ resolve):
# #   bash esr_gait/scripts/pipeline/run_all.sh runs.txt
# #   FORCE=1 bash esr_gait/scripts/pipeline/run_all.sh runs.txt    # redo all steps even if outputs exist
# #
# # Input: runs.txt with one run per line: <run id> [label]
# #   e.g.  ESR/nonlinear/2026-10-30/20-30-19 Seed1
# #   (a leading "plots/" is allowed and removed; "#" lines and empty lines are skipped)
# #
# # For every run:
# #   1. eval_esr      evaluate ../outputs/<date>/<time>/PPOJax_saved.pkl -> plots/<run id>/raw_joint_data.csv
# #   2. despike_run   remove spikes + low-pass (10 Hz, GRF 20 Hz)      -> plots/<run id>_despiked_lp10/
# #   3. analyze_run   analysis of the original and of the despiked run
# #
# # Steps whose output already exists are skipped (eval_esr: raw_joint_data.csv, despike_run: despiked
# # raw_joint_data.csv, analyze_run: only if ANALYZE_OUTPUT below names a file that analyze_run writes,
# # otherwise analyze_run always runs). No marker files are created. FORCE=1 redoes everything.
# # Note: after an aborted eval_esr (incomplete raw_joint_data.csv) delete the file or use FORCE=1.
# #
# # After all runs:
# #   aggregate_run over all original runs     -> plots/aggregate/<runs file name>
# #   aggregate_run over all despiked runs     -> plots/aggregate/<runs file name>_despiked
# #
# # The run lists needed by aggregate_run are created in a temporary folder
# # and deleted automatically at the end (also on error or abort).
# #
# # set -e: the script stops at the first error.

# set -e

# FORCE="${FORCE:-0}"

# # File (relative to the run folder) that analyze_run writes at the end, e.g. "summary_metrics.csv".
# # If set, analyze_run is skipped when this file exists. Empty = analyze_run always runs.
# ANALYZE_OUTPUT=""

# # true if the run folder $1 is already analyzed
# already_analyzed() {
#     [ "$FORCE" != "1" ] && [ -n "$ANALYZE_OUTPUT" ] && [ -f "$1/$ANALYZE_OUTPUT" ]
# }

# # Input file
# RUNS_FILE="$1"

# if [ -z "$RUNS_FILE" ]; then
#     echo "Usage: $0 <runs_file>"
#     exit 1
# fi

# BASE_NAME=$(basename "$RUNS_FILE" .txt)

# # Temporary run lists for aggregate_run, removed automatically on exit
# TMP_DIR=$(mktemp -d)
# trap 'rm -rf "$TMP_DIR"' EXIT

# AGG_RUNS_FILE="$TMP_DIR/runs_plots.txt"
# AGG_DESPIKED_RUNS_FILE="$TMP_DIR/runs_despiked_plots.txt"
# > "$AGG_RUNS_FILE"
# > "$AGG_DESPIKED_RUNS_FILE"

# # Read the runs file on file descriptor 3, so that the python calls
# # below cannot accidentally swallow the remaining lines via stdin
# while read -r RUN_ID LABEL <&3 || [ -n "$RUN_ID" ]; do

#     # Skip empty lines and comments
#     [[ -z "$RUN_ID" || "$RUN_ID" == \#* ]] && continue

#     # Accept IDs with or without leading "plots/" in the runs file
#     RUN_ID="${RUN_ID#plots/}"
#     SUBTYPE=$(echo "$RUN_ID" | cut -d'/' -f1)       # ESR or SACH

#     # ESR/<model_type>/<date>/<time>  vs.  SACH/<date>/<time>
#     if [ "$SUBTYPE" = "ESR" ]; then
#         RUN_TIMESTAMP=$(echo "$RUN_ID" | cut -d'/' -f3-)
#     else
#         RUN_TIMESTAMP=$(echo "$RUN_ID" | cut -d'/' -f2-)
#     fi

#     # Plot directory
#     RUN_PATH="plots/$RUN_ID"

#     # PPO checkpoint
#     PPO_PATH="../outputs/$RUN_TIMESTAMP/PPOJax_saved.pkl"

#     # Despiked path (created by despike_run)
#     DESPIKED_PATH="${RUN_PATH}_despiked_lp10"

#     echo ""
#     echo "=========================================="
#     echo "Processing: $RUN_PATH"
#     echo "PPO file:   $PPO_PATH"
#     echo "=========================================="

#     # --- 1. eval_esr (skipped if raw_joint_data.csv already exists) ---
#     if [ "$FORCE" != "1" ] && [ -f "$RUN_PATH/raw_joint_data.csv" ]; then
#         echo "-> eval_esr: skipped (raw_joint_data.csv exists)"
#     else
#         echo "-> eval_esr"
#         python -m esr_gait.scripts.pipeline.eval_esr \
#             --path "$PPO_PATH"
#     fi

#     # --- 2. despike_run (skipped if the despiked run already exists) ---
#     if [ "$FORCE" != "1" ] && [ -f "$DESPIKED_PATH/raw_joint_data.csv" ]; then
#         echo "-> despike_run: skipped (despiked run exists)"
#     else
#         echo "-> despike_run"
#         python -m esr_gait.scripts.pipeline.despike_run \
#             --path "$RUN_PATH/raw_joint_data.csv" \
#             --lowpass_hz 10 \
#             --grf_lowpass_hz 20
#     fi

#     # --- 3. analyze_run (skipped if ANALYZE_OUTPUT exists, see top) ---
#     if already_analyzed "$RUN_PATH"; then
#         echo "-> analyze original run: skipped (output exists)"
#     else
#         echo "-> analyze original run"
#         python -m esr_gait.scripts.pipeline.analyze_run \
#             --path "$RUN_PATH/raw_joint_data.csv"
#     fi

#     if already_analyzed "$DESPIKED_PATH"; then
#         echo "-> analyze despiked run: skipped (output exists)"
#     else
#         echo "-> analyze despiked run"
#         python -m esr_gait.scripts.pipeline.analyze_run \
#             --path "$DESPIKED_PATH/raw_joint_data.csv"
#     fi

#     # Collect runs (with plots/ prefix and label) for aggregate_run
#     echo "$RUN_PATH $LABEL"          >> "$AGG_RUNS_FILE"
#     echo "$DESPIKED_PATH $LABEL"     >> "$AGG_DESPIKED_RUNS_FILE"

# done 3< "$RUNS_FILE"

# echo ""
# echo "=========================================="
# echo "Running aggregate_run (original)"
# echo "=========================================="

# python -m esr_gait.scripts.pipeline.aggregate_run \
#     --name "$BASE_NAME" \
#     --runs_file "$AGG_RUNS_FILE"

# echo ""
# echo "=========================================="
# echo "Running aggregate_run (despiked)"
# echo "=========================================="

# python -m esr_gait.scripts.pipeline.aggregate_run \
#     --name "${BASE_NAME}_despiked" \
#     --runs_file "$AGG_DESPIKED_RUNS_FILE"

# echo ""
# echo "Done."


# TODO: NEW
#!/bin/bash
#
# run_all.sh - standard pipeline for several runs (e.g. seeds) of one experiment
#
# Usage (from the "evaluation" folder, so that plots/ and ../outputs/ resolve):
#   bash esr_gait/scripts/pipeline/run_all.sh runs.txt
#   FORCE=1 bash esr_gait/scripts/pipeline/run_all.sh runs.txt    # redo all steps even if outputs exist
#
# Input: runs.txt with one run per line: <run id> [label]
#   e.g.  ESR/linear/2026-10-30/20-30-19 Seed1      (ESR/<model_type>/<date>/<time>)
#         SACH/2026-12-05/10-43-47 Seed1            (SACH/<date>/<time>)
#   (a leading "plots/" is allowed and removed; "#" lines and empty lines are skipped)
#   Do not mix ESR and SACH runs in one file.
#
# For every run:
#   1. eval_esr               evaluate ../outputs/<date>/<time>/PPOJax_saved.pkl -> plots/<run id>/raw_joint_data.csv
#   2. despike_run            remove spikes + low-pass (10 Hz, GRF 20 Hz)        -> plots/<run id>_despiked_lp10/
#   3. analyze_run            analysis of the original and of the despiked run
#   4. plot_contact_pistoning contact times + socket joint of the despiked run (plots + plot_data/*.csv)
#
# Steps whose output already exists are skipped (FORCE=1 redoes everything).
# Note: after an aborted eval_esr (incomplete raw_joint_data.csv) delete the file or use FORCE=1.
#
# After all runs:
#   aggregate_run over all original runs  -> plots/aggregate/<runs file name>
#   aggregate_run over all despiked runs  -> plots/aggregate/<runs file name>_despiked
#                                            (incl. socket joint and contact times)
#
# The run lists needed by aggregate_run are created in a temporary folder
# and deleted automatically at the end (also on error or abort).
# set -e: the script stops at the first error (except plot_contact_pistoning, which only warns).

set -e

FORCE="${FORCE:-0}"
LOWPASS_HZ=10
GRF_LOWPASS_HZ=20

# File (relative to the run folder) that analyze_run writes; if it exists, analyze_run is skipped
ANALYZE_OUTPUT="literature_comparison_metrics.csv"

# true if the run folder $1 is already analyzed
already_analyzed() {
    [ "$FORCE" != "1" ] && [ -n "$ANALYZE_OUTPUT" ] && [ -f "$1/$ANALYZE_OUTPUT" ]
}

RUNS_FILE="$1"
if [ -z "$RUNS_FILE" ]; then
    echo "Usage: $0 <runs_file>"
    exit 1
fi

BASE_NAME=$(basename "$RUNS_FILE" .txt)

# Temporary run lists for aggregate_run, removed automatically on exit
TMP_DIR=$(mktemp -d)
trap 'rm -rf "$TMP_DIR"' EXIT

AGG_RUNS_FILE="$TMP_DIR/runs_plots.txt"
AGG_DESPIKED_RUNS_FILE="$TMP_DIR/runs_despiked_plots.txt"
> "$AGG_RUNS_FILE"
> "$AGG_DESPIKED_RUNS_FILE"

# Read the runs file on file descriptor 3, so that the python calls
# below cannot accidentally swallow the remaining lines via stdin
while read -r RUN_ID LABEL <&3 || [ -n "$RUN_ID" ]; do

    # Skip empty lines and comments
    [[ -z "$RUN_ID" || "$RUN_ID" == \#* ]] && continue

    # Accept IDs with or without leading "plots/" in the runs file
    RUN_ID="${RUN_ID#plots/}"
    SUBTYPE=$(echo "$RUN_ID" | cut -d'/' -f1)       # ESR or SACH

    # ESR/<model_type>/<date>/<time>  vs.  SACH/<date>/<time>
    if [ "$SUBTYPE" = "ESR" ]; then
        RUN_TIMESTAMP=$(echo "$RUN_ID" | cut -d'/' -f3-)
    else
        RUN_TIMESTAMP=$(echo "$RUN_ID" | cut -d'/' -f2-)
    fi

    RUN_PATH="plots/$RUN_ID"
    PPO_PATH="../outputs/$RUN_TIMESTAMP/PPOJax_saved.pkl"
    DESPIKED_PATH="${RUN_PATH}_despiked_lp${LOWPASS_HZ}"

    echo ""
    echo "=========================================="
    echo "Processing: $RUN_PATH"
    echo "PPO file:   $PPO_PATH"
    echo "=========================================="

    # --- 1. eval_esr (skipped if raw_joint_data.csv already exists) ---
    if [ "$FORCE" != "1" ] && [ -f "$RUN_PATH/raw_joint_data.csv" ]; then
        echo "-> eval_esr: skipped (raw_joint_data.csv exists)"
    else
        echo "-> eval_esr"
        python -m esr_gait.scripts.pipeline.eval_esr --path "$PPO_PATH"
    fi

    # --- 2. despike_run (skipped if the despiked run already exists) ---
    if [ "$FORCE" != "1" ] && [ -f "$DESPIKED_PATH/raw_joint_data.csv" ]; then
        echo "-> despike_run: skipped (despiked run exists)"
    else
        echo "-> despike_run"
        python -m esr_gait.scripts.pipeline.despike_run \
            --path "$RUN_PATH/raw_joint_data.csv" \
            --lowpass_hz "$LOWPASS_HZ" \
            --grf_lowpass_hz "$GRF_LOWPASS_HZ"
    fi

    # --- 3. analyze_run (original + despiked) ---
    if already_analyzed "$RUN_PATH"; then
        echo "-> analyze original run: skipped (output exists)"
    else
        echo "-> analyze original run"
        python -m esr_gait.scripts.pipeline.analyze_run \
            --path "$RUN_PATH/raw_joint_data.csv"
    fi

    if already_analyzed "$DESPIKED_PATH"; then
        echo "-> analyze despiked run: skipped (output exists)"
    else
        echo "-> analyze despiked run"
        python -m esr_gait.scripts.pipeline.analyze_run \
            --path "$DESPIKED_PATH/raw_joint_data.csv"
    fi

    # --- 4. contact times + socket joint (original + despiked run) ---
    if [ "$FORCE" != "1" ] && [ -f "$RUN_PATH/contact_socket_data/socket_joint_limits.csv" ]; then
        echo "-> original plot_contact_pistoning: skipped (output exists)"
    else
        echo "-> original plot_contact_pistoning"
        python -m esr_gait.scripts.contact.plot_contact_pistoning \
            --path "$RUN_PATH/raw_joint_data.csv" \
            || echo "WARNING: plot_contact_pistoning failed for $RUN_PATH (continuing)"
    fi

    if [ "$FORCE" != "1" ] && [ -f "$DESPIKED_PATH/contact_socket_data/socket_joint_limits.csv" ]; then
        echo "-> despiked plot_contact_pistoning: skipped (output exists)"
    else
        echo "-> despiked plot_contact_pistoning"
        python -m esr_gait.scripts.contact.plot_contact_pistoning \
            --path "$DESPIKED_PATH/raw_joint_data.csv" \
            || echo "WARNING: plot_contact_pistoning failed for $RUN_PATH (continuing)"
    fi



    # Collect runs (with plots/ prefix and label) for aggregate_run
    echo "$RUN_PATH $LABEL"          >> "$AGG_RUNS_FILE"
    echo "$DESPIKED_PATH $LABEL"     >> "$AGG_DESPIKED_RUNS_FILE"

done 3< "$RUNS_FILE"

echo ""
echo "=========================================="
echo "Running aggregate_run (original)"
echo "=========================================="

python -m esr_gait.scripts.pipeline.aggregate_run \
    --name "$BASE_NAME" \
    --runs_file "$AGG_RUNS_FILE"

echo ""
echo "=========================================="
echo "Running aggregate_run (despiked)"
echo "=========================================="

python -m esr_gait.scripts.pipeline.aggregate_run \
    --name "${BASE_NAME}_despiked" \
    --runs_file "$AGG_DESPIKED_RUNS_FILE"

echo ""
echo "Done."