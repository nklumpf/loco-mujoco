#!/usr/bin/env bash
# All 25 alignment conditions from Kobayashi et al. (2014), Clin. Biomech. 29, 47-56:
#   Angle       2, 4, 6 deg   (flexion/extension -> socket_ori Z, abduction/adduction -> socket_ori X)
#   Translation 5, 10, 15 mm  (anterior/posterior -> socket_pos X, lateral/medial -> socket_pos Z)
#   + nominal alignment (all offsets 0)
# Both signs are run for every condition.
#
# Pipeline per condition:
#   1. eval_esr               (simulation -> raw_joint_data.csv)
#   2. despike_run            (-> <run>_despiked_lp10/raw_joint_data.csv)
#   3. analyze_run            (original run)
#   4. analyze_run            (despiked run)
#   5. plot_contact_pistoning (despiked run: contact_times.png, socket_joint.png, plot_data/*.csv)
#
# Nominal alignment = plain timestamp folder: plots/ESR/linear/<DATE>/<TIME>
#
# Usage: ./alignments.sh <date> <time>
# Example: ./alignments.sh 2026-11-21 06-28-35

if [ "$#" -lt 2 ]; then
    echo "Usage: $0 <date> <time>"
    echo "Example: $0 2026-11-21 06-28-35"
    exit 1
fi

DATE="$1"
TIME="$2"

CK="../outputs/$DATE/$TIME/PPOJax_saved.pkl"
N_STEPS=1000
MASS=86.6

BASE="plots/ESR/linear/$DATE"
LOWPASS_HZ="${LOWPASS_HZ:-10}"
DESPIKE_SUFFIX="_despiked_lp${LOWPASS_HZ}"

if [[ ! -f "$CK" ]]; then
    echo "Checkpoint not found: $CK"
    exit 1
fi

SKIP_SIM="${SKIP_SIM:-0}"
SKIP_DESPIKE="${SKIP_DESPIKE:-0}"
NOMINAL_SIM="${NOMINAL_SIM:-0}"
NOMINAL="${NOMINAL:-1}"
PLOT_SOCKET="${PLOT_SOCKET:-1}"

FAILED=()
N_OK=0

# run <name> <folder suffix or ""> <simulate 0/1> [eval_esr args...]
run() {
    local name="$1"
    local folder="$2"
    local simulate="$3"
    shift 3

    local run_path="$BASE/${TIME}"
    [[ -n "$folder" ]] && run_path="${run_path}_${folder}"

    local raw="$run_path/raw_joint_data.csv"
    local dsp_path="${run_path}${DESPIKE_SUFFIX}"
    local dsp_raw="$dsp_path/raw_joint_data.csv"

    echo
    echo "=========================================="
    echo "=== $name ($(date +%H:%M:%S)) ==="
    echo "=========================================="

    # 1) simulation
    # if [[ "$simulate" == "1" && "$SKIP_SIM" != "1" ]]; then
    #     echo "-> eval_esr"
    #     python -m esr_gait.scripts.pipeline.eval_esr --path "$CK" \
    #         --n_steps "$N_STEPS" --body_mass_kg "$MASS" "$@" \
    #         || { echo "ERROR eval_esr: $name"; FAILED+=("$name (eval)"); return; }
    # fi

    if [[ ! -f "$raw" ]]; then
        echo "WARNING: missing raw data for $name"
        echo "Expected: $raw"
        FAILED+=("$name (no raw data)")
        return
    fi

    # 2) despike
    if [[ "$SKIP_DESPIKE" != "1" ]]; then
        echo "-> despike_run"
        python -m esr_gait.scripts.pipeline.despike_run --path "$raw" \
            --lowpass_hz "$LOWPASS_HZ" \
            || { echo "ERROR despike_run: $name"; FAILED+=("$name (despike)"); return; }
    fi

    if [[ ! -f "$dsp_raw" ]]; then
        echo "WARNING: missing despiked data for $name"
        echo "Expected: $dsp_raw"
        FAILED+=("$name (no despiked data)")
        return
    fi

    # 3) analyze original run
    # echo "-> analyze original run"
    # python -m esr_gait.scripts.pipeline.analyze_run --path "$raw" \
    #     || { echo "ERROR analyze (original): $name"; FAILED+=("$name (analyze orig)"); return; }

    # 4) analyze despiked run
    echo "-> analyze despiked run"
    python -m esr_gait.scripts.pipeline.analyze_run --path "$dsp_raw" \
        || { echo "ERROR analyze (despiked): $name"; FAILED+=("$name (analyze despiked)"); return; }

    # 5) contact times + socket joint (pistoning) on the despiked run
    if [[ "$PLOT_SOCKET" == "1" ]]; then
        echo "-> plot_contact_pistoning (despiked)"
        python -m esr_gait.scripts.contact.plot_contact_pistoning \
            --path "$dsp_raw" --body_mass "$MASS" \
            || { echo "ERROR plot_contact_pistoning: $name"; FAILED+=("$name (contact/socket)"); return; }
    fi

    echo "SUCCESS: $name"
    N_OK=$((N_OK + 1))
}

# Nominal alignment (reference for all conditions)
if [[ "$NOMINAL" == "1" ]]; then
    run "nominal" "" "$NOMINAL_SIM"
fi

# Translation: 5, 10, 15 mm
for p in 0.005 0.01 0.015; do
    for s in "" "-"; do
        v="${s}${p}"

        run "pos_x_${v}" "pos${v}_0_ori0_0_0" 1 \
            --socket_pos "${v}" 0

        run "pos_z_${v}" "pos0_${v}_ori0_0_0" 1 \
            --socket_pos 0 "${v}"
    done
done

# Rotation: 2, 4, 6 degrees (in radians)
for a in 0.0349 0.0698 0.1047; do
    for s in "" "-"; do
        v="${s}${a}"

        run "ori_x_${v}" "pos0_0_ori${v}_0_0" 1 \
            --socket_ori "${v}" 0 0

        run "ori_z_${v}" "pos0_0_ori0_0_${v}" 1 \
            --socket_ori 0 0 "${v}"
    done
done

echo
echo "=========================================="
echo "All alignment evaluations finished ($N_OK conditions without errors)."
if [[ ${#FAILED[@]} -gt 0 ]]; then
    echo "Problems in ${#FAILED[@]} step(s):"
    printf '  - %s\n' "${FAILED[@]}"
fi
echo "=========================================="