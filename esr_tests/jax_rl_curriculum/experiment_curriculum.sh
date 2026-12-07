for SEED in 0 1 2; do
    echo "=== Seed $SEED: Stage P1 ==="
    # Create a temporary file to store the script's output
    OUTPUT_FILE=$(mktemp)

    # Run the first script and redirect all its output to the temporary file
    python experiment.py --config-name conf_P1_SACH +experiment.seed=$SEED > "$OUTPUT_FILE"

    # Display the script's full output to the console for you to see all prints
    cat "$OUTPUT_FILE"

    # Extract the CHECKPOINT_PATH from the output file
    SAVE_PATH=$(grep "CHECKPOINT_PATH" "$OUTPUT_FILE" | cut -d: -f2)
    rm "$OUTPUT_FILE"

    # Check if a path was captured
    if [ -z "$SAVE_PATH" ]; then
        echo "Error: Could not determine save path for seed $SEED."
        # Clean up the temporary file
        #rm "$OUTPUT_FILE"
        exit 1
    fi

    echo "=== Seed $SEED: Stage P2 (checkpoint: $SAVE_PATH) ==="
    python experiment.py --config-name conf_P2_SACH \
        +experiment.seed=$SEED \
        checkpoint_path="$SAVE_PATH"
done

# # # Create a temporary file to store the script's output
# OUTPUT_FILE=$(mktemp)

# # # Run the first script and redirect all its output to the temporary file
# python experiment.py --config-name conf_P1 > "$OUTPUT_FILE"

# # Display the script's full output to the console for you to see all prints
# cat "$OUTPUT_FILE"

# # Extract the CHECKPOINT_PATH from the output file
# SAVE_PATH=$(grep "CHECKPOINT_PATH" "$OUTPUT_FILE" | cut -d: -f2)

# # Check if a path was captured
# if [ -z "$SAVE_PATH" ]; then
#     echo "Error: Could not determine save path from the first script."
#     # Clean up the temporary file
#     rm "$OUTPUT_FILE"
#     exit 1
# fi

# echo "Captured save path: $SAVE_PATH"

# # Clean up the temporary file
# rm "$OUTPUT_FILE"


# python experiment.py --config-name conf_P2 checkpoint_path="$SAVE_PATH"

# # python experiment.py --config-name conf_P2 checkpoint_path="/home/naomiklumpf/loco-mujoco/esr_tests/jax_rl_curriculum/outputs/2026-10-27/07-14-55/PPOJax_saved.pkl"