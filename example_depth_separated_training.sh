#!/bin/bash

# Example script for depth-separated sky training
# This script demonstrates how to use the complete pipeline

echo "🚀 Depth-Separated Sky Training Example"
echo "======================================="

# Configuration
MINI_GS_PATH="/nas2/home/yifanzhou/DJI_project/submit/gaussian-splatting-skybox-cubmap-skygs/mini-splatting/ms/outputs/vanke_c2_300"
DATASET_PATH="/nas2/home/yifanzhou/datasets/DJI/vanke/developer_data/perspective_split/camera_2_slice_300_skybox_from_segformer"
OUTPUT_DIR="output/depth_separated_training"
DEPTH_THRESHOLD=50.0
STAGE1_ITERATIONS=10000
STAGE2_ITERATIONS=5000

echo "📁 Mini-gs path: $MINI_GS_PATH"
echo "📁 Dataset path: $DATASET_PATH"
echo "📁 Output directory: $OUTPUT_DIR"
echo "🎯 Depth threshold: ${DEPTH_THRESHOLD}m"
echo "🏗️  Stage 1 iterations: $STAGE1_ITERATIONS"
echo "🌌 Stage 2 iterations: $STAGE2_ITERATIONS"
echo ""

# Step 1: Run complete pipeline
echo "🔍 Running complete pipeline..."
python process_depth_separated_training.py \
    --mini_gs_path "$MINI_GS_PATH" \
    --dataset_path "$DATASET_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --depth_threshold $DEPTH_THRESHOLD \
    --stage1_iterations $STAGE1_ITERATIONS \
    --stage2_iterations $STAGE2_ITERATIONS \
    --iteration 30000

echo ""
echo "✅ Pipeline completed!"
echo "📁 Check results in: $OUTPUT_DIR"

# Alternative: Run individual steps
echo ""
echo "🔧 Alternative: Run individual steps"
echo "===================================="

# Step 1: Only separation
echo "1. Run depth separation only:"
echo "python process_depth_separated_training.py \\"
echo "    --mini_gs_path \"$MINI_GS_PATH\" \\"
echo "    --dataset_path \"$DATASET_PATH\" \\"
echo "    --output_dir \"$OUTPUT_DIR\" \\"
echo "    --depth_threshold $DEPTH_THRESHOLD \\"
echo "    --skip_stage1 --skip_stage2 --skip_rendering"

# Step 2: Only stage 1 training
echo ""
echo "2. Run stage 1 training only:"
echo "python process_depth_separated_training.py \\"
echo "    --mini_gs_path \"$MINI_GS_PATH\" \\"
echo "    --dataset_path \"$DATASET_PATH\" \\"
echo "    --output_dir \"$OUTPUT_DIR\" \\"
echo "    --skip_separation --skip_stage2 --skip_rendering"

# Step 3: Only stage 2 training
echo ""
echo "3. Run stage 2 training only:"
echo "python process_depth_separated_training.py \\"
echo "    --mini_gs_path \"$MINI_GS_PATH\" \\"
echo "    --dataset_path \"$DATASET_PATH\" \\"
echo "    --output_dir \"$OUTPUT_DIR\" \\"
echo "    --skip_separation --skip_stage1 --skip_rendering"

# Step 4: Only rendering
echo ""
echo "4. Run rendering only:"
echo "python process_depth_separated_training.py \\"
echo "    --mini_gs_path \"$MINI_GS_PATH\" \\"
echo "    --dataset_path \"$DATASET_PATH\" \\"
echo "    --output_dir \"$OUTPUT_DIR\" \\"
echo "    --skip_separation --skip_stage1 --skip_stage2"

echo ""
echo "🎯 Custom depth thresholds:"
echo "   --depth_threshold 30.0  # More conservative (less sky)"
echo "   --depth_threshold 70.0  # More aggressive (more sky)"
echo "   --depth_threshold 100.0 # Very aggressive (most sky)"

echo ""
echo "🎯 Custom training iterations:"
echo "   --stage1_iterations 5000   # Faster scene training"
echo "   --stage2_iterations 2000   # Faster sky training"
echo "   --stage1_iterations 20000  # More thorough scene training"
echo "   --stage2_iterations 10000  # More thorough sky training"
