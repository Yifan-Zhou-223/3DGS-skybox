#!/bin/bash

# Example script for staged training: scene first, then sky
# This approach trains scene and sky separately for better results

echo "🚀 Starting Staged Training Pipeline"
echo "====================================="

# Configuration
DATASET_PATH="/path/to/your/dataset"
MODEL_PATH="output/staged_training"
SCENE_ITERATIONS=30000
SKY_ITERATIONS=10000

echo "📁 Dataset: $DATASET_PATH"
echo "📁 Model: $MODEL_PATH"
echo "🔄 Scene iterations: $SCENE_ITERATIONS"
echo "🌌 Sky iterations: $SKY_ITERATIONS"
echo ""

# Stage 1: Train scene only (no skybox, let scene gaussians handle background)
echo "🌅 Stage 1: Training scene without skybox..."
echo "   Note: For sky_gaussian mode, disable skybox to let scene gaussians handle background"
python train.py \
    -s "$DATASET_PATH" \
    -m "$MODEL_PATH/stage1_scene" \
    --enable_skybox \
    --sky_type gaussian \
    --iterations $SCENE_ITERATIONS \
    --test_iterations 7000 15000 25000 \
    --save_iterations 7000 15000 25000 30000

if [ $? -ne 0 ]; then
    echo "❌ Stage 1 failed!"
    exit 1
fi

echo "✅ Stage 1 completed successfully!"
echo ""

# Stage 2: Train sky gaussians only (with frozen scene)
echo "🌌 Stage 2: Training sky gaussians with frozen scene..."
echo "   Note: train_sky.py uses sky_mask for proper data separation"
python train_sky.py \
    -s "$DATASET_PATH" \
    -m "$MODEL_PATH/stage1_scene" \
    --model_path "$MODEL_PATH/stage1_scene" \
    --enable_skybox \
    --sky_type gaussian \
    --skybox_points 100000 \
    --iterations $SKY_ITERATIONS \
    --test_iterations 2000 5000 8000 \
    --save_iterations 2000 5000 8000 10000

if [ $? -ne 0 ]; then
    echo "❌ Stage 2 failed!"
    exit 1
fi

echo "✅ Stage 2 completed successfully!"
echo ""

# Copy final results to combined model
echo "📋 Copying final results..."
mkdir -p "$MODEL_PATH/final"
cp -r "$MODEL_PATH/stage1_scene"/* "$MODEL_PATH/final/"
cp -r "$MODEL_PATH/stage1_scene/skybox" "$MODEL_PATH/final/"

echo "🎉 Staged training completed!"
echo "📁 Final model: $MODEL_PATH/final"
echo "🌌 Sky gaussians: $MODEL_PATH/final/skybox/"
echo ""

# Optional: Render test images
echo "🖼️  Rendering test images..."
python render.py \
    -m "$MODEL_PATH/final" \
    --iteration 30000 \
    --skip_train \
    --skip_test

echo "✨ All done! Check the rendered images in $MODEL_PATH/final/test/ours_30000/renders/"
