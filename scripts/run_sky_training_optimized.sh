#!/bin/bash

# Sky Gaussian Training with Optimized Model
# This script demonstrates how to use the optimized sky gaussian model

echo "🚀 Sky Gaussian Training with Optimized Model"
echo "=============================================="

# Configuration
DATASET_PATH="/nas2/home/yifanzhou/datasets/DJI/skycity/developer_data/perspective_split/camera_6_skymasks_from_segformer"
MODEL_PATH="output/dji_ori/skycity-r2-alpha-skybox-skymask-from-segformer-100k-skygs-updated/camera_6_skymasks_from_segformer"
PORT=6209

echo "📁 Dataset: $DATASET_PATH"
echo "📁 Model: $MODEL_PATH"
echo "🌐 Port: $PORT"
echo ""

# Standard sky gaussian training (original)
echo "📦 Training with Standard Sky Gaussian Model"
echo "--------------------------------------------"
python train_sky.py \
    -s "$DATASET_PATH" \
    -m "$MODEL_PATH" \
    --eval \
    -r 2 \
    --port $PORT \
    --enable_skybox \
    --enable_skymask \
    --sky_type gaussian \
    --iterations 100 \
    --test_iterations 50 100 \
    --save_iterations 50 100

echo ""
echo "🚀 Training with Optimized Sky Gaussian Model"
echo "---------------------------------------------"
python train_sky.py \
    -s "$DATASET_PATH" \
    -m "$MODEL_PATH" \
    --eval \
    -r 2 \
    --port $PORT \
    --enable_skybox \
    --enable_skymask \
    --sky_type gaussian \
    --iterations 100 \
    --test_iterations 50 100 \
    --save_iterations 50 100 \
    --use_optimized_sky \
    --sphere_radius 25.0 \
    --sphere_center 0 0 0

echo ""
echo "🎯 Rendering with Optimized Model"
echo "---------------------------------"
python render.py \
    -m "$MODEL_PATH" \
    --enable_skybox \
    --enable_skymask \
    --sky_type gaussian

echo ""
echo "✅ Training and rendering completed!"
echo "Check the results in: $MODEL_PATH/test/ours_30000/"
