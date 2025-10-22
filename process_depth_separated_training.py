#!/usr/bin/env python3
"""
Complete pipeline for depth-based sky separation and two-stage training
This script processes mini-gs output, separates sky and scene components,
and performs two-stage training with the separated components.
"""

import os
import sys
import argparse
import subprocess
from pathlib import Path
from utils.depth_sky_separation import DepthSkySeparator

def run_depth_separation(mini_gs_path, output_dir, depth_threshold=50.0, iteration=30000):
    """
    Run depth-based sky separation
    
    Args:
        mini_gs_path: Path to mini-gs output directory
        output_dir: Output directory for separated components
        depth_threshold: Depth threshold for sky identification
        iteration: Iteration number to use from mini-gs output
        
    Returns:
        Path to separation output directory
    """
    print("🔍 Step 1: Depth-based Sky Separation")
    print("=" * 50)
    
    # Create separator
    separator = DepthSkySeparator(
        depth_threshold=depth_threshold,
        sky_ratio_threshold=0.8,
        device="cuda"
    )
    
    # Process mini-gs output
    scene_gaussians, sky_gaussians, sky_masks = separator.process_mini_gs_output(
        mini_gs_path,
        output_dir,
        iteration
    )
    
    print(f"✅ Separation completed! Results saved to {output_dir}")
    return output_dir

def run_stage1_training(separation_dir, dataset_path, model_path, iterations=10000):
    """
    Run Stage 1: Scene Gaussian training
    
    Args:
        separation_dir: Directory containing separated components
        dataset_path: Path to dataset
        model_path: Path to save model
        iterations: Number of training iterations
        
    Returns:
        Path to trained model
    """
    print("🏗️  Step 2: Stage 1 - Scene Gaussian Training")
    print("=" * 50)
    
    # Create command
    cmd = [
        "python", "train_depth_separated_sky.py",
        "-s", dataset_path,
        "-m", model_path,
        "--separation_dir", separation_dir,
        "--stage1_iterations", str(iterations),
        "--stage2_iterations", "0",  # Skip stage 2 for now
        "--test_iterations", str(iterations // 2), str(iterations),
        "--save_iterations", str(iterations // 2), str(iterations),
        "--enable_skybox",
        "--enable_skymask",
        "--sky_type", "gaussian",
        "--skybox_points", "50000"
    ]
    
    print(f"Running command: {' '.join(cmd)}")
    
    # Run training
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"❌ Stage 1 training failed!")
        print(f"Error: {result.stderr}")
        return None
    
    print(f"✅ Stage 1 training completed! Model saved to {model_path}")
    return model_path

def run_stage2_training(separation_dir, dataset_path, model_path, iterations=5000):
    """
    Run Stage 2: Sky Gaussian training
    
    Args:
        separation_dir: Directory containing separated components
        dataset_path: Path to dataset
        model_path: Path to trained model from stage 1
        iterations: Number of training iterations
        
    Returns:
        Path to final model
    """
    print("🌌 Step 3: Stage 2 - Sky Gaussian Training")
    print("=" * 50)
    
    # Create command
    cmd = [
        "python", "train_depth_separated_sky.py",
        "-s", dataset_path,
        "-m", model_path,
        "--separation_dir", separation_dir,
        "--stage1_iterations", "0",  # Skip stage 1
        "--stage2_iterations", str(iterations),
        "--test_iterations", str(iterations // 2), str(iterations),
        "--save_iterations", str(iterations // 2), str(iterations),
        "--enable_skybox",
        "--enable_skymask",
        "--sky_type", "gaussian",
        "--skybox_points", "50000",
        "--sky_densify_grad_threshold", "0.0002",
        "--sky_densify_max_ratio", "0.01"
    ]
    
    print(f"Running command: {' '.join(cmd)}")
    
    # Run training
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"❌ Stage 2 training failed!")
        print(f"Error: {result.stderr}")
        return None
    
    print(f"✅ Stage 2 training completed! Final model saved to {model_path}")
    return model_path

def run_rendering(model_path, dataset_path):
    """
    Run rendering with the trained model
    
    Args:
        model_path: Path to trained model
        dataset_path: Path to dataset
    """
    print("🎨 Step 4: Rendering Results")
    print("=" * 50)
    
    # Create command
    cmd = [
        "python", "render.py",
        "-m", model_path,
        "-s", dataset_path,
        "--enable_skybox",
        "--enable_skymask",
        "--sky_type", "gaussian"
    ]
    
    print(f"Running command: {' '.join(cmd)}")
    
    # Run rendering
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"❌ Rendering failed!")
        print(f"Error: {result.stderr}")
        return False
    
    print(f"✅ Rendering completed! Results saved to {model_path}/test/ours_30000/")
    return True

def main():
    parser = argparse.ArgumentParser(description="Complete depth-separated training pipeline")
    parser.add_argument("--mini_gs_path", type=str, required=True,
                       help="Path to mini-gs output directory")
    parser.add_argument("--dataset_path", type=str, required=True,
                       help="Path to dataset")
    parser.add_argument("--output_dir", type=str, required=True,
                       help="Output directory for all results")
    parser.add_argument("--depth_threshold", type=float, default=50.0,
                       help="Depth threshold for sky identification (meters)")
    parser.add_argument("--stage1_iterations", type=int, default=10000,
                       help="Iterations for scene training stage")
    parser.add_argument("--stage2_iterations", type=int, default=5000,
                       help="Iterations for sky training stage")
    parser.add_argument("--iteration", type=int, default=30000,
                       help="Iteration number to use from mini-gs output")
    parser.add_argument("--skip_separation", action="store_true",
                       help="Skip separation step (use existing separated components)")
    parser.add_argument("--skip_stage1", action="store_true",
                       help="Skip stage 1 training")
    parser.add_argument("--skip_stage2", action="store_true",
                       help="Skip stage 2 training")
    parser.add_argument("--skip_rendering", action="store_true",
                       help="Skip rendering step")
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Define paths
    separation_dir = os.path.join(args.output_dir, "separated_components")
    stage1_model_path = os.path.join(args.output_dir, "stage1_scene")
    stage2_model_path = os.path.join(args.output_dir, "stage2_sky")
    
    print("🚀 Starting Depth-Separated Training Pipeline")
    print("=" * 60)
    print(f"📁 Mini-gs path: {args.mini_gs_path}")
    print(f"📁 Dataset path: {args.dataset_path}")
    print(f"📁 Output directory: {args.output_dir}")
    print(f"🎯 Depth threshold: {args.depth_threshold}m")
    print(f"🏗️  Stage 1 iterations: {args.stage1_iterations}")
    print(f"🌌 Stage 2 iterations: {args.stage2_iterations}")
    print("=" * 60)
    
    # Step 1: Depth-based sky separation
    if not args.skip_separation:
        separation_dir = run_depth_separation(
            args.mini_gs_path,
            separation_dir,
            args.depth_threshold,
            args.iteration
        )
        if separation_dir is None:
            print("❌ Separation failed, exiting...")
            return
    else:
        print("⏭️  Skipping separation step")
    
    # Step 2: Stage 1 - Scene Gaussian training
    if not args.skip_stage1:
        stage1_model_path = run_stage1_training(
            separation_dir,
            args.dataset_path,
            stage1_model_path,
            args.stage1_iterations
        )
        if stage1_model_path is None:
            print("❌ Stage 1 training failed, exiting...")
            return
    else:
        print("⏭️  Skipping stage 1 training")
    
    # Step 3: Stage 2 - Sky Gaussian training
    if not args.skip_stage2:
        stage2_model_path = run_stage2_training(
            separation_dir,
            args.dataset_path,
            stage2_model_path,
            args.stage2_iterations
        )
        if stage2_model_path is None:
            print("❌ Stage 2 training failed, exiting...")
            return
    else:
        print("⏭️  Skipping stage 2 training")
    
    # Step 4: Rendering
    if not args.skip_rendering:
        success = run_rendering(stage2_model_path, args.dataset_path)
        if not success:
            print("❌ Rendering failed")
            return
    else:
        print("⏭️  Skipping rendering step")
    
    print("\n🎉 Pipeline completed successfully!")
    print("=" * 60)
    print(f"📁 Separation results: {separation_dir}")
    print(f"📁 Stage 1 model: {stage1_model_path}")
    print(f"📁 Stage 2 model: {stage2_model_path}")
    print(f"🎨 Rendered results: {stage2_model_path}/test/ours_30000/")
    print("=" * 60)

if __name__ == "__main__":
    main()
