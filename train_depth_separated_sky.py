#!/usr/bin/env python3
"""
Two-stage training with depth-separated sky and scene Gaussians
Stage 1: Train scene Gaussians (loaded from separated scene model)
Stage 2: Train sky Gaussians using SkyGaussianModelOptimized
"""

"""
This script still have some problems.
"""

import os
import torch
import json
import numpy as np
from pathlib import Path
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, OptimizationParams, get_combined_args
from scene import Scene, GaussianModel
from scene.sky_gaussian_model_optimized import SkyGaussianModelOptimized
from gaussian_renderer import render
from utils.loss_utils import l1_loss, ssim
from utils.image_utils import psnr
from utils.depth_sky_separation import DepthSkySeparator
from train import prepare_output_and_logger, training_report
from utils.general_utils import safe_state
from tqdm import tqdm
import time

def load_separated_components(separation_dir):
    """
    Load separated scene and sky components
    
    Args:
        separation_dir: Directory containing separated components
        
    Returns:
        Tuple of (scene_gaussians, sky_masks, metadata)
    """
    print(f"📦 Loading separated components from {separation_dir}")
    
    # Load metadata
    metadata_file = os.path.join(separation_dir, "separation_metadata.json")
    with open(metadata_file, 'r') as f:
        metadata = json.load(f)
    
    # Load scene Gaussians
    scene_ply_path = os.path.join(separation_dir, "scene_gaussians.ply")
    scene_gaussians = load_gaussians_from_ply(scene_ply_path)
    
    # Load sky masks
    sky_masks = {}
    mask_dir = os.path.join(separation_dir, "sky_masks")
    mask_metadata_file = os.path.join(mask_dir, "sky_mask_metadata.json")
    
    if os.path.exists(mask_metadata_file):
        with open(mask_metadata_file, 'r') as f:
            mask_metadata = json.load(f)
        
        for image_name in mask_metadata['image_names']:
            mask_path = os.path.join(mask_dir, f"{image_name}_sky_mask.npy")
            if os.path.exists(mask_path):
                sky_masks[image_name] = np.load(mask_path)
    
    print(f"✅ Loaded components:")
    print(f"   - Scene Gaussians: {scene_gaussians.get_xyz.shape[0]}")
    print(f"   - Sky masks: {len(sky_masks)}")
    print(f"   - Depth threshold: {metadata['depth_threshold']}")
    
    return scene_gaussians, sky_masks, metadata

def load_gaussians_from_ply(ply_path):
    """
    Load Gaussian model from PLY file
    
    Args:
        ply_path: Path to PLY file
        
    Returns:
        GaussianModel instance
    """
    from plyfile import PlyData
    
    print(f"📦 Loading Gaussians from {ply_path}")
    
    # Create Gaussian model
    gaussians = GaussianModel(sh_degree=3)
    
    # Load PLY data
    plydata = PlyData.read(ply_path)
    vertices = plydata['vertex']
    
    # Get the actual data array
    if hasattr(vertices, 'data'):
        vertices_data = vertices.data
    else:
        vertices_data = vertices
    
    # Extract data
    xyz = np.stack((np.asarray(vertices_data["x"]),
                   np.asarray(vertices_data["y"]),
                   np.asarray(vertices_data["z"])), axis=1)
    
    # Handle different PLY formats - check if we have separate fields
    field_names = vertices_data.dtype.names
    if "f_dc_0" in field_names:
        # Separate format (f_dc_0, f_dc_1, f_dc_2, etc.)
        features_dc = np.stack((np.asarray(vertices_data["f_dc_0"]),
                              np.asarray(vertices_data["f_dc_1"]),
                              np.asarray(vertices_data["f_dc_2"])), axis=1).reshape(-1, 1, 3)
        
        # Handle f_rest features - get all f_rest fields
        f_rest_fields = [f for f in field_names if f.startswith("f_rest_")]
        f_rest_fields.sort()  # Sort to ensure correct order
        
        if len(f_rest_fields) >= 9:  # We need 9 fields for 3x3 matrix
            features_rest = np.stack([np.asarray(vertices_data[f]) for f in f_rest_fields[:9]], axis=1).reshape(-1, 3, 3)
        else:
            # Fallback: create zero features
            print(f"⚠️  Warning: Only {len(f_rest_fields)} f_rest fields found, expected 9. Using zero features.")
            features_rest = np.zeros((xyz.shape[0], 3, 3))
    else:
        # Standard format (if it exists)
        features_dc = np.asarray(vertices_data["f_dc"]).reshape(-1, 1, 3)
        features_rest = np.asarray(vertices_data["f_rest"]).reshape(-1, 3, 3)
    
    opacities = np.asarray(vertices_data["opacity"]).reshape(-1, 1)
    
    # Handle scales
    if "scale_0" in field_names:
        scales = np.stack((np.asarray(vertices_data["scale_0"]),
                          np.asarray(vertices_data["scale_1"]),
                          np.asarray(vertices_data["scale_2"])), axis=1)
    else:
        scales = np.ones((xyz.shape[0], 3))
    
    # Handle rotations
    if "rot_0" in field_names:
        rotations = np.stack((np.asarray(vertices_data["rot_0"]),
                             np.asarray(vertices_data["rot_1"]),
                             np.asarray(vertices_data["rot_2"]),
                             np.asarray(vertices_data["rot_3"])), axis=1)
    else:
        # Default identity quaternions
        rotations = np.zeros((xyz.shape[0], 4))
        rotations[:, 0] = 1  # w component
    
    # Set parameters
    gaussians._xyz = torch.nn.Parameter(torch.tensor(xyz, dtype=torch.float, device="cuda").requires_grad_(True))
    gaussians._features_dc = torch.nn.Parameter(torch.tensor(features_dc, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
    gaussians._features_rest = torch.nn.Parameter(torch.tensor(features_rest, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
    gaussians._opacity = torch.nn.Parameter(torch.tensor(opacities, dtype=torch.float, device="cuda").requires_grad_(True))
    gaussians._scaling = torch.nn.Parameter(torch.tensor(scales, dtype=torch.float, device="cuda").requires_grad_(True))
    gaussians._rotation = torch.nn.Parameter(torch.tensor(rotations, dtype=torch.float, device="cuda").requires_grad_(True))
    
    # Initialize other attributes
    gaussians.max_radii2D = torch.zeros((gaussians.get_xyz.shape[0]), device="cuda")
    gaussians.xyz_gradient_accum = torch.zeros((gaussians.get_xyz.shape[0], 1), device="cuda")
    gaussians.denom = torch.zeros((gaussians.get_xyz.shape[0], 1), device="cuda")
    
    return gaussians

def add_sky_masks_to_cameras(scene, sky_masks):
    """
    Add sky masks to camera objects
    
    Args:
        scene: Scene object
        sky_masks: Dictionary of sky masks
    """
    print("🎯 Adding sky masks to cameras...")
    
    train_cameras = scene.getTrainCameras()
    test_cameras = scene.getTestCameras()
    
    for camera in train_cameras + test_cameras:
        if hasattr(camera, 'image_name') and camera.image_name in sky_masks:
            if not hasattr(camera, 'guidance'):
                camera.guidance = {}
            camera.guidance['sky_mask'] = sky_masks[camera.image_name]
            print(f"   - Added sky mask to {camera.image_name}")

def train_scene_stage(dataset, opt, pipe, scene_gaussians, sky_masks, testing_iterations, saving_iterations):
    """
    Stage 1: Train scene Gaussians with sky masks for loss calculation
    
    Args:
        dataset: Dataset
        opt: Optimization parameters
        pipe: Pipeline parameters
        scene_gaussians: Pre-loaded scene Gaussians
        sky_masks: Sky masks for loss calculation
        testing_iterations: Testing iterations
        saving_iterations: Saving iterations
        
    Returns:
        Trained scene Gaussians
    """
    print("🏗️  Stage 1: Training Scene Gaussians")
    print("=" * 50)
    
    # Create scene
    scene = Scene(dataset, scene_gaussians)
    
    # Add sky masks to cameras
    add_sky_masks_to_cameras(scene, sky_masks)
    
    # Setup training
    scene_gaussians.training_setup(opt)
    
    # Training parameters
    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    
    # Training loop
    viewpoint_stack = scene.getTrainCameras().copy()
    viewpoint_indices = list(range(len(viewpoint_stack)))
    
    progress_bar = tqdm(range(opt.iterations), desc="Scene Training")
    
    for iteration in range(1, opt.iterations + 1):
        # Update learning rate
        scene_gaussians.update_learning_rate(iteration)
        
        # Pick random camera
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
            viewpoint_indices = list(range(len(viewpoint_stack)))
        
        from random import randint
        rand_idx = randint(0, len(viewpoint_indices) - 1)
        viewpoint_cam = viewpoint_stack.pop(rand_idx)
        vind = viewpoint_indices.pop(rand_idx)
        
        # Render
        render_pkg = render(viewpoint_cam, scene_gaussians, pipe, background, 
                          use_trained_exp=dataset.train_test_exp, 
                          separate_sh=False, 
                          sky_renderer=None, 
                          is_training=True, 
                          debug_sky_mask=True, 
                          model_path=scene.model_path, 
                          iter=iteration)
        
        image, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]
        
        # Loss calculation with sky mask
        gt_image = viewpoint_cam.original_image.cuda()
        
        if hasattr(viewpoint_cam, 'guidance') and 'sky_mask' in viewpoint_cam.guidance:
            sky_mask = viewpoint_cam.guidance['sky_mask']
            if sky_mask is not None:
                if not isinstance(sky_mask, torch.Tensor):
                    sky_mask = torch.from_numpy(sky_mask).to("cuda")
                sky_mask = sky_mask.bool()
                
                # Resize sky_mask to match image size
                if sky_mask.shape != image.shape[1:]:
                    sky_mask = torch.nn.functional.interpolate(
                        sky_mask.unsqueeze(0).unsqueeze(0).float(), 
                        size=image.shape[1:], 
                        mode='nearest'
                    ).squeeze(0).squeeze(0).bool()
                
                # Only compute loss on non-sky regions
                non_sky_mask = ~sky_mask
                if non_sky_mask.any():
                    image_masked = image * non_sky_mask.unsqueeze(0).float()
                    gt_image_masked = gt_image * non_sky_mask.unsqueeze(0).float()
                    Ll1 = l1_loss(image_masked, gt_image_masked)
                    ssim_value = ssim(image_masked, gt_image_masked)
                else:
                    Ll1 = torch.tensor(0.0, device=image.device)
                    ssim_value = torch.tensor(1.0, device=image.device)
            else:
                Ll1 = l1_loss(image, gt_image)
                ssim_value = ssim(image, gt_image)
        else:
            Ll1 = l1_loss(image, gt_image)
            ssim_value = ssim(image, gt_image)
        
        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_value)
        
        # Backward pass
        loss.backward()
        
        # Update progress
        if iteration % 10 == 0:
            progress_bar.set_postfix({"Loss": f"{loss.item():.6f}"})
            progress_bar.update(10)
        
        # Densification
        if iteration < opt.densify_until_iter:
            scene_gaussians.max_radii2D[visibility_filter] = torch.max(scene_gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
            scene_gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)
            
            if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                scene_gaussians.densify_and_prune(opt.densify_grad_threshold, 0.005, scene.cameras_extent, size_threshold, radii)
            
            if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                scene_gaussians.reset_opacity()
        
        # Optimizer step
        if iteration < opt.iterations:
            scene_gaussians.exposure_optimizer.step()
            scene_gaussians.exposure_optimizer.zero_grad(set_to_none=True)
            scene_gaussians.optimizer.step()
            scene_gaussians.optimizer.zero_grad(set_to_none=True)
        
        # Save checkpoints
        if iteration in saving_iterations:
            print(f"\n[ITER {iteration}] Saving Scene Gaussians")
            scene.save(iteration)
    
    progress_bar.close()
    print("✅ Scene training completed!")
    return scene_gaussians

def train_sky_stage(dataset, opt, pipe, scene_gaussians, sky_masks, testing_iterations, saving_iterations):
    """
    Stage 2: Train sky Gaussians using SkyGaussianModelOptimized
    
    Args:
        dataset: Dataset
        opt: Optimization parameters
        pipe: Pipeline parameters
        scene_gaussians: Trained scene Gaussians
        sky_masks: Sky masks
        testing_iterations: Testing iterations
        saving_iterations: Saving iterations
        
    Returns:
        Trained sky Gaussians
    """
    print("🌌 Stage 2: Training Sky Gaussians")
    print("=" * 50)
    
    # Create scene
    scene = Scene(dataset, scene_gaussians)
    
    # Add sky masks to cameras
    add_sky_masks_to_cameras(scene, sky_masks)
    
    # Create sky Gaussians
    sky_gaussians = SkyGaussianModelOptimized(
        sh_degree=dataset.sh_degree,
        skybox_points=pipe.skybox_points,
        sphere_center=[0, 0, 0],
        sphere_radius=20.0,
        white_background=dataset.white_background,
        densify_grad_threshold=pipe.sky_densify_grad_threshold,
        densify_max_ratio=pipe.sky_densify_max_ratio
    )
    
    # Setup training
    sky_gaussians.training_setup(opt)
    
    # Training parameters
    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    
    # Training loop
    viewpoint_stack = scene.getTrainCameras().copy()
    viewpoint_indices = list(range(len(viewpoint_stack)))
    
    progress_bar = tqdm(range(opt.iterations), desc="Sky Training")
    
    for iteration in range(1, opt.iterations + 1):
        # Update learning rate
        sky_gaussians.update_learning_rate(iteration)
        
        # Pick random camera
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
            viewpoint_indices = list(range(len(viewpoint_stack)))
        
        from random import randint
        rand_idx = randint(0, len(viewpoint_indices) - 1)
        viewpoint_cam = viewpoint_stack.pop(rand_idx)
        vind = viewpoint_indices.pop(rand_idx)
        
        # Render with sky Gaussians
        render_pkg = render(viewpoint_cam, scene_gaussians, pipe, background, 
                          use_trained_exp=dataset.train_test_exp, 
                          separate_sh=False, 
                          sky_renderer=sky_gaussians, 
                          is_training=True, 
                          debug_sky_mask=True, 
                          model_path=scene.model_path, 
                          iter=iteration)
        
        image, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]
        
        # Loss calculation
        gt_image = viewpoint_cam.original_image.cuda()
        Ll1 = l1_loss(image, gt_image)
        ssim_value = ssim(image, gt_image)
        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_value)
        
        # Backward pass
        loss.backward()
        
        # Update progress
        if iteration % 10 == 0:
            progress_bar.set_postfix({"Loss": f"{loss.item():.6f}"})
            progress_bar.update(10)
        
        # Densification for sky Gaussians
        if iteration < opt.densify_until_iter:
            sky_gaussians.max_radii2D[visibility_filter] = torch.max(sky_gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
            sky_gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)
            
            if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                sky_gaussians.densify_and_prune(opt.densify_grad_threshold, 0.005, scene.cameras_extent)
        
        # Optimizer step
        if iteration < opt.iterations:
            sky_gaussians.update_optimizer()
        
        # Save checkpoints
        if iteration in saving_iterations:
            print(f"\n[ITER {iteration}] Saving Sky Gaussians")
            skybox_path = os.path.join(scene.model_path, "skybox")
            os.makedirs(skybox_path, exist_ok=True)
            
            sky_state = sky_gaussians.capture()
            if sky_state is not None:
                torch.save((sky_state, iteration), os.path.join(skybox_path, f"sky_gaussians_{iteration}.pth"))
                sky_gaussians.save_ply(os.path.join(skybox_path, f"sky_gaussians_{iteration}.ply"))
    
    progress_bar.close()
    print("✅ Sky training completed!")
    return sky_gaussians

def main():
    parser = ArgumentParser(description="Two-stage training with depth-separated components")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    
    # Additional arguments
    parser.add_argument("--separation_dir", type=str, required=True,
                       help="Directory containing separated components")
    parser.add_argument("--stage1_iterations", type=int, default=10000,
                       help="Iterations for scene training stage")
    parser.add_argument("--stage2_iterations", type=int, default=5000,
                       help="Iterations for sky training stage")
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[5000, 10000],
                       help="Testing iterations")
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[5000, 10000],
                       help="Saving iterations")
    parser.add_argument("--quiet", action="store_true", help="Suppress output")
    
    args = parser.parse_args()
    
    # Initialize system state
    safe_state(args.quiet)
    
    # Extract parameters
    dataset = lp.extract(args)
    opt = op.extract(args)
    pipe = pp.extract(args)
    
    # Load separated components
    scene_gaussians, sky_masks, metadata = load_separated_components(args.separation_dir)
    
    # Update iterations for each stage
    opt.iterations = args.stage1_iterations
    test_iterations = args.test_iterations
    save_iterations = args.save_iterations
    
    print(f"🚀 Starting two-stage training:")
    print(f"   - Stage 1 (Scene): {args.stage1_iterations} iterations")
    print(f"   - Stage 2 (Sky): {args.stage2_iterations} iterations")
    
    # Stage 1: Train scene Gaussians
    scene_gaussians = train_scene_stage(dataset, opt, pipe, scene_gaussians, sky_masks, 
                                      test_iterations, save_iterations)
    
    # Stage 2: Train sky Gaussians
    opt.iterations = args.stage2_iterations
    sky_gaussians = train_sky_stage(dataset, opt, pipe, scene_gaussians, sky_masks, 
                                  test_iterations, save_iterations)
    
    # Save final models
    print("\n💾 Saving final models...")
    
    # Save scene Gaussians
    scene = Scene(dataset, scene_gaussians)
    scene.save(args.stage1_iterations)
    
    # Save sky Gaussians
    skybox_path = os.path.join(dataset.model_path, "skybox")
    os.makedirs(skybox_path, exist_ok=True)
    
    sky_state = sky_gaussians.capture()
    if sky_state is not None:
        torch.save((sky_state, args.stage2_iterations), os.path.join(skybox_path, "sky_gaussians_final.pth"))
        sky_gaussians.save_ply(os.path.join(skybox_path, "sky_gaussians_final.ply"))
    
    # Print training summary
    sky_gaussians.print_training_summary()
    
    print("✅ Two-stage training completed!")
    print(f"📁 Results saved to: {dataset.model_path}")

if __name__ == "__main__":
    main()
