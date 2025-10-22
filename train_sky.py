#!/usr/bin/env python3
"""
Train sky gaussians separately after scene training is complete.
This script loads a pre-trained scene model and only trains the sky gaussians.
"""

import os
import torch
import torch.nn as nn
from tqdm import tqdm
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, OptimizationParams, get_combined_args
from scene import Scene, GaussianModel
from scene.sky_gaussian_model import SkyGaussianModel
from scene.sky_gaussian_model_optimized import SkyGaussianModelOptimized
from gaussian_renderer import render
from utils.loss_utils import l1_loss, ssim
from utils.image_utils import psnr
from utils.system_utils import searchForMaxIteration
from train import prepare_output_and_logger
from utils.general_utils import safe_state
import numpy as np
from datetime import datetime
from gaussian_renderer import render, network_gui

def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from):
    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)
    
    # Load pre-trained scene gaussians (frozen)
    gaussians = GaussianModel(dataset.sh_degree, opt.optimizer_type)
    scene = Scene(dataset, gaussians, load_iteration=30000)  # Load the final trained model
    
    # The scene gaussians are already loaded by the Scene class
    # We just need to freeze them for sky-only training
    print("🔄 Freezing pre-trained scene gaussians...")
    
    # Freeze all Gaussian parameters
    gaussians._xyz.requires_grad = False
    gaussians._features_dc.requires_grad = False
    gaussians._features_rest.requires_grad = False
    gaussians._scaling.requires_grad = False
    gaussians._rotation.requires_grad = False
    gaussians._opacity.requires_grad = False
    if hasattr(gaussians, '_exposure'):
        gaussians._exposure.requires_grad = False
    
    print("✅ Scene gaussians frozen")
    print(f"   - Number of scene gaussians: {gaussians.get_xyz.shape[0]}")
    print(f"   - Scene gaussians loaded from: point_cloud/iteration_{scene.loaded_iter}/point_cloud.ply")
    
    # Initialize sky gaussians for training
    print(f"🌌 Initializing sky gaussians with {pipe.skybox_points} points...")
    
    if args.use_optimized_sky:
        print("🚀 Using optimized sky gaussian model with sphere constraints")
        sky_renderer = SkyGaussianModelOptimized(
            sh_degree=dataset.sh_degree,
            skybox_points=pipe.skybox_points,
            sphere_center=args.sphere_center,
            sphere_radius=args.sphere_radius,
            white_background=dataset.white_background,
            densify_grad_threshold=pipe.sky_densify_grad_threshold,
            densify_max_ratio=pipe.sky_densify_max_ratio
        )
    else:
        print("📦 Using standard sky gaussian model")
        sky_renderer = SkyGaussianModel(
            sh_degree=dataset.sh_degree,
            skybox_points=pipe.skybox_points,
            white_background=dataset.white_background
        )
    
    # Calculate scene center and extent for sky gaussians
    train_cameras = scene.getTrainCameras()
    if train_cameras:
        camera_centers = torch.stack([cam.camera_center for cam in train_cameras])
        scene_center = camera_centers.mean(dim=0)
        scene_extent = (camera_centers.max(dim=0)[0] - camera_centers.min(dim=0)[0]) / 2
        print(f"   - Scene center: {scene_center}")
        print(f"   - Scene extent: {scene_extent}")
    else:
        scene_center = torch.zeros(3, device="cuda")
        scene_extent = torch.ones(3, device="cuda")
        print("⚠️  No training cameras found, using default scene bounds")
    
    # Create sky gaussians
    try:
        if args.use_optimized_sky:
            # Optimized version creates sky gaussians in training_setup
            sky_renderer.training_setup(opt)
        else:
            # Standard version needs scene center and extent
            sky_renderer.create_sky_gaussians(scene_center, scene_extent)
            sky_renderer.training_setup(opt)
        print(f"✅ Sky gaussians created and ready for training, points: {pipe.skybox_points}")
    except Exception as e:
        print(f"❌ Failed to create sky gaussians: {e}")
        return
    
    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    
    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)
    
    viewpoint_stack = scene.getTrainCameras().copy()
    viewpoint_indices = list(range(len(viewpoint_stack)))
    ema_loss_for_log = 0.0
    
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Sky Training Progress")
    first_iter += 1
    
    for iteration in range(first_iter, opt.iterations + 1):
        if network_gui.conn == None:
            network_gui.try_connect()
        while network_gui.conn != None:
            try:
                net_image_bytes = None
                custom_cam, do_training, pipe.convert_SHs_python, pipe.compute_cov3D_python, keep_alive, scaling_modifer = network_gui.receive()
                if custom_cam != None:
                    net_image = render(custom_cam, gaussians, pipe, background, scaling_modifer)["render"]
                    net_image_bytes = memoryview((torch.clamp(net_image, 0, 1) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())
                network_gui.send(net_image_bytes, dataset.source_path)
                if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                    break
            except Exception as e:
                network_gui.conn = None
        
        iter_start.record()
        
        # Only update sky gaussians learning rate
        sky_renderer.update_learning_rate(iteration)
        
        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
            viewpoint_indices = list(range(len(viewpoint_stack)))
        viewpoint_cam = viewpoint_stack.pop(0)
        viewpoint_indices.pop(0)
        
        # Render
        if (iteration - 1) == debug_from:
            pipe.debug = True
        
        # Use sky_mask for proper training data separation
        try:
            render_pkg = render(viewpoint_cam, gaussians, pipe, background, sky_renderer=sky_renderer, is_training=True)
            image, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]
        except Exception as e:
            print(f"❌ Rendering failed at iteration {iteration}: {e}")
            continue
        
        # Loss - only compute on sky regions
        gt_image = viewpoint_cam.original_image.cuda()
        
        # Only compute loss on sky regions
        sky_mask = None
        if hasattr(viewpoint_cam, 'guidance') and 'sky_mask' in viewpoint_cam.guidance:
            sky_mask = viewpoint_cam.guidance['sky_mask']
            if sky_mask is not None:
                # Ensure sky_mask is tensor format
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
                
                # Debug sky mask info
                if iteration % 100 == 0:
                    sky_pixels = sky_mask.sum().item()
                    total_pixels = sky_mask.numel()
                    print(f"🔍 Iter {iteration}: Sky mask - {sky_pixels}/{total_pixels} pixels ({sky_pixels/total_pixels*100:.1f}%)")
                
                # Only compute loss on sky regions
                if sky_mask.any():
                    image_masked = image * sky_mask.unsqueeze(0).float()
                    gt_image_masked = gt_image * sky_mask.unsqueeze(0).float()
                    Ll1 = l1_loss(image_masked, gt_image_masked)
                    ssim_value = ssim(image_masked, gt_image_masked)
                else:
                    # If no sky regions, use zero loss
                    Ll1 = torch.tensor(0.0, device=image.device)
                    ssim_value = torch.tensor(1.0, device=image.device)
            else:
                # No sky_mask, compute loss on entire image
                Ll1 = l1_loss(image, gt_image)
                ssim_value = ssim(image, gt_image)
        else:
            # No sky_mask, compute loss on entire image
            Ll1 = l1_loss(image, gt_image)
            ssim_value = ssim(image, gt_image)
        
        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_value)
        
        # Sky-specific loss (only in sky regions)
        sky_loss = 0.0
        if sky_mask is not None:
            # Get alpha channel
            alpha = render_pkg["alpha"]  # [1, H, W]
            if alpha.dim() == 3:
                alpha = alpha.squeeze(0)  # [H, W]
            
            # Resize sky_mask to match alpha
            if sky_mask.shape != alpha.shape:
                sky_mask_alpha = torch.nn.functional.interpolate(
                    sky_mask.unsqueeze(0).unsqueeze(0).float(), 
                    size=alpha.shape, 
                    mode='nearest'
                ).squeeze(0).squeeze(0).bool()
            else:
                sky_mask_alpha = sky_mask
            
            # Sky loss: in sky regions, alpha should be close to 0 (transparent)
            alpha_clamped = torch.clamp(alpha, min=1e-6, max=1.-1e-6)
            sky_loss = torch.where(sky_mask_alpha, -torch.log(1 - alpha_clamped), -torch.log(alpha_clamped)).mean()
            
            # Add sky loss weight
            sky_loss_weight = 0.1  # Higher weight for sky-only training
            loss += sky_loss_weight * sky_loss
            sky_loss = sky_loss.item()
        
        loss.backward()
        
        # Add densification stats for sky gaussians
        if "viewspace_points" in render_pkg and "visibility_filter" in render_pkg:
            sky_renderer.add_densification_stats(render_pkg["viewspace_points"], render_pkg["visibility_filter"])
            if iteration % 1000 == 0:  # Debug every 1000 iterations
                print(f"🔍 Iter {iteration}: Added densification stats, denom sum: {sky_renderer.denom.sum().item()}")
        
        iter_end.record()
        
        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            
            if iteration % 10 == 0:
                progress_bar.set_postfix({
                    "Loss": f"{ema_loss_for_log:.{7}f}", 
                    "Sky Loss": f"{sky_loss:.{7}f}",
                    "L1": f"{Ll1.item():.{7}f}",
                    "SSIM": f"{ssim_value.item():.{7}f}"
                })
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()
            
            # Log and save
            training_report(tb_writer, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, render, (pipe, background, 1.0, False, None, False, sky_renderer, True))
            
            # Densify and prune sky gaussians (more conservative)
            if iteration > 2000 and iteration % 500 == 0:  # Start densification after 2000 iterations, every 500 iterations
                if hasattr(render_pkg, 'radii'):
                    sky_renderer.densify_and_prune(0.01, 0.01, scene.cameras_extent, 20, render_pkg["radii"])  # Higher grad threshold
                else:
                    sky_renderer.densify_and_prune(0.01, 0.01, scene.cameras_extent)  # Higher grad threshold
            
            # Print simple statistics for optimized sky model
            if args.use_optimized_sky and iteration % 10000 == 0 and iteration > 0:
                print(f"\n📊 Sky Gaussian Statistics at Iteration {iteration}:")
                print(f"   - Current points: {sky_renderer.get_xyz.shape[0]}")
                print(f"   - Total densifications: {sky_renderer.training_stats['total_densifications']}")
                print(f"   - Total prunings: {sky_renderer.training_stats['total_prunings']}")
            
            if (iteration in saving_iterations):
                print("\n[ITER {}] Saving Sky Gaussians".format(iteration))
                skybox_path = os.path.join(scene.model_path, "skybox")
                os.makedirs(skybox_path, exist_ok=True)
                
                sky_state = sky_renderer.capture()
                if sky_state is not None:
                    # sky_state is a tuple containing all the state information
                    torch.save((sky_state, iteration), os.path.join(skybox_path, f"sky_gaussians_{iteration}.pth"))
                    # Also save PLY for visualization
                    sky_renderer.save_ply(os.path.join(skybox_path, f"sky_gaussians_{iteration}.ply"))
            
            if (iteration in checkpoint_iterations):
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save((gaussians.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")
            
            # Optimizer step (only sky gaussians)
            if iteration < opt.iterations:
                sky_renderer.update_optimizer()
            
            if iteration < opt.iterations:
                sky_renderer.update_learning_rate(iteration)
            
            if iteration == opt.iterations:
                # Save final sky gaussians
                print("\n[ITER {}] Saving Final Sky Gaussians".format(iteration))
                skybox_path = os.path.join(scene.model_path, "skybox")
                os.makedirs(skybox_path, exist_ok=True)
                
                sky_state = sky_renderer.capture()
                if sky_state is not None:
                    # sky_state is a tuple containing all the state information
                    torch.save((sky_state, iteration), os.path.join(skybox_path, "sky_gaussians_final.pth"))
                    # Also save PLY for visualization
                    sky_renderer.save_ply(os.path.join(skybox_path, "sky_gaussians_final.ply"))
                    
                    # Save optimized version info if using optimized model
                    if args.use_optimized_sky:
                        # Print simple training summary
                        sky_renderer.print_training_summary()
                        
                        # Save simple statistics
                        import json
                        stats_json = {
                            'initial_points': sky_renderer.training_stats['initial_points'],
                            'final_points': sky_renderer.training_stats['final_points'],
                            'total_densifications': sky_renderer.training_stats['total_densifications'],
                            'total_prunings': sky_renderer.training_stats['total_prunings'],
                            'sphere_center': args.sphere_center,
                            'sphere_radius': args.sphere_radius
                        }
                        
                        with open(os.path.join(skybox_path, "sky_training_stats.json"), 'w') as f:
                            json.dump(stats_json, f, indent=2)
                        
                        print(f"📊 Training stats saved to: sky_training_stats.json")

def training_report(tb_writer, iteration, Ll1, loss, l1_loss, elapsed, testing_iterations, scene : Scene, renderFunc, renderArgs):
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/l1_loss', Ll1.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)

    # Report test and saves of trained model
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        validation_configs = ({'name': 'test', 'cameras' : scene.getTestCameras()}, 
                              {'name': 'train', 'cameras' : [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, 30, 5)]})

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                for idx, viewpoint in enumerate(config['cameras']):
                    image = torch.clamp(renderFunc(viewpoint, scene.gaussians, *renderArgs)["render"], 0.0, 1.0)
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    if torch.isnan(image).any():
                        print(f"NaN detected in {config['name']} image at viewpoint {idx}")
                        continue
                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()
                psnr_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])          
                print(f"\n[ITER {iteration}] Evaluating {config['name']}: L1 {l1_test:.6f} PSNR {psnr_test:.6f}")
                if tb_writer:
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)

        if tb_writer:
            tb_writer.add_histogram("scene/opacity_histogram", scene.gaussians.get_opacity, iteration)
            tb_writer.add_scalar('total_points', scene.gaussians.get_xyz.shape[0], iteration)
        torch.cuda.empty_cache()

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Sky-only training script")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    op = OptimizationParams(parser)
    
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    parser.add_argument("--debug_sky_mask", action='store_true', default=False)
    parser.add_argument("--use_optimized_sky", action='store_true', help="Use optimized sky gaussian model with sphere constraints")
    parser.add_argument("--sphere_radius", type=float, default=20.0, help="Sphere radius for sky gaussians")
    parser.add_argument("--sphere_center", nargs=3, type=float, default=[0, 0, 0], help="Sphere center for sky gaussians")
    parser.add_argument("--quiet", action="store_true", help="Suppress output")
    
    args = get_combined_args(parser)
    print("Sky-only training script")
    print(f"Model path: {args.model_path}")
    
    # Initialize system state (RNG)
    safe_state(args.quiet)

    # Start GUI server, configure and run training
    network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    
    # Load dataset
    dataset = model.extract(args)
    
    # Set up pipeline
    pipe = pipeline.extract(args)
    
    # Force sky_type to gaussian for sky-only training
    pipe.sky_type = "gaussian"
    print(f"🔧 Forced sky_type to: {pipe.sky_type}")
    print(f"Sky points: {pipe.skybox_points}")
    
    # Set up optimization
    opt = op.extract(args)
    
    # Override iterations for sky training
    opt.iterations = 30000  # Sky training typically needs fewer iterations
    print(f"Sky training iterations: {opt.iterations}")
    
    # No need to find checkpoint - Scene class automatically loads the trained model
    print("ℹ️  Using pre-trained scene model (automatically loaded by Scene class)")
    
    # Start training
    training(dataset, opt, pipe, args.test_iterations, args.save_iterations, args.checkpoint_iterations, None, args.debug_from)
