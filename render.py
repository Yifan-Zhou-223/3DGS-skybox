#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
from scene import Scene
import os
from tqdm import tqdm
from os import makedirs
from gaussian_renderer import render
import torchvision
from utils.general_utils import safe_state
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel
from utils.sky_cubemap import SkyCubeMap, create_static_white_skybox, load_skybox_from_checkpoint
from scene.sky_gaussian_model import SkyGaussianModel
from scene.sky_gaussian_model_optimized import SkyGaussianModelOptimized
try:
    from diff_gaussian_rasterization import SparseGaussianAdam
    SPARSE_ADAM_AVAILABLE = True
except:
    SPARSE_ADAM_AVAILABLE = False


def render_set(model_path, name, iteration, views, gaussians, pipeline, background, train_test_exp, separate_sh, sky_renderer=None):
    render_path = os.path.join(model_path, name, "ours_{}".format(iteration), "renders")
    gts_path = os.path.join(model_path, name, "ours_{}".format(iteration), "gt")

    makedirs(render_path, exist_ok=True)
    makedirs(gts_path, exist_ok=True)

    for idx, view in enumerate(tqdm(views, desc="Rendering progress")):
        rendering = render(view, gaussians, pipeline, background, use_trained_exp=train_test_exp, separate_sh=separate_sh, sky_renderer=sky_renderer, is_training=False)["render"]
        gt = view.original_image[0:3, :, :]

        if args.train_test_exp:
            rendering = rendering[..., rendering.shape[-1] // 2:]
            gt = gt[..., gt.shape[-1] // 2:]

        torchvision.utils.save_image(rendering, os.path.join(render_path, '{0:05d}'.format(idx) + ".png"))
        torchvision.utils.save_image(gt, os.path.join(gts_path, '{0:05d}'.format(idx) + ".png"))

def load_sky_renderer_for_rendering(dataset, pipeline, iteration, training_args=None):
    """
    Load sky renderer for rendering
    
    Args:
        dataset: Dataset parameters
        pipeline: Pipeline parameters
        iteration: Iteration number
    
    Returns:
        Sky renderer instance, or None if not found
    """
    skybox_path = os.path.join(dataset.model_path, "skybox")
    
    if pipeline.sky_type == "cubemap":
        if pipeline.static_white_skybox:
            # Static white skybox
            print("🌌 Using static white skybox")
            return create_static_white_skybox(
                resolution=512,  # Default resolution
                white_background=dataset.white_background,
                device='cuda' if torch.cuda.is_available() else 'cpu'
            )
        else:
            # Trainable skybox - try to load saved parameters
            if iteration == -1:
                # Use latest skybox
                skybox_file = os.path.join(skybox_path, "skybox_final.pth")
            else:
                # Use specified iteration skybox
                skybox_file = os.path.join(skybox_path, f"skybox_{iteration}.pth")
            
            if os.path.exists(skybox_file):
                print(f"🌌 Loading skybox: {skybox_file}")
                try:
                    return load_skybox_from_checkpoint(skybox_file)
                except Exception as e:
                    print(f"⚠️  Skybox loading failed: {e}")
                    return None
            else:
                print(f"⚠️  Skybox file not found: {skybox_file}")
                return None
    
    elif pipeline.sky_type == "gaussian":
        # Load sky gaussians
        if iteration == -1:
            # Use latest sky gaussians
            sky_gaussians_file = os.path.join(skybox_path, "sky_gaussians_final.pth")
        else:
            # Use specified iteration sky gaussians
            sky_gaussians_file = os.path.join(skybox_path, f"sky_gaussians_{iteration}.pth")
        
        if os.path.exists(sky_gaussians_file):
            print(f"🌌 Loading sky gaussians: {sky_gaussians_file}")
            try:
                # Load captured state
                loaded_data = torch.load(sky_gaussians_file, map_location='cuda' if torch.cuda.is_available() else 'cpu')
                
                # Handle different save formats
                if isinstance(loaded_data, tuple) and len(loaded_data) == 2:
                    # New format: (sky_state, iteration)
                    model_args, iteration = loaded_data
                    print(f"🔍 Loaded new format: {len(model_args)} model args, iteration {iteration}")
                else:
                    # Old format: just model_args
                    model_args = loaded_data
                    iteration = -1
                    print(f"🔍 Loaded old format: {len(model_args) if isinstance(model_args, tuple) else 'not tuple'} model args")
                
                # Check if this is an optimized model by checking the number of elements
                if isinstance(model_args, tuple) and len(model_args) >= 18:
                    print("🚀 Loading optimized sky gaussians with sphere constraints")
                    # Extract sphere parameters from the tuple (they should be in the training_stats)
                    training_stats = model_args[17] if len(model_args) > 17 else {}
                    sphere_center = training_stats.get('sphere_center', [0, 0, 0]) if isinstance(training_stats, dict) else [0, 0, 0]
                    sphere_radius = training_stats.get('sphere_radius', 20.0) if isinstance(training_stats, dict) else 20.0
                    
                    sky_gaussians = SkyGaussianModelOptimized(
                        sh_degree=dataset.sh_degree,
                        skybox_points=pipeline.skybox_points,
                        sphere_center=sphere_center,
                        sphere_radius=sphere_radius,
                        white_background=dataset.white_background,
                        densify_grad_threshold=pipeline.sky_densify_grad_threshold,
                        densify_max_ratio=pipeline.sky_densify_max_ratio
                    )
                elif isinstance(model_args, dict) and 'sphere_center' in model_args:
                    print("🚀 Loading optimized sky gaussians with sphere constraints (old format)")
                    sky_gaussians = SkyGaussianModelOptimized(
                        sh_degree=dataset.sh_degree,
                        skybox_points=pipeline.skybox_points,
                        sphere_center=model_args['sphere_center'],
                        sphere_radius=model_args['sphere_radius'],
                        white_background=dataset.white_background,
                        densify_grad_threshold=pipeline.sky_densify_grad_threshold,
                        densify_max_ratio=pipeline.sky_densify_max_ratio
                    )
                else:
                    print("📦 Loading standard sky gaussians")
                    sky_gaussians = SkyGaussianModel(
                        sh_degree=dataset.sh_degree,
                        skybox_points=pipeline.skybox_points,
                        white_background=dataset.white_background
                    )
                
                sky_gaussians.restore(model_args, training_args)
                return sky_gaussians
            except Exception as e:
                print(f"⚠️  Sky gaussians loading failed: {e}")
                return None
        else:
            print(f"⚠️  Sky gaussians file not found: {sky_gaussians_file}")
            return None
    
    return None

def debug_skybox_faces(sky_cubemap, model_path, iteration):
    """Debug skybox cubemap faces"""
    import os
    import imageio
    import numpy as np
    
    debug_dir = os.path.join(model_path, "skybox", "debug")
    os.makedirs(debug_dir, exist_ok=True)
    
    # Cubemap face names
    face_names = ['+X', '-X', '+Y', '-Y', '+Z', '-Z']
    
    # Get sigmoid values
    cubemap_sigmoid = torch.sigmoid(sky_cubemap.sky_cube_map)
    
    # Save each face
    for i, face_name in enumerate(face_names):
        face_image = cubemap_sigmoid[i].detach().cpu().numpy()
        face_image = (face_image * 255).astype(np.uint8)
        imageio.imwrite(os.path.join(debug_dir, f"face_{face_name}_{iteration}.png"), face_image)
    
    print(f"🔍 Skybox debug images saved to: {debug_dir}")

def render_sets(dataset : ModelParams, iteration : int, pipeline : PipelineParams, skip_train : bool, skip_test : bool, separate_sh: bool, training_args=None):
    with torch.no_grad():
        gaussians = GaussianModel(dataset.sh_degree)
        scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)

        bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        # Load sky renderer (if enabled)
        sky_renderer = None
        if pipeline.enable_skybox:
            sky_renderer = load_sky_renderer_for_rendering(dataset, pipeline, iteration, training_args)
            if sky_renderer is not None:
                if pipeline.sky_type == "cubemap":
                    print(f"✅ Sky renderer loaded successfully: {'Static white' if hasattr(sky_renderer, 'static_white') and sky_renderer.static_white else 'Trainable'}")
                    
                    # Debug skybox (only during rendering)
                    if not (hasattr(sky_renderer, 'static_white') and sky_renderer.static_white):
                        print("🔍 Debugging skybox cube face mapping...")
                        debug_skybox_faces(sky_renderer, dataset.model_path, iteration)
                elif pipeline.sky_type == "gaussian":
                    print(f"✅ Sky gaussians loaded successfully: {sky_renderer.skybox_points} points")
            else:
                print("⚠️  Sky renderer enabled but no sky renderer file found, using traditional background rendering")

        if not skip_train:
             render_set(dataset.model_path, "train", scene.loaded_iter, scene.getTrainCameras(), gaussians, pipeline, background, dataset.train_test_exp, separate_sh, sky_renderer)

        if not skip_test:
             render_set(dataset.model_path, "test", scene.loaded_iter, scene.getTestCameras(), gaussians, pipeline, background, dataset.train_test_exp, separate_sh, sky_renderer)

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    from arguments import OptimizationParams
    op = OptimizationParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser)
    print("Rendering " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    render_sets(model.extract(args), args.iteration, pipeline.extract(args), args.skip_train, args.skip_test, SPARSE_ADAM_AVAILABLE, op.extract(args))
