#
# Copyright (C) 2023 - 2024, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
import math
from diff_gauss import GaussianRasterizationSettings, GaussianRasterizer
from scene.gaussian_model import GaussianModel
from scene.sky_gaussian_model import SkyGaussianModel
from utils.sh_utils import eval_sh

def render_with_sky_gaussians(viewpoint_camera, scene_gaussians, sky_gaussians, pipe, bg_color, 
                             scaling_modifier=1.0, separate_sh=False, override_color=None, 
                             use_trained_exp=False, is_training=True, debug_sky_mask=False, 
                             model_path=None, iter=None):
    """
    Render scene with separate scene and sky Gaussian models.
    
    Args:
        viewpoint_camera: Camera viewpoint
        scene_gaussians: Main scene Gaussian model
        sky_gaussians: Sky Gaussian model
        pipe: Pipeline parameters
        bg_color: Background color
        scaling_modifier: Scaling modifier
        separate_sh: Whether to use separate SH
        override_color: Override color
        use_trained_exp: Whether to use trained exposure
        is_training: Whether in training mode
        debug_sky_mask: Whether to debug sky mask
        model_path: Model path for debugging
        iter: Current iteration
    
    Returns:
        Dictionary containing render results
    """
    
    # Get sky mask from camera
    sky_mask = None
    if hasattr(viewpoint_camera, 'guidance') and 'sky_mask' in viewpoint_camera.guidance:
        sky_mask = viewpoint_camera.guidance['sky_mask']
        if sky_mask is not None:
            if not isinstance(sky_mask, torch.Tensor):
                # Get device from scene_gaussians parameters
                device = scene_gaussians.get_xyz.device
                sky_mask = torch.from_numpy(sky_mask).to(device)
            sky_mask = sky_mask.bool()
            
            # Resize sky mask to match camera resolution
            H, W = viewpoint_camera.image_height, viewpoint_camera.image_width
            if sky_mask.shape != (H, W):
                sky_mask = torch.nn.functional.interpolate(
                    sky_mask.unsqueeze(0).unsqueeze(0).float(), 
                    size=(H, W), 
                    mode='nearest'
                ).squeeze(0).squeeze(0).bool()
    
    # Render scene gaussians (non-sky regions)
    scene_render = render_scene_gaussians(
        viewpoint_camera, scene_gaussians, pipe, bg_color, 
        scaling_modifier, separate_sh, override_color, use_trained_exp,
        sky_mask, is_training
    )
    
    # Render sky gaussians (sky regions)
    sky_render = render_sky_gaussians(
        viewpoint_camera, sky_gaussians, pipe, bg_color,
        scaling_modifier, separate_sh, use_trained_exp,
        sky_mask, is_training
    )
    
    # Combine renders based on sky mask
    if sky_mask is not None:
        final_render = combine_renders(scene_render, sky_render, sky_mask)
    else:
        # If no sky mask, use scene render with sky as background
        final_render = combine_renders(scene_render, sky_render, None)
    
    return final_render

def render_scene_gaussians(viewpoint_camera, gaussians, pipe, bg_color, scaling_modifier=1.0,
                          separate_sh=False, override_color=None, use_trained_exp=False,
                          sky_mask=None, is_training=True):
    """Render scene gaussians (non-sky regions)"""
    
    # Create zero tensor for gradients
    screenspace_points = torch.zeros_like(gaussians.get_xyz, dtype=gaussians.get_xyz.dtype, 
                                        requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    # Use black background when sky is present
    if sky_mask is not None:
        raster_bg = torch.zeros_like(bg_color)
    else:
        raster_bg = bg_color

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=raster_bg,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=gaussians.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    # Get gaussian parameters
    means3D = gaussians.get_xyz
    means2D = screenspace_points
    opacity = gaussians.get_opacity

    # Handle covariance computation
    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        cov3D_precomp = gaussians.get_covariance(scaling_modifier)
    else:
        scales = gaussians.get_scaling
        rotations = gaussians.get_rotation

    # Handle color computation
    shs = None
    colors_precomp = None
    if override_color is None:
        if pipe.convert_SHs_python:
            shs_view = gaussians.get_features.transpose(1, 2).view(-1, 3, (gaussians.max_sh_degree+1)**2)
            dir_pp = (gaussians.get_xyz - viewpoint_camera.camera_center.repeat(gaussians.get_features.shape[0], 1))
            dir_pp_normalized = dir_pp/dir_pp.norm(dim=1, keepdim=True)
            sh2rgb = eval_sh(gaussians.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
        else:
            if separate_sh:
                dc, shs = gaussians.get_features_dc, gaussians.get_features_rest
            else:
                shs = gaussians.get_features
    else:
        colors_precomp = override_color

    # Rasterize
    if separate_sh:
        rendered_image, depth_image, norm_image, alpha_image, radii, extra = rasterizer(
            means3D=means3D,
            means2D=means2D,
            shs=shs,
            colors_precomp=colors_precomp,
            opacities=opacity,
            scales=scales,
            rotations=rotations,
            cov3Ds_precomp=cov3D_precomp,
            norm3Ds_precomp=None,
            extra_attrs=torch.empty(0))
    else:
        rendered_image, depth_image, norm_image, alpha_image, radii, extra = rasterizer(
            means3D=means3D,
            means2D=means2D,
            shs=shs,
            colors_precomp=colors_precomp,
            opacities=opacity,
            scales=scales,
            rotations=rotations,
            cov3Ds_precomp=cov3D_precomp,
            norm3Ds_precomp=None,
            extra_attrs=torch.empty(0))

    # Apply exposure
    if use_trained_exp:
        exposure = gaussians.get_exposure_from_name(viewpoint_camera.image_name)
        rendered_image = torch.matmul(rendered_image.permute(1, 2, 0), exposure[:3, :3]).permute(2, 0, 1) + exposure[:3, 3, None, None]

    rendered_image = rendered_image.clamp(0, 1)
    
    return {
        "render": rendered_image,
        "viewspace_points": screenspace_points,
        "visibility_filter": (radii > 0).nonzero(),
        "radii": radii,
        "depth": depth_image,
        "alpha": alpha_image
    }

def render_sky_gaussians(viewpoint_camera, sky_gaussians, pipe, bg_color, scaling_modifier=1.0,
                        separate_sh=False, use_trained_exp=False, sky_mask=None, is_training=True):
    """Render sky gaussians (sky regions)"""
    
    if not sky_gaussians.sky_created:
        # Return black image if sky not created
        H, W = viewpoint_camera.image_height, viewpoint_camera.image_width
        device = sky_gaussians.get_xyz.device if hasattr(sky_gaussians, 'get_xyz') else 'cuda'
        return {
            "render": torch.zeros((3, H, W), device=device),
            "viewspace_points": torch.zeros((0, 3), device=device),
            "visibility_filter": torch.empty(0, dtype=torch.long, device=device),
            "radii": torch.zeros(0, device=device),
            "depth": torch.zeros((1, H, W), device=device),
            "alpha": torch.zeros((1, H, W), device=device)
        }
    
    # Create zero tensor for gradients
    screenspace_points = torch.zeros_like(sky_gaussians.get_xyz, dtype=sky_gaussians.get_xyz.dtype, 
                                        requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    # Use black background for sky rendering
    raster_bg = torch.zeros_like(bg_color)

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=raster_bg,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=sky_gaussians.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    # Get sky gaussian parameters
    means3D = sky_gaussians.get_xyz
    means2D = screenspace_points
    opacity = sky_gaussians.get_opacity

    # Handle covariance computation
    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        cov3D_precomp = sky_gaussians.get_covariance(scaling_modifier)
    else:
        scales = sky_gaussians.get_scaling
        rotations = sky_gaussians.get_rotation

    # Handle color computation
    shs = None
    colors_precomp = None
    if pipe.convert_SHs_python:
        shs_view = sky_gaussians.get_features.transpose(1, 2).view(-1, 3, (sky_gaussians.max_sh_degree+1)**2)
        dir_pp = (sky_gaussians.get_xyz - viewpoint_camera.camera_center.repeat(sky_gaussians.get_features.shape[0], 1))
        dir_pp_normalized = dir_pp/dir_pp.norm(dim=1, keepdim=True)
        sh2rgb = eval_sh(sky_gaussians.active_sh_degree, shs_view, dir_pp_normalized)
        colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
    else:
        if separate_sh:
            dc, shs = sky_gaussians.get_features_dc, sky_gaussians.get_features_rest
        else:
            shs = sky_gaussians.get_features

    # Rasterize
    if separate_sh:
        rendered_image, depth_image, norm_image, alpha_image, radii, extra = rasterizer(
            means3D=means3D,
            means2D=means2D,
            shs=shs,
            colors_precomp=colors_precomp,
            opacities=opacity,
            scales=scales,
            rotations=rotations,
            cov3Ds_precomp=cov3D_precomp,
            norm3Ds_precomp=None,
            extra_attrs=torch.empty(0))
    else:
        rendered_image, depth_image, norm_image, alpha_image, radii, extra = rasterizer(
            means3D=means3D,
            means2D=means2D,
            shs=shs,
            colors_precomp=colors_precomp,
            opacities=opacity,
            scales=scales,
            rotations=rotations,
            cov3Ds_precomp=cov3D_precomp,
            norm3Ds_precomp=None,
            extra_attrs=torch.empty(0))

    rendered_image = rendered_image.clamp(0, 1)
    
    return {
        "render": rendered_image,
        "viewspace_points": screenspace_points,
        "visibility_filter": (radii > 0).nonzero(),
        "radii": radii,
        "depth": depth_image,
        "alpha": alpha_image
    }

def combine_renders(scene_render, sky_render, sky_mask):
    """
    Combine scene and sky renders based on sky mask
    
    Args:
        scene_render: Scene render results
        sky_render: Sky render results
        sky_mask: [H, W] boolean tensor indicating sky pixels
    
    Returns:
        Combined render results
    """
    if sky_mask is None:
        # If no sky mask, use scene render with sky as background
        final_render = scene_render["render"] + (1 - scene_render["alpha"]) * sky_render["render"]
    else:
        # Use sky mask to combine renders
        final_render = scene_render["render"].clone()
        final_render[:, sky_mask] = sky_render["render"][:, sky_mask]
    
    return {
        "render": final_render,
        "viewspace_points": scene_render["viewspace_points"],
        "visibility_filter": scene_render["visibility_filter"],
        "radii": scene_render["radii"],
        "depth": scene_render["depth"],
        "alpha": scene_render["alpha"]
    }
