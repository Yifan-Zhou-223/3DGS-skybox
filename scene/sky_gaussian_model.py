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
import torch.nn as nn
import numpy as np
from utils.general_utils import inverse_sigmoid, get_expon_lr_func, build_rotation
from utils.sh_utils import RGB2SH
from simple_knn._C import distCUDA2
from scene.gaussian_model import GaussianModel

class SkyGaussianModel(GaussianModel):
    """
    Sky Gaussian Model that inherits from the main GaussianModel.
    This allows for seamless integration with the existing 3DGS pipeline.
    """
    
    def __init__(self, sh_degree=3, skybox_points=1000, white_background=True, device='cuda'):
        super().__init__(sh_degree)
        
        self.skybox_points = skybox_points
        self.white_background = white_background
        self.device = device
        self.skybox_locked = True  # Sky points are locked, no densification
        
        # Sky-specific attributes
        self.sky_created = False
        
    def create_sky_gaussians(self, scene_center, scene_extent):
        """
        Create sky Gaussian points around the scene.
        Based on hierarchical-3d-gaussians implementation.
        
        Args:
            scene_center: Center of the scene
            scene_extent: Extent of the scene
        """
        # Calculate radius for sky points
        radius = torch.linalg.norm(scene_extent) * 10
        
        # Generate spherical distribution (same as hierarchical-3d-gaussians)
        theta = (2.0 * torch.pi * torch.rand(self.skybox_points, device=self.device)).float()
        phi = (torch.arccos(1.0 - 1.4 * torch.rand(self.skybox_points, device=self.device))).float()
        
        # Sky point coordinates
        sky_xyz = torch.zeros((self.skybox_points, 3), device=self.device)
        sky_xyz[:, 0] = radius * torch.cos(theta) * torch.sin(phi)
        sky_xyz[:, 1] = radius * torch.sin(theta) * torch.sin(phi)
        sky_xyz[:, 2] = radius * torch.cos(phi)
        sky_xyz += scene_center
        
        # Sky color (blueish tint)
        sky_color = torch.ones((self.skybox_points, 3), device=self.device)
        sky_color[:, 0] *= 0.7  # Red component
        sky_color[:, 1] *= 0.8  # Green component
        sky_color[:, 2] *= 0.95  # Blue component
        
        # Convert to SH features
        features = torch.zeros((self.skybox_points, 3, (self.max_sh_degree + 1) ** 2), device=self.device)
        features[:, :3, 0] = RGB2SH(sky_color)
        
        # Sky opacity (higher transparency for sky)
        sky_opacity = torch.ones((self.skybox_points, 1), device=self.device) * 0.7
        sky_opacity = self.inverse_opacity_activation(sky_opacity)
        
        # Sky scaling (larger scale for sky points)
        sky_scaling = torch.log(torch.ones((self.skybox_points, 3), device=self.device) * 0.1)
        
        # Sky rotation (identity quaternions)
        sky_rotation = torch.zeros((self.skybox_points, 4), device=self.device)
        sky_rotation[:, 0] = 1  # w component
        
        # Set parameters (using parent class methods)
        self._xyz = nn.Parameter(sky_xyz.requires_grad_(True))
        self._features_dc = nn.Parameter(features[:, :, 0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(features[:, :, 1:].transpose(1, 2).contiguous().requires_grad_(True))
        self._opacity = nn.Parameter(sky_opacity.requires_grad_(True))
        self._scaling = nn.Parameter(sky_scaling.requires_grad_(True))
        self._rotation = nn.Parameter(sky_rotation.requires_grad_(True))
        
        # Initialize other required attributes
        self.max_radii2D = torch.zeros((self.skybox_points), device=self.device)
        self.xyz_gradient_accum = torch.zeros((self.skybox_points, 1), device=self.device)
        self.denom = torch.zeros((self.skybox_points, 1), device=self.device)
        
        # Initialize exposure parameters (required by parent class)
        self.exposure_mapping = {}
        self.pretrained_exposures = None
        exposure = torch.eye(3, 4, device=self.device)[None].repeat(1, 1, 1)  # Single exposure for sky
        self._exposure = nn.Parameter(exposure.requires_grad_(True))
        
        self.sky_created = True
        print(f"Created {self.skybox_points} sky Gaussian points")
    
    def training_setup(self, training_args):
        """Setup training parameters for sky gaussians"""
        # Use parent class training setup
        super().training_setup(training_args)
        
        # Override learning rates for sky-specific training
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                param_group['lr'] = 0.01  # Higher learning rate for sky points
            elif param_group["name"] == "opacity":
                param_group['lr'] = 0.01  # Higher learning rate for sky opacity
    
    def update_learning_rate(self, iteration):
        """Update learning rate for sky gaussians"""
        # Use parent class learning rate update
        super().update_learning_rate(iteration)
    
    def update_optimizer(self):
        """Update optimizer for sky gaussians"""
        if self.optimizer is not None:
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
    
    def densify_and_prune(self, max_grad, min_opacity, extent):
        """Override densification to prevent sky point modification"""
        # Sky points are locked, no densification
        pass
    
    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        """Override densification stats to prevent sky point modification"""
        # Sky points are locked, no densification stats
        pass
    
    def prune_points(self, mask):
        """Override pruning to prevent sky point removal"""
        # Sky points are locked, no pruning
        pass
    
    def densify_and_clone(self, grads, grad_threshold, scene_extent):
        """Override cloning to prevent sky point cloning"""
        # Sky points are locked, no cloning
        pass
    
    def densify_and_split(self, grads, grad_threshold, scene_extent, N=2):
        """Override splitting to prevent sky point splitting"""
        # Sky points are locked, no splitting
        pass
    
    def reset_opacity(self):
        """Override opacity reset to prevent sky point opacity modification"""
        # Sky points are locked, no opacity reset
        pass
    
    def capture(self):
        """Capture sky gaussians state for saving"""
        if not self.sky_created:
            return None
        
        return (
            self.active_sh_degree,
            self._xyz,
            self._features_dc,
            self._features_rest,
            self._scaling,
            self._rotation,
            self._opacity,
            self.max_radii2D,
            self.xyz_gradient_accum,
            self.denom,
            self.optimizer.state_dict() if self.optimizer is not None else None,
            self.spatial_lr_scale,
            self._exposure,
            self.skybox_points,
            self.white_background,
            self.skybox_locked,
            self.sky_created,
        )
    
    def restore(self, model_args, training_args):
        """Restore sky gaussians from captured state"""
        if len(model_args) < 16:  # Check if we have sky-specific args (updated count)
            # Old format without sky-specific parameters
            (self.active_sh_degree,
             self._xyz,
             self._features_dc,
             self._features_rest,
             self._scaling,
             self._rotation,
             self._opacity,
             self.max_radii2D,
             self.xyz_gradient_accum,
             self.denom,
             opt_dict,
             self.spatial_lr_scale) = model_args
            # Initialize exposure for old format
            self.exposure_mapping = {}
            self.pretrained_exposures = None
            exposure = torch.eye(3, 4, device=self.device)[None].repeat(1, 1, 1)
            self._exposure = nn.Parameter(exposure.requires_grad_(True))
        else:
            # New format with sky-specific parameters
            (self.active_sh_degree,
             self._xyz,
             self._features_dc,
             self._features_rest,
             self._scaling,
             self._rotation,
             self._opacity,
             self.max_radii2D,
             self.xyz_gradient_accum,
             self.denom,
             opt_dict,
             self.spatial_lr_scale,
             self._exposure,
             self.skybox_points,
             self.white_background,
             self.skybox_locked,
             self.sky_created) = model_args
        
        # Setup training if optimizer state exists
        if opt_dict is not None and training_args is not None:
            self.training_setup(training_args)
            self.optimizer.load_state_dict(opt_dict)
        
        self.sky_created = True
    
    def get_sky_mask_indices(self, sky_mask):
        """
        Get indices of sky pixels for conditional rendering
        
        Args:
            sky_mask: [H, W] boolean tensor indicating sky pixels
            
        Returns:
            sky_indices: Indices of sky pixels for rendering
        """
        if sky_mask is None:
            return None
        
        # Get sky pixel coordinates
        sky_coords = torch.nonzero(sky_mask, as_tuple=False)
        if sky_coords.numel() == 0:
            return None
        
        # Convert to flat indices (for now, return all sky points)
        # In a more sophisticated implementation, we could select specific sky points
        # based on the sky_mask direction
        return torch.arange(self.skybox_points, device=self.device)
    
    def get_scene_mask_indices(self, sky_mask):
        """
        Get indices of non-sky pixels for conditional rendering
        
        Args:
            sky_mask: [H, W] boolean tensor indicating sky pixels
            
        Returns:
            scene_indices: Indices of non-sky pixels for rendering
        """
        if sky_mask is None:
            return None
        
        # Get non-sky pixel coordinates
        non_sky_coords = torch.nonzero(~sky_mask, as_tuple=False)
        if non_sky_coords.numel() == 0:
            return None
        
        # For sky model, we don't have scene points, so return None
        return None
    
    def get_exposure(self):
        """Get exposure parameters"""
        return self._exposure
    
    def get_exposure_from_name(self, image_name):
        """Get exposure for a specific image name"""
        if self.pretrained_exposures is None:
            return self._exposure[0]  # Return the single sky exposure
        else:
            return self.pretrained_exposures[image_name]
    
    def save_ply(self, path):
        """Save sky gaussians as PLY file in the same format as GaussianModel"""
        if not self.sky_created:
            print("⚠️  Sky gaussians not created yet, cannot save PLY")
            return False
        
        try:
            import os
            import numpy as np
            from plyfile import PlyData, PlyElement
            from utils.system_utils import mkdir_p
            
            mkdir_p(os.path.dirname(path))
            
            # Extract data in the same format as GaussianModel
            xyz = self._xyz.detach().cpu().numpy()
            normals = np.zeros_like(xyz)
            f_dc = self._features_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
            f_rest = self._features_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
            opacities = self._opacity.detach().cpu().numpy()
            scale = self._scaling.detach().cpu().numpy()
            rotation = self._rotation.detach().cpu().numpy()
            
            # Use the same attribute list as GaussianModel
            dtype_full = [(attribute, 'f4') for attribute in self.construct_list_of_attributes()]
            
            elements = np.empty(xyz.shape[0], dtype=dtype_full)
            attributes = np.concatenate((xyz, normals, f_dc, f_rest, opacities, scale, rotation), axis=1)
            elements[:] = list(map(tuple, attributes))
            el = PlyElement.describe(elements, 'vertex')
            PlyData([el]).write(path)
            
            print(f"✅ Sky gaussians PLY saved to: {path}")
            return True
            
        except Exception as e:
            print(f"⚠️  Failed to save sky gaussians PLY: {e}")
            return False
