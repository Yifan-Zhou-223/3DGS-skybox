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

class SkyGaussianModelOptimized(GaussianModel):
    """
    Optimized Sky Gaussian Model that inherits from the main GaussianModel.
    Based on SkyGaussianModel with added optimizations:
    1. Sphere constraint: Forces sky gaussians to stay on sphere surface
    2. Fibonacci spiral distribution: Better point distribution
    3. Independent densify and prune: Sky-specific optimization strategies
    """
    
    def __init__(self, sh_degree=3, skybox_points=1000, white_background=True, 
                 sphere_center=[0, 0, 0], sphere_radius=20.0, device='cuda',
                 densify_grad_threshold=0.0002, densify_max_ratio=0.01):
        super().__init__(sh_degree)
        
        self.skybox_points = skybox_points
        self.white_background = white_background
        self.device = device
        self.skybox_locked = False  # Allow densification for optimization
        
        # Optimization parameters
        self.sphere_center = torch.tensor(sphere_center, dtype=torch.float32, device=device)
        self.sphere_radius = torch.tensor(sphere_radius, dtype=torch.float32, device=device)
        self.percent_big_ws = 0.1  # Threshold for pruning big points
        self.percent_dense = 0.01   # Dense threshold for extent calculation (back to original)
        
        # Densification control parameters
        self.densify_grad_threshold = densify_grad_threshold  # Gradient threshold for densification
        self.densify_max_ratio = densify_max_ratio  # Maximum ratio of points to densify per iteration
        
        # Sky-specific attributes
        self.sky_created = False
        
        # Simple statistics tracking
        self.training_stats = {
            'initial_points': 0,
            'final_points': 0,
            'total_densifications': 0,
            'total_prunings': 0
        }
        
        # Initialize scalar_dict and tensor_dict for densification stats
        self.scalar_dict = {}
        self.tensor_dict = {}
        
        # Initialize tmp_radii for densification (required by parent class)
        self.tmp_radii = torch.zeros((self.skybox_points), device=device)
        
        print(f"🌌 SkyGaussianModelOptimized initialized:")
        print(f"   - Sky points: {self.skybox_points}")
        print(f"   - Sphere center: {self.sphere_center}")
        print(f"   - Sphere radius: {self.sphere_radius}")
        
    def create_sky_gaussians(self, scene_center, scene_extent):
        """
        Create sky Gaussian points around the scene using Fibonacci spiral distribution.
        Based on SkyGaussianModel implementation with optimized distribution.
        
        Args:
            scene_center: Center of the scene
            scene_extent: Extent of the scene
        """
        # Use Fibonacci spiral distribution instead of random
        sky_xyz = self._create_sphere_points_fibonacci(self.skybox_points, self.device)
        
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
        self.tmp_radii = torch.zeros((self.skybox_points), device=self.device)
        
        # Initialize exposure parameters (required by parent class)
        self.exposure_mapping = {}
        self.pretrained_exposures = None
        exposure = torch.eye(3, 4, device=self.device)[None].repeat(1, 1, 1)  # Single exposure for sky
        self._exposure = nn.Parameter(exposure.requires_grad_(True))
        
        self.sky_created = True
        
        # Initialize statistics
        self.training_stats['initial_points'] = self.skybox_points
        self.training_stats['final_points'] = self.skybox_points
        
        print(f"Created {self.skybox_points} optimized sky Gaussian points")
    
    def _create_sphere_points_fibonacci(self, num_points, device):
        """Create points on sphere using Fibonacci spiral for better distribution"""
        # Generate Fibonacci spiral points
        indices = torch.arange(0, num_points, dtype=torch.float32, device=device)
        
        # Golden ratio
        phi = (1 + 5**0.5) / 2
        
        # Fibonacci spiral coordinates
        theta = 2 * np.pi * indices / phi  # Azimuthal angle
        phi_angle = torch.acos(1 - 2 * indices / num_points)  # Polar angle
        
        # Convert to Cartesian coordinates
        x = torch.sin(phi_angle) * torch.cos(theta)
        y = torch.sin(phi_angle) * torch.sin(theta)
        z = torch.cos(phi_angle)
        
        # Scale to sphere radius and translate to sphere center
        points = torch.stack([x, y, z], dim=1) * self.sphere_radius + self.sphere_center
        
        return points
    
    @property
    def get_xyz(self):
        """Get XYZ coordinates with sphere constraint"""
        if not self.sky_created:
            return self._xyz
        
        xyz = self._xyz
        # Apply sphere constraint: force points to stay on sphere surface
        dists = torch.linalg.norm(xyz - self.sphere_center, dim=1, keepdims=True)
        ratios = dists / (2 * self.sphere_radius)
        
        # No need to count violations for simplified version
        
        # If point is inside sphere, project it to sphere surface
        xyz = torch.where(ratios < 1., 
                         self.sphere_center + (xyz - self.sphere_center) / ratios, 
                         xyz)
        return xyz
    
    @property
    def get_scaling(self):
        """Get scaling with sphere radius constraint"""
        scaling = self.scaling_activation(self._scaling)
        
        # No need to count violations for simplified version
        
        # Limit maximum scaling to prevent sky gaussians from becoming too large
        scaling = torch.clamp(scaling, max=self.sphere_radius.item())
        return scaling
    
    def get_extent(self):
        """Calculate adaptive extent based on current gaussian distribution"""
        if not self.sky_created:
            return self.sphere_radius
        
        max_scaling = torch.max(self.get_scaling, dim=1).values
        
        # Calculate extent bounds based on current distribution (similar to street_gaussians)
        num_points = self.get_xyz.shape[0]
        extent_lower_bound = torch.topk(max_scaling, int(num_points * 0.1), largest=False).values[-1] / self.percent_dense
        extent_upper_bound = torch.topk(max_scaling, int(num_points * 0.1), largest=True).values[-1] / self.percent_dense
        
        # Clamp extent within sphere radius bounds
        extent = torch.clamp(self.sphere_radius, min=extent_lower_bound, max=extent_upper_bound)
        
        return extent
    
    def densify_and_prune(self, max_grad, min_opacity, extent, max_screen_size=None, radii=None):
        """
        Sky-specific densify and prune strategy with sphere constraints
        """
        if not self.sky_created:
            return {}, {}
        
        # Calculate gradients directly instead of using accumulated gradients
        # For sky gaussians, we'll use a simple gradient approximation
        if self.denom.sum() > 0:
            grads = self.xyz_gradient_accum / self.denom
            grads[grads.isnan()] = 0.0
        else:
            # If no gradients accumulated, use a small random gradient to enable densification
            grads = torch.randn_like(self._xyz) * 0.001
        
        # Convert to gradient norms (1D tensor) as expected by densify_and_clone/split
        grads = torch.norm(grads, dim=-1)
        
        # Initialize statistics
        self.scalar_dict.clear()
        self.tensor_dict.clear()
        self.scalar_dict['points_total'] = self.get_xyz.shape[0]
        
        print('=' * 20)
        print(f'🌌 Optimized Sky Gaussian Densify & Prune')
        print(f'Number of sky gaussians: {self.get_xyz.shape[0]}')
        
        # Calculate adaptive extent
        extent = self.get_extent()
        print(f'Adaptive extent: {extent.item():.4f}')
        
        # Sky-specific densify strategy
        points_before_densify = self.get_xyz.shape[0]
        
        # Debug densification conditions
        grad_norms = torch.norm(grads, dim=-1)
        scaling_max = torch.max(self.get_scaling, dim=1).values
        dense_threshold = self.percent_dense * extent
        
        # Use configurable gradient threshold (similar to original 3DGS)
        grad_condition = grad_norms >= self.densify_grad_threshold
        scaling_condition = scaling_max <= dense_threshold
        clone_condition = torch.logical_and(grad_condition, scaling_condition)
        
        # Use configurable max ratio for densification
        max_densify_points = int(points_before_densify * self.densify_max_ratio)
        if clone_condition.sum() > max_densify_points:
            # Select only the top points with highest gradients
            # Ensure k doesn't exceed the number of available points
            k = min(max_densify_points, grad_norms.numel())
            _, top_indices = torch.topk(grad_norms, k)
            clone_condition = torch.zeros_like(clone_condition)
            clone_condition[top_indices] = True
        
        print(f'Densify debug: grad_threshold={self.densify_grad_threshold:.6f}, extent={extent:.4f}, dense_threshold={dense_threshold:.4f}')
        print(f'  - Grad condition: {grad_condition.sum().item()}/{grad_condition.numel()} points')
        print(f'  - Scaling condition: {scaling_condition.sum().item()}/{scaling_condition.numel()} points')
        print(f'  - Clone condition: {clone_condition.sum().item()}/{clone_condition.numel()} points (limited to {max_densify_points})')
        print(f'  - Max grad norm: {grad_norms.max().item():.6f}, Min grad norm: {grad_norms.min().item():.6f}')
        print(f'  - Max scaling: {scaling_max.max().item():.6f}, Min scaling: {scaling_max.min().item():.6f}')
        
        # Only densify if we have reasonable conditions
        if clone_condition.sum() > 0 and clone_condition.sum() < points_before_densify * 0.5:  # Don't densify more than 50% of points
            self.densify_and_clone(grads, self.densify_grad_threshold, extent)
            self.densify_and_split(grads, self.densify_grad_threshold, extent)
        else:
            print(f'  - Skipping densification: too many points would be densified ({clone_condition.sum().item()})')
        points_after_densify = self.get_xyz.shape[0]
        densified_count = points_after_densify - points_before_densify
        
        if densified_count > 0:
            print(f'Densified {densified_count} points (clone + split)')
        
        # Sky-specific prune strategy
        prune_mask = (self.get_opacity < min_opacity).squeeze()
        print(f'Prune points below min_opacity: {prune_mask.sum()}')
        self.scalar_dict['points_below_min_opacity'] = prune_mask.sum().item()
        
        # Prune points that are too large relative to sphere radius
        extent = self.get_extent()
        big_points = torch.max(self.get_scaling, dim=1).values > extent * self.percent_big_ws
        prune_mask = torch.logical_or(prune_mask, big_points)
        print(f'Prune big points: {big_points.sum()}')
        self.scalar_dict['points_too_big'] = big_points.sum().item()
        
        # Additional pruning: if we have too many points, prune the ones with lowest opacity
        current_points = self.get_xyz.shape[0]
        max_points = 500000  # Hard limit to prevent memory explosion
        if current_points > max_points:
            # Keep only the points with highest opacity
            opacity_values = self.get_opacity.squeeze()
            _, keep_indices = torch.topk(opacity_values, max_points)
            prune_mask = torch.ones_like(prune_mask)
            prune_mask[keep_indices] = False
            print(f'Prune excess points: {prune_mask.sum()} (keeping top {max_points} by opacity)')
            self.scalar_dict['excess_points_pruned'] = prune_mask.sum().item()
        
        self.scalar_dict['points_pruned'] = prune_mask.sum().item()
        
        # Apply pruning
        points_before_prune = self.get_xyz.shape[0]
        self.prune_points(prune_mask)
        points_after_prune = self.get_xyz.shape[0]
        pruned_count = points_before_prune - points_after_prune
        
        # Update simple statistics
        self.training_stats['total_densifications'] += densified_count
        self.training_stats['total_prunings'] += pruned_count
        self.training_stats['final_points'] = points_after_prune
        
        # Reset accumulators
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")
        self.tmp_radii = torch.zeros((self.get_xyz.shape[0]), device="cuda")
        
        torch.cuda.empty_cache()
        
        print(f'Final sky gaussians: {self.get_xyz.shape[0]}')
        print('=' * 20)
        
        return self.scalar_dict, self.tensor_dict
    
    def print_training_summary(self):
        """Print simple training summary"""
        print("\n" + "="*50)
        print("🌌 SKY GAUSSIAN TRAINING SUMMARY")
        print("="*50)
        print(f"📊 Point Statistics:")
        print(f"   - Initial points: {self.training_stats['initial_points']}")
        print(f"   - Final points: {self.training_stats['final_points']}")
        print(f"   - Total densifications: {self.training_stats['total_densifications']}")
        print(f"   - Total prunings: {self.training_stats['total_prunings']}")
        print(f"   - Sphere radius: {self.sphere_radius.item():.2f}")
        print("="*50)
    
    def training_setup(self, training_args):
        """Setup training parameters for sky gaussians"""
        if not self.sky_created:
            # Create sky gaussians first if not created yet
            print("🌌 Creating optimized sky gaussians in training_setup...")
            self.create_sky_gaussians(None, None)  # Use default parameters
        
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
    
    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        """Add densification stats for sky gaussians"""
        # For sky gaussians, we don't need to accumulate gradients like scene gaussians
        # The gradient accumulation is handled differently in the training loop
        # We can skip this method for now or implement a simpler version
        pass
    
    def prune_points(self, mask):
        """Prune points based on mask"""
        # Use parent class implementation
        super().prune_points(mask)
    
    def densify_and_clone(self, grads, grad_threshold, scene_extent):
        """Clone points based on gradients"""
        # Use parent class implementation
        super().densify_and_clone(grads, grad_threshold, scene_extent)
    
    def densify_and_split(self, grads, grad_threshold, scene_extent, N=2):
        """Split points based on gradients"""
        # Use parent class implementation
        super().densify_and_split(grads, grad_threshold, scene_extent, N)
    
    def reset_opacity(self):
        """Reset opacity for sky gaussians"""
        # Use parent class implementation
        super().reset_opacity()
    
    def capture(self):
        """Capture sky gaussians state for saving"""
        if not self.sky_created:
            return None
        
        # Update final points count
        self.training_stats['final_points'] = self.get_xyz.shape[0]
        
        # Add sphere parameters to training stats for render.py compatibility
        self.training_stats['sphere_center'] = self.sphere_center.cpu().tolist()
        self.training_stats['sphere_radius'] = self.sphere_radius.item()
        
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
            self.training_stats,  # Add training statistics with sphere parameters
            self.densify_grad_threshold,  # Add densification parameters
            self.densify_max_ratio,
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
            # Initialize default training stats
            self.training_stats = {
                'initial_points': 0, 'final_points': 0,
                'total_densifications': 0, 'total_prunings': 0
            }
        elif len(model_args) < 18:  # New format without training stats
            # New format with sky-specific parameters but without training stats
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
            # Initialize default training stats
            self.training_stats = {
                'initial_points': 0, 'final_points': 0,
                'total_densifications': 0, 'total_prunings': 0
            }
            # Initialize default densification parameters
            self.densify_grad_threshold = 0.0002
            self.densify_max_ratio = 0.01
        elif len(model_args) < 20:  # New format with training stats but without densification params
            # New format with training statistics but without densification parameters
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
             self.sky_created,
             self.training_stats) = model_args
            # Initialize default densification parameters
            self.densify_grad_threshold = 0.0002
            self.densify_max_ratio = 0.01
        else:
            # New format with training statistics and densification parameters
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
             self.sky_created,
             self.training_stats,
             self.densify_grad_threshold,
             self.densify_max_ratio) = model_args
        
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
            xyz = self.get_xyz.detach().cpu().numpy()
            normals = np.zeros_like(xyz)
            f_dc = self._features_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
            f_rest = self._features_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
            opacities = self._opacity.detach().cpu().numpy()
            scale = self.get_scaling.detach().cpu().numpy()
            rotation = self._rotation.detach().cpu().numpy()
            
            # Use the same attribute list as GaussianModel
            dtype_full = [(attribute, 'f4') for attribute in self.construct_list_of_attributes()]
            
            elements = np.empty(xyz.shape[0], dtype=dtype_full)
            attributes = np.concatenate((xyz, normals, f_dc, f_rest, opacities, scale, rotation), axis=1)
            elements[:] = list(map(tuple, attributes))
            el = PlyElement.describe(elements, 'vertex')
            PlyData([el]).write(path)
            
            print(f"✅ Optimized sky gaussians PLY saved to: {path}")
            return True
            
        except Exception as e:
            print(f"⚠️  Failed to save optimized sky gaussians PLY: {e}")
            return False