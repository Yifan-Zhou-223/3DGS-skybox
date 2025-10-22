#!/usr/bin/env python3
"""
Depth-based Sky Separation Tool
This tool uses depth maps from mini-gs results to identify and separate sky regions,
then splits the Gaussian model into scene and sky components.
"""

import os
import torch
import numpy as np
import json
from pathlib import Path
from plyfile import PlyData, PlyElement
from scene.gaussian_model import GaussianModel
from scene.sky_gaussian_model_optimized import SkyGaussianModelOptimized
from utils.general_utils import build_rotation
from utils.sh_utils import RGB2SH
import argparse
from tqdm import tqdm
import imageio
from PIL import Image

class DepthSkySeparator:
    """
    Tool for separating sky and scene Gaussians based on depth information
    """
    
    def __init__(self, depth_threshold=50.0, sky_ratio_threshold=0.8, device='cuda'):
        """
        Initialize the depth-based sky separator
        
        Args:
            depth_threshold: Depth threshold for sky identification (meters)
            sky_ratio_threshold: Ratio of sky pixels in a view to consider it as sky view
            device: Device to use for computation
        """
        self.depth_threshold = depth_threshold
        self.sky_ratio_threshold = sky_ratio_threshold
        self.device = device
        
    def load_depth_maps(self, depth_dir):
        """
        Load depth maps from mini-gs output directory
        
        Args:
            depth_dir: Path to depth directory (e.g., test/ours_30000/depth/)
            
        Returns:
            List of depth maps and corresponding image names
        """
        depth_files = sorted([f for f in os.listdir(depth_dir) if f.endswith('_depth.npy')])
        depth_maps = []
        image_names = []
        
        print(f"📁 Loading {len(depth_files)} depth maps from {depth_dir}")
        
        for depth_file in tqdm(depth_files, desc="Loading depth maps"):
            depth_path = os.path.join(depth_dir, depth_file)
            depth_map = np.load(depth_path)
            depth_maps.append(depth_map)
            
            # Extract image name from depth file
            image_name = depth_file.replace('_depth.npy', '')
            image_names.append(image_name)
            
        return depth_maps, image_names
    
    def create_sky_masks(self, depth_maps, image_names):
        """
        Create sky masks based on depth threshold
        
        Args:
            depth_maps: List of depth maps
            image_names: List of corresponding image names
            
        Returns:
            Dictionary mapping image names to sky masks
        """
        sky_masks = {}
        
        print(f"🎯 Creating sky masks with depth threshold: {self.depth_threshold}m")
        
        for depth_map, image_name in tqdm(zip(depth_maps, image_names), 
                                        total=len(depth_maps), 
                                        desc="Creating sky masks"):
            # Convert depth map to tensor
            if isinstance(depth_map, np.ndarray):
                depth_tensor = torch.from_numpy(depth_map).to(self.device)
            else:
                depth_tensor = depth_map.to(self.device)
            
            # Create sky mask: pixels with depth > threshold are considered sky
            sky_mask = depth_tensor > self.depth_threshold
            
            # Additional filtering: remove isolated sky pixels
            sky_mask = self._filter_sky_mask(sky_mask)
            
            sky_masks[image_name] = sky_mask.cpu().numpy()
            
        return sky_masks
    
    def _filter_sky_mask(self, sky_mask):
        """
        Filter sky mask to remove noise and isolated pixels
        
        Args:
            sky_mask: Boolean tensor of sky mask
            
        Returns:
            Filtered sky mask
        """
        # Convert to numpy for morphological operations
        mask_np = sky_mask.cpu().numpy()
        
        # Remove small connected components (noise)
        from scipy import ndimage
        labeled_array, num_features = ndimage.label(mask_np)
        
        # Keep only components larger than 100 pixels
        for i in range(1, num_features + 1):
            component_size = np.sum(labeled_array == i)
            if component_size < 100:
                mask_np[labeled_array == i] = False
        
        return torch.from_numpy(mask_np).to(self.device)
    
    def load_gaussian_model(self, ply_path):
        """
        Load Gaussian model from PLY file
        
        Args:
            ply_path: Path to PLY file
            
        Returns:
            GaussianModel instance
        """
        print(f"📦 Loading Gaussian model from {ply_path}")
        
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
        gaussians._xyz = torch.nn.Parameter(torch.tensor(xyz, dtype=torch.float, device=self.device).requires_grad_(True))
        gaussians._features_dc = torch.nn.Parameter(torch.tensor(features_dc, dtype=torch.float, device=self.device).transpose(1, 2).contiguous().requires_grad_(True))
        gaussians._features_rest = torch.nn.Parameter(torch.tensor(features_rest, dtype=torch.float, device=self.device).transpose(1, 2).contiguous().requires_grad_(True))
        gaussians._opacity = torch.nn.Parameter(torch.tensor(opacities, dtype=torch.float, device=self.device).requires_grad_(True))
        gaussians._scaling = torch.nn.Parameter(torch.tensor(scales, dtype=torch.float, device=self.device).requires_grad_(True))
        gaussians._rotation = torch.nn.Parameter(torch.tensor(rotations, dtype=torch.float, device=self.device).requires_grad_(True))
        
        # Initialize other attributes
        gaussians.max_radii2D = torch.zeros((gaussians.get_xyz.shape[0]), device=self.device)
        gaussians.xyz_gradient_accum = torch.zeros((gaussians.get_xyz.shape[0], 1), device=self.device)
        gaussians.denom = torch.zeros((gaussians.get_xyz.shape[0], 1), device=self.device)
        
        print(f"✅ Loaded {gaussians.get_xyz.shape[0]} Gaussians")
        return gaussians
    
    def separate_gaussians(self, gaussians, sky_masks, cameras_data):
        """
        Separate Gaussians into scene and sky components based on sky masks
        
        Args:
            gaussians: Original Gaussian model
            sky_masks: Dictionary of sky masks
            cameras_data: Camera data for projection
            
        Returns:
            Tuple of (scene_gaussians, sky_gaussians)
        """
        print("🔄 Separating Gaussians into scene and sky components...")
        
        # Get all Gaussian positions
        xyz = gaussians.get_xyz
        num_gaussians = xyz.shape[0]
        
        # Initialize masks for scene and sky Gaussians
        scene_mask = torch.ones(num_gaussians, dtype=torch.bool, device=self.device)
        sky_mask = torch.zeros(num_gaussians, dtype=torch.bool, device=self.device)
        
        # Process each camera view
        for view_idx, (image_name, sky_mask_2d) in enumerate(tqdm(sky_masks.items(), desc="Processing views")):
            if image_name not in cameras_data:
                continue
                
            camera = cameras_data[image_name]
            
            # Project 3D points to 2D
            points_2d = self._project_points_to_camera(xyz, camera)
            
            # Check which points project to sky regions
            sky_mask_2d_tensor = torch.from_numpy(sky_mask_2d).to(self.device)
            points_in_sky = self._get_points_in_sky_regions(points_2d, sky_mask_2d_tensor, camera)
            
            # Update masks
            sky_mask |= points_in_sky
            scene_mask &= ~points_in_sky
        
        # Create scene Gaussians (non-sky)
        scene_gaussians = self._extract_gaussians(gaussians, scene_mask, "scene")
        
        # Create sky Gaussians (sky regions)
        sky_gaussians = self._extract_gaussians(gaussians, sky_mask, "sky")
        
        print(f"✅ Separation complete:")
        print(f"   - Scene Gaussians: {scene_gaussians.get_xyz.shape[0]}")
        print(f"   - Sky Gaussians: {sky_gaussians.get_xyz.shape[0]}")
        
        return scene_gaussians, sky_gaussians
    
    def _project_points_to_camera(self, points_3d, camera):
        """
        Project 3D points to 2D camera coordinates
        
        Args:
            points_3d: 3D points [N, 3]
            camera: Camera parameters
            
        Returns:
            2D projected points [N, 2]
        """
        # Extract camera parameters
        R = camera['R']  # Rotation matrix
        T = camera['T']  # Translation vector
        K = camera['K']  # Intrinsic matrix
        
        # Convert to tensors
        R = torch.tensor(R, dtype=torch.float32, device=self.device)
        T = torch.tensor(T, dtype=torch.float32, device=self.device)
        K = torch.tensor(K, dtype=torch.float32, device=self.device)
        
        # Transform points to camera coordinates
        points_cam = torch.matmul(points_3d, R.T) + T.unsqueeze(0)
        
        # Project to image plane
        points_2d = torch.matmul(points_cam, K.T)
        points_2d = points_2d[:, :2] / points_2d[:, 2:3]
        
        return points_2d
    
    def _get_points_in_sky_regions(self, points_2d, sky_mask_2d, camera):
        """
        Check which 3D points project to sky regions in 2D
        
        Args:
            points_2d: 2D projected points [N, 2]
            sky_mask_2d: 2D sky mask [H, W]
            camera: Camera parameters
            
        Returns:
            Boolean mask indicating which points are in sky regions [N]
        """
        H, W = sky_mask_2d.shape
        
        # Convert to pixel coordinates
        x_coords = points_2d[:, 0].round().long()
        y_coords = points_2d[:, 1].round().long()
        
        # Check bounds
        valid_mask = (x_coords >= 0) & (x_coords < W) & (y_coords >= 0) & (y_coords < H)
        
        # Initialize result mask
        points_in_sky = torch.zeros(points_2d.shape[0], dtype=torch.bool, device=self.device)
        
        # Check sky mask for valid points
        valid_indices = valid_mask.nonzero(as_tuple=True)[0]
        if len(valid_indices) > 0:
            valid_x = x_coords[valid_indices]
            valid_y = y_coords[valid_indices]
            points_in_sky[valid_indices] = sky_mask_2d[valid_y, valid_x]
        
        return points_in_sky
    
    def _extract_gaussians(self, gaussians, mask, component_name):
        """
        Extract subset of Gaussians based on mask
        
        Args:
            gaussians: Original Gaussian model
            mask: Boolean mask for selection
            component_name: Name for logging
            
        Returns:
            New Gaussian model with selected points
        """
        print(f"🔧 Extracting {component_name} Gaussians...")
        
        # Create new Gaussian model
        new_gaussians = GaussianModel(sh_degree=gaussians.active_sh_degree)
        
        # Extract parameters
        new_gaussians._xyz = torch.nn.Parameter(gaussians._xyz[mask].clone().requires_grad_(True))
        new_gaussians._features_dc = torch.nn.Parameter(gaussians._features_dc[mask].clone().requires_grad_(True))
        new_gaussians._features_rest = torch.nn.Parameter(gaussians._features_rest[mask].clone().requires_grad_(True))
        new_gaussians._opacity = torch.nn.Parameter(gaussians._opacity[mask].clone().requires_grad_(True))
        new_gaussians._scaling = torch.nn.Parameter(gaussians._scaling[mask].clone().requires_grad_(True))
        new_gaussians._rotation = torch.nn.Parameter(gaussians._rotation[mask].clone().requires_grad_(True))
        
        # Initialize other attributes
        new_gaussians.max_radii2D = torch.zeros((new_gaussians.get_xyz.shape[0]), device=self.device)
        new_gaussians.xyz_gradient_accum = torch.zeros((new_gaussians.get_xyz.shape[0], 1), device=self.device)
        new_gaussians.denom = torch.zeros((new_gaussians.get_xyz.shape[0], 1), device=self.device)
        
        return new_gaussians
    
    def save_sky_masks(self, sky_masks, output_dir):
        """
        Save sky masks as images and numpy arrays
        
        Args:
            sky_masks: Dictionary of sky masks
            output_dir: Output directory
        """
        mask_dir = os.path.join(output_dir, "sky_masks")
        os.makedirs(mask_dir, exist_ok=True)
        
        print(f"💾 Saving sky masks to {mask_dir}")
        
        for image_name, mask in tqdm(sky_masks.items(), desc="Saving masks"):
            # Save as numpy array
            np.save(os.path.join(mask_dir, f"{image_name}_sky_mask.npy"), mask)
            
            # Save as image
            mask_image = (mask * 255).astype(np.uint8)
            imageio.imwrite(os.path.join(mask_dir, f"{image_name}_sky_mask.png"), mask_image)
        
        # Save mask metadata
        metadata = {
            "depth_threshold": self.depth_threshold,
            "sky_ratio_threshold": self.sky_ratio_threshold,
            "num_masks": len(sky_masks),
            "image_names": list(sky_masks.keys())
        }
        
        with open(os.path.join(mask_dir, "sky_mask_metadata.json"), 'w') as f:
            json.dump(metadata, f, indent=2)
    
    def save_gaussians(self, gaussians, output_path, component_name):
        """
        Save Gaussian model to PLY file
        
        Args:
            gaussians: Gaussian model to save
            output_path: Output PLY file path
            component_name: Component name for logging
        """
        print(f"💾 Saving {component_name} Gaussians to {output_path}")
        
        # Create output directory
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Save as PLY
        gaussians.save_ply(output_path)
    
    def process_mini_gs_output(self, mini_gs_path, output_dir, iteration=30000):
        """
        Process mini-gs output to separate sky and scene
        
        Args:
            mini_gs_path: Path to mini-gs output directory
            output_dir: Output directory for separated components
            iteration: Iteration number to use (default: 30000)
        """
        print(f"🚀 Processing mini-gs output: {mini_gs_path}")
        print(f"📁 Output directory: {output_dir}")
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Load depth maps from train directory (not test)
        depth_dir = os.path.join(mini_gs_path, "train", f"ours_{iteration}", "depth")
        if not os.path.exists(depth_dir):
            # Fallback to test directory if train doesn't exist
            depth_dir = os.path.join(mini_gs_path, "test", f"ours_{iteration}", "depth")
            print(f"⚠️  Train depth directory not found, using test directory: {depth_dir}")
        
        depth_maps, image_names = self.load_depth_maps(depth_dir)
        
        # Create sky masks
        sky_masks = self.create_sky_masks(depth_maps, image_names)
        
        # Save sky masks
        self.save_sky_masks(sky_masks, output_dir)
        
        # Load camera data
        cameras_file = os.path.join(mini_gs_path, "cameras.json")
        with open(cameras_file, 'r') as f:
            cameras_data = json.load(f)
        
        # Load Gaussian model
        ply_path = os.path.join(mini_gs_path, "point_cloud", f"iteration_{iteration}", "point_cloud.ply")
        gaussians = self.load_gaussian_model(ply_path)
        
        # Separate Gaussians
        scene_gaussians, sky_gaussians = self.separate_gaussians(gaussians, sky_masks, cameras_data)
        
        # Save separated Gaussians
        scene_ply_path = os.path.join(output_dir, "scene_gaussians.ply")
        sky_ply_path = os.path.join(output_dir, "sky_gaussians.ply")
        
        self.save_gaussians(scene_gaussians, scene_ply_path, "scene")
        self.save_gaussians(sky_gaussians, sky_ply_path, "sky")
        
        # Save separation metadata
        metadata = {
            "original_gaussians": gaussians.get_xyz.shape[0],
            "scene_gaussians": scene_gaussians.get_xyz.shape[0],
            "sky_gaussians": sky_gaussians.get_xyz.shape[0],
            "depth_threshold": self.depth_threshold,
            "sky_ratio_threshold": self.sky_ratio_threshold,
            "mini_gs_path": mini_gs_path,
            "iteration": iteration
        }
        
        with open(os.path.join(output_dir, "separation_metadata.json"), 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"✅ Processing complete! Results saved to {output_dir}")
        return scene_gaussians, sky_gaussians, sky_masks

def main():
    parser = argparse.ArgumentParser(description="Depth-based Sky Separation Tool")
    parser.add_argument("--mini_gs_path", type=str, required=True, 
                       help="Path to mini-gs output directory")
    parser.add_argument("--output_dir", type=str, required=True,
                       help="Output directory for separated components")
    parser.add_argument("--depth_threshold", type=float, default=50.0,
                       help="Depth threshold for sky identification (meters)")
    parser.add_argument("--sky_ratio_threshold", type=float, default=0.8,
                       help="Ratio of sky pixels to consider as sky view")
    parser.add_argument("--iteration", type=int, default=30000,
                       help="Iteration number to use from mini-gs output")
    parser.add_argument("--device", type=str, default="cuda",
                       help="Device to use for computation")
    
    args = parser.parse_args()
    
    # Create separator
    separator = DepthSkySeparator(
        depth_threshold=args.depth_threshold,
        sky_ratio_threshold=args.sky_ratio_threshold,
        device=args.device
    )
    
    # Process mini-gs output
    scene_gaussians, sky_gaussians, sky_masks = separator.process_mini_gs_output(
        args.mini_gs_path,
        args.output_dir,
        args.iteration
    )

if __name__ == "__main__":
    main()
