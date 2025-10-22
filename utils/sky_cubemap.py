import torch
import torch.nn as nn
import numpy as np
import imageio
import os
import math
import nvdiffrast.torch as dr
from utils.general_utils import get_expon_lr_func
from utils.sh_utils import RGB2SH
from simple_knn._C import distCUDA2

class SkyCubeMap(nn.Module):
    def __init__(self, resolution=512, white_background=True, device='cuda', static_white=False):
        super().__init__()

        self.resolution = resolution
        self.white_background = white_background
        self.device = device
        self.static_white = static_white  # Whether to use static white skybox

        eps = 1e-3

        if self.static_white:
            # Static white skybox, no training needed
            if self.white_background:
                base = torch.ones(6, self.resolution, self.resolution, 3, device=device, dtype=torch.float)
            else:
                base = torch.zeros(6, self.resolution, self.resolution, 3, device=device, dtype=torch.float)
            self.sky_cube_map = nn.Parameter(base, requires_grad=False)
        else:
            # Trainable skybox
            if self.white_background:
                base = torch.ones(6, self.resolution, self.resolution, 3, device=device, dtype=torch.float) * (1. - eps)
            else:
                base = torch.zeros(6, self.resolution, self.resolution, 3, device=device, dtype=torch.float) + eps
            self.sky_cube_map = nn.Parameter(base, requires_grad=True)
        
        # Pre-allocate sky color cache
        self.max_h, self.max_w = 1080, 1920
        if white_background:
            self.sky_color = torch.ones((self.max_h, self.max_w, 3), device=device, dtype=torch.float)
        else:
            self.sky_color = torch.zeros((self.max_h, self.max_w, 3), device=device, dtype=torch.float)

    def training_setup(self, lr_init=0.01, lr_final=0.0001, max_steps=30000):
        """Setup training parameters"""
        if self.static_white:
            # Static white skybox doesn't need optimizer
            self.optimizer = None
            self.sky_cube_map_scheduler_args = None
            return
            
        params = [{'params': [self.sky_cube_map], 'lr': lr_init, 'name': 'sky_cube_map'}]
        self.optimizer = torch.optim.Adam(params=params, lr=0, eps=1e-15)

        self.sky_cube_map_scheduler_args = get_expon_lr_func(
            lr_init=lr_init,
            lr_final=lr_final,
            max_steps=max_steps,
        )

    def update_learning_rate(self, iteration):
        """Update learning rate"""
        if self.static_white or self.optimizer is None:
            return
            
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "sky_cube_map":
                lr = self.sky_cube_map_scheduler_args(iteration)
                param_group['lr'] = lr

    def update_optimizer(self):
        """Optimizer step"""
        if self.static_white or self.optimizer is None:
            return
            
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)

    def state_dict(self):
        """Return skybox state dictionary"""
        return {
            'sky_cube_map': self.sky_cube_map,
            'resolution': self.resolution,
            'white_background': self.white_background,
            'optimizer': self.optimizer.state_dict() if hasattr(self, 'optimizer') else None
        }

    def load_state_dict(self, state_dict):
        """Load skybox state"""
        self.sky_cube_map.data = state_dict['sky_cube_map']
        if 'optimizer' in state_dict and state_dict['optimizer'] is not None and hasattr(self, 'optimizer') and self.optimizer is not None:
            self.optimizer.load_state_dict(state_dict['optimizer'])

    def get_ray_directions(self, camera, perturb=False):
        """Get ray directions from camera - using reference implementation method"""
        H, W = camera.image_height, camera.image_width
        
        # World to camera transformation matrix
        w2c = camera.world_view_transform.transpose(0, 1)
        R, T = w2c[:3, :3], w2c[:3, 3]
        
        # Use camera intrinsic matrix K if available, otherwise calculate manually
        if hasattr(camera, 'K') and camera.K is not None:
            K = camera.K
        else:
            # Calculate intrinsic matrix manually
            fx = W / (2 * math.tan(camera.FoVx * 0.5))
            fy = H / (2 * math.tan(camera.FoVy * 0.5))
            cx, cy = W * 0.5, H * 0.5
            K = torch.tensor([[fx, 0, cx],
                             [0, fy, cy],
                             [0, 0, 1]], device=self.device, dtype=torch.float32)
        
        # Calculate camera origin
        rays_o = -torch.matmul(R.T, T).squeeze()
        
        # Calculate pixel world coordinates
        i, j = torch.meshgrid(torch.arange(W, dtype=torch.float32, device=self.device),
                              torch.arange(H, dtype=torch.float32, device=self.device),
                              indexing='xy')
        
        if perturb:
            # Add random perturbation during training
            perturb_i = torch.rand(H, W, device=self.device)
            perturb_j = torch.rand(H, W, device=self.device)
            xy1 = torch.stack([i + perturb_i, j + perturb_j, torch.ones_like(i)], dim=2)
        else:
            xy1 = torch.stack([i + 0.5, j + 0.5, torch.ones_like(i)], dim=2)
        
        # Pixel coordinates to camera coordinates
        # Use 3x3 matrix inverse (more stable)
        K_inv = torch.inverse(K)
        pixel_camera = torch.matmul(xy1, K_inv.T)
        
        # Camera coordinates to world coordinates
        pixel_world = torch.matmul(pixel_camera - T.squeeze(), R)
        
        # Calculate ray directions
        rays_d = pixel_world - rays_o.unsqueeze(0).unsqueeze(0)
        rays_d = rays_d / torch.norm(rays_d, dim=2, keepdim=True)
        
        return rays_d



    def forward(self, camera, alpha=None, perturb=True, is_training=True, debug_sky_mask=False, model_path=None, iter=None):
        """Forward pass, return sky color """
        H, W = camera.image_height, camera.image_width
        
        # Get sky mask
        sky_mask = None
        # print(f"🔍 Camera object debug:")
        # print(f"   - camera type: {type(camera)}")
        # print(f"   - hasattr(camera, 'guidance'): {hasattr(camera, 'guidance')}")
        # if hasattr(camera, 'guidance'):
        #     print(f"   - camera.guidance: {camera.guidance}")
        #     print(f"   - 'sky_mask' in camera.guidance: {'sky_mask' in camera.guidance}")
        # print(f"   - hasattr(camera, 'image_path'): {hasattr(camera, 'image_path')}")
        # if hasattr(camera, 'image_path'):
        #     print(f"   - camera.image_path: {camera.image_path}")
        
        # print(f"🔍 Camera debug info:")
        # print(f"   - hasattr(camera, 'guidance'): {hasattr(camera, 'guidance')}")
        # if hasattr(camera, 'guidance'):
        #     print(f"   - camera.guidance: {camera.guidance}")
        #     print(f"   - 'sky_mask' in camera.guidance: {'sky_mask' in camera.guidance}")
        if hasattr(camera, 'guidance') and 'sky_mask' in camera.guidance:
            sky_mask = camera.guidance['sky_mask']
            # print(f"   - sky_mask type: {type(sky_mask)}")
            if sky_mask is not None:
                # print(f"   - sky_mask shape: {sky_mask.shape if hasattr(sky_mask, 'shape') else 'None'}")
                # Ensure sky_mask is tensor format
                if not isinstance(sky_mask, torch.Tensor):
                    sky_mask = torch.from_numpy(sky_mask).to(self.device)
                sky_mask = sky_mask.bool()
                # print(f"   - Converted sky_mask shape: {sky_mask.shape}")
                
                # Debug info: sky_mask size and content
                # print(f"🔍 Sky Mask debug info:")
                # print(f"   - Image size: {H}x{W}")
                # print(f"   - Sky mask size: {sky_mask.shape}")
                # print(f"   - Sky mask type: {sky_mask.dtype}")
                # print(f"   - Sky mask value range: [{sky_mask.min().item():.3f}, {sky_mask.max().item():.3f}]")
                # print(f"   - Sky pixel count: {sky_mask.sum().item()}/{sky_mask.numel()} ({sky_mask.sum().item()/sky_mask.numel()*100:.1f}%)")
                
                # Size adjustment moved to unified processing location
            # else:
            #     print(f"   - sky_mask is None")
        # else:
        #     print(f"   - No sky_mask found in guidance")
                    
        if sky_mask is None and alpha is not None:
            # Generate sky mask from alpha channel
            if alpha.dim() == 3:
                alpha = alpha.squeeze(0)  # [H, W]
            sky_mask = (1 - alpha) > 1e-3  # High transparency regions are considered sky
            # print(f"🔍 Generated Sky Mask from Alpha: {sky_mask.shape}, sky pixels: {sky_mask.sum().item()}/{sky_mask.numel()}")
        
        # Unified processing of sky_mask size adjustment
        if sky_mask is not None:
            if sky_mask.shape != (H, W):
                sky_mask = torch.nn.functional.interpolate(
                    sky_mask.unsqueeze(0).unsqueeze(0).float(), 
                    size=(H, W), 
                    mode='nearest'
                ).squeeze(0).squeeze(0).bool()
        
        # Get ray directions
        ray_directions = self.get_ray_directions(camera, perturb=perturb)  # [H, W, 3]
        
        # # Debug info: ray direction range
        # print(f"🔍 Ray direction debug info:")
        # print(f"   - Ray direction shape: {ray_directions.shape}")
        # print(f"   - X range: [{ray_directions[..., 0].min().item():.3f}, {ray_directions[..., 0].max().item():.3f}]")
        # print(f"   - Y range: [{ray_directions[..., 1].min().item():.3f}, {ray_directions[..., 1].max().item():.3f}]")
        # print(f"   - Z range: [{ray_directions[..., 2].min().item():.3f}, {ray_directions[..., 2].max().item():.3f}]")
        # print(f"   - Ray length range: [{torch.norm(ray_directions, dim=-1).min().item():.3f}, {torch.norm(ray_directions, dim=-1).max().item():.3f}]")
        
        if sky_mask is None:
            # Sample cubemap for entire image
            sky_color = dr.texture(self.sky_cube_map[None, ...].sigmoid(), 
                                  ray_directions[None, ...], 
                                  filter_mode='linear', 
                                  boundary_mode='cube')
            sky_color = sky_color[0].permute(2, 0, 1).clamp(0., 1.)  # [3, H, W]
        else:
            # Conditional sampling: only sample cubemap in sky regions
            if is_training:
                # During training: create new tensor
                if self.white_background:
                    sky_color = torch.ones((H, W, 3), device=self.device, dtype=torch.float32)
                else:
                    sky_color = torch.zeros((H, W, 3), device=self.device, dtype=torch.float32)
            else:
                # During inference: use pre-allocated cache (optimization)
                if H <= self.max_h and W <= self.max_w:
                    sky_color = self.sky_color[:H, :W, :].clone()
                else:
                    # If size exceeds cache, create new tensor
                    sky_color = torch.zeros((H, W, 3), device=self.device, dtype=torch.float32)
                
                if self.white_background:
                    sky_color.fill_(1.0)
                else:
                    sky_color.fill_(0.0)
            
            # Only sample cubemap in sky regions
            if sky_mask.sum() > 0:
                rays_d_masked = ray_directions[sky_mask]  # [N, 3]
                sky_color_masked = dr.texture(self.sky_cube_map[None, ...].sigmoid(), 
                                            rays_d_masked[None, None, ...], 
                                            filter_mode='linear', 
                                            boundary_mode='cube')
                sky_color_masked = sky_color_masked.squeeze(0).squeeze(0)  # [N, 3]
                sky_color[sky_mask] = sky_color_masked
            
            sky_color = sky_color.permute(2, 0, 1).clamp(0., 1.)  # [3, H, W]

        # Ensure output shape matches input image
        if sky_color.shape[1:] != (H, W):
            sky_color = torch.nn.functional.interpolate(
                sky_color.unsqueeze(0), 
                size=(H, W), 
                mode='bilinear', 
                align_corners=False
            ).squeeze(0)
        
        # Debug mode: save sky_mask visualization
        if debug_sky_mask and sky_mask is not None and iter%100==0:
            self._save_sky_mask_debug(sky_color, sky_mask, camera, H, W, model_path, iter)
        
        return sky_color

    def _save_sky_mask_debug(self, sky_color, sky_mask, camera, H, W, model_path=None, iter=None):
        """Save sky_mask debug visualization"""
        import os
        import imageio
        import numpy as np
        import cv2
        
        # Create debug directory - following the pattern of debug_skybox_faces
        debug_dir = os.path.join(model_path, "skybox", "sky_mask_debug")
        # print(f"🔍 Debug directory: {debug_dir}")
        # print(f"🔍 camera.image_name: {camera.image_name}")
        os.makedirs(debug_dir, exist_ok=True)
        
        # Only take filename part to avoid path issues
        image_name = os.path.basename(camera.image_name)
        
        # Save original sky color
        sky_color_np = (sky_color.permute(1, 2, 0).detach().cpu().numpy() * 255).astype(np.uint8)
        imageio.imwrite(os.path.join(debug_dir, f"sky_color_{image_name}_{iter}.png"), sky_color_np)
        
        # Save sky mask
        sky_mask_np = (sky_mask.detach().cpu().numpy() * 255).astype(np.uint8)
        imageio.imwrite(os.path.join(debug_dir, f"sky_mask_{image_name}_{iter}.png"), sky_mask_np)
        
        # Create visualization: red for sky regions, green for non-sky regions
        visualization = np.zeros((H, W, 3), dtype=np.uint8)
        sky_mask_cpu = sky_mask.detach().cpu().numpy()
        visualization[sky_mask_cpu] = [255, 0, 0]  # Sky regions: red
        visualization[~sky_mask_cpu] = [0, 255, 0]  # Non-sky regions: green
        imageio.imwrite(os.path.join(debug_dir, f"sky_mask_vis_{image_name}_{iter}.png"), visualization)
        
        # Create mixed visualization: sky color + mask overlay
        mixed_vis = sky_color_np.copy()
        mixed_vis[sky_mask_cpu] = mixed_vis[sky_mask_cpu] * 0.7 + np.array([255, 0, 0]) * 0.3  # Add red to sky regions
        imageio.imwrite(os.path.join(debug_dir, f"sky_mixed_{image_name}_{iter}.png"), mixed_vis.astype(np.uint8))
        
        # New: load and save original input image for comparison
        try:
            # print(f"🔍 Camera info debug:")
            # print(f"   - camera.image_path: {getattr(camera, 'image_path', 'None')}")
            # print(f"   - camera.image_name: {getattr(camera, 'image_name', 'None')}")
            # print(f"   - hasattr(camera, 'image_path'): {hasattr(camera, 'image_path')}")
            
            if hasattr(camera, 'image_path') and camera.image_path and os.path.exists(camera.image_path):
                original_image = cv2.imread(camera.image_path)
                if original_image is not None:
                    # Resize original image to match current rendering size
                    original_image_resized = cv2.resize(original_image, (W, H))
                    imageio.imwrite(os.path.join(debug_dir, f"original_{image_name}_{iter}.png"), original_image_resized)
                    # print(f"🔍 Saved original input image: {camera.image_path}")
                    
                    # Create comparison image: original image + sky_mask overlay
                    comparison = original_image_resized.copy()
                    # Add semi-transparent red overlay in sky regions
                    comparison[sky_mask_cpu] = comparison[sky_mask_cpu] * 0.7 + np.array([0, 0, 255]) * 0.3  # BGR format
                    imageio.imwrite(os.path.join(debug_dir, f"comparison_{image_name}_{iter}.png"), comparison)
                    # print(f"🔍 Saved comparison image (original+mask)")
                # else:
                #     print(f"⚠️  Cannot read original image: {camera.image_path}")
            # else:
            #     print(f"⚠️  Original image path does not exist or is empty: {getattr(camera, 'image_path', 'None')}")
        except Exception as e:
            # print(f"⚠️  Error saving original image: {e}")
            pass
        
        # print(f"🔍 Saved sky_mask debug images to: {debug_dir}")

    def save_cubemap(self, save_path):
        """Save cubemap as latlong format"""
        sky_latlong = self.cubemap_to_latlong(self.sky_cube_map, [self.resolution, self.resolution * 2])
        sky_latlong = (sky_latlong.clamp(0., 1.).detach().cpu().numpy() * 255).astype(np.uint8)
        imageio.imwrite(save_path, sky_latlong)

    def cubemap_to_latlong(self, cubemap, res):
        """Convert cubemap to latlong format - using original method"""
        gy, gx = torch.meshgrid(torch.linspace(0.0 + 1.0 / res[0], 1.0 - 1.0 / res[0], res[0], device=self.device),
                                torch.linspace(-1.0 + 1.0 / res[1], 1.0 - 1.0 / res[1], res[1], device=self.device),
                                indexing='ij')

        sintheta, costheta = torch.sin(gy * np.pi), torch.cos(gy * np.pi)
        sinphi, cosphi = torch.sin(gx * np.pi), torch.cos(gx * np.pi)

        reflvec = torch.stack((
            sintheta * sinphi,
            costheta,
            -sintheta * cosphi
        ), dim=-1)
            
        # Use nvdiffrast for sampling
        return dr.texture(cubemap[None, ...], reflvec[None, ...].contiguous(), 
                         filter_mode='linear', boundary_mode='cube')[0]

def load_skybox_from_checkpoint(skybox_path, device='cuda'):
    """
    Load skybox from checkpoint
    
    Args:
        skybox_path: Skybox file path
        device: Device
    
    Returns:
        SkyCubeMap: Loaded skybox object
    """
    if not os.path.exists(skybox_path):
        raise FileNotFoundError(f"Skybox file not found: {skybox_path}")
    
    # Load state dictionary
    state_dict = torch.load(skybox_path, map_location=device)
    
    # Create skybox object
    sky_cubemap = SkyCubeMap(
        resolution=state_dict['resolution'],
        white_background=state_dict['white_background'],
        device=device
    )
    
    # Initialize training parameters (ensure optimizer exists)
    sky_cubemap.training_setup()
    
    # Load state
    sky_cubemap.load_state_dict(state_dict)
    
    return sky_cubemap

def blend_with_skybox(rendered_rgb, alpha, sky_color):
    """
    Blend rendered RGB with skybox
    
    Args:
        rendered_rgb: [3, H, W] - Rendered RGB image
        alpha: [1, H, W] or [H, W] - Alpha channel
        sky_color: [3, H, W] - Sky color
    
    Returns:
        final_color: [3, H, W] - Final blended color
    """
    # Ensure alpha dimensions are correct
    if alpha.dim() == 3:
        alpha = alpha.squeeze(0)  # [H, W]
    
    # Expand alpha dimension to match RGB
    alpha = alpha.unsqueeze(0)  # [1, H, W]
    
    # Ensure all tensors are on the same device
    rendered_rgb = rendered_rgb.to(alpha.device)
    sky_color = sky_color.to(alpha.device)
    
    # Blending formula: final = rgb + (1 - alpha) * sky
    final_color =  rendered_rgb + (1 - alpha) * sky_color
    
    return final_color

def create_static_white_skybox(resolution=512, white_background=True, device='cuda'):
    """
    Create static white skybox
    
    Args:
        resolution: Skybox resolution
        white_background: Whether to use white background
        device: Device
    
    Returns:
        SkyCubeMap: Static white skybox instance
    """
    sky_cubemap = SkyCubeMap(
        resolution=resolution,
        white_background=white_background,
        device=device,
        static_white=True
    )
    
    # Setup training parameters (though optimizer won't be used)
    sky_cubemap.training_setup()
    
    return sky_cubemap

