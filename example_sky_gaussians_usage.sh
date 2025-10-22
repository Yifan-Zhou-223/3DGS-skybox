#!/bin/bash

# Sky Gaussians Usage Examples

echo "=== 3D Gaussian Splatting with Sky Gaussians ==="
echo ""

# Example 1: Traditional mode (no skybox)
echo "1. Traditional mode (no skybox):"
echo "python train.py -s /path/to/dataset -m outputs/traditional --iterations 30000"
echo ""

# Example 2: Cubemap skybox mode
echo "2. Cubemap skybox mode:"
echo "python train.py -s /path/to/dataset -m outputs/cubemap --iterations 30000 --enable_skybox --sky_type cubemap"
echo ""

# Example 3: Sky gaussians mode (NEW ARCHITECTURE)
echo "3. Sky gaussians mode (with separate Gaussian models):"
echo "python train.py -s /path/to/dataset -m outputs/sky_gaussians --iterations 30000 --enable_skybox --sky_type gaussian --skybox_points 2000"
echo ""

# Example 4: Static white skybox
echo "4. Static white skybox:"
echo "python train.py -s /path/to/dataset -m outputs/static_white --iterations 30000 --enable_skybox --sky_type cubemap --static_white_skybox"
echo ""

# Example 5: Rendering commands
echo "5. Rendering commands:"
echo "# Traditional mode rendering"
echo "python render.py -m outputs/traditional -s /path/to/dataset"
echo ""
echo "# Cubemap skybox rendering"
echo "python render.py -m outputs/cubemap -s /path/to/dataset --enable_skybox --sky_type cubemap"
echo ""
echo "# Sky gaussians rendering"
echo "python render.py -m outputs/sky_gaussians -s /path/to/dataset --enable_skybox --sky_type gaussian"
echo ""

echo "=== Parameter Descriptions ==="
echo "--enable_skybox: Enable sky rendering"
echo "  - Default: False (use traditional background rendering)"
echo "  - Enable: True (use sky renderer)"
echo ""
echo "--sky_type: Type of sky renderer"
echo "  - 'cubemap': Use cubemap-based sky rendering"
echo "  - 'gaussian': Use Gaussian points for sky rendering"
echo ""
echo "--skybox_points: Number of sky Gaussian points (only for gaussian type)"
echo "  - Default: 1000"
echo "  - Higher values: Better sky quality but more memory usage"
echo ""
echo "--static_white_skybox: Use static white skybox (only for cubemap type)"
echo "  - Default: False (use trainable skybox)"
echo "  - Enable: True (use static white skybox, no training needed)"
echo ""

echo "=== Output Files ==="
echo "When using sky gaussians, the following files will be created in model_path/skybox/:"
echo "  - sky_gaussians_*.pth: Sky gaussians parameters for each iteration"
echo "  - sky_gaussians_final.pth: Final sky gaussians parameters"
echo ""
echo "When using cubemap skybox, the following files will be created in model_path/skybox/:"
echo "  - skybox_*.png: Skybox latlong format images"
echo "  - skybox_*.pth: Skybox parameters for each iteration"
echo "  - skybox_final.png: Final skybox image"
echo "  - skybox_final.pth: Final skybox parameters"
echo ""

echo "=== Architecture Comparison ==="
echo "| Feature | Cubemap | Sky Gaussians (Old) | Sky Gaussians (New) |"
echo "|---------|---------|---------------------|-------------------|"
echo "| Model Type | nn.Module | nn.Module | GaussianModel |"
echo "| Memory Usage | High (texture) | Low (point cloud) | Low (point cloud) |"
echo "| Training Speed | Fast | Medium | Fast |"
echo "| Sky Quality | High | Medium | High |"
echo "| Integration | Easy | Hard | Easy |"
echo "| Data Separation | No | No | Yes (sky_mask) |"
echo "| Model Merging | No | No | Yes |"
echo "| Densification | N/A | Disabled | Disabled |"
echo "| Parameter Consistency | N/A | Manual | Automatic |"
echo ""

echo "=== Usage Tips ==="
echo "1. For high-quality sky textures, use cubemap mode"
echo "2. For memory-constrained environments, use gaussian mode"
echo "3. For scenes with complex sky distributions, use gaussian mode"
echo "4. For simple white backgrounds, use static white skybox"
echo "5. Adjust --skybox_points based on scene complexity and available memory"
