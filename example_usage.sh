#!/bin/bash

# Skybox Function Usage Examples

echo "=== 3D Gaussian Splatting with Skybox ==="
echo ""

# Example 1: No skybox (traditional mode)
echo "1. Traditional mode training (no skybox):"
echo "python train.py -s /path/to/dataset -m outputs/traditional --iterations 30000"
echo ""

# Example 2: Enable trainable skybox mode
echo "2. Trainable skybox mode training:"
echo "python train.py -s /path/to/dataset -m outputs/skybox --iterations 30000 --enable_skybox"
echo ""

# Example 3: Enable static white skybox mode
echo "3. Static white skybox mode training:"
echo "python train.py -s /path/to/dataset -m outputs/static_skybox --iterations 30000 --enable_skybox --static_white_skybox"
echo ""

# Example 4: Use script execution
echo "4. Use script execution (modify scripts/run_dji_ori_skycity_camera.py):"
echo "Add --enable_skybox parameter to the script"
echo ""

# Example 5: Test different resolutions
echo "5. Test different resolutions:"
echo "python train.py -s /path/to/dataset -m outputs/skybox_512 --iterations 1000 --enable_skybox"
echo ""

# Example 6: Rendering commands
echo "6. Rendering commands:"
echo "# Traditional mode rendering"
echo "python render.py -m outputs/traditional -s /path/to/dataset"
echo ""
echo "# Trainable skybox rendering"
echo "python render.py -m outputs/skybox -s /path/to/dataset --enable_skybox"
echo ""
echo "# Static white skybox rendering"
echo "python render.py -m outputs/static_skybox -s /path/to/dataset --enable_skybox --static_white_skybox"
echo ""

echo "=== Parameter Description ==="
echo "--enable_skybox: Enable skybox functionality"
echo "  - Default: False (use traditional background rendering)"
echo "  - Enable: True (use skybox rendering)"
echo ""
echo "--static_white_skybox: Use static white skybox"
echo "  - Default: False (use trainable skybox)"
echo "  - Enable: True (use static white skybox, no training needed)"
echo ""
echo "=== Output Files ==="
echo "When enabling trainable skybox, creates skybox/ folder in model directory containing:"
echo "  - skybox_*.png: Skybox latlong format images"
echo "  - skybox_*.pth: Skybox parameter files"
echo "  - skybox_final.png: Final skybox image"
echo "  - skybox_final.pth: Final skybox parameters"
echo ""
echo "Static white skybox doesn't save parameter files as it's predefined."
