#!/bin/bash

# Sky Mask Usage Examples

echo "🎯 Sky Mask Usage Examples"
echo "================================"

echo ""
echo "1. Traditional training (no skybox):"
echo "python train.py -s data -m model"

echo ""
echo "2. Static white skybox training:"
echo "python train.py -s data -m model --enable_skybox --static_white_skybox"

echo ""
echo "3. Trainable skybox training (no sky_mask):"
echo "python train.py -s data -m model --enable_skybox"

echo ""
echo "4. Trainable skybox training (with sky_mask):"
echo "python train.py -s data -m model --enable_skybox --enable_skymask"

echo ""
echo "5. Rendering (with trained skybox):"
echo "python render.py -m model --iteration 7000 --enable_skybox"

echo ""
echo "6. Rendering (with sky_mask):"
echo "python render.py -m model --iteration 7000 --enable_skybox --enable_skymask"

echo ""
echo "📁 Data directory structure:"
echo "data/"
echo "├── images/           # Original images"
echo "├── sky_mask/         # Sky mask images (optional)"
echo "│   ├── image1.png"
echo "│   ├── image2.png"
echo "│   └── ..."
echo "└── sparse/           # COLMAP reconstruction results"
echo "    ├── cameras.bin"
echo "    ├── images.bin"
echo "    └── points3D.bin"

echo ""
echo "🔧 Sky mask generation:"
echo "Use scripts from street_gaussians project to generate sky_mask:"
echo "python script/waymo/generate_sky_mask_dji.py --datadir data --box_threshold 0.3 --text_threshold 0.25"

echo ""
echo "✅ Features:"
echo "- Supports pre-generated sky_mask files"
echo "- Supports automatic sky_mask generation from alpha channel"
echo "- Conditional sampling: only sample cubemap in sky regions"
echo "- Sky loss function: ensures sky regions learn correct transparency"
echo "- Compatible with existing training and rendering pipeline"
