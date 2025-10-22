# 3D Gaussian Splatting with Sky Rendering

Enhanced 3D Gaussian Splatting with multiple sky rendering methods including traditional, cubemap, and Skygaussian approaches.

## Features

- **Traditional Mode**: Standard 3D Gaussian Splatting without skybox
- **Static White Skybox**: Simple white background skybox
- **Cubemap Skybox**: 6-face cube map sky rendering
- **SkyGaussian**: SkyGaussian rendering with Gaussian points
- **Staged Training**: Separate scene and sky training to avoid interference

## Quick Start

### Setup
```bash
conda env create --file environment.yml
conda activate gaussian_splatting
```
**Using the diff-gaussian-rasterization-with-alpha**

### Training Methods

#### 1. Traditional Mode (No Skybox)
```bash
python train.py -s /path/to/dataset -m outputs/traditional --iterations 30000
```

#### 2. Cubemap Skybox
```bash
# Trainable cubemap
python train.py -s /path/to/dataset -m outputs/cubemap \
    --enable_skybox --sky_type cubemap --iterations 30000

# Static white cubemap
python train.py -s /path/to/dataset -m outputs/static_white \
    --enable_skybox --sky_type cubemap --static_white_skybox --iterations 30000
```

#### 3. Staged Training (Skygaussian)
```bash
# Stage 1: Train scene (with sky mask)
python train.py -s /path/to/dataset -m output/stage1_scene \
    --enable_skybox --enable_skymask --sky_type gaussian \
    --iterations 30000

# Stage 2: Train sky (with custom densification)
python train_sky.py -s /path/to/dataset -m output/stage1_scene \
    --model_path output/stage1_scene --enable_skybox --enable_skymask \
    --sky_type gaussian --use_optimized_sky --sphere_radius 25.0 \
    --sphere_center 0 0 0 --skybox_points 100000 \
    --sky_densify_grad_threshold 0.0001 --sky_densify_max_ratio 0.005 \
    --iterations 30000
```

#### 4. Depth-Separated Training (Advanced) (still have some problems)
```bash
# Complete pipeline: separation + two-stage training
python process_depth_separated_training.py \
    --mini_gs_path /path/to/mini_gs/output \
    --dataset_path /path/to/dataset \
    --output_dir output/depth_separated \
    --depth_threshold 50.0 \
    --stage1_iterations 10000 \
    --stage2_iterations 5000

# Individual steps
python process_depth_separated_training.py \
    --mini_gs_path /path/to/mini_gs/output \
    --dataset_path /path/to/dataset \
    --output_dir output/depth_separated \
    --skip_stage1 --skip_stage2 --skip_rendering  # Only separation
```

### Rendering

#### Traditional Rendering
```bash
python render.py -m outputs/traditional -s /path/to/dataset
```

#### Skybox Rendering
```bash
# Cubemap rendering
python render.py -m outputs/cubemap -s /path/to/dataset --enable_skybox --sky_type cubemap

# Gaussian sky rendering
python render.py -m outputs/sky_gaussians -s /path/to/dataset --enable_skybox --sky_type gaussian
```

### Video Rendering

#### Basic Video
```bash
python render_video.py -m /path/to/model --fps 30 --n_frames 1500
```

#### Camera Path Interpolation
```bash
python render_video_advanced.py -m /path/to/model \
    --interpolate_path --num_interpolated_frames 500 --fps 30
```

## Key Parameters

| Parameter | Description | Options | Default |
|-----------|-------------|---------|---------|
| `--enable_skybox` | Enable sky rendering | True/False | False |
| `--sky_type` | Sky rendering type | `cubemap`/`gaussian` | - |
| `--skybox_points` | Number of sky Gaussian points | Integer | 1000 |
| `--static_white_skybox` | Use static white skybox | True/False | False |
| `--sky_densify_grad_threshold` | Gradient threshold for sky densification | Float | 0.0002 |
| `--sky_densify_max_ratio` | Max ratio of sky points to densify per iteration | Float | 0.01 |
| `--depth_threshold` | Depth threshold for sky identification (meters) | Float | 50.0 |
| `--stage1_iterations` | Iterations for scene training stage | Integer | 10000 |
| `--stage2_iterations` | Iterations for sky training stage | Integer | 5000 |
| `--iterations` | Training iterations | Integer | 30000 |
| `--resolution` | Image resolution | 1/2/4/8 or pixels | Auto |

## Data Format

```
dataset/
├── images/           # Input images
├── sparse/          # COLMAP reconstruction
│   └── 0/
│       ├── cameras.bin
│       ├── images.bin
│       └── points3D.bin
└── sky_mask/        # Sky masks (optional)
    ├── image1.png
    └── ...
```

## Method Comparison

| Feature | Traditional | Cubemap | Gaussian Sky | Staged Training |
|---------|-------------|---------|-------------|-----------------|
| **Memory Usage** | Low | High | Medium | Medium |
| **Training Speed** | Fast | Fast | Fast | Medium |
| **Sky Quality** | N/A | High | High | High |
| **Data Separation** | No | No | Yes | Yes |
| **Use Case** | Simple scenes | High-quality sky | Memory-constrained | Complex scenes |

## Usage Scenarios

### High-Quality Sky Textures
- **Recommended**: Cubemap skybox
- **Use case**: Architectural visualization, game development
- **Command**: `--enable_skybox --sky_type cubemap`

### Memory-Constrained Environments
- **Recommended**: Gaussian sky points
- **Use case**: Mobile devices, real-time rendering
- **Command**: `--enable_skybox --sky_type gaussian --skybox_points 1000`

### Simple Backgrounds
- **Recommended**: Static white skybox
- **Use case**: Indoor scenes, product visualization
- **Command**: `--enable_skybox --static_white_skybox`

### Complex Sky Distributions
- **Recommended**: Staged training + Gaussian sky points
- **Use case**: Outdoor scenes, drone footage
- **Command**: Use staged training approach

## Advanced Features

### Sky Mask Integration
```bash
# Generate sky masks
python script/waymo/generate_sky_mask_dji.py --datadir data --box_threshold 0.3 --text_threshold 0.25

# Training with sky mask
python train.py -s data -m model --enable_skybox --enable_skymask
```

### Performance Optimization

#### Training Acceleration
```bash
pip uninstall diff-gaussian-rasterization -y
cd submodules/diff-gaussian-rasterization
rm -r build
git checkout 3dgs_accel
pip install .
python train.py -s data -m model --optimizer_type sparse_adam
```

#### Memory Optimization
```bash
python train.py -s data -m model --data_device cpu
```

### Depth Regularization
```bash
python train.py -s data -m model -d /path/to/depth/maps
```

### Exposure Compensation
```bash
python train.py -s data -m model \
    --exposure_lr_init 0.001 --exposure_lr_final 0.0001 \
    --exposure_lr_delay_steps 5000 --exposure_lr_delay_mult 0.001 \
    --train_test_exp
```

### Anti-aliasing
```bash
python train.py -s data -m model --antialiasing
```

## Output Files

### Traditional Mode
```
outputs/traditional/
├── chkpnt30000.pth
└── point_cloud/
```

### Cubemap Mode
```
outputs/cubemap/
├── chkpnt30000.pth
└── skybox/
    ├── skybox_*.png
    ├── skybox_*.pth
    ├── skybox_final.png
    └── skybox_final.pth
```

### Gaussian Sky Mode
```
outputs/sky_gaussians/
├── chkpnt30000.pth
└── skybox/
    ├── sky_gaussians_*.pth
    ├── sky_gaussians_final.pth
    └── sky_gaussians_final.ply
```

### Staged Training
```
output/
├── stage1_scene/           # Stage 1: Scene training
│   ├── chkpnt30000.pth
│   └── skybox/
└── final/                 # Final combined result
    ├── chkpnt30000.pth
    └── skybox/
        ├── sky_gaussians_final.pth
        └── sky_gaussians_final.ply
```

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   - Reduce `--skybox_points` count
   - Use `--data_device cpu`
   - Lower image resolution

2. **Sky and Scene Interference**
   - Use staged training
   - Ensure sky_mask is correctly generated
   - Adjust training parameters

3. **Video Rendering Fails**
   - Check OpenCV installation
   - Try different output formats
   - Reduce rendering frame count

### Debug Mode
```bash
# Enable debug mode
python train.py -s data -m model --debug

# Debug sky mask
python train.py -s data -m model --debug_sky_mask
```

## File Structure

```
gaussian-splatting-skybox-cubmap-skygs/
├── train.py                    # Main training script
├── train_sky.py               # Sky-specific training script
├── render.py                  # Rendering script
├── render_video*.py           # Video rendering scripts
├── scene/
│   ├── gaussian_model.py      # Scene Gaussian model
│   └── sky_gaussian_model.py  # Sky Gaussian model
├── gaussian_renderer/
│   └── sky_renderer.py        # Sky renderer
├── utils/
│   └── sky_cubemap.py         # Cubemap skybox utilities
├── scripts/                   # Run scripts
├── example_*.sh              # Usage example scripts
└── *.md                      # Documentation files
```

## Examples

### Basic Training Examples
```bash
# Traditional mode
python train.py -s data -m model

# Cubemap skybox
python train.py -s data -m model --enable_skybox --sky_type cubemap

# Gaussian sky points
python train.py -s data -m model --enable_skybox --sky_type gaussian --skybox_points 2000

# Static white skybox
python train.py -s data -m model --enable_skybox --static_white_skybox
```

### Rendering Examples
```bash
# Traditional rendering
python render.py -m model -s data

# Skybox rendering
python render.py -m model -s data --enable_skybox --sky_type cubemap

# Video rendering
python render_video.py -m model --fps 30 --n_frames 1500
```

## Performance Tips

1. **For high-quality results**: Use cubemap mode
2. **For memory efficiency**: Use Gaussian sky points
3. **For complex scenes**: Use staged training
4. **For simple backgrounds**: Use static white skybox
5. **For training speed**: Use sparse Adam optimizer

## License

This project follows the original 3D Gaussian Splatting project license terms.

## Acknowledgments

- Original 3D Gaussian Splatting project
- Taming-3DGS acceleration optimization
- Depth Anything v2 depth estimation
- All contributors and users