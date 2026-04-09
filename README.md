# img2svg

High-fidelity raster image to SVG converter. Converts PNG, JPG, and WebP images to accurate multi-layer SVGs using color quantization, outline separation, hierarchical stacking, and potrace tracing.

## How it works

1. **Outline/fill separation** - Detects dark outlines separately from interior shading via luminance thresholding
2. **K-means color quantization** - Clusters fill and outline pixels into distinct color groups
3. **Hierarchical stacking** - Each layer includes all layers above it, eliminating white gaps between adjacent color regions
4. **Potrace tracing** - Converts each binary mask to smooth bezier curves
5. **Iterative feedback** (optional) - Renders SVG back to raster, finds error regions, adds correction layers

## Requirements

### System dependencies

- [potrace](http://potrace.sourceforge.net/) - bitmap tracing
- [Inkscape](https://inkscape.org/) - required only for `--feedback` mode (SVG rendering)

### Python dependencies

```
numpy
pillow
opencv-python
scikit-image  # optional, for SSIM metrics in feedback mode
```

### Install on Fedora

```bash
sudo dnf install potrace inkscape
pip install numpy pillow opencv-python scikit-image
```

### Install on Ubuntu/Debian

```bash
sudo apt install potrace inkscape
pip install numpy pillow opencv-python scikit-image
```

### Install on macOS

```bash
brew install potrace inkscape
pip install numpy pillow opencv-python scikit-image
```

## Installation

```bash
# Clone the repo
git clone https://github.com/HalfCrafted/img2svg.git
cd img2svg

# Install Python dependencies
pip install -r requirements.txt

# Option A: Run directly
python img2svg.py input.png

# Option B: Install to PATH
cp img2svg.py ~/.local/bin/img2svg
chmod +x ~/.local/bin/img2svg
img2svg input.png
```

## Usage

```bash
# Basic conversion
img2svg input.png

# Custom output path
img2svg input.png -o output.svg

# More color layers for complex images
img2svg input.png --colors 20

# Fewer colors for simpler graphics
img2svg input.png --colors 8

# Adjust outline color layers
img2svg input.png --outline-colors 5

# Higher trace resolution (default: 1200)
img2svg input.png --resolution 1800

# Enable iterative feedback correction
img2svg input.png --feedback

# More feedback iterations
img2svg input.png --feedback --iterations 8
```

## Options

| Flag | Default | Description |
|------|---------|-------------|
| `-o, --output` | `<input>.svg` | Output SVG path |
| `--colors` | `14` | Number of fill color layers |
| `--outline-colors` | `3` | Number of outline color layers |
| `--resolution` | `1200` | Max trace dimension in pixels |
| `--feedback` | off | Enable iterative feedback correction |
| `--iterations` | `5` | Max feedback iterations |

## Examples

### Protein blob (organic shape with internal shading)

```bash
img2svg protein.png
# SSIM: 0.990, 266 KB, 17 layers
```

### Receptor (geometric shape with clean lines)

```bash
img2svg receptor.webp
# 20 KB, 17 layers
```

### Recoloring workflow

Tint the source image first, then trace for best results:

```python
import colorsys
from PIL import Image
import numpy as np

img = Image.open('input.png').convert('RGBA')
arr = np.array(img, dtype=np.float64)

target_hue = 90 / 360  # green

for y in range(arr.shape[0]):
    for x in range(arr.shape[1]):
        r, g, b, a = arr[y, x]
        if a < 128:
            continue
        h, s, v = colorsys.rgb_to_hsv(r/255, g/255, b/255)
        if v > 0.92 and s < 0.05:
            continue
        nr, ng, nb = colorsys.hsv_to_rgb(target_hue, s, v)
        arr[y, x, :3] = [nr*255, ng*255, nb*255]

Image.fromarray(arr.astype(np.uint8)).save('tinted.png')
```

Then trace the tinted image:

```bash
img2svg tinted.png -o output.svg
```

## How it compares

Tested on a 1952x2200 protein illustration:

| Metric | Value |
|--------|-------|
| SSIM | 0.990 |
| PSNR | 41.0 dB |
| MSE | 5.1 |

## License

MIT
