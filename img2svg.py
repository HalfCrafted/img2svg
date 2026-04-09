#!/usr/bin/env python3
"""
img2svg - High-fidelity raster image to SVG converter.

Converts PNG/JPG images to accurate SVGs using multi-layer color quantization,
outline separation, hierarchical stacking, and potrace tracing.
Optionally runs iterative feedback correction to refine the result.

Requirements: potrace, inkscape (for feedback mode), python3 with
              numpy, pillow, opencv-python, scikit-image (for metrics)

Usage:
    img2svg input.png                     # Basic conversion
    img2svg input.png -o output.svg       # Custom output path
    img2svg input.png --colors 20         # More color layers
    img2svg input.png --feedback          # Enable iterative correction
    img2svg input.png --feedback --iterations 8  # More correction passes
"""
import subprocess
import sys
import tempfile
import os
import re
import argparse

import numpy as np
from PIL import Image
import cv2


# ── Tracing helpers ──────────────────────────────────────────────

def mask_to_pbm(mask):
    """Pack binary mask to PBM P4 format."""
    h, w = mask.shape
    row_bytes = (w + 7) // 8
    packed = np.zeros((h, row_bytes), dtype=np.uint8)
    for bit_pos in range(8):
        cols = np.arange(bit_pos, w, 8)
        byte_idx = cols // 8
        if len(cols) > 0:
            packed[:, byte_idx] |= (mask[:, cols] > 0).astype(np.uint8) << (7 - bit_pos)
    return f'P4\n{w} {h}\n'.encode() + packed.tobytes()


def trace_mask(mask, color, tmpdir, turdsize=3, alphamax=1.0, opttol=0.1):
    """Trace binary mask with potrace, return SVG <g> element string."""
    pbm = os.path.join(tmpdir, 'l.pbm')
    svg = os.path.join(tmpdir, 'l.svg')
    with open(pbm, 'wb') as f:
        f.write(mask_to_pbm(mask))

    r, g, b = color
    proc = subprocess.run([
        'potrace', pbm, '-s', '-o', svg,
        '--color', f'#{r:02x}{g:02x}{b:02x}',
        '--turdsize', str(turdsize),
        '--alphamax', str(alphamax),
        '--opttolerance', str(opttol),
    ], capture_output=True, text=True)
    if proc.returncode != 0:
        return None

    with open(svg) as f:
        content = f.read()

    m = re.search(r'<g[^>]*transform="([^"]*)"[^>]*>(.*?)</g>', content, re.DOTALL)
    if m:
        transform, inner = m.group(1), m.group(2)
        hex_c = f'#{r:02x}{g:02x}{b:02x}'
        inner = re.sub(r'fill="[^"]*"', f'fill="{hex_c}"', inner)
        return f'<g transform="{transform}" fill="{hex_c}">\n{inner}\n</g>'
    return None


def smooth(mask, k=3):
    """Morphological smooth."""
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kern), cv2.MORPH_OPEN, kern)


# ── Color analysis ───────────────────────────────────────────────

def separate_outline_fill(img_rgba, bg_thresh=235, dark_thresh=110):
    """Split image into background, outline, and fill regions."""
    arr = np.array(img_rgba)
    h, w = arr.shape[:2]
    alpha = arr[:, :, 3] if arr.shape[2] == 4 else np.full((h, w), 255, np.uint8)

    is_bg = ((arr[:, :, 0] > bg_thresh) & (arr[:, :, 1] > bg_thresh)
             & (arr[:, :, 2] > bg_thresh)) | (alpha < 128)
    is_fg = ~is_bg
    gray = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2GRAY)
    is_outline = is_fg & (gray < dark_thresh)
    is_fill = is_fg & ~is_outline

    return is_fg, is_outline, is_fill


def cluster_pixels(img_rgba, mask_bool, n_colors):
    """K-means cluster pixels within a boolean mask."""
    arr = np.array(img_rgba)
    h, w = arr.shape[:2]
    rgb = arr[:, :, :3].astype(np.float32)

    coords = np.argwhere(mask_bool)
    colors = rgb[mask_bool]

    if len(colors) < n_colors:
        if len(colors) == 0:
            return []
        mc = tuple(int(c) for c in np.mean(colors, axis=0))
        m = np.zeros((h, w), np.uint8)
        m[mask_bool] = 255
        return [{'mask': m, 'color': mc, 'area': len(colors)}]

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
    _, labels, centers = cv2.kmeans(colors, n_colors, None, criteria, 10, cv2.KMEANS_PP_CENTERS)
    labels, centers = labels.flatten(), centers.astype(np.uint8)

    layers = []
    for i in range(n_colors):
        m = np.zeros((h, w), np.uint8)
        cl = coords[labels == i]
        if len(cl) == 0:
            continue
        m[cl[:, 0], cl[:, 1]] = 255
        layers.append({'mask': m, 'color': tuple(int(c) for c in centers[i]), 'area': len(cl)})
    layers.sort(key=lambda x: x['area'], reverse=True)
    return layers


def make_hierarchical(layers, base_mask):
    """Stack layers hierarchically: each layer covers itself + all layers above it.
    Eliminates gaps between adjacent color regions."""
    result = [{'mask': base_mask.copy(), 'color': layers[0]['color'], 'area': layers[0]['area']}]
    for i in range(1, len(layers)):
        cum = np.zeros_like(base_mask)
        for j in range(i, len(layers)):
            cum = cv2.bitwise_or(cum, layers[j]['mask'])
        result.append({'mask': cum, 'color': layers[i]['color'], 'area': layers[i]['area']})
    return result


# ── SVG assembly ─────────────────────────────────────────────────

def assemble_svg(groups, trace_w, trace_h, orig_w, orig_h):
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{orig_w}" height="{orig_h}" viewBox="0 0 {trace_w} {trace_h}">\n'
        f'<rect width="{trace_w}" height="{trace_h}" fill="white"/>\n'
    ]
    parts.extend(g + '\n' for g in groups)
    parts.append('</svg>')
    return ''.join(parts)


# ── Feedback correction ──────────────────────────────────────────

def render_svg(svg_path, w, h):
    """Render SVG to numpy array via Inkscape."""
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
        png = f.name
    subprocess.run(['inkscape', svg_path, '--export-type=png',
                    f'--export-filename={png}', f'--export-width={w}', f'--export-height={h}'],
                   capture_output=True, text=True)
    img = cv2.imread(png)
    os.unlink(png)
    return img


def find_corrections(original, rendered, min_error=10, min_area=10):
    """Find error regions and their target colors."""
    diff = np.abs(original.astype(float) - rendered.astype(float))
    error = np.mean(diff, axis=2)
    error_mask = (error > min_error).astype(np.uint8) * 255

    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    error_mask = cv2.morphologyEx(cv2.morphologyEx(error_mask, cv2.MORPH_CLOSE, kern), cv2.MORPH_OPEN, kern)

    coords = np.argwhere(error_mask > 0)
    if len(coords) < min_area:
        return []

    target = original[error_mask > 0].astype(np.float32)
    n = min(6, max(1, len(target) // 30))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5)
    _, labels, centers = cv2.kmeans(target, n, None, criteria, 5, cv2.KMEANS_PP_CENTERS)
    labels, centers = labels.flatten(), centers.astype(np.uint8)

    h, w = original.shape[:2]
    corrections = []
    for i in range(n):
        m = np.zeros((h, w), np.uint8)
        cl = coords[labels == i]
        if len(cl) < min_area:
            continue
        m[cl[:, 0], cl[:, 1]] = 255
        b, g, r = int(centers[i][0]), int(centers[i][1]), int(centers[i][2])
        corrections.append({'mask': m, 'color': (r, g, b), 'area': len(cl)})
    return corrections


# ── Main pipeline ────────────────────────────────────────────────

def convert(input_path, output_path, n_fill=14, n_outline=3, max_dim=1200,
            feedback=False, max_iter=5):
    print(f"Loading {input_path}...")
    img = Image.open(input_path).convert('RGBA')
    orig_w, orig_h = img.size

    w, h = img.size
    if max(w, h) > max_dim:
        scale = max_dim / max(w, h)
        nw, nh = int(w * scale), int(h * scale)
        img_work = img.resize((nw, nh), Image.LANCZOS)
        print(f"  Tracing at {nw}x{nh}")
    else:
        img_work, nw, nh = img, w, h

    # Separate outline and fill
    print("Analyzing colors...")
    is_fg, is_outline, is_fill = separate_outline_fill(img_work)
    fg_mask = is_fg.astype(np.uint8) * 255

    fill_layers = cluster_pixels(img_work, is_fill, n_fill)
    outline_layers = cluster_pixels(img_work, is_outline, n_outline)
    print(f"  {len(fill_layers)} fill + {len(outline_layers)} outline layers")

    # Hierarchical stacking
    fill_stack = make_hierarchical(fill_layers, fg_mask) if fill_layers else []
    if outline_layers:
        ol_fg = np.zeros_like(fg_mask)
        for l in outline_layers:
            ol_fg = cv2.bitwise_or(ol_fg, l['mask'])
        outline_stack = make_hierarchical(outline_layers, ol_fg)
    else:
        outline_stack = []

    # Trace
    all_layers = fill_stack + outline_stack
    print(f"Tracing {len(all_layers)} layers...")
    groups = []
    with tempfile.TemporaryDirectory() as tmpdir:
        for layer in all_layers:
            g = trace_mask(smooth(layer['mask'], 3), layer['color'], tmpdir)
            if g:
                groups.append(g)

    # Save initial SVG
    svg = assemble_svg(groups, nw, nh, orig_w, orig_h)
    with open(output_path, 'w') as f:
        f.write(svg)
    print(f"  Initial: {os.path.getsize(output_path)/1024:.0f} KB, {len(groups)} paths")

    # Feedback loop
    if feedback:
        try:
            from skimage.metrics import structural_similarity as ssim
        except ImportError:
            print("  (install scikit-image for SSIM metrics)")
            ssim = None

        orig_cv = cv2.resize(cv2.imread(input_path), (nw, nh))
        best_ssim, best_svg = 0, svg

        for iteration in range(max_iter + 1):
            rendered = render_svg(output_path, nw, nh)
            if rendered is None:
                break

            if ssim:
                s = ssim(orig_cv, rendered, channel_axis=2)
                mse = np.mean((orig_cv.astype(float) - rendered.astype(float))**2)
                print(f"  Iter {iteration}: SSIM={s:.4f}, MSE={mse:.1f}")
                if s > best_ssim:
                    best_ssim, best_svg = s, svg
            else:
                mse = np.mean((orig_cv.astype(float) - rendered.astype(float))**2)
                print(f"  Iter {iteration}: MSE={mse:.1f}")

            if iteration >= max_iter:
                break

            min_err = max(5, 12 - iteration * 2)
            corrections = find_corrections(orig_cv, rendered, min_error=min_err, min_area=10)
            if not corrections:
                print(f"  Converged (no corrections at threshold={min_err})")
                break

            with tempfile.TemporaryDirectory() as tmpdir:
                added = 0
                for c in corrections:
                    g = trace_mask(smooth(c['mask'], 3), c['color'], tmpdir, turdsize=2, alphamax=1.2)
                    if g:
                        groups.append(g)
                        added += 1
                print(f"  +{added} correction layers")

            svg = assemble_svg(groups, nw, nh, orig_w, orig_h)
            with open(output_path, 'w') as f:
                f.write(svg)

        # Write best result
        with open(output_path, 'w') as f:
            f.write(best_svg)

    size = os.path.getsize(output_path) / 1024
    print(f"\nDone: {output_path} ({size:.0f} KB)")
    return output_path


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Convert raster images to accurate SVGs')
    p.add_argument('input', help='Input image (PNG, JPG, etc.)')
    p.add_argument('-o', '--output', help='Output SVG path')
    p.add_argument('--colors', type=int, default=14, help='Number of fill color layers (default: 14)')
    p.add_argument('--outline-colors', type=int, default=3, help='Outline color layers (default: 3)')
    p.add_argument('--resolution', type=int, default=1200, help='Max trace dimension (default: 1200)')
    p.add_argument('--feedback', action='store_true', help='Enable iterative feedback correction')
    p.add_argument('--iterations', type=int, default=5, help='Max feedback iterations (default: 5)')
    args = p.parse_args()

    out = args.output or args.input.rsplit('.', 1)[0] + '.svg'
    convert(args.input, out, args.colors, args.outline_colors, args.resolution,
            args.feedback, args.iterations)
