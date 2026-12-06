#!/usr/bin/env python3
"""Charts from the official T4 run (results/summary.json, per_image.csv, imgs/)."""

import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(ROOT, "results")
IMG_DIR = os.path.join(RES_DIR, "imgs")

GRID_IDS = [0, 3, 10, 14, 20, 25]
CROP_CENTERS = {
    0: (0.50, 0.42),   # face
    3: (0.50, 0.40),
    10: (0.50, 0.48),  # sign lettering
    14: (0.50, 0.48),
    20: (0.50, 0.45),
    25: (0.52, 0.42),  # fox
}


def load_font(size: int, bold: bool = False):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for p in candidates:
        if os.path.isfile(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def make_latency_chart(summary: dict):
    lat = summary["latency_ms"]
    vram = summary["vram"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.4, 5.2), dpi=180)
    c_vae = "#3B6FB6"
    c_dwd = "#E06D3B"
    x = np.arange(2)
    labels = ["Stock VAE", "DWD head"]

    # A. Decode-stage latency
    dec = [lat["decode_vae_mean"], lat["decode_dwd_mean"]]
    bars = ax1.bar(x, dec, color=[c_vae, c_dwd], width=0.62)
    ax1.set_yscale("log")
    ax1.set_ylim(1, 4000)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=10)
    ax1.set_ylabel("Latency (ms, log scale)", fontsize=10)
    ax1.set_title("A. Decode-stage latency", fontsize=11, fontweight="bold", pad=10)
    ax1.text(0, dec[0] * 1.12, f"{dec[0]:.1f} ms", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#1E3F6B")
    ax1.text(1, dec[1] * 1.25, f"{dec[1]:.3f} ms\n({lat['decode_speedup']:.2f}×)", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#9A3B12")

    # B. End-to-end (text encode + denoise + decode)
    e2e = [lat["e2e_total_vae_mean"], lat["e2e_total_dwd_mean"]]
    ax2.bar(x, e2e, color=[c_vae, c_dwd], width=0.62)
    ax2.set_ylim(0, max(e2e) * 1.25)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=10)
    ax2.set_ylabel("Latency (ms)", fontsize=10)
    ax2.set_title("B. End-to-end latency", fontsize=11, fontweight="bold", pad=10)
    ax2.text(0, e2e[0] + max(e2e) * 0.03, f"{e2e[0]/1000:.3f} s", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#1E3F6B")
    ax2.text(1, e2e[1] + max(e2e) * 0.03, f"{e2e[1]/1000:.3f} s\n({lat['e2e_total_speedup']:.4f}×)", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#9A3B12")

    # C. Peak and activation VRAM
    w = 0.35
    peak = [vram["vae_peak_gb"], vram["dwd_peak_gb"]]
    act = [vram["vae_activation_gb"], vram["dwd_activation_gb"]]
    b1 = ax3.bar(x - w / 2, peak, width=w, color=[c_vae, c_dwd], label="Peak allocated")
    b2 = ax3.bar(x + w / 2, act, width=w, color=["#9BB8DC", "#F0A57A"], label="Activation overhead")
    ax3.set_ylim(0, max(peak) * 1.35)
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontsize=10)
    ax3.set_ylabel("GPU memory (GB)", fontsize=10)
    ax3.set_title("C. Measured VRAM", fontsize=11, fontweight="bold", pad=10)
    ax3.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, fontsize=8)
    for rect, val in zip(b1, peak):
        ax3.text(rect.get_x() + rect.get_width() / 2, val + 0.15, f"{val:.3f} GB",
                 ha="center", va="bottom", fontsize=8, fontweight="bold")
    for rect, val in zip(b2, act):
        ax3.text(rect.get_x() + rect.get_width() / 2, val + 0.15, f"{val:.3f} GB",
                 ha="center", va="bottom", fontsize=8)

    fig.suptitle(
        "FLUX.2 [klein] 4B stock VAE vs P-Flux-2-Klein-4B-DWD - Kaggle Tesla T4, fp16, 1024×1024, 4 steps, n=30",
        fontsize=12, fontweight="bold", y=0.98,
    )
    fig.text(
        0.5, 0.01,
        "Official means from the existing run harness (2 warmup runs, torch.cuda.synchronize). "
        "End-to-end is text encode + denoise + decode. Activation overhead is peak minus resident weights.",
        ha="center", fontsize=8.2, color="#555555",
    )
    fig.tight_layout(rect=[0, 0.05, 1, 0.92])
    out_path = os.path.join(RES_DIR, "latency.png")
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved {out_path}")


def crop_roi(im: Image.Image, pid: int, crop_size: int = 280) -> Image.Image:
    W, H = im.size
    cx_f, cy_f = CROP_CENTERS.get(pid, (0.5, 0.5))
    cx, cy = int(W * cx_f), int(H * cy_f)
    half = crop_size // 2
    x0 = max(0, min(W - crop_size, cx - half))
    y0 = max(0, min(H - crop_size, cy - half))
    return im.crop((x0, y0, x0 + crop_size, y0 + crop_size))


def make_side_by_side(rows_by_id: dict):
    tile = 240
    pad = 10
    label_w = 250
    header_h = 78
    col_header_h = 28
    n = len(GRID_IDS)

    W_tot = pad + label_w + 4 * (tile + pad)
    H_tot = header_h + col_header_h + n * (tile + pad) + 36

    canvas = Image.new("RGB", (W_tot, H_tot), "#FFFFFF")
    draw = ImageDraw.Draw(canvas)
    f_title = load_font(20, bold=True)
    f_sub = load_font(12, bold=False)
    f_col = load_font(13, bold=True)
    f_name = load_font(14, bold=True)
    f_met = load_font(11, bold=False)
    f_foot = load_font(10, bold=False)

    draw.text((pad, 12), "Stock FLUX.2 [klein] 4B VAE vs P-Flux-2-Klein-4B-DWD - official T4 pairs", fill="#111111", font=f_title)
    draw.text((pad, 42), "Six saved 1024×1024 pairs from the 30-prompt Tesla T4 run (2 portraits, 2 text, 2 texture). Metrics are official per-image scores.",
              fill="#444444", font=f_sub)

    col_titles = ["Stock VAE (full)", "DWD head (full)", "Stock VAE (100% crop)", "DWD head (100% crop)"]
    for ci, ct in enumerate(col_titles):
        x0 = pad + label_w + ci * (tile + pad)
        draw.text((x0 + 4, header_h + 4), ct, fill="#1E3F6B" if ci in (0, 2) else "#9A3B12", font=f_col)

    def fit_tile(im):
        bg = Image.new("RGB", (tile, tile), "#F2F4F7")
        th = im.copy()
        th.thumbnail((tile, tile), Image.LANCZOS)
        bg.paste(th, ((tile - th.width) // 2, (tile - th.height) // 2))
        return bg

    short = {
        0: "Portrait (fisherman)",
        3: "Portrait (carpenter)",
        10: "Text (FRESH BREAD)",
        14: "Text (SPEED LIMIT 40)",
        20: "Texture (alpine valley)",
        25: "Texture (fox in snow)",
    }

    for ri, pid in enumerate(GRID_IDS):
        y0 = header_h + col_header_h + ri * (tile + pad)
        row = rows_by_id[str(pid)]
        im_v = Image.open(os.path.join(IMG_DIR, f"p{pid}_vae.png")).convert("RGB")
        im_d = Image.open(os.path.join(IMG_DIR, f"p{pid}_dwd.png")).convert("RGB")
        tiles = [
            fit_tile(im_v),
            fit_tile(im_d),
            crop_roi(im_v, pid, 280).resize((tile, tile), Image.NEAREST),
            crop_roi(im_d, pid, 280).resize((tile, tile), Image.NEAREST),
        ]
        for ci, t_im in enumerate(tiles):
            x0 = pad + label_w + ci * (tile + pad)
            canvas.paste(t_im, (x0, y0))
            draw.rectangle([x0, y0, x0 + tile - 1, y0 + tile - 1], outline="#CCCCCC", width=1)

        lx = pad + 4
        draw.text((lx, y0 + 8), short[pid], fill="#111111", font=f_name)
        lines = [
            f"PSNR vs VAE:  {float(row['psnr_dwd_vs_vae']):.2f} dB",
            f"SSIM vs VAE:  {float(row['ssim_dwd_vs_vae']):.4f}",
            f"LPIPS (VGG):  {float(row['lpips_vgg_dwd_vs_vae']):.4f}",
            f"LPIPS (Alex): {float(row['lpips_alex_dwd_vs_vae']):.4f}",
            f"Laplacian:    {float(row['sharpness_ratio'])*100:.1f}% of VAE",
            f"CLIP (VAE):   {float(row['clip_vae']):.2f}",
            f"CLIP (DWD):   {float(row['clip_dwd']):.2f}",
        ]
        if row.get("ocr_target"):
            lines.append(f"OCR target:   {row['ocr_target']}")
            lines.append(f"Official match VAE/DWD: {row['ocr_match_vae']}/{row['ocr_match_dwd']}")
        for li, line in enumerate(lines):
            draw.text((lx, y0 + 32 + li * 18), line, fill="#333333", font=f_met)

    draw.text(
        (pad, H_tot - 24),
        "Generated on a Kaggle Tesla T4 in fp16 at 1024×1024, 4 steps, same seeds. "
        "Production-path pairs (not shared-latent hybrids). Crops are 280×280 shown at native scale.",
        fill="#666666", font=f_foot,
    )
    out_path = os.path.join(RES_DIR, "side_by_side.png")
    canvas.save(out_path, optimize=True)
    print(f"Saved {out_path}")


def main():
    summary = json.load(open(os.path.join(RES_DIR, "summary.json")))
    assert summary.get("ok") is True
    assert "latency_ms" in summary
    with open(os.path.join(RES_DIR, "per_image.csv")) as fh:
        rows = list(csv.DictReader(fh))
    rows_by_id = {r["id"]: r for r in rows}
    make_latency_chart(summary)
    make_side_by_side(rows_by_id)


if __name__ == "__main__":
    main()
