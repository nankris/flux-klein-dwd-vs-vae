#!/usr/bin/env python3
"""Full 30-prompt benchmark for pruna-dwd on Kaggle T4 (fp16; no bf16 on T4).
Compares stock black-forest-labs/FLUX.2-klein-4B (with AutoencoderKLFlux2 VAE decoder)
against PrunaAI/P-Flux-2-Klein-4B-DWD (decoder-free DWD tail + pixel head -> Oklab -> sRGB).

Protocol:
- 30 prompts: 10 portraits/faces, 10 text-in-image signs/posters, 10 fine texture/landscape
- 1024x1024 if fits in 15 GB T4 VRAM, else automatic fallback to 768x768 (recorded in summary.json)
- Same seeds, same initial noise, same 4-step FlowMatchEuler schedule
- Measures BOTH:
  (1) End-to-end production paths: Stock FLUX.2-klein-4B + VAE vs P-Flux-2-Klein-4B-DWD (same seed)
  (2) Shared step-3 denoised latent isolation (Hybrid VAE): exact same prefix hidden state hs_3
      entering step 3 -> stock_tail + Euler + VAE decode vs dwd_tail + pixel head
- Warmup 2 runs; mean/median/std ms with torch.cuda.synchronize()
- Isolated peak VRAM per path (resident weights + peak activation overhead)
- Quality: PSNR, SSIM, LPIPS (VGG & Alex), Laplacian sharpness ratio, CLIPScore (openai/clip-vit-base-patch32),
  and pytesseract OCR normalized substring match on the 10 text-in-image prompts.

Outputs in output/ (or BENCHMARK_OUTPUT_DIR):
  per_image.csv, summary.json, log.txt, imgs/p{id}_{vae,dwd}.png (6 selected side-by-side pairs)
"""

import csv
import gc
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
import traceback
import types
from pathlib import Path

OUTPUT_DIR = Path(os.environ.get("BENCHMARK_OUTPUT_DIR", Path(__file__).resolve().parent / "output"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
EVAL_DIR = OUTPUT_DIR / "eval_imgs"

LOG_PATH = OUTPUT_DIR / "log.txt"

PROMPTS = [
    # --- 10 Portraits / Faces ---
    {"id": 0, "category": "portrait", "seed": 1000, "ocr_target": "",
     "prompt": "a close-up portrait of an elderly fisherman with a grey beard and weathered skin, soft window light, 85mm photo"},
    {"id": 1, "category": "portrait", "seed": 1001, "ocr_target": "",
     "prompt": "studio portrait of a young South Asian woman with dark curly hair wearing a handwoven linen shawl, sharp focus on eyes, natural lighting"},
    {"id": 2, "category": "portrait", "seed": 1002, "ocr_target": "",
     "prompt": "candid portrait of a smiling street musician holding a brass trumpet, shallow depth of field, golden hour sunlight"},
    {"id": 3, "category": "portrait", "seed": 1003, "ocr_target": "",
     "prompt": "close-up headshot of a middle-aged carpenter with sawdust on his flannel collar, detailed facial hair, documentary photography"},
    {"id": 4, "category": "portrait", "seed": 1004, "ocr_target": "",
     "prompt": "editorial portrait of a woman in round tortoise-shell glasses reading by a rain-streaked cafe window, fine skin texture, 50mm lens"},
    {"id": 5, "category": "portrait", "seed": 1005, "ocr_target": "",
     "prompt": "portrait of an older Japanese ceramicist in a pottery workshop, clay dust on apron, crisp details, soft overhead light"},
    {"id": 6, "category": "portrait", "seed": 1006, "ocr_target": "",
     "prompt": "natural outdoor portrait of a freckled child laughing in an autumn orchard, knitted wool sweater, crisp focus"},
    {"id": 7, "category": "portrait", "seed": 1007, "ocr_target": "",
     "prompt": "black and white portrait of a jazz pianist looking sideways under a spotlight, sharp wrinkles and eyelashes, film grain"},
    {"id": 8, "category": "portrait", "seed": 1008, "ocr_target": "",
     "prompt": "close-up portrait of a firefighter in turnout gear after a shift, soot smudges on cheek, dramatic side lighting"},
    {"id": 9, "category": "portrait", "seed": 1009, "ocr_target": "",
     "prompt": "head-and-shoulders portrait of a botanist holding a fern leaf in a sunlit greenhouse, clear eyeglasses, detailed hair strands"},

    # --- 10 Text-in-Image (Signs / Posters / Storefronts) ---
    {"id": 10, "category": "text", "seed": 1010, "ocr_target": "FRESH BREAD",
     "prompt": 'a clean wooden bakery storefront sign in sharp focus with bold black capital letters reading "FRESH BREAD" on a white painted board, daylight photo'},
    {"id": 11, "category": "text", "seed": 1011, "ocr_target": "OPEN DAILY",
     "prompt": 'a crisp front-facing photo of a white rectangular storefront sign with bold red capital letters reading "OPEN DAILY", bright even daylight'},
    {"id": 12, "category": "text", "seed": 1012, "ocr_target": "BOOKSHOP",
     "prompt": 'a flat front-view photograph of a dark green wooden shop fascia board with large crisp gold capital letters reading "BOOKSHOP", daylight'},
    {"id": 13, "category": "text", "seed": 1013, "ocr_target": "COFFEE HOUSE",
     "prompt": 'a clean black chalkboard sign photographed straight-on with neat bold white block capital letters reading "COFFEE HOUSE", sharp focus'},
    {"id": 14, "category": "text", "seed": 1014, "ocr_target": "SPEED LIMIT 40",
     "prompt": 'a straight-on photograph of a clean white rectangular metal road sign with bold black capital letters reading "SPEED LIMIT 40", clear blue sky behind'},
    {"id": 15, "category": "text", "seed": 1015, "ocr_target": "CITY MUSEUM",
     "prompt": 'a front-facing photo of a dark blue stone entrance banner with large crisp white sans-serif capital letters reading "CITY MUSEUM", daylight'},
    {"id": 16, "category": "text", "seed": 1016, "ocr_target": "EXIT ONLY",
     "prompt": 'a sharp straight-on photograph of a clean white metal parking sign with bold red capital letters reading "EXIT ONLY", even daylight'},
    {"id": 17, "category": "text", "seed": 1017, "ocr_target": "FARMERS MARKET",
     "prompt": 'a front-facing photograph of a clean cream painted wooden banner with bold dark green capital letters reading "FARMERS MARKET", bright morning sun'},
    {"id": 18, "category": "text", "seed": 1018, "ocr_target": "PUBLIC LIBRARY",
     "prompt": 'a crisp straight-on architectural photo of a carved limestone frieze with sharp dark capital letters reading "PUBLIC LIBRARY", clear lighting'},
    {"id": 19, "category": "text", "seed": 1019, "ocr_target": "NO PARKING",
     "prompt": 'a clean front-facing photograph of a white enameled street sign with bold red capital letters reading "NO PARKING", sharp focus, daylight'},

    # --- 10 Fine Texture / Landscape ---
    {"id": 20, "category": "texture", "seed": 1020, "ocr_target": "",
     "prompt": "a misty alpine valley at sunrise with dense pine forests, jagged granite peaks, and a winding river, crisp high-detail landscape photograph"},
    {"id": 21, "category": "texture", "seed": 1021, "ocr_target": "",
     "prompt": "macro photograph of morning frost crystals covering blades of wild grass and a spider web, razor-sharp fine detail, cool dawn light"},
    {"id": 22, "category": "texture", "seed": 1022, "ocr_target": "",
     "prompt": "aerial view of turquoise ocean waves crashing onto dark volcanic basalt cliffs with fine white sea foam, crisp midday photography"},
    {"id": 23, "category": "texture", "seed": 1023, "ocr_target": "",
     "prompt": "close-up architectural photograph of a weathered red brick wall covered in creeping ivy and fine mortar cracks, raking afternoon light"},
    {"id": 24, "category": "texture", "seed": 1024, "ocr_target": "",
     "prompt": "macro texture study of hand-knitted raw wool fabric and linen threads stacked on a wooden loom, ultra-sharp fiber detail"},
    {"id": 25, "category": "texture", "seed": 1025, "ocr_target": "",
     "prompt": "a red fox standing in fresh powdery snow at sunrise with crisp fur strands and snow crystals, professional wildlife photograph"},
    {"id": 26, "category": "texture", "seed": 1026, "ocr_target": "",
     "prompt": "ancient redwood tree trunk bark covered in velvety green moss and tiny ferns in a damp Pacific Northwest forest, crisp detail"},
    {"id": 27, "category": "texture", "seed": 1027, "ocr_target": "",
     "prompt": "sweeping Sahara sand dunes at late afternoon with razor-sharp wind ripples across the sand surface, dramatic low sun"},
    {"id": 28, "category": "texture", "seed": 1028, "ocr_target": "",
     "prompt": "overhead photograph of fallen autumn maple leaves glistening with rain droplets on wet cobblestones, rich micro-texture"},
    {"id": 29, "category": "texture", "seed": 1029, "ocr_target": "",
     "prompt": "detailed close-up of iridescent peacock feathers showing fine barbules and intricate eye patterns, studio macro photography"},
]

# 6 prompts to save full-res PNG pairs for results/side_by_side.png (2 per category)
SAVE_GRID_IDS = {0, 3, 10, 14, 20, 25}


def log(msg: str):
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(LOG_PATH, "a") as fh:
        fh.write(line + "\n")


def sh(cmd: str, check: bool = True):
    log(f"$ {cmd}")
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if r.stdout.strip():
        log(r.stdout.strip()[-2000:])
    if r.stderr.strip():
        log("STDERR: " + r.stderr.strip()[-1500:])
    if check and r.returncode != 0:
        raise RuntimeError(f"Command failed ({r.returncode}): {cmd}")
    return r


def norm_ocr(s: str) -> str:
    return re.sub(r"[^A-Z0-9]+", " ", s.upper()).strip()


def laplacian_var(rgb_u8) -> float:
    import numpy as np
    gray = (0.299 * rgb_u8[..., 0] + 0.587 * rgb_u8[..., 1] + 0.114 * rgb_u8[..., 2]).astype(np.float32)
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1] + gray[2:, 1:-1]
        + gray[1:-1, :-2] + gray[1:-1, 2:]
    )
    return float(lap.var())


def main():
    t_start = time.perf_counter()
    log("=== pruna DWD vs stock VAE: full 30-prompt benchmark starting ===")

    # Dependencies and the upstream dwd_klein package must be installed beforehand.
    import numpy as np
    import torch
    import torch.nn as nn
    from PIL import Image
    import torchao
    from torchao.quantization import FqnToConfig  # fail fast if the pin did not land

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for the benchmark")
    dev = torch.device("cuda:0")
    dtype = torch.float16
    gpu_name = torch.cuda.get_device_name(dev)
    gpu_mem_gb = round(torch.cuda.get_device_properties(dev).total_memory / 1e9, 2)
    log(f"GPU: {gpu_name} ({gpu_mem_gb} GB), torch={torch.__version__}, torchao={torchao.__version__}, dtype={dtype}")

    from diffusers import AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler, Flux2Transformer2DModel
    from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline
    from transformers import AutoTokenizer, Qwen3ForCausalLM

    from dwd_klein import schedule as S
    from dwd_klein.color import latent_ids, oklab_norm_to_srgb, text_ids, to_uint8, unpack_latents, unpatchify
    from dwd_klein.encoders import MAX_LEN, TE_LAYERS, resolve
    from dwd_klein.model import Tail, rope
    from dwd_klein.pipeline import DEFAULT_REPO, load_tail_weights

    base_repo = "black-forest-labs/FLUX.2-klein-4B"
    sd_tail, meta_tail = load_tail_weights(DEFAULT_REPO)
    base_path = resolve(base_repo, vae=True)

    # ---------------- Phase 1: Text Encoding ----------------
    log("--- Phase 1: Qwen3 Text Encoding (27 layers, fp16) ---")
    torch.cuda.reset_peak_memory_stats(dev)
    te = Qwen3ForCausalLM.from_pretrained(base_path, subfolder="text_encoder", torch_dtype=dtype)
    n_layers = max(TE_LAYERS)
    te.model.layers = nn.ModuleList(list(te.model.layers)[:n_layers])
    te.model.norm = nn.Identity()
    te.lm_head = nn.Identity()
    te.config.num_hidden_layers = n_layers
    te = te.to(dev).eval().requires_grad_(False)
    tok = AutoTokenizer.from_pretrained(base_path, subfolder="tokenizer")

    @torch.no_grad()
    def encode_one(p_str: str) -> torch.Tensor:
        with torch.autocast("cuda", enabled=False):
            return Flux2KleinPipeline._get_qwen3_prompt_embeds(
                text_encoder=te, tokenizer=tok, prompt=[p_str], dtype=dtype, device=dev,
                max_sequence_length=MAX_LEN, hidden_states_layers=TE_LAYERS
            )

    # Warmup 2 runs
    for w_i in range(2):
        _ = encode_one(PROMPTS[w_i]["prompt"])
    torch.cuda.synchronize()

    embeds_cpu = []
    te_times = []
    for item in PROMPTS:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        pe = encode_one(item["prompt"])
        torch.cuda.synchronize()
        te_times.append((time.perf_counter() - t0) * 1000.0)
        embeds_cpu.append(pe.cpu())

    te_peak_gb = torch.cuda.max_memory_allocated(dev) / 1e9
    log(f"Encoded {len(PROMPTS)} prompts; mean TE={statistics.mean(te_times):.2f} ms, peak VRAM={te_peak_gb:.3f} GB")

    del te, tok
    gc.collect()
    torch.cuda.empty_cache()

    # ---------------- Phase 2: Diffusion + Decode ----------------
    log("--- Phase 2: Transformer + Stock Tail + DWD Tail + VAE ---")
    k_blocks = int(meta_tail["k"])
    transformer = Flux2Transformer2DModel.from_pretrained(base_path, subfolder="transformer", torch_dtype=dtype)
    stock_tail = Tail(transformer, k_blocks, head=False).to(dtype).eval().requires_grad_(False)

    blocks = list(transformer.single_transformer_blocks)
    moved = [b.to("meta") for b in blocks[len(blocks) - k_blocks:]]
    donor = types.SimpleNamespace(
        single_transformer_blocks=moved,
        time_guidance_embed=transformer.time_guidance_embed,
        single_stream_modulation=transformer.single_stream_modulation,
        norm_out=transformer.norm_out.to("meta"),
        proj_out=transformer.proj_out.to("meta"),
        inner_dim=transformer.inner_dim,
    )
    dwd_tail = Tail(donor, k_blocks, head=True)
    transformer.single_transformer_blocks = nn.ModuleList(blocks[:len(blocks) - k_blocks])
    transformer.norm_out = None
    transformer.proj_out = None
    dwd_tail.load_state_dict({n: v.to(dtype) for n, v in sd_tail.items()}, strict=True, assign=True)
    dwd_tail = dwd_tail.to(dtype).eval().requires_grad_(False)
    dwd_tail.pure_bf16 = False
    stock_tail.pure_bf16 = False

    prefix = transformer.to(dev, dtype).eval().requires_grad_(False)
    vae_mod = AutoencoderKLFlux2.from_pretrained(base_path, subfolder="vae", torch_dtype=dtype).eval().requires_grad_(False)
    bn_mean = vae_mod.bn.running_mean.view(-1).float().to(dev)
    bn_std = torch.sqrt(vae_mod.bn.running_var.view(-1).float() + vae_mod.config.batch_norm_eps).to(dev)
    sched = FlowMatchEulerDiscreteScheduler.from_pretrained(base_path, subfolder="scheduler")

    @torch.no_grad()
    def run_prefix(x, enc, timestep, img_ids, txt_ids):
        with torch.autocast("cuda", enabled=False):
            n_txt = enc.shape[1]
            temb = prefix.time_guidance_embed(timestep, None)
            m_img = prefix.double_stream_modulation_img(temb)
            m_txt = prefix.double_stream_modulation_txt(temb)
            m_s = prefix.single_stream_modulation(temb)
            hs = prefix.x_embedder(x)
            ctx = prefix.context_embedder(enc)
            rot = rope(prefix, img_ids, txt_ids)
            for blk in prefix.transformer_blocks:
                ctx, hs = blk(hidden_states=hs, encoder_hidden_states=ctx, temb_mod_img=m_img, temb_mod_txt=m_txt,
                              image_rotary_emb=rot, joint_attention_kwargs=None)
            hs = torch.cat([ctx, hs], dim=1)
            for blk in prefix.single_transformer_blocks:
                hs = blk(hidden_states=hs, encoder_hidden_states=None, temb_mod=m_s, image_rotary_emb=rot,
                         joint_attention_kwargs=None)
            return hs, rot, n_txt

    def make_schedule(h: int, w: int, n_txt: int, steps: int = 4):
        sched.set_timesteps(sigmas=np.linspace(1.0, 1.0 / steps, steps), device="cpu",
                            mu=S.compute_empirical_mu(h * w, steps))
        ts = [(torch.tensor([t], device=dev).to(dtype) / 1000) * 1000 for t in sched.timesteps.float().tolist()]
        dts = [float(sched.sigmas[i + 1] - sched.sigmas[i]) for i in range(steps)]
        return ts, dts, latent_ids(h, w, dev), text_ids(n_txt, dev)

    def make_noise(h: int, w: int, seed: int):
        g = torch.Generator(dev).manual_seed(seed)
        lat = torch.randn(1, 128, h, w, generator=g, device=dev, dtype=dtype)
        return lat.reshape(1, 128, h * w).permute(0, 2, 1).contiguous()

    @torch.no_grad()
    def vae_decode_u8(lat, h, w):
        with torch.autocast("cuda", enabled=False):
            z = unpack_latents(lat.float(), h, w, bn_mean, bn_std).to(dtype)
            img = vae_mod.decode(z, return_dict=False)[0].float().clamp(-1, 1)
            return to_uint8(img)

    @torch.no_grad()
    def head_decode_u8(toks, h, w):
        with torch.autocast("cuda", enabled=False):
            y = dwd_tail.head(toks)
            return to_uint8(oklab_norm_to_srgb(unpatchify(y.float(), h, w)).clamp(-1, 1))

    # Isolated VRAM measurement + resolution check (1024x1024 else 768x768)
    chosen_res = None
    vram_stats = {}
    for W, H in [(1024, 1024), (768, 768)]:
        try:
            h, w = H // 16, W // 16
            pe0 = embeds_cpu[0].to(dev, dtype)
            ts, dts, iid, tid = make_schedule(h, w, pe0.shape[1], 4)

            dwd_tail.to("cpu")
            stock_tail.to(dev)
            vae_mod.to(dev, dtype)
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            base_vae = torch.cuda.memory_allocated(dev)
            torch.cuda.reset_peak_memory_stats(dev)
            lat = make_noise(h, w, 999)
            for i in range(4):
                hs, rot, n = run_prefix(lat, pe0, ts[i], iid, tid)
                v = stock_tail.proj_out(stock_tail.tokens(hs, ts[i], rot, n))
                lat = (lat.float() + v.float() * dts[i]).to(dtype)
            _ = vae_decode_u8(lat, h, w)
            torch.cuda.synchronize()
            peak_vae = torch.cuda.max_memory_allocated(dev)

            stock_tail.to("cpu")
            vae_mod.to("cpu")
            dwd_tail.to(dev)
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            base_dwd = torch.cuda.memory_allocated(dev)
            torch.cuda.reset_peak_memory_stats(dev)
            lat_d = make_noise(h, w, 999)
            for i in range(3):
                hs, rot, n = run_prefix(lat_d, pe0, ts[i], iid, tid)
                v = dwd_tail.proj_out(dwd_tail.tokens(hs, ts[i], rot, n))
                lat_d = (lat_d.float() + v.float() * dts[i]).to(dtype)
            hs, rot, n = run_prefix(lat_d, pe0, ts[3], iid, tid)
            _ = head_decode_u8(dwd_tail.tokens(hs, ts[3], rot, n), h, w)
            torch.cuda.synchronize()
            peak_dwd = torch.cuda.max_memory_allocated(dev)

            chosen_res = (W, H)
            vram_stats = {
                "resolution": f"{W}x{H}",
                "text_encoder_peak_gb": round(te_peak_gb, 3),
                "vae_resident_gb": round(base_vae / 1e9, 3),
                "vae_peak_gb": round(peak_vae / 1e9, 3),
                "vae_activation_gb": round((peak_vae - base_vae) / 1e9, 3),
                "dwd_resident_gb": round(base_dwd / 1e9, 3),
                "dwd_peak_gb": round(peak_dwd / 1e9, 3),
                "dwd_activation_gb": round((peak_dwd - base_dwd) / 1e9, 3),
            }
            log(f"VRAM ({W}x{H}): {vram_stats}")
            break
        except torch.cuda.OutOfMemoryError:
            log(f"OOM at {W}x{H}, falling back...")
            gc.collect()
            torch.cuda.empty_cache()

    if chosen_res is None:
        raise RuntimeError("OOM at both 1024x1024 and 768x768")

    W, H = chosen_res
    h, w = H // 16, W // 16
    stock_tail.to(dev)
    vae_mod.to(dev, dtype)
    dwd_tail.to(dev)
    torch.cuda.synchronize()

    # Warmup 2 runs on both paths
    log("Running 2 warmup iterations...")
    ts, dts, iid, tid = make_schedule(h, w, embeds_cpu[0].shape[1], 4)
    for wi in range(2):
        pe_w = embeds_cpu[wi].to(dev, dtype)
        lat = make_noise(h, w, 500 + wi)
        for i in range(4):
            hs, rot, n = run_prefix(lat, pe_w, ts[i], iid, tid)
            v = stock_tail.proj_out(stock_tail.tokens(hs, ts[i], rot, n))
            lat = (lat.float() + v.float() * dts[i]).to(dtype)
        _ = vae_decode_u8(lat, h, w)

        lat_d = make_noise(h, w, 500 + wi)
        for i in range(3):
            hs, rot, n = run_prefix(lat_d, pe_w, ts[i], iid, tid)
            v = dwd_tail.proj_out(dwd_tail.tokens(hs, ts[i], rot, n))
            lat_d = (lat_d.float() + v.float() * dts[i]).to(dtype)
        hs, rot, n = run_prefix(lat_d, pe_w, ts[3], iid, tid)
        _ = head_decode_u8(dwd_tail.tokens(hs, ts[3], rot, n), h, w)
    torch.cuda.synchronize()

    (OUTPUT_DIR / "imgs").mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for idx, item in enumerate(PROMPTS):
        pe = embeds_cpu[idx].to(dev, dtype)
        seed = item["seed"]

        def run_stock_vae():
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            lat = make_noise(h, w, seed)
            for i in range(4):
                hs, rot, n = run_prefix(lat, pe, ts[i], iid, tid)
                v = stock_tail.proj_out(stock_tail.tokens(hs, ts[i], rot, n))
                lat = (lat.float() + v.float() * dts[i]).to(dtype)
            torch.cuda.synchronize()
            td = (time.perf_counter() - t0) * 1000.0
            t1 = time.perf_counter()
            img = vae_decode_u8(lat, h, w)
            torch.cuda.synchronize()
            tdec = (time.perf_counter() - t1) * 1000.0
            return img, td, tdec

        def run_dwd_and_hybrid():
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            lat_d = make_noise(h, w, seed)
            for i in range(3):
                hs, rot, n = run_prefix(lat_d, pe, ts[i], iid, tid)
                v = dwd_tail.proj_out(dwd_tail.tokens(hs, ts[i], rot, n))
                lat_d = (lat_d.float() + v.float() * dts[i]).to(dtype)
            hs3, rot3, n3 = run_prefix(lat_d, pe, ts[3], iid, tid)
            toks = dwd_tail.tokens(hs3, ts[3], rot3, n3)
            torch.cuda.synchronize()
            td = (time.perf_counter() - t0) * 1000.0
            t1 = time.perf_counter()
            img_d = head_decode_u8(toks, h, w)
            torch.cuda.synchronize()
            tdec = (time.perf_counter() - t1) * 1000.0

            # Shared step-3 denoised latent isolation (hybrid VAE)
            v_h = stock_tail.proj_out(stock_tail.tokens(hs3, ts[3], rot3, n3))
            lat_h = (lat_d.float() + v_h.float() * dts[3]).to(dtype)
            img_h = vae_decode_u8(lat_h, h, w)
            torch.cuda.synchronize()
            return img_d, img_h, td, tdec

        # Alternate execution order to eliminate thermal/clock drift bias
        if idx % 2 == 0:
            img_v, den_v, dec_v = run_stock_vae()
            img_d, img_h, den_d, dec_d = run_dwd_and_hybrid()
        else:
            img_d, img_h, den_d, dec_d = run_dwd_and_hybrid()
            img_v, den_v, dec_v = run_stock_vae()

        av = img_v[0].cpu().numpy()
        ad = img_d[0].cpu().numpy()
        ah = img_h[0].cpu().numpy()

        Image.fromarray(av).save(EVAL_DIR / f"p{idx}_vae.png")
        Image.fromarray(ad).save(EVAL_DIR / f"p{idx}_dwd.png")
        Image.fromarray(ah).save(EVAL_DIR / f"p{idx}_hyb.png")
        if item["id"] in SAVE_GRID_IDS:
            Image.fromarray(av).save(OUTPUT_DIR / "imgs" / f"p{idx}_vae.png")
            Image.fromarray(ad).save(OUTPUT_DIR / "imgs" / f"p{idx}_dwd.png")

        te_ms = te_times[idx]
        rows.append({
            "id": item["id"],
            "category": item["category"],
            "seed": seed,
            "prompt": item["prompt"],
            "ocr_target": item["ocr_target"],
            "text_encode_ms": round(te_ms, 2),
            "denoise_vae_ms": round(den_v, 2),
            "decode_vae_ms": round(dec_v, 2),
            "e2e_vae_no_text_ms": round(den_v + dec_v, 2),
            "e2e_vae_total_ms": round(te_ms + den_v + dec_v, 2),
            "denoise_dwd_ms": round(den_d, 2),
            "decode_dwd_ms": round(dec_d, 2),
            "e2e_dwd_no_text_ms": round(den_d + dec_d, 2),
            "e2e_dwd_total_ms": round(te_ms + den_d + dec_d, 2),
        })
        if (idx + 1) % 5 == 0 or idx == 0:
            r_cur = rows[-1]
            log(f"[{idx+1}/30] VAE={r_cur['e2e_vae_total_ms']}ms (dec {r_cur['decode_vae_ms']}ms) | "
                f"DWD={r_cur['e2e_dwd_total_ms']}ms (dec {r_cur['decode_dwd_ms']}ms)")

    del prefix, stock_tail, dwd_tail, vae_mod, transformer
    gc.collect()
    torch.cuda.empty_cache()

    # ---------------- Phase 3: Quality Evaluation ----------------
    log("--- Phase 3: PSNR, SSIM, LPIPS (VGG & Alex), Sharpness, CLIPScore, OCR ---")
    import lpips
    import pytesseract
    from skimage.metrics import structural_similarity as ssim
    from transformers import CLIPModel, CLIPProcessor

    lp_vgg = lpips.LPIPS(net="vgg").to(dev).eval()
    lp_alex = lpips.LPIPS(net="alex").to(dev).eval()
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(dev).eval()
    clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    def to_lp(arr):
        return torch.from_numpy(arr).to(dev).float().permute(2, 0, 1).unsqueeze(0) / 127.5 - 1.0

    @torch.no_grad()
    def clip_score(im_pil, text):
        inp = clip_proc(text=[text], images=im_pil, return_tensors="pt", padding=True, truncation=True).to(dev)
        out = clip_model(**inp)
        ie = out.image_embeds / out.image_embeds.norm(dim=-1, keepdim=True)
        te_ = out.text_embeds / out.text_embeds.norm(dim=-1, keepdim=True)
        return float((ie * te_).sum().item() * 100.0)

    for idx, row in enumerate(rows):
        im_v = Image.open(EVAL_DIR / f"p{idx}_vae.png")
        im_d = Image.open(EVAL_DIR / f"p{idx}_dwd.png")
        im_h = Image.open(EVAL_DIR / f"p{idx}_hyb.png")
        av, ad, ah = np.array(im_v), np.array(im_d), np.array(im_h)

        mse_v = float(((ad.astype(np.float32) - av.astype(np.float32)) ** 2).mean())
        psnr_v = 99.0 if mse_v == 0 else 10.0 * math.log10(255.0 ** 2 / mse_v)
        mse_h = float(((ad.astype(np.float32) - ah.astype(np.float32)) ** 2).mean())
        psnr_h = 99.0 if mse_h == 0 else 10.0 * math.log10(255.0 ** 2 / mse_h)

        ssim_v = float(ssim(av, ad, channel_axis=2, data_range=255))
        ssim_h = float(ssim(ah, ad, channel_axis=2, data_range=255))

        with torch.no_grad():
            td_lp, tv_lp, th_lp = to_lp(ad), to_lp(av), to_lp(ah)
            lpips_vgg_v = float(lp_vgg(td_lp, tv_lp).item())
            lpips_alex_v = float(lp_alex(td_lp, tv_lp).item())
            lpips_vgg_h = float(lp_vgg(td_lp, th_lp).item())

        lv, ld = laplacian_var(av), laplacian_var(ad)
        cv = clip_score(im_v, row["prompt"])
        cd = clip_score(im_d, row["prompt"])

        ocr_v, ocr_d, ocr_exact_v, ocr_exact_d = "", "", "", ""
        if row["ocr_target"]:
            ocr_v = norm_ocr(pytesseract.image_to_string(im_v))
            ocr_d = norm_ocr(pytesseract.image_to_string(im_d))
            tgt = norm_ocr(row["ocr_target"])
            ocr_exact_v = int(tgt in ocr_v)
            ocr_exact_d = int(tgt in ocr_d)

        row.update({
            "psnr_dwd_vs_vae": round(psnr_v, 3),
            "ssim_dwd_vs_vae": round(ssim_v, 4),
            "lpips_vgg_dwd_vs_vae": round(lpips_vgg_v, 4),
            "lpips_alex_dwd_vs_vae": round(lpips_alex_v, 4),
            "psnr_dwd_vs_hybrid": round(psnr_h, 3),
            "ssim_dwd_vs_hybrid": round(ssim_h, 4),
            "lpips_vgg_dwd_vs_hybrid": round(lpips_vgg_h, 4),
            "lap_var_vae": round(lv, 2),
            "lap_var_dwd": round(ld, 2),
            "sharpness_ratio": round(ld / max(lv, 1e-6), 4),
            "clip_vae": round(cv, 3),
            "clip_dwd": round(cd, 3),
            "ocr_vae": ocr_v,
            "ocr_dwd": ocr_d,
            "ocr_match_vae": ocr_exact_v,
            "ocr_match_dwd": ocr_exact_d,
        })

    # Write per_image.csv
    csv_path = OUTPUT_DIR / "per_image.csv"
    with open(csv_path, "w", newline="") as fh:
        w_csv = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w_csv.writeheader()
        w_csv.writerows(rows)

    def mean_of(key, subset=None):
        arr = [r[key] for r in (subset or rows) if r[key] != ""]
        return round(statistics.mean(arr), 4) if arr else None

    def med_of(key, subset=None):
        arr = [r[key] for r in (subset or rows) if r[key] != ""]
        return round(statistics.median(arr), 4) if arr else None

    by_cat = {}
    for cat in ("portrait", "text", "texture"):
        sub = [r for r in rows if r["category"] == cat]
        by_cat[cat] = {
            "n": len(sub),
            "psnr_dwd_vs_vae": mean_of("psnr_dwd_vs_vae", sub),
            "ssim_dwd_vs_vae": mean_of("ssim_dwd_vs_vae", sub),
            "lpips_vgg_dwd_vs_vae": mean_of("lpips_vgg_dwd_vs_vae", sub),
            "psnr_dwd_vs_hybrid": mean_of("psnr_dwd_vs_hybrid", sub),
            "sharpness_ratio": mean_of("sharpness_ratio", sub),
            "clip_vae": mean_of("clip_vae", sub),
            "clip_dwd": mean_of("clip_dwd", sub),
        }
        if cat == "text":
            by_cat[cat]["ocr_match_rate_vae"] = mean_of("ocr_match_vae", sub)
            by_cat[cat]["ocr_match_rate_dwd"] = mean_of("ocr_match_dwd", sub)

    e2e_vae_m = mean_of("e2e_vae_total_ms")
    e2e_dwd_m = mean_of("e2e_dwd_total_ms")
    nt_vae_m = mean_of("e2e_vae_no_text_ms")
    nt_dwd_m = mean_of("e2e_dwd_no_text_ms")
    dec_vae_m = mean_of("decode_vae_ms")
    dec_dwd_m = mean_of("decode_dwd_ms")

    summary = {
        "ok": True,
        "hardware": f"{gpu_name} ({gpu_mem_gb} GB)",
        "dtype": "float16",
        "resolution": f"{W}x{H}",
        "steps": 4,
        "n_prompts": len(rows),
        "wall_s": round(time.perf_counter() - t_start, 1),
        "vram": vram_stats,
        "latency_ms": {
            "text_encode_mean": mean_of("text_encode_ms"),
            "decode_vae_mean": dec_vae_m,
            "decode_vae_median": med_of("decode_vae_ms"),
            "decode_dwd_mean": dec_dwd_m,
            "decode_dwd_median": med_of("decode_dwd_ms"),
            "decode_speedup": round(dec_vae_m / max(dec_dwd_m, 1e-6), 2),
            "e2e_no_text_vae_mean": nt_vae_m,
            "e2e_no_text_dwd_mean": nt_dwd_m,
            "e2e_no_text_speedup": round(nt_vae_m / max(nt_dwd_m, 1e-6), 4),
            "e2e_total_vae_mean": e2e_vae_m,
            "e2e_total_dwd_mean": e2e_dwd_m,
            "e2e_total_speedup": round(e2e_vae_m / max(e2e_dwd_m, 1e-6), 4),
        },
        "quality_overall": {
            "psnr_dwd_vs_vae": mean_of("psnr_dwd_vs_vae"),
            "ssim_dwd_vs_vae": mean_of("ssim_dwd_vs_vae"),
            "lpips_vgg_dwd_vs_vae": mean_of("lpips_vgg_dwd_vs_vae"),
            "lpips_alex_dwd_vs_vae": mean_of("lpips_alex_dwd_vs_vae"),
            "psnr_dwd_vs_hybrid": mean_of("psnr_dwd_vs_hybrid"),
            "ssim_dwd_vs_hybrid": mean_of("ssim_dwd_vs_hybrid"),
            "lpips_vgg_dwd_vs_hybrid": mean_of("lpips_vgg_dwd_vs_hybrid"),
            "sharpness_ratio": mean_of("sharpness_ratio"),
            "clip_vae": mean_of("clip_vae"),
            "clip_dwd": mean_of("clip_dwd"),
        },
        "by_category": by_cat,
    }
    with open(OUTPUT_DIR / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    log("=== pruna DWD vs stock VAE COMPLETE ===")
    log(json.dumps(summary, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log("FATAL ERROR: " + repr(e))
        log(traceback.format_exc())
        with open(OUTPUT_DIR / "summary.json", "w") as fh:
            json.dump({"ok": False, "error": repr(e), "trace": traceback.format_exc()}, fh, indent=2)
        sys.exit(1)
