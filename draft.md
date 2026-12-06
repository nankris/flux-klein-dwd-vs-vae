# Decoder-free FLUX.2 Klein is much faster at decode, and only a little faster end to end

*I ran Pruna's P-Flux-2-Klein-4B-DWD against the stock FLUX.2 [klein] 4B VAE on a Kaggle Tesla T4, at 1024×1024, in float16, for 30 prompts.*

On a Tesla T4, dropping the VAE decoder cut the decode step from 833.5243 ms to 4.325 ms, a 192.72× speedup. The full pipeline got only 1.0881× faster, from 10062.9853 ms to 9248.2433 ms. Peak allocated VRAM fell from 10.634 GB to 8.509 GB. Image quality stayed close to the stock path but not identical, and the text-rendering numbers are too weak to read much into.

## Why I ran this

I started from a [Pruna AI post](https://x.com/PrunaAI/status/2127810001754370104) (158 likes, 9,660 impressions, and 117 bookmarks when I checked) announcing open-source P-Flux-2-Klein-4B-DWD and P-Q-Image-2.1-DWD. Both are image generators that drop the VAE decoder and predict pixels from the diffusion transformer. The idea, from [Decoding Without a Decoder](https://arxiv.org/abs/2611.22287), is that in a 4-step distilled model the convolutional VAE decode is no longer a rounding error, so skipping it should save time and peak memory.

I wanted a measurement on a 16 GB-class GPU, not a data-centre card. This write-up is the official Tesla T4 run: 30 prompts, 1024×1024, float16, four steps. I am not treating an earlier isolated CPU decode bench, or Pruna's own B200 numbers, as the official result here.

## Setup

### What I compared

I compared stock [`black-forest-labs/FLUX.2-klein-4B`](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) plus its `AutoencoderKLFlux2` decoder with [`PrunaAI/P-Flux-2-Klein-4B-DWD`](https://huggingface.co/PrunaAI/P-Flux-2-Klein-4B-DWD). Both model cards are Apache-2.0. DWD is not a drop-in VAE replacement. It fine-tunes a tail of the transformer and adds a small linear pixel head that emits normalized Oklab patches, then converts those to sRGB without calling the VAE. Steps 0 to 2 still run in latent space through that tail, and only the last step uses the pixel head.

### Prompts and protocol

The prompt set is 30 items written for this run: 10 portraits, 10 text-in-image signs, and 10 texture or landscape scenes. Both paths used the same seeds, the same 4-step FlowMatch Euler schedule, and the same precomputed text embeddings. I encoded prompts once with a 27-layer Qwen3 text encoder in float16, then ran two warmup iterations and 30 measured images, with `torch.cuda.synchronize()` around the timed regions. To reduce clock-drift bias, the two paths swapped execution order from one prompt to the next. Resolution was 1024×1024, which fit, so there was no fallback to 768.

### Hardware and software

The Kaggle session had two Tesla T4s visible, and the run used GPU 0, reported as Tesla T4 (15.64 GB), in float16. PyTorch was 2.11.0+cu130. After a `torchao>=0.15.0` upgrade (the pin landed at torchao 0.18.0) the session imported `FqnToConfig` before loading diffusers, and all 30 prompts finished. Official wall time in `summary.json` is 1031.7 seconds, which includes model download and load as well as the timed images. Tesseract was already present on the machine. CLIPScore used `openai/clip-vit-base-patch32`, reported as cosine similarity times 100 against the prompt.

### What the numbers mean

I report two official quality comparisons. DWD vs VAE compares the two production paths: same seed, but DWD uses its own tail. DWD vs hybrid starts from the same step-3 DWD tokens, then decodes once with the pixel head and once by running the stock tail projection plus the VAE, which isolates the final decode more tightly. Official end-to-end time is text encode plus denoise plus decode. Official decode time is the VAE decode versus the DWD pixel-head conversion only.

## Results

### Speed and memory

Official means, n=30, Tesla T4, float16, 1024×1024, 4 steps:

| Stage | Stock VAE | DWD | Speedup (VAE / DWD) |
|---|---:|---:|---:|
| Decode only | 833.5243 ms (median 832.5) | 4.325 ms (median 4.31) | 192.72× |
| End-to-end, no text encode | 9907.4357 ms | 9092.6947 ms | 1.0896× |
| End-to-end, including text encode | 10062.9853 ms | 9248.2433 ms | 1.0881× |
| Text encode (shared) | 155.5497 ms | 155.5497 ms | same (shared) |

The last row is the same official text-encode mean, not a second measurement. Mean text encode was 155.5497 ms. Peak allocated VRAM was 10.634 GB on the VAE path and 8.509 GB on the DWD path. Activation overhead (peak minus resident weights) was 2.597 GB versus 0.610 GB. 1024×1024 in float16 fit on a 15.64 GB T4 for both paths, and DWD's activation overhead of 0.610 GB is well below the VAE path's 2.597 GB. Text-encoder peak was 6.403 GB, measured in a separate phase before the denoising weights were loaded.

![Decode, end-to-end, and VRAM on a Tesla T4](results/latency.png)

### Quality

Official quality, n=30, DWD compared with the stock VAE production path unless noted:

| Metric | Overall (n=30) | Portrait (n=10) | Text (n=10) | Texture (n=10) |
|---|---:|---:|---:|---:|
| PSNR vs VAE (dB) | 26.0256 | 25.0968 | 28.5765 | 24.4035 |
| SSIM vs VAE | 0.864 | 0.8565 | 0.9036 | 0.832 |
| LPIPS-VGG vs VAE (lower is closer) | 0.1418 | 0.1596 | 0.0992 | 0.1666 |
| LPIPS-Alex vs VAE | 0.0754 | n/a | n/a | n/a |
| PSNR vs hybrid (dB) | 26.3174 | 25.081 | 29.4002 | 24.4711 |
| SSIM vs hybrid | 0.8671 | n/a | n/a | n/a |
| LPIPS-VGG vs hybrid | 0.1392 | n/a | n/a | n/a |
| Laplacian sharpness ratio (DWD / VAE) | 0.8975 | 0.948 | 1.0363 | 0.7082 |
| CLIPScore, VAE | 35.1259 | 34.4411 | 37.593 | 33.3437 |
| CLIPScore, DWD | 35.32 | 34.7408 | 37.808 | 33.4113 |
| Official OCR match rate | n/a | n/a | 0.1 VAE / 0.2 DWD | n/a |

The empty cells are not missing measurements that I filled in. The official summary only reports those fields at the level shown, so LPIPS-Alex, hybrid SSIM, and hybrid LPIPS-VGG are official only in the overall block (and in `per_image.csv`).

A few patterns stand out. Average appearance is close (official PSNR 26.0256 dB, SSIM 0.864 versus the stock path; 26.3174 dB and 0.8671 versus the shared-token hybrid). CLIPScore is slightly higher for DWD in every official category, by a small amount (overall 35.32 versus 35.1259). Texture has the softest official sharpness ratio (0.7082). Text is the closest official pair (PSNR 28.5765, SSIM 0.9036) and the only category with a sharpness ratio above 1 (1.0363).

### The OCR check

Official OCR match rates on the 10 text prompts are 0.1 for VAE (1 of 10) and 0.2 for DWD (2 of 10), or 1/10 and 2/10. I am keeping those as the official rates. A look at the scorer is inspection only. After upper-casing and stripping to letters and digits, a prompt counts as a match if the target string appears *inside* the Tesseract output, not only if the whole string is equal. That is why `Y I GA AE FARMERS MARKET` counts as a hit for `FARMERS MARKET` on both paths, and `T F CITY MUSEUM` counts as a hit for DWD. Several other official OCR fields are empty, meaning Tesseract returned no usable text. On the saved "SPEED LIMIT 40" pair, both images actually show a sign that reads "SPEED" over "4.0", and the official matcher recorded a miss for both.

### Side by side

![Six official 1024×1024 VAE vs DWD pairs from the T4 run](results/side_by_side.png)

The six saved pairs are production-path images, not the hybrid isolation. Some scenes stay very close (the bakery sign, the alpine valley). Others shift pose or expression, which is expected when the last transformer blocks differ along with the decoder.

## What it means

- The decode-stage speedup is real on a T4, but end-to-end speedup is modest, because the four transformer steps still dominate.
- Peak allocated VRAM also fell, and a 1024×1024 float16 image fit on this T4 for both paths.
- Average appearance is close to the stock path and to the shared-token hybrid, with a small official CLIPScore edge for DWD. Texture sharpness dropped more than portraits or signs.
- Official OCR match rates are low on both paths, so they are no evidence of a meaningful text-rendering win.

If you are deciding whether to try DWD on a 16 GB-class GPU, expect a modest end-to-end gain and a lower VRAM peak, and compare texture-heavy prompts against the stock VAE before switching.

## Caveats and what I'd do next

This is 30 prompts, one seed per prompt, four steps, and float16 on a Tesla T4. It is not a B200 or `torch.compile` number, and it says nothing about other base models. Because DWD replaces a transformer tail, you cannot treat it as a universal VAE swap, and LoRAs that target those final blocks should not be assumed to transfer. The official production-path quality scores compare two full generations, not two decodes of an identical latent. The hybrid column is the closer decode isolation, and it was not separately timed.

Before saying much more about text, I would want a compile-mode rerun, a shared-latent timing of decode only on GPU, and a stricter OCR protocol (full-string equality, or a human letter-level read). The scorer quirk above did not change the official 0.1 / 0.2 rates.

During import, the log printed a warning that torchao Tensor objects could not be imported and that this may affect loading checkpoints serialized with torchao. The run still completed all 30 prompts with `ok: true` after torchao 0.18.0 was installed, so I am recording that as an inspection note, not as a failed run.

## Reproduce

Official scores and charts are in [this repository](https://github.com/nankris/flux-klein-dwd-vs-vae): `results/summary.json`, `results/per_image.csv`, `results/latency.png`, `results/side_by_side.png`, and the six saved image pairs under `results/imgs/`. From a clone, `run.py` is the harness that produced the official numbers on a Tesla T4, and the charts can be redrawn with:

```bash
python make_charts_t4.py
```

Both model weights are Apache-2.0. The repository includes only the measured outputs and scripts, not the weight files.
