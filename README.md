# Decoder-free FLUX.2 Klein vs the stock VAE

This experiment compares decoder-free image generation with the stock VAE path on a Tesla T4.

**Write-up:** *Decoder-free FLUX.2 Klein is much faster at decode, and only a little faster end to end* (draft, not yet published) on [Tech in General](https://nandigamharikrishna.substack.com); see also [the draft](draft.md).

## Question

How much does replacing the VAE decoder with a pixel head change latency, memory use and image quality in a complete generation pipeline?

## Setup

The benchmark compares [FLUX.2-klein-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) with [P-Flux-2-Klein-4B-DWD](https://huggingface.co/PrunaAI/P-Flux-2-Klein-4B-DWD). The prompt set in `run.py` contains 30 original prompts: 10 portraits, 10 signs and 10 texture or landscape scenes. Each prompt uses one seed shared between paths. The recorded run used a Tesla T4 (15.64 GB), float16, 1024x1024 images, four steps and two warmups. Text embeddings were precomputed and execution order alternated. The quality comparison also uses [CLIP](https://huggingface.co/openai/clip-vit-base-patch32), LPIPS and Tesseract. Details are in [the draft](draft.md) and [the recorded summary](results/summary.json).

## Results

Means below are copied from [results/summary.json](results/summary.json); per-image measurements are in [results/per_image.csv](results/per_image.csv).

| Measurement | Stock VAE | DWD |
|---|---:|---:|
| Decode latency (ms) | 833.5243 | 4.325 |
| End-to-end latency including text encoding (ms) | 10062.9853 | 9248.2433 |
| Peak allocated GPU memory (GB) | 10.634 | 8.509 |
| CLIPScore | 35.1259 | 35.32 |

The reported decode speedup is 192.72×; end-to-end speedup is 1.0881×. DWD versus the stock path has PSNR 26.0256 dB and SSIM 0.864. These values are also in `results/summary.json`.

![Latency and memory](results/latency.png)
![Selected image pairs](results/side_by_side.png)

## Reproduce

From a fresh clone, the following CPU-only check recalculates the reported means and category tables from the committed CSV and compares them with the summary. It needs only Python's standard library:

```sh
python3 check_results.py
```

To redraw the charts from the committed summary, CSV and images, install the chart dependencies and run:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install matplotlib numpy pillow
python make_charts_t4.py
```

This writes the charts in `results/`. Use a scratch clone to preserve the committed images. The complete benchmark requires a CUDA GPU, Tesseract installed on the system, access to model weights, and the upstream `dwd_klein` package from the DWD model repository. Install a CUDA-compatible PyTorch build and the remaining dependencies, then install that upstream package and run:

```sh
python -m pip install -r requirements.txt
python -m pip install 'git+https://huggingface.co/PrunaAI/P-Flux-2-Klein-4B-DWD'
python run.py
```

Model and package downloads require network access; no paid API is used by the script. Authenticate through the standard Hugging Face environment if access is required. Outputs default to the ignored `output/` directory; set `BENCHMARK_OUTPUT_DIR` to choose another directory. The model and dependency versions available upstream may have changed since the recorded run, so the commands do not guarantee identical results.

## Repository layout

- `run.py`: prompts, benchmark and evaluation harness.
- `check_results.py`: CPU-only summary verification.
- `make_charts_t4.py`: chart generation.
- `results/`: recorded summary, measurements and selected generated images.
- `draft.md`: write-up draft.

## Licences

Repository code is MIT licensed; see [LICENSE](LICENSE). The FLUX.2-klein-4B and P-Flux-2-Klein-4B-DWD model cards state Apache-2.0. The [CLIP model card](https://huggingface.co/openai/clip-vit-base-patch32) must be checked for its current licence; it was not available for verification offline. The prompts are included in the code; no external dataset was used. Model weights and external datasets are not redistributed; selected generated images and measurements are included. Check the linked cards and upstream package terms before reuse.

## Caveats

This is a small prompt set with one seed per prompt on one GPU type. DWD modifies the transformer tail as well as the final decode, so the production-path image comparison does not isolate the decoder. The hybrid quality comparison is closer to a shared-token comparison but was not timed separately. OCR checks whether the normalized target appears within the recognized text, rather than requiring the entire output to match. The run completed despite a torchao import warning. The GPU benchmark and current upstream dependencies have not been rerun in this audit, and upstream package revisions were not pinned in the recorded run.
