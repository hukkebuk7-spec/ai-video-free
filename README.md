# AI video + 3D on free GPUs

One public repo for the free-GPU side of the studio:

- **Colab** = quick checks, short clips, one image-to-3D test.
- **Kaggle** = longer clips, batch prompts, full shape + texture.
- **GitHub** = the code and notebooks.
- **Google Drive** = Colab outputs and checkpoints.
- **Kaggle working dir** = long-run outputs, then download or push to Drive/GitHub.

No GPU work runs on the phone.

## Open these links

| What | Link |
|---|---|
| Quick video (Colab) | https://colab.research.google.com/github/hukkebuk7-spec/ai-video-free/blob/main/colab/wan22_quick.ipynb |
| Quick 3D (Colab) | https://colab.research.google.com/github/hukkebuk7-spec/ai-video-free/blob/main/colab/hunyuan3d_quick.ipynb |
| Long video (Kaggle notebook file) | https://github.com/hukkebuk7-spec/ai-video-free/blob/main/kaggle/wan22_long.ipynb |
| Long 3D (Kaggle notebook file) | https://github.com/hukkebuk7-spec/ai-video-free/blob/main/kaggle/hunyuan3d_long.ipynb |
| Kaggle new notebook | https://www.kaggle.com/code |
| Kaggle API token | https://www.kaggle.com/settings/account |
| Google sign-in | https://accounts.google.com/ |
| Hugging Face token (optional) | https://huggingface.co/settings/tokens |

## Authorize once

1. Open the Colab link while signed in to Google.
2. Runtime -> Change runtime type -> **T4 GPU**.
3. Run the first cells. `drive.mount()` opens Google's consent screen. Approve it.
4. For Kaggle, sign in, create a notebook, then **File -> Import notebook -> GitHub** and paste:
   `https://github.com/hukkebuk7-spec/ai-video-free`
5. Kaggle Settings -> Accelerator -> **GPU T4 x2**; Internet -> **On**.
6. Optional: create a Kaggle API token and save it as `~/.kaggle/kaggle.json` if you want to push runs from the phone.

I cannot click through your Google or Kaggle account. The links above are the consent screens; after you approve, the notebooks run under your account.

## Model choice

### Video: Wan 2.2 TI2V-5B

Wan 2.2 is the strongest practical open video model here. The 5B TI2V model does text-to-video and image-to-video in one checkpoint.

- Official 720p needs ~24 GB VRAM.
- Free Colab/Kaggle GPUs are 16 GB, so the notebooks use **480p, 49 frames, 20-30 steps** and CPU offload.
- The 14B model is not a free-tier option; it needs a rented 24-80 GB GPU.
- The old `ai-video/wan22_kaggle.ipynb` in `studio-ops` used `DiffusionPipeline` and `fp16`, which is not the right Wan 2.2 path. These notebooks use `WanPipeline`, the float32 VAE, and device-aware dtype.

### 3D: Hunyuan3D-2GP, not TRELLIS

**Chosen: Hunyuan3D-2GP** (DeepBeepMeep's GPU-poor fork of Tencent Hunyuan3D-2).

Why:

- It runs shape generation under ~6 GB and the full shape + texture pipeline with offload profiles, which fits a free 16 GB T4.
- It includes PBR texture generation.
- TRELLIS v1 documents 16 GB and is Linux-only; TRELLIS.2 documents 24 GB minimum. Neither fits the free tiers reliably.
- If a 24 GB card is ever available, TRELLIS.2 is the higher-quality option and can be added later.

The 3D notebooks install Hunyuan3D-2GP, compile its CUDA rasterizers, launch the local Gradio API, and call it from Python. The Gradio UI is also available on the local port if you tunnel it.

## Free-tier reality

| Resource | Limit | Use |
|---|---|---|
| Colab free T4 | 16 GB VRAM, ~12 h max, disconnects | 1-2 s clips, 3D mini/shape tests |
| Kaggle GPU | T4 x2 or P100, 12 h/session, ~30 GPU-h/week | 5 s clips, batch prompts, full textured 3D |
| Google Drive | 15 GB free | outputs and checkpoints |
| GitHub | code only | notebooks and scripts |

There is no free always-on GPU. Long jobs must be checkpointed and restarted.

## Output layout

- Colab: `/content/drive/MyDrive/studio-ops/ai-video/out/`
- Kaggle: `/kaggle/working/out/`
- 3D assets: `.../3d/`
- Manifests: `.../manifests/`

## Security

- No keys are stored in this repo.
- Use Colab **Secrets** or Kaggle **Add-ons -> Secrets** for `HF_TOKEN` or `KAGGLE_KEY`.
- Never paste a token into a notebook cell that gets committed.
