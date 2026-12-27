# H3 Dual KSampler Advanced

Use a strong LoRA or model for the first few steps of MiniMax H3 generation, then let a second model finish the shot. This ComfyUI node handles both stages in one workflow and carries the video and audio latents across the switch.

## Why split the steps?

In our H3 experiments, the early steps often established the broad composition, camera path, and subject movement. Later steps could refine the image while retaining much of that initial direction.

That observation suggested a workflow similar to the high-noise and low-noise stages familiar to Wan 2.2 users. With H3, you can try it using **one checkpoint and two versions of the same model**, with a LoRA applied to just one branch. No dedicated pair of expert checkpoints is required.

We built this node for cases where a LoRA gives the shot the right energy but produces exaggerated motion, blur, or ghosting when applied throughout. Applying it early gives it a chance to shape the shot, then the base model takes over. The result depends on the model, prompt, and seed. Later steps can still change motion and composition.

## Installation

Clone this repository into your ComfyUI `custom_nodes` directory, restart ComfyUI, and search for **H3 Dual KSampler Advanced**. Use a ComfyUI installation with MiniMax H3 support. The node requires no additional Python packages.

## Quick start

Try a six-step run with the LoRA active for the first three steps.

```text
H3 model with sigma shifts applied
  ├── Load LoRA (Model Only) ──► high_model   steps 1–3
  └────────────────────────────► low_model    steps 4–6
```

1. Apply your usual H3 sampling shifts before branching the model. Video shift 12 and audio shift 3 are one example.
2. Set the LoRA strength in `Load LoRA (Model Only)`. Connect its output to `high_model`. Connect the model from **before** the LoRA loader to `low_model`.
3. Connect `positive` and `latent_image` from your existing H3 workflow. Keep your reference image, guide, resolution, and frame count settings upstream.
4. Set `sampler_name` to `euler`, `scheduler` to `beta`, `steps` to `6`, and `switch_at_step` to `3`. Start with `high_cfg` and `low_cfg` at `1.0`. Connect `negative` if any active stage uses a different CFG.
5. Send the same `latent` output to both `VAE Decode` and `VAE Decode (Audio)`, using the corresponding H3 VAEs.

You can also connect two compatible H3 models directly. When both stages are active, their video shift, audio shift, and noise scale must match.

## Choosing the switch point

`switch_at_step` counts how many denoising steps use `high_model`. It applies to the entire clip. High and Low refer to noise levels.

| `switch_at_step` | High model | Low model |
|---:|:---|:---|
| 0 | Off | 1–6 |
| 1 | 1 | 2–6 |
| 2 | 1–2 | 3–6 |
| 3 | 1–3 | 4–6 |
| 6 | 1–6 | Off |

For a quick comparison, fix the seed, prompt, and LoRA strength. Try **0, 3, and 6** to compare the base model, early-only LoRA, and full-run LoRA. If the effect is still too strong at 3, try 2.

The node adds initial noise once. Both stages share one sigma schedule. The first stage stops at the boundary sigma and passes its partially denoised latent directly to the second stage. No step is repeated.

## Manual sigmas

Connect ComfyUI’s `Manual Sigmas` output to `manual_sigmas` to override `steps` and `scheduler`. Supply one descending video sigma sequence for both stages. H3 handles the audio conversion. For a full denoising run, start at 1 and end at 0.

Example for six Beta steps with video shift 12

```text
1, 0.9917265773, 0.9693593979, 0.9233605266, 0.8206143975, 0.5487077236, 0
```

Seven sigma values give six updates. Choose a switch point from 0 through 6. Disconnect `manual_sigmas` to use the built-in scheduler again.

## Compatibility and testing

Euler is recommended. The sampler is recreated at the switch, as in a workflow with two KSampler (Advanced) nodes. Stochastic samplers and samplers that depend on previous steps may produce different results from one uninterrupted run.

CPU tests with stand-ins for model loading and DiT predictions verified agreement with two KSampler (Advanced) nodes for the tested H3 audio/video latent handling and Euler sampling path. These tests check sampling behavior. Judge motion, image quality, and audio on your own clips.
