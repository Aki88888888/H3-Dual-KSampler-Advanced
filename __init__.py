"""Two stock ComfyUI sampling passes over one MiniMax H3 AV schedule."""

import torch

import comfy.model_management
import comfy.sample
import comfy.samplers
import comfy.utils
import latent_preview


def _schedule(model, steps, sampler_name, scheduler, manual_sigmas):
    if manual_sigmas is None:
        # Use KSampler's sampler-specific handling of the penultimate sigma.
        sigmas = comfy.samplers.KSampler(
            model, steps, torch.device("cpu"), sampler=sampler_name,
            scheduler=scheduler, denoise=1.0, model_options=model.model_options,
        ).sigmas
    else:
        if not isinstance(manual_sigmas, torch.Tensor):
            raise ValueError("manual_sigmas には Manual Sigmas の SIGMAS 出力を接続してください。")
        sigmas = manual_sigmas.detach().to(device="cpu", dtype=torch.float32).clone()
    if sigmas.ndim != 1 or sigmas.numel() < 2 or not torch.isfinite(sigmas).all():
        raise ValueError("σ列には有限な値を2個以上、1次元で指定してください。")
    if sigmas[0] > 1 or sigmas[-1] != 0 or not (sigmas[:-1] > sigmas[1:]).all():
        raise ValueError("H3のσ列は1以下から始め、重複なしの降順で末尾を0にしてください。")
    return sigmas


def _check_shifts(high_model, low_model):
    high = high_model.get_model_object("model_sampling")
    low = low_model.get_model_object("model_sampling")
    for key in ("shift", "audio_shift", "noise_scale"):
        h, l = getattr(high, key, None), getattr(low, key, None)
        if h != l:
            raise ValueError(
                f"High/Low の {key} が異なります ({h} / {l})。"
                "同じ ModelSamplingMiniMaxH3 の出力から分岐してください。"
            )


class H3DualKSamplerAdvanced:
    CATEGORY = "sampling/MiniMax H3"
    FUNCTION = "sample"
    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    OUTPUT_TOOLTIPS = ("H3の映像と音声を含む最終LATENT。映像・音声の両VAE Decodeへ接続します。",)
    DESCRIPTION = (
        "HighとLowのモデルを指定更新数で切り替えます。初期ノイズは最初の一度のみ。"
        "Manual Sigmas 接続時は steps と scheduler を使用しません。"
    )

    @classmethod
    def INPUT_TYPES(cls):
        cfg = {"default": 1.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01}
        return {
            "required": {
                "high_model": ("MODEL", {"tooltip": "前半。例：LoRA適用後のH3。"}),
                "low_model": ("MODEL", {"tooltip": "後半。例：同じShiftのLoRA未適用H3。"}),
                "positive": ("CONDITIONING",),
                "latent_image": ("LATENT", {"tooltip": "H3の開始AV Latent。"}),
                "seed": ("INT", {"default": 234401, "min": 0, "max": 0xffffffffffffffff,
                                 "control_after_generate": True}),
                "steps": ("INT", {"default": 6, "min": 1, "max": 10000}),
                "switch_at_step": ("INT", {
                    "default": 3, "min": 0, "max": 10000,
                    "tooltip": "Highを使う更新数。6更新で3ならHigh 1〜3、Low 4〜6。0なら全Low。",
                }),
                "high_cfg": ("FLOAT", dict(cfg)),
                "low_cfg": ("FLOAT", dict(cfg)),
                "sampler_name": (comfy.samplers.KSampler.SAMPLERS, {"default": "euler"}),
                "scheduler": (comfy.samplers.KSampler.SCHEDULERS, {"default": "beta"}),
            },
            "optional": {
                "negative": ("CONDITIONING", {"tooltip": "使用するCFGが全て1.0なら省略可。"}),
                "manual_sigmas": ("SIGMAS", {
                    "tooltip": "任意。Manual Sigmasの全列を接続。更新数は値の個数−1。終端0を含めます。",
                }),
            },
        }

    def sample(self, high_model, low_model, positive, latent_image, seed, steps,
               switch_at_step, high_cfg, low_cfg, sampler_name, scheduler,
               negative=None, manual_sigmas=None):
        start_model = high_model if switch_at_step else low_model
        sigmas = _schedule(start_model, steps, sampler_name, scheduler, manual_sigmas)
        total = len(sigmas) - 1
        cut = switch_at_step
        if not 0 <= cut <= total:
            raise ValueError(f"switch_at_step は実際の更新数に合わせて 0〜{total} で指定してください。")
        if 0 < cut < total:
            _check_shifts(high_model, low_model)
        stages = [(m, cfg, a, b) for m, cfg, a, b in (
            (high_model, high_cfg, 0, cut), (low_model, low_cfg, cut, total)
        ) if b > a]
        if negative is None and any(cfg != 1.0 for _, cfg, _, _ in stages):
            raise ValueError("CFGが1.0以外の場合は negative を接続してください。")

        out = latent_image.copy()
        samples = comfy.sample.fix_empty_latent_channels(
            start_model, out["samples"], out.pop("downscale_ratio_spacial", None),
            out.pop("downscale_ratio_temporal", None),
        )
        preview = latent_preview.prepare_callback(start_model, total)
        for model, cfg, begin, end in stages:
            # Preserve Comfy's nested AV layout, audio scaling and inverse noise
            # scaling. Low consumes the regular latent output, never the x0 preview.
            if begin == 0:
                noise = comfy.sample.prepare_noise(samples, seed, out.get("batch_index"))
            else:
                noise = comfy.sample.prepare_empty_noise(samples)
            guider = comfy.samplers.CFGGuider(model)
            if negative is None:
                guider.inner_set_conds({"positive": positive})  # BasicGuider
            else:
                guider.set_conds(positive, negative)
            guider.set_cfg(cfg)

            def callback(step, x0, x, stage_total, offset=begin):
                preview(offset + step, x0, x, total)

            samples = guider.sample(
                noise, samples, comfy.samplers.sampler_object(sampler_name),
                sigmas[begin:end + 1].clone(), denoise_mask=out.get("noise_mask"),
                callback=callback, disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED, seed=seed,
            ).to(device=comfy.model_management.intermediate_device(),
                 dtype=comfy.model_management.intermediate_dtype())
            del noise, guider
        out["samples"] = samples
        return (out,)


NODE_CLASS_MAPPINGS = {"H3DualKSamplerAdvanced": H3DualKSamplerAdvanced}
NODE_DISPLAY_NAME_MAPPINGS = {"H3DualKSamplerAdvanced": "H3 Dual KSampler Advanced"}
