"""Local AI texturing model (component ``paint-ai-sdxl``), run as a script in that component's own Python.

SDXL base 1.0 + the depth ControlNet + the fp16-fixed VAE make one picture of the object from one view's
depth map. ``orrunfx.paint.ai`` calls it once a view and projects the pictures back as a paint folder. This
file imports nothing from orrunfx: the app's Python has no PyTorch, the component's Python has no Orrastra.

    python -I ai_local.py --depth view0_depth.png --prompt "rusty iron" --seed 1 --out view0.png
"""

from __future__ import annotations

import argparse
import sys

BASE_MODEL = "stabilityai/stable-diffusion-xl-base-1.0"
CONTROLNET = "diffusers/controlnet-depth-sdxl-1.0"
VAE = "madebyollin/sdxl-vae-fp16-fix"
NEGATIVE = "background, shadows, lighting, reflections, text, watermark, blurry"
STEPS = 30
CONTROL = 0.8


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--depth", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=STEPS)
    a = ap.parse_args(argv)

    # the optional component's own Python has these (never the app's)
    import torch  # ty: ignore[import-not-found]
    from diffusers import (  # ty: ignore[import-not-found]
        AutoencoderKL,
        ControlNetModel,
        StableDiffusionXLControlNetPipeline,
    )
    from PIL import Image  # ty: ignore[import-not-found]

    cuda = torch.cuda.is_available()
    dtype = torch.float16 if cuda else torch.float32
    cn = ControlNetModel.from_pretrained(CONTROLNET, torch_dtype=dtype)
    vae = AutoencoderKL.from_pretrained(VAE, torch_dtype=dtype)
    pipe = StableDiffusionXLControlNetPipeline.from_pretrained(BASE_MODEL, controlnet=cn, vae=vae,
                                                               torch_dtype=dtype)
    if cuda:
        pipe.enable_model_cpu_offload()
    depth = Image.open(a.depth).convert("RGB")
    w, h = depth.size
    gen = torch.Generator("cpu").manual_seed(a.seed)
    # "flat lit albedo" keeps baked light out of the colour, since the field lights it again
    img = pipe(prompt=f"{a.prompt}, flat even lighting, albedo texture", negative_prompt=NEGATIVE,
               image=depth, controlnet_conditioning_scale=CONTROL, num_inference_steps=a.steps,
               width=w - w % 8, height=h - h % 8, generator=gen).images[0]
    img.resize((w, h)).save(a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
