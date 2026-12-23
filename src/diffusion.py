# Génération par inpainting avec Stable Diffusion, sans réentraînement.
import time

import cv2
import numpy as np
import torch
from PIL import Image

from synthesis import crop, paste_back

MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-inpainting"
PROMPTS = {
    "crack": "macro photo of a hazelnut with a cracked shell, deep dark crack",
    "cut": "macro photo of a hazelnut with a cut in the shell, sharp scratch",
    "hole": "macro photo of a hazelnut with a small round hole in the shell",
    "print": "macro photo of a hazelnut with a white ink mark printed on the shell",
    "controle": "macro photo of an intact hazelnut, smooth clean natural shell",
}
NEGATIVE = "cartoon, drawing, blurry, low quality"


def load_pipeline(device):
    from diffusers import StableDiffusionInpaintPipeline
    half = device == "cuda"
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16 if half else torch.float32,
        variant="fp16" if half else None, safety_checker=None, requires_safety_checker=False)
    pipe.set_progress_bar_config(disable=True)
    return pipe.to(device)


def resolution(pipe):
    return pipe.unet.config.sample_size * pipe.vae_scale_factor


def generate(pipe, cases, seeds, steps, strength, guidance=7.5):
    # Renvoie les images complètes et la durée moyenne par image, en secondes.
    size = resolution(pipe)
    starts, masks, prompts = [], [], []
    for case in cases:
        start, mask = crop(case["start"], case["window"]), crop(case["repaint"], case["window"])
        starts.append(Image.fromarray(cv2.resize(start, (size, size), interpolation=cv2.INTER_AREA)))
        masks.append(Image.fromarray(cv2.resize(mask * 255, (size, size), interpolation=cv2.INTER_NEAREST)))
        prompts.append(PROMPTS[case["row"].defect if case["row"].label else "controle"])
    # Une graine par image : le résultat ne dépend pas de la composition du lot.
    generators = [torch.Generator("cpu").manual_seed(int(s)) for s in seeds]
    begin = time.perf_counter()
    output = pipe(prompt=prompts, negative_prompt=[NEGATIVE] * len(cases), image=starts,
                  mask_image=masks, height=size, width=size, strength=strength,
                  num_inference_steps=steps, guidance_scale=guidance,
                  generator=generators, output_type="np").images
    duration = (time.perf_counter() - begin) / len(cases)
    if not np.isfinite(output).all():
        raise FloatingPointError("Valeurs invalides en sortie du modèle")
    windows = (output * 255).round().astype(np.uint8)
    images = [paste_back(c["target"], w, c["repaint"], c["window"]) for c, w in zip(cases, windows)]
    return images, duration
