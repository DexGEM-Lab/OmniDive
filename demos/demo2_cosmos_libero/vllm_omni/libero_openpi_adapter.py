"""Model-specific input seam for the v0.34.0 native generic action path."""
from __future__ import annotations

import json

import numpy as np


def validate_observation(observation, *, structured):
    if not isinstance(observation, dict):
        raise ValueError('Expected a LIBERO OpenPI observation mapping')
    prompt = observation.get('prompt', '')
    image = observation.get('observation/image')
    if not isinstance(prompt, str):
        raise ValueError('Expected a text prompt')
    if structured and prompt:
        caption, end = json.JSONDecoder().raw_decode(prompt)
        suffix = prompt[end:]
        if (not isinstance(caption, dict) or not {'actions', 'cinematography'} <= caption.keys()
                or suffix not in ('', ' The video is 0.8 seconds long and is of 20 FPS.')):
            raise ValueError('Expected a prebuilt LIBERO JSON caption, optionally with duration/FPS suffix')
    if not isinstance(image, np.ndarray) or image.shape != (256, 512, 3) or image.dtype != np.uint8:
        raise ValueError('Expected a joined uint8 HWC observation/image of shape (256, 512, 3)')
    return prompt, image


def prepare_openpi_video(observation, *, structured):
    import torch
    import torch.nn.functional as F

    prompt, image = validate_observation(observation, structured=structured)
    # NVIDIA reflection_pad_to_target for this fixed camera layout: aspect fit
    # 256x512 -> 160x320 (bicubic/AA with uint8 rounding), then pad bottom by 32.
    chw = torch.from_numpy(np.array(image, copy=True, order='C')).permute(2, 0, 1).unsqueeze(0)
    resized = F.interpolate(chw.float(), (160, 320), mode='bicubic', align_corners=False, antialias=True)
    resized = resized.round().clamp_(0, 255)
    canvas = F.pad(resized, (0, 0, 0, 32), mode='reflect')
    # [B,C,T,H,W]. The native generic policy repeats the first frame to T=17,
    # encodes frame zero, and crops the latent to the unpadded content extent.
    return prompt, canvas.unsqueeze(2) / 127.5 - 1.0, (192, 320, 160, 320)


def build_libero_scheduler(steps, shift, device):
    # The framework moved this symbol after Omni v0.34.0. Use the audited
    # converter/runtime revision's actual solver path, not Omni's DROID import.
    from cosmos_framework.generation.diffusion.solvers.unipc import FlowUniPCMultistepScheduler

    scheduler = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1.0, use_dynamic_shifting=False)
    scheduler.set_timesteps(steps, device=device, shift=float(shift))
    return scheduler
