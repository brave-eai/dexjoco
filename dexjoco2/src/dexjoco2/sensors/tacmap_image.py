"""Shared TacMap grayscale transform for simulation, previews and offline conversion."""

import numpy as np

TACMAP_ENCODING = "tacmap_uint8_v1"


def tacmap_image(depth_mm):
    """TacMap uint8 image, independently filtered for each pad.

    Input is our float32 millimetre depth (the upstream quantizer takes metres).
    Quantize first, then torchvision GaussianBlur, as in the reference sensor.
    Never modify the stored floating-point depths.
    """
    import torch
    from torchvision.transforms.functional import gaussian_blur
    values = np.asarray(depth_mm, dtype=np.float32)
    if values.ndim < 2 or values.shape[-2] != values.shape[-1] or not values.shape[-1] or 240 % values.shape[-1]:
        raise ValueError('TacMap images require square pads at a divisor of 240 pixels')
    if not np.isfinite(values).all():
        raise ValueError('Non-finite tactile depth')
    step = 240 // values.shape[-1]
    kernel = max(1, 9 // step)
    if kernel % 2 == 0:
        kernel += 1  # Gaussian kernels must be odd at reduced resolutions.
    # Most pads are untouched. Filtering a zero image is exactly zero.
    flat = values.reshape(-1, *values.shape[-2:])
    active = np.any(flat != 0, axis=(1, 2))
    result = np.zeros_like(flat, dtype=np.uint8)
    if not active.any():
        return result.reshape(values.shape)
    depth = torch.from_numpy(flat[active])
    mask = depth < .5
    depth[mask] /= .005
    depth[~mask] = (depth[~mask] - .5) / .03 + 100
    quantized = depth.clamp(0, 255).to(torch.uint8)
    pads = quantized.reshape(-1, *values.shape[-2:])
    result[active] = gaussian_blur(pads, [kernel, kernel], [1.5, 1.5]).numpy()
    return result.reshape(values.shape)
