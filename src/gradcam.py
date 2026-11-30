"""Pure PyTorch Grad-CAM++ explainability for BTXRD EfficientNet-B3 and EfficientNet-V2-S models."""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def find_last_conv2d(module: nn.Module) -> nn.Conv2d:
    """Return the deepest nn.Conv2d layer inside `module`."""
    last = None
    for m in module.modules():
        if isinstance(m, nn.Conv2d):
            last = m
    if last is None:
        raise RuntimeError("No Conv2d layer found for Grad-CAM++.")
    return last


def generate_gradcam_pp(
    model: nn.Module,
    target_layer: nn.Module,
    input_tensor: torch.Tensor,
    extra_tensor: torch.Tensor | None = None,
    class_idx: int = 0,
    output_size: tuple[int, int] = (640, 640),
    output_extractor=None,
) -> np.ndarray:
    """Compute normalized [0..1] Grad-CAM++ heatmap for any PyTorch CNN classifier."""
    model.eval()
    device = next(model.parameters()).device
    activations: dict[str, torch.Tensor] = {}
    gradients: dict[str, torch.Tensor] = {}

    def fwd_hook(_mod, _inp, out):
        activations["value"] = out
        if out.requires_grad:
            out.register_hook(lambda g: gradients.__setitem__("value", g))

    handle = target_layer.register_forward_hook(fwd_hook)
    try:
        model.zero_grad(set_to_none=True)
        x = input_tensor.to(device).detach().clone().requires_grad_(True)
        with torch.enable_grad():
            raw_out = model(x, extra_tensor.to(device)) if extra_tensor is not None else model(x)
            logits = output_extractor(raw_out) if output_extractor is not None else raw_out
            if logits.ndim == 1:
                logits = logits.unsqueeze(0)
            score = logits[0, min(int(class_idx), logits.shape[1] - 1)]
            score.backward()

        acts = activations.get("value")
        grads = gradients.get("value")
        if acts is None or grads is None:
            return np.zeros(output_size, dtype=np.float32)

        acts = acts.detach()
        grads = grads.detach()

        # Chattopadhay et al. (2018) Grad-CAM++ channel importance weights
        g2 = grads ** 2
        g3 = grads ** 3
        sum_acts = (acts * g3).sum(dim=(2, 3), keepdim=True)
        denom = 2.0 * g2 + sum_acts
        alpha = torch.where(denom != 0.0, g2 / (denom + 1e-8), torch.zeros_like(g2))
        weights = (alpha * torch.relu(grads)).sum(dim=(2, 3), keepdim=True)
        cam_t = torch.relu((weights * acts).sum(dim=1)).unsqueeze(1)
        cam_up = F.interpolate(cam_t, size=output_size, mode="bilinear", align_corners=False)
        cam = cam_up.squeeze().cpu().numpy().astype(np.float32)
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)

    c_min, c_max = float(cam.min()), float(cam.max())
    if c_max - c_min > 1e-8:
        cam = (cam - c_min) / (c_max - c_min)
    else:
        cam = np.zeros(output_size, dtype=np.float32)
    return np.clip(cam, 0.0, 1.0).astype(np.float32)


_COLORMAP_MAP = {
    "turbo": cv2.COLORMAP_TURBO,
    "jet": cv2.COLORMAP_JET,
    "inferno": cv2.COLORMAP_INFERNO,
}


def colorize_heatmap(cam: np.ndarray, colormap: str = "turbo") -> np.ndarray:
    """Convert normalized [0..1] 2D heatmap into an RGB uint8 image."""
    cmap_key = colormap.lower().strip()
    if cmap_key not in _COLORMAP_MAP:
        raise ValueError(f"Unsupported colormap '{colormap}'. Choose from {list(_COLORMAP_MAP)}.")
    heat_u8 = np.clip(cam * 255.0, 0, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(heat_u8, _COLORMAP_MAP[cmap_key])
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def blend_gradcam(
    rgb_uint8: np.ndarray,
    cam: np.ndarray,
    alpha: float = 0.45,
    colormap: str = "turbo",
) -> np.ndarray:
    """Overlay a colorized Grad-CAM++ heatmap onto an RGB radiograph image."""
    alpha_clamped = float(np.clip(alpha, 0.0, 1.0))
    heat_rgb = colorize_heatmap(cam, colormap=colormap)
    if heat_rgb.shape[:2] != rgb_uint8.shape[:2]:
        heat_rgb = cv2.resize(
            heat_rgb, (rgb_uint8.shape[1], rgb_uint8.shape[0]), interpolation=cv2.INTER_CUBIC
        )
    blended = (1.0 - alpha_clamped) * rgb_uint8.astype(np.float32) + alpha_clamped * heat_rgb.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)
