"""Ben Graham preprocessing for retinal fundus images.

Reference: Graham, B. (2015). Kaggle Diabetic Retinopathy competition #1
solution. The two operations that matter most:

1. Circular crop around the retina, removing the black border that
   surrounds most fundus photographs (the camera aperture).
2. Subtract a Gaussian-blurred copy from the original and rescale, which
   suppresses lighting/colour drift across cameras and emphasises
   micro-structures (microaneurysms, exudates, haemorrhages).

The exact recipe used here is the canonical one from the APTOS 2019
top solutions:

    img = original - GaussianBlur(original, sigma = imgSize/30) * 4 + 128

Functions return BGR numpy arrays (OpenCV convention) unless noted.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def _crop_to_retina(img: np.ndarray, tol: int = 7) -> np.ndarray:
    """Crop the black aperture around the retina.

    A pixel is considered "retina" if its grayscale value exceeds `tol`.
    The bounding box of those pixels is returned. If the image is too
    dark (rare), the original image is returned unchanged.
    """
    if img.ndim == 2:
        gray = img
    else:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    mask = gray > tol
    if not mask.any():
        return img

    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    y0, y1 = np.where(rows)[0][[0, -1]]
    x0, x1 = np.where(cols)[0][[0, -1]]

    if img.ndim == 2:
        return img[y0 : y1 + 1, x0 : x1 + 1]
    return img[y0 : y1 + 1, x0 : x1 + 1, :]


def _circle_mask(size: int) -> np.ndarray:
    """Boolean mask, True inside the inscribed circle of a size x size square."""
    yy, xx = np.ogrid[:size, :size]
    cy = cx = (size - 1) / 2.0
    r2 = (size / 2.0) ** 2
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r2


def ben_graham(
    img_bgr: np.ndarray,
    image_size: int = 512,
    sigma_scale: float = 30.0,
    blend: float = 4.0,
    bias: int = 128,
    apply_circle_mask: bool = True,
) -> np.ndarray:
    """Apply the full Ben Graham transform.

    Parameters
    ----------
    img_bgr:
        Input image in BGR uint8 (OpenCV-loaded).
    image_size:
        Side length of the output square image.
    sigma_scale:
        Gaussian sigma is image_size / sigma_scale. 30 is the value Ben
        Graham used and the value that the APTOS top solutions copied.
    blend:
        Weight on the blurred image in the addWeighted step. The
        canonical value is 4.
    bias:
        Constant offset (128) so the result is roughly mid-grey.
    apply_circle_mask:
        Zero out pixels outside the inscribed circle. The retina is
        circular; the corners contain no diagnostic information and add
        noise to the network.
    """
    if img_bgr is None or img_bgr.size == 0:
        raise ValueError("ben_graham received an empty image")

    cropped = _crop_to_retina(img_bgr)
    resized = cv2.resize(cropped, (image_size, image_size), interpolation=cv2.INTER_AREA)

    sigma = image_size / sigma_scale
    blurred = cv2.GaussianBlur(resized, (0, 0), sigmaX=sigma, sigmaY=sigma)
    out = cv2.addWeighted(resized, 4.0, blurred, -blend, bias)

    if apply_circle_mask:
        mask = _circle_mask(image_size)
        if out.ndim == 3:
            out[~mask] = 0
        else:
            out[~mask] = 0
    return out


def load_and_preprocess(path: str | Path, image_size: int = 512) -> np.ndarray:
    """Read an image from disk and run the Ben Graham transform."""
    path = str(path)
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return ben_graham(img, image_size=image_size)
