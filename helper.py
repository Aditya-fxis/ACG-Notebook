import io
import os
import urllib.request
import urllib.error
import numpy as np
from PIL import Image

from color_space import ColorSpaceConverter

def srgb_to_linear(img: np.ndarray) -> np.ndarray:
    """
    Apply sRGB to linear conversion curve.
    """
    return np.where(img <= 0.04045, img / 12.92, ((img + 0.055) / 1.055) ** 2.4)

def linear_to_srgb(img: np.ndarray) -> np.ndarray:
    """
    Apply linear to sRGB gamma expansion.
    """
    return np.where(img <= 0.0031308, img * 12.92, 1.055 * np.power(np.clip(img, 0, None), 1.0 / 2.4) - 0.055)

def load_image_from_pil(pil_img: Image.Image, max_size=512) -> np.ndarray:
    """
    Load PIL Image into linear floating representation.
    """
    if pil_img.mode != 'RGB':
        pil_img = pil_img.convert('RGB')
    w, h = pil_img.size
    if max_size is not None and max(w, h) > max_size:
        scale = max_size / max(w, h)
        pil_img = pil_img.resize((int(w * scale), int(h * scale)), Image.Resampling.BILINEAR)
    img = np.array(pil_img).astype(np.float32) / 255.0
    return srgb_to_linear(img)

def load_image_from_source(source, max_size=512) -> np.ndarray:
    """
    Download or load an image target from a local file path or network URL.
    """
    if source is None:
        raise ValueError("Image source cannot be None.")
    if not isinstance(source, (str, bytes, os.PathLike)) and not hasattr(source, 'read'):
        raise TypeError(f"Unsupported image source type: {type(source)}. Expected string, path, or file-like object.")
    if not isinstance(source, str):
        return load_image_from_pil(Image.open(source), max_size)
    if source.startswith(('http://', 'https://')):
        req = urllib.request.Request(source, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req) as response:
            pil_img = Image.open(io.BytesIO(response.read()))
    else:
        pil_img = Image.open(source)
    return load_image_from_pil(pil_img, max_size)

def save_and_convert_to_pil(img_linear: np.ndarray) -> Image.Image:
    """
    Convert a linear float image array back into a standard uint8 PIL Image.
    """
    img_srgb = linear_to_srgb(img_linear)
    img_uint8 = (np.clip(img_srgb, 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(img_uint8)

def unpack_upload(uploader_value):
    """
    Extract PIL Image from widgets uploader state.
    """
    if not uploader_value:
        return None
    if isinstance(uploader_value, dict):
        uploader_value = list(uploader_value.values())
    if isinstance(uploader_value, (list, tuple)) and len(uploader_value) > 0:
        return Image.open(io.BytesIO(uploader_value[0]['content']))
    return None

def _adjust_color(img: np.ndarray, temp: float, tint: float) -> np.ndarray:
    """
    Apply temperature and tint adjustments.
    """
    r_scale = 1.0 + temp * 0.1 + tint * 0.02
    b_scale = 1.0 - temp * 0.1 + tint * 0.02
    g_scale = 1.0 - tint * 0.05
    matrix = np.array([
        [r_scale, 0.0, 0.0],
        [0.0, g_scale, 0.0],
        [0.0, 0.0, b_scale]
    ])
    return (img.reshape(-1, 3) @ matrix.T).reshape(img.shape)

def _adjust_contrast_sat(img: np.ndarray, contrast: float, sat: float) -> np.ndarray:
    """
    Apply contrast and saturation adjustments.
    """
    if contrast != 1.0:
        img = 0.18 + (img - 0.18) * contrast
    if sat != 1.0:
        luma = img @ np.array([0.2126, 0.7152, 0.0722])
        img = luma[:, :, np.newaxis] + (img - luma[:, :, np.newaxis]) * sat
    return img

def adjust_image(
    img_linear: np.ndarray,
    exposure: float = 0.0,
    contrast: float = 1.0,
    saturation: float = 1.0,
    temperature: float = 0.0,
    tint: float = 0.0
) -> np.ndarray:
    """
    Adjust exposure, contrast, saturation, temperature, and tint of a linear RGB image.
    """
    img = img_linear * (2.0 ** exposure)
    if temperature != 0.0 or tint != 0.0:
        img = _adjust_color(img, temperature, tint)
    img = _adjust_contrast_sat(img, contrast, saturation)
    return np.clip(img, 0.0, 1.0)


def lab_to_rgb_patch(lab_val: np.ndarray) -> np.ndarray:
    """
    Convert a single LAB color coordinate to sRGB [0, 1] for display purposes.
    """
    lab_arr = np.array([[lab_val]], dtype=np.float32)
    rgb_arr = ColorSpaceConverter.lab_to_rgb(lab_arr)[0, 0]
    return linear_to_srgb(rgb_arr)

