from __future__ import annotations

import argparse
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

@dataclass
class DistortionConfig:

    deformation_blob_range: tuple[int, int] = (2, 5)
    deformation_sigma_frac: tuple[float, float] = (0.07, 0.18)
    deformation_disp_frac: tuple[float, float] = (0.008, 0.025)
    deformation_mode_probs: tuple[float, float, float] = (0.70, 0.20, 0.10)

    apply_global_blur: bool = True
    global_blur_sigma_frac: tuple[float, float] = (0.0008, 0.0020)
    global_blur_sigma_limits_px: tuple[float, float] = (0.6, 1.8)

    apply_local_blur: bool = True
    local_blur_blob_range: tuple[int, int] = (1, 3)
    local_blur_area_sigma_frac: tuple[float, float] = (0.08, 0.20)
    local_blur_strength_sigma_frac: tuple[float, float] = (0.006, 0.016)
    local_blur_strength_limits_px: tuple[float, float] = (4.0, 14.0)
    local_blur_alpha_range: tuple[float, float] = (0.55, 1.00)

    apply_dropout: bool = True
    dropout_region_range: tuple[int, int] = (1, 3)
    dropout_radius_frac: tuple[float, float] = (0.04, 0.12)
    dropout_minor_axis_ratio: tuple[float, float] = (0.35, 0.80)
    dropout_irregular_parts_range: tuple[int, int] = (2, 4)
    dropout_fill_mode: Literal["background", "black", "white"] = "background"
    dropout_prefer_foreground: bool = True

    base_seed: int = 20260716


def create_meshgrid(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    ys, xs = np.meshgrid(
        np.arange(h, dtype=np.float32),
        np.arange(w, dtype=np.float32),
        indexing="ij",
    )
    return xs, ys


def random_int_inclusive(rng: np.random.Generator, value_range: tuple[int, int]) -> int:
    low, high = value_range
    if low > high:
        raise ValueError(f"Invalid integer range: {value_range}")
    return int(rng.integers(low, high + 1))


def random_signed_magnitude(
    rng: np.random.Generator,
    magnitude_range: tuple[float, float],
) -> float:
    magnitude = float(rng.uniform(*magnitude_range))
    return magnitude if rng.random() < 0.5 else -magnitude


def clipped_scaled_range(
    min_dim: int,
    frac_range: tuple[float, float],
    limits_px: tuple[float, float],
) -> tuple[float, float]:
    low = max(frac_range[0] * min_dim, limits_px[0])
    high = min(frac_range[1] * min_dim, limits_px[1])
    if high < low:
        high = low
    return float(low), float(high)


def image_specific_rng(base_seed: int, image_stem: str) -> np.random.Generator:
    digest = hashlib.sha256(f"{base_seed}:{image_stem}".encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], byteorder="little", signed=False)
    return np.random.default_rng(seed)


def dtype_range(dtype: np.dtype) -> tuple[float, float]:
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return float(info.min), float(info.max)
    return 0.0, 1.0


def cast_like(array: np.ndarray, reference: np.ndarray) -> np.ndarray:
    if np.issubdtype(reference.dtype, np.integer):
        low, high = dtype_range(reference.dtype)
        return np.clip(array, low, high).astype(reference.dtype)
    return array.astype(reference.dtype)


def add_local_translation_field(
    dx: np.ndarray,
    dy: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    cx: float,
    cy: float,
    ax: float,
    ay: float,
    sigma: float,
) -> None:
    g = np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2.0 * sigma**2)).astype(np.float32)
    dx += ax * g
    dy += ay * g


def add_local_radial_field(
    dx: np.ndarray,
    dy: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    cx: float,
    cy: float,
    strength: float,
    sigma: float,
) -> None:
    vx = xs - cx
    vy = ys - cy
    norm = np.sqrt(vx**2 + vy**2) + 1e-6
    g = np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2.0 * sigma**2)).astype(np.float32)
    dx += strength * (vx / norm) * g
    dy += strength * (vy / norm) * g


def add_local_swirl_field(
    dx: np.ndarray,
    dy: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    cx: float,
    cy: float,
    strength: float,
    sigma: float,
) -> None:
    vx = xs - cx
    vy = ys - cy
    norm = np.sqrt(vx**2 + vy**2) + 1e-6
    g = np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2.0 * sigma**2)).astype(np.float32)
    dx += strength * (-vy / norm) * g
    dy += strength * (vx / norm) * g


def generate_local_deformation_field(
    h: int,
    w: int,
    rng: np.random.Generator,
    config: DistortionConfig,
) -> tuple[np.ndarray, np.ndarray, dict]:
    min_dim = min(h, w)
    xs, ys = create_meshgrid(h, w)
    dx = np.zeros((h, w), dtype=np.float32)
    dy = np.zeros((h, w), dtype=np.float32)

    n_blobs = random_int_inclusive(rng, config.deformation_blob_range)
    sigma_px_range = (
        config.deformation_sigma_frac[0] * min_dim,
        config.deformation_sigma_frac[1] * min_dim,
    )
    disp_px_range = (
        config.deformation_disp_frac[0] * min_dim,
        config.deformation_disp_frac[1] * min_dim,
    )

    modes: list[str] = []
    sigmas: list[float] = []
    displacements: list[float] = []

    for _ in range(n_blobs):
        cx = float(rng.uniform(0, w - 1))
        cy = float(rng.uniform(0, h - 1))
        sigma = float(rng.uniform(*sigma_px_range))
        mode = str(
            rng.choice(
                ["translation", "radial", "swirl"],
                p=config.deformation_mode_probs,
            )
        )

        if mode == "translation":
            ax = random_signed_magnitude(rng, disp_px_range)
            ay = random_signed_magnitude(rng, disp_px_range)
            add_local_translation_field(dx, dy, xs, ys, cx, cy, ax, ay, sigma)
            displacement = float(np.hypot(ax, ay))
        elif mode == "radial":
            strength = random_signed_magnitude(rng, disp_px_range)
            add_local_radial_field(dx, dy, xs, ys, cx, cy, strength, sigma)
            displacement = abs(strength)
        else:

            swirl_range = (0.5 * disp_px_range[0], 0.75 * disp_px_range[1])
            strength = random_signed_magnitude(rng, swirl_range)
            add_local_swirl_field(dx, dy, xs, ys, cx, cy, strength, sigma)
            displacement = abs(strength)

        modes.append(mode)
        sigmas.append(sigma)
        displacements.append(displacement)

    metadata = {
        "deformation_blobs": n_blobs,
        "deformation_modes": "|".join(modes),
        "deformation_sigma_mean_px": float(np.mean(sigmas)),
        "deformation_disp_mean_px": float(np.mean(displacements)),
        "deformation_max_abs_dx_px": float(np.max(np.abs(dx))),
        "deformation_max_abs_dy_px": float(np.max(np.abs(dy))),
    }
    return dx, dy, metadata


def warp_array(
    arr: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    is_label: bool = False,
) -> np.ndarray:
    h, w = arr.shape[:2]
    if dx.shape != (h, w) or dy.shape != (h, w):
        raise ValueError(
            f"Displacement shape mismatch: arr={(h, w)}, dx={dx.shape}, dy={dy.shape}"
        )

    xs, ys = create_meshgrid(h, w)
    map_x = xs + dx
    map_y = ys + dy

    interpolation = cv2.INTER_NEAREST if is_label else cv2.INTER_LINEAR
    border_mode = cv2.BORDER_CONSTANT if is_label else cv2.BORDER_REFLECT101
    original_dtype = arr.dtype

    if arr.dtype == np.bool_:
        arr_in = arr.astype(np.uint8)
    else:
        arr_in = arr

    if is_label and arr_in.dtype not in (np.uint8, np.int16, np.float32):
        arr_in = arr_in.astype(np.float32)

    warped = cv2.remap(
        arr_in,
        map_x,
        map_y,
        interpolation=interpolation,
        borderMode=border_mode,
        borderValue=0,
    )

    if is_label:
        if original_dtype == np.bool_:
            return warped > 0.5
        return warped.astype(original_dtype)
    return warped.astype(original_dtype)


def apply_global_gaussian_blur(
    image: np.ndarray,
    rng: np.random.Generator,
    config: DistortionConfig,
) -> tuple[np.ndarray, dict]:
    if not config.apply_global_blur:
        return image, {"global_blur_sigma_px": 0.0}

    min_dim = min(image.shape[:2])
    sigma_range = clipped_scaled_range(
        min_dim,
        config.global_blur_sigma_frac,
        config.global_blur_sigma_limits_px,
    )
    sigma = float(rng.uniform(*sigma_range))

    out = cv2.GaussianBlur(
        image,
        ksize=(0, 0),
        sigmaX=sigma,
        sigmaY=sigma,
        borderType=cv2.BORDER_REFLECT101,
    )
    return out.astype(image.dtype), {"global_blur_sigma_px": sigma}


def generate_local_blur_alpha(
    h: int,
    w: int,
    rng: np.random.Generator,
    config: DistortionConfig,
) -> tuple[np.ndarray, dict]:
    min_dim = min(h, w)
    xs, ys = create_meshgrid(h, w)
    alpha = np.zeros((h, w), dtype=np.float32)
    n_blobs = random_int_inclusive(rng, config.local_blur_blob_range)

    area_sigma_range = (
        config.local_blur_area_sigma_frac[0] * min_dim,
        config.local_blur_area_sigma_frac[1] * min_dim,
    )
    sigmas: list[float] = []
    alphas: list[float] = []

    for _ in range(n_blobs):
        cx = float(rng.uniform(0, w - 1))
        cy = float(rng.uniform(0, h - 1))
        sigma = float(rng.uniform(*area_sigma_range))
        peak_alpha = float(rng.uniform(*config.local_blur_alpha_range))

        g = np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2.0 * sigma**2)).astype(np.float32)
        alpha = np.maximum(alpha, peak_alpha * g)
        sigmas.append(sigma)
        alphas.append(peak_alpha)

    return np.clip(alpha, 0.0, 1.0), {
        "local_blur_blobs": n_blobs,
        "local_blur_area_sigma_mean_px": float(np.mean(sigmas)),
        "local_blur_peak_alpha_mean": float(np.mean(alphas)),
    }


def apply_local_gaussian_blur(
    image: np.ndarray,
    rng: np.random.Generator,
    config: DistortionConfig,
) -> tuple[np.ndarray, dict]:
    if not config.apply_local_blur:
        return image, {
            "local_blur_blobs": 0,
            "local_blur_area_sigma_mean_px": 0.0,
            "local_blur_peak_alpha_mean": 0.0,
            "local_blur_strength_sigma_px": 0.0,
        }

    h, w = image.shape[:2]
    min_dim = min(h, w)
    strength_range = clipped_scaled_range(
        min_dim,
        config.local_blur_strength_sigma_frac,
        config.local_blur_strength_limits_px,
    )
    blur_sigma = float(rng.uniform(*strength_range))

    blurred = cv2.GaussianBlur(
        image,
        ksize=(0, 0),
        sigmaX=blur_sigma,
        sigmaY=blur_sigma,
        borderType=cv2.BORDER_REFLECT101,
    )
    alpha, metadata = generate_local_blur_alpha(h, w, rng, config)

    alpha_for_mix = alpha[..., None] if image.ndim == 3 else alpha
    out = (
        image.astype(np.float32) * (1.0 - alpha_for_mix)
        + blurred.astype(np.float32) * alpha_for_mix
    )
    metadata["local_blur_strength_sigma_px"] = blur_sigma
    return cast_like(out, image), metadata


def to_gray_float(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image.astype(np.float32)
    if image.shape[2] == 4:
        image = image[:, :, :3]
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)


def estimate_background_value(image: np.ndarray) -> np.ndarray | float:
    h, w = image.shape[:2]
    band = max(2, int(round(0.03 * min(h, w))))

    if image.ndim == 2:
        border = np.concatenate(
            [
                image[:band, :].ravel(),
                image[-band:, :].ravel(),
                image[:, :band].ravel(),
                image[:, -band:].ravel(),
            ]
        )
        return float(np.median(border))

    border = np.concatenate(
        [
            image[:band, :, :].reshape(-1, image.shape[2]),
            image[-band:, :, :].reshape(-1, image.shape[2]),
            image[:, :band, :].reshape(-1, image.shape[2]),
            image[:, -band:, :].reshape(-1, image.shape[2]),
        ],
        axis=0,
    )
    return np.median(border, axis=0)


def estimate_foreground_mask(image: np.ndarray) -> np.ndarray:
    gray = to_gray_float(image)
    background = float(estimate_background_value(gray))
    dynamic = float(np.percentile(gray, 99) - np.percentile(gray, 1))
    threshold = max(5.0, 0.06 * dynamic)
    mask = (np.abs(gray - background) > threshold).astype(np.uint8)

    min_dim = min(gray.shape)
    kernel_size = max(3, int(round(0.008 * min_dim)))
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return mask.astype(bool)


def choose_dropout_center(
    rng: np.random.Generator,
    h: int,
    w: int,
    foreground_mask: np.ndarray | None,
) -> tuple[int, int]:
    if foreground_mask is not None:
        ys, xs = np.nonzero(foreground_mask)
        if len(xs) >= 20:
            idx = int(rng.integers(0, len(xs)))
            return int(xs[idx]), int(ys[idx])
    return int(rng.integers(0, w)), int(rng.integers(0, h))


def generate_local_dropout_mask(
    image: np.ndarray,
    rng: np.random.Generator,
    config: DistortionConfig,
) -> tuple[np.ndarray, dict]:
    h, w = image.shape[:2]
    min_dim = min(h, w)
    mask = np.zeros((h, w), dtype=np.uint8)
    n_regions = random_int_inclusive(rng, config.dropout_region_range)

    foreground = (
        estimate_foreground_mask(image)
        if config.dropout_prefer_foreground
        else None
    )

    target_radii: list[float] = []
    for _ in range(n_regions):
        cx, cy = choose_dropout_center(rng, h, w, foreground)
        base_radius = float(
            rng.uniform(
                config.dropout_radius_frac[0] * min_dim,
                config.dropout_radius_frac[1] * min_dim,
            )
        )
        n_parts = random_int_inclusive(rng, config.dropout_irregular_parts_range)

        for _ in range(n_parts):
            part_cx = int(round(cx + rng.normal(0, 0.28 * base_radius)))
            part_cy = int(round(cy + rng.normal(0, 0.28 * base_radius)))
            major = max(3, int(round(base_radius * rng.uniform(0.65, 1.15))))
            minor = max(
                2,
                int(
                    round(
                        major
                        * rng.uniform(*config.dropout_minor_axis_ratio)
                    )
                ),
            )
            angle = float(rng.uniform(0, 180))
            cv2.ellipse(
                mask,
                center=(part_cx, part_cy),
                axes=(major, minor),
                angle=angle,
                startAngle=0,
                endAngle=360,
                color=1,
                thickness=-1,
            )
        target_radii.append(base_radius)

    smooth_kernel = max(3, int(round(0.008 * min_dim)))
    if smooth_kernel % 2 == 0:
        smooth_kernel += 1
    kernel = np.ones((smooth_kernel, smooth_kernel), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    return mask.astype(bool), {
        "dropout_regions": n_regions,
        "dropout_radius_mean_px": float(np.mean(target_radii)),
        "dropout_fraction": float(mask.mean()),
    }


def apply_local_region_dropout(
    image: np.ndarray,
    rng: np.random.Generator,
    config: DistortionConfig,
) -> tuple[np.ndarray, np.ndarray, dict]:
    if not config.apply_dropout:
        empty = np.zeros(image.shape[:2], dtype=bool)
        return image, empty, {
            "dropout_regions": 0,
            "dropout_radius_mean_px": 0.0,
            "dropout_fraction": 0.0,
        }

    dropout_mask, metadata = generate_local_dropout_mask(image, rng, config)
    out = image.copy()

    low, high = dtype_range(image.dtype)
    if config.dropout_fill_mode == "black":
        fill_value: np.ndarray | float = low
    elif config.dropout_fill_mode == "white":
        fill_value = high
    else:
        fill_value = estimate_background_value(image)

    if image.ndim == 2:
        out[dropout_mask] = np.asarray(fill_value, dtype=image.dtype)
    else:
        fill_array = np.asarray(fill_value, dtype=image.dtype)
        out[dropout_mask, :] = fill_array

    return out, dropout_mask, metadata


def process_one_image(
    image_path: str | Path,
    matched_npy: list[Path],
    out_png_dir: str | Path,
    out_npy_dir: str | Path,
    config: DistortionConfig,
) -> dict:
    image_path = Path(image_path)
    image_stem = image_path.stem

    image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Unreadable image: {image_path}")

    h, w = image.shape[:2]
    rng = image_specific_rng(config.base_seed, image_stem)

    dx, dy, metadata = generate_local_deformation_field(h, w, rng, config)
    distorted_image = warp_array(image, dx, dy, is_label=False)

    distorted_image, global_meta = apply_global_gaussian_blur(
        distorted_image, rng, config
    )
    metadata.update(global_meta)

    distorted_image, local_meta = apply_local_gaussian_blur(
        distorted_image, rng, config
    )
    metadata.update(local_meta)

    distorted_image, _, dropout_meta = apply_local_region_dropout(
        distorted_image, rng, config
    )
    metadata.update(dropout_meta)

    if distorted_image.shape[:2] != (h, w):
        raise RuntimeError(
            f"Image shape changed: before={(h, w)}, after={distorted_image.shape[:2]}"
        )

    out_img_path = Path(out_png_dir) / image_path.name
    if not cv2.imwrite(str(out_img_path), distorted_image):
        raise IOError(f"Cannot save image: {out_img_path}")

    for path in matched_npy:
        mask = np.load(path, allow_pickle=False)
        if mask.shape != (h, w) or not np.isin(mask, [0, 1]).all():
            raise ValueError(f"Expected binary mask on the same image grid: {path}")
        warped = warp_array(mask, dx, dy, is_label=True)
        np.save(Path(out_npy_dir) / path.name, warped)
    metadata.update(image_name=image_path.name, height=h, width=w, matched_masks=len(matched_npy))
    return metadata


def batch_process(png_dir, npy_dir, out_root, config):
    images = sorted(png_dir.glob("*.png"))
    masks = {p.stem: [] for p in images}
    if not images:
        raise ValueError("No PNG images")
    for path in sorted(npy_dir.glob("*.npy")):
        roi, separator, key = path.stem.partition("_")
        if not roi or not separator or key not in masks:
            raise ValueError(f"Unmatched ROI_imageID mask: {path}")
        masks[key].append(path)
    if not any(masks.values()):
        raise ValueError("No masks")
    out_root.mkdir(parents=True, exist_ok=False)
    for folder in ("png", "npy"):
        (out_root / folder).mkdir()
    for image in images:
        process_one_image(image, masks[image.stem], out_root / "png", out_root / "npy", config)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("images", type=Path)
    p.add_argument("masks", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=20260716)
    args = p.parse_args()
    batch_process(args.images, args.masks, args.output, DistortionConfig(base_seed=args.seed))
