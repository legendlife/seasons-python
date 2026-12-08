#!/usr/bin/env python3

from __future__ import annotations

import argparse
import ctypes
import math
import os
import shutil
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

# (dark -> bright)
UNICODE_RAMP = " ·.:-=+*#%@"
ASCII_RAMP = " .:-=+*#%@"

SEASON_NAMES = ("Summer", "Autumn", "Winter", "Spring")


@dataclass(frozen=True)
class SeasonPalette:
    sky_top: Tuple[float, float, float]
    sky_mid: Tuple[float, float, float]
    sky_horizon: Tuple[float, float, float]
    cloud_color: Tuple[float, float, float]
    cloud_strength: float
    sun_pos: Tuple[float, float]
    sun_color: Tuple[float, float, float]
    sunbeam_strength: float
    shore_color: Tuple[float, float, float]
    shore_foliage: Tuple[float, float, float]
    water_deep: Tuple[float, float, float]
    water_shallow: Tuple[float, float, float]
    water_reflect_tint: Tuple[float, float, float]
    reflect_strength: float
    sparkle_color: Tuple[float, float, float]
    sparkle_weight: float
    bank_base: Tuple[float, float, float]
    bank_highlight: Tuple[float, float, float]
    bank_shadow: Tuple[float, float, float]
    snow_cover: float
    dapple_strength: float
    fallen_leaves: float
    trunk_dark: Tuple[float, float, float]
    trunk_light: Tuple[float, float, float]
    frost_on_bark: float
    leaf_density: float
    leaf_color_a: Tuple[float, float, float]
    leaf_color_b: Tuple[float, float, float]
    leaf_accent: Tuple[float, float, float]
    accent_ratio: float
    firefly_weight: float
    autumn_leaf_weight: float
    snow_weight: float
    petal_weight: float


SEASON_PALETTES: Tuple[SeasonPalette, ...] = (
    # 0: Summer
    SeasonPalette(
        sky_top=(0.24, 0.56, 0.84),
        sky_mid=(0.48, 0.78, 0.90),
        sky_horizon=(0.82, 0.93, 0.84),
        cloud_color=(0.98, 0.99, 0.94),
        cloud_strength=0.22,
        sun_pos=(0.30, 0.05),
        sun_color=(1.00, 0.95, 0.72),
        sunbeam_strength=0.38,
        shore_color=(0.12, 0.30, 0.28),
        shore_foliage=(0.16, 0.38, 0.24),
        water_deep=(0.08, 0.36, 0.50),
        water_shallow=(0.24, 0.62, 0.70),
        water_reflect_tint=(0.80, 0.94, 0.96),
        reflect_strength=0.58,
        sparkle_color=(1.00, 0.99, 0.88),
        sparkle_weight=1.00,
        bank_base=(0.44, 0.76, 0.22),
        bank_highlight=(0.74, 0.92, 0.34),
        bank_shadow=(0.14, 0.32, 0.12),
        snow_cover=0.00,
        dapple_strength=0.80,
        fallen_leaves=0.00,
        trunk_dark=(0.16, 0.10, 0.06),
        trunk_light=(0.38, 0.24, 0.14),
        frost_on_bark=0.00,
        leaf_density=1.00,
        leaf_color_a=(0.22, 0.58, 0.18),
        leaf_color_b=(0.44, 0.78, 0.22),
        leaf_accent=(0.74, 0.92, 0.34),
        accent_ratio=0.26,
        firefly_weight=1.00,
        autumn_leaf_weight=0.00,
        snow_weight=0.00,
        petal_weight=0.00,
    ),
    # 1: Autumn
    SeasonPalette(
        sky_top=(0.34, 0.28, 0.52),
        sky_mid=(0.78, 0.48, 0.36),
        sky_horizon=(0.98, 0.76, 0.46),
        cloud_color=(1.00, 0.82, 0.58),
        cloud_strength=0.30,
        sun_pos=(0.28, 0.16),
        sun_color=(1.00, 0.76, 0.38),
        sunbeam_strength=0.26,
        shore_color=(0.30, 0.20, 0.18),
        shore_foliage=(0.56, 0.28, 0.14),
        water_deep=(0.18, 0.22, 0.34),
        water_shallow=(0.58, 0.40, 0.32),
        water_reflect_tint=(0.98, 0.78, 0.58),
        reflect_strength=0.65,
        sparkle_color=(1.00, 0.86, 0.54),
        sparkle_weight=0.68,
        bank_base=(0.56, 0.42, 0.16),
        bank_highlight=(0.82, 0.60, 0.22),
        bank_shadow=(0.24, 0.16, 0.08),
        snow_cover=0.00,
        dapple_strength=0.35,
        fallen_leaves=1.00,
        trunk_dark=(0.15, 0.09, 0.06),
        trunk_light=(0.36, 0.22, 0.14),
        frost_on_bark=0.00,
        leaf_density=0.82,
        leaf_color_a=(0.88, 0.46, 0.10),
        leaf_color_b=(0.78, 0.20, 0.12),
        leaf_accent=(0.98, 0.76, 0.20),
        accent_ratio=0.34,
        firefly_weight=0.00,
        autumn_leaf_weight=1.00,
        snow_weight=0.00,
        petal_weight=0.00,
    ),
    # 2: Winter
    SeasonPalette(
        sky_top=(0.58, 0.66, 0.76),
        sky_mid=(0.72, 0.79, 0.88),
        sky_horizon=(0.84, 0.89, 0.95),
        cloud_color=(0.94, 0.96, 0.99),
        cloud_strength=0.25,
        sun_pos=(0.30, 0.12),
        sun_color=(0.94, 0.96, 1.00),
        sunbeam_strength=0.06,
        shore_color=(0.24, 0.30, 0.38),
        shore_foliage=(0.34, 0.40, 0.50),
        water_deep=(0.16, 0.25, 0.36),
        water_shallow=(0.34, 0.45, 0.58),
        water_reflect_tint=(0.82, 0.88, 0.96),
        reflect_strength=0.45,
        sparkle_color=(0.96, 0.99, 1.00),
        sparkle_weight=0.35,
        bank_base=(0.88, 0.92, 0.98),
        bank_highlight=(0.97, 0.99, 1.00),
        bank_shadow=(0.60, 0.69, 0.80),
        snow_cover=1.00,
        dapple_strength=0.05,
        fallen_leaves=0.00,
        trunk_dark=(0.16, 0.13, 0.12),
        trunk_light=(0.34, 0.29, 0.27),
        frost_on_bark=0.80,
        leaf_density=0.02,
        leaf_color_a=(0.76, 0.82, 0.90),
        leaf_color_b=(0.66, 0.74, 0.84),
        leaf_accent=(0.92, 0.96, 1.00),
        accent_ratio=0.50,
        firefly_weight=0.00,
        autumn_leaf_weight=0.00,
        snow_weight=1.00,
        petal_weight=0.00,
    ),
    # 3: Spring
    SeasonPalette(
        sky_top=(0.32, 0.62, 0.90),
        sky_mid=(0.58, 0.82, 0.96),
        sky_horizon=(0.94, 0.90, 0.88),
        cloud_color=(1.00, 0.97, 0.98),
        cloud_strength=0.25,
        sun_pos=(0.30, 0.08),
        sun_color=(1.00, 0.96, 0.86),
        sunbeam_strength=0.24,
        shore_color=(0.18, 0.36, 0.32),
        shore_foliage=(0.28, 0.50, 0.36),
        water_deep=(0.12, 0.38, 0.56),
        water_shallow=(0.30, 0.64, 0.74),
        water_reflect_tint=(0.88, 0.92, 0.98),
        reflect_strength=0.60,
        sparkle_color=(1.00, 0.97, 0.94),
        sparkle_weight=0.75,
        bank_base=(0.42, 0.74, 0.32),
        bank_highlight=(0.68, 0.90, 0.48),
        bank_shadow=(0.18, 0.38, 0.18),
        snow_cover=0.00,
        dapple_strength=0.65,
        fallen_leaves=0.00,
        trunk_dark=(0.18, 0.11, 0.08),
        trunk_light=(0.40, 0.27, 0.18),
        frost_on_bark=0.00,
        leaf_density=0.80,
        leaf_color_a=(0.38, 0.76, 0.34),
        leaf_color_b=(0.58, 0.86, 0.44),
        leaf_accent=(0.98, 0.68, 0.80),
        accent_ratio=0.45,
        firefly_weight=0.00,
        autumn_leaf_weight=0.00,
        snow_weight=0.00,
        petal_weight=1.00,
    ),
)


def _lerp_val(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _lerp_rgb(
    a: Tuple[float, float, float], b: Tuple[float, float, float], t: float
) -> np.ndarray:
    return np.array(
        (
            a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t,
        ),
        dtype=np.float32,
    )


def compute_season_blend(
    cycle_phase: float,
) -> Tuple[int, int, float, Dict[str, object]]:
    """
    Given cycle_phase in [0, 4), return (idx_a, idx_b, blend_t, interpolated_params).
    Uses a smooth plateau + smoothstep curve so each season lingers briefly
    before smoothly morphing into the next.
    """
    phase = cycle_phase % 4.0
    idx_a = int(phase) % 4
    idx_b = (idx_a + 1) % 4
    frac = phase - int(phase)

    if frac <= 0.40:
        t = 0.0
    else:
        u = (frac - 0.40) / 0.60
        t = u * u * (3.0 - 2.0 * u)

    pa = SEASON_PALETTES[idx_a]
    pb = SEASON_PALETTES[idx_b]

    params: Dict[str, object] = {
        "sky_top": _lerp_rgb(pa.sky_top, pb.sky_top, t),
        "sky_mid": _lerp_rgb(pa.sky_mid, pb.sky_mid, t),
        "sky_horizon": _lerp_rgb(pa.sky_horizon, pb.sky_horizon, t),
        "cloud_color": _lerp_rgb(pa.cloud_color, pb.cloud_color, t),
        "cloud_strength": _lerp_val(pa.cloud_strength, pb.cloud_strength, t),
        "sun_pos": (
            _lerp_val(pa.sun_pos[0], pb.sun_pos[0], t),
            _lerp_val(pa.sun_pos[1], pb.sun_pos[1], t),
        ),
        "sun_color": _lerp_rgb(pa.sun_color, pb.sun_color, t),
        "sunbeam_strength": _lerp_val(pa.sunbeam_strength, pb.sunbeam_strength, t),
        "shore_color": _lerp_rgb(pa.shore_color, pb.shore_color, t),
        "shore_foliage": _lerp_rgb(pa.shore_foliage, pb.shore_foliage, t),
        "water_deep": _lerp_rgb(pa.water_deep, pb.water_deep, t),
        "water_shallow": _lerp_rgb(pa.water_shallow, pb.water_shallow, t),
        "water_reflect_tint": _lerp_rgb(
            pa.water_reflect_tint, pb.water_reflect_tint, t
        ),
        "reflect_strength": _lerp_val(pa.reflect_strength, pb.reflect_strength, t),
        "sparkle_color": _lerp_rgb(pa.sparkle_color, pb.sparkle_color, t),
        "sparkle_weight": _lerp_val(pa.sparkle_weight, pb.sparkle_weight, t),
        "bank_base": _lerp_rgb(pa.bank_base, pb.bank_base, t),
        "bank_highlight": _lerp_rgb(pa.bank_highlight, pb.bank_highlight, t),
        "bank_shadow": _lerp_rgb(pa.bank_shadow, pb.bank_shadow, t),
        "snow_cover": _lerp_val(pa.snow_cover, pb.snow_cover, t),
        "dapple_strength": _lerp_val(pa.dapple_strength, pb.dapple_strength, t),
        "fallen_leaves": _lerp_val(pa.fallen_leaves, pb.fallen_leaves, t),
        "trunk_dark": _lerp_rgb(pa.trunk_dark, pb.trunk_dark, t),
        "trunk_light": _lerp_rgb(pa.trunk_light, pb.trunk_light, t),
        "frost_on_bark": _lerp_val(pa.frost_on_bark, pb.frost_on_bark, t),
        "leaf_density": _lerp_val(pa.leaf_density, pb.leaf_density, t),
        "leaf_color_a": _lerp_rgb(pa.leaf_color_a, pb.leaf_color_a, t),
        "leaf_color_b": _lerp_rgb(pa.leaf_color_b, pb.leaf_color_b, t),
        "leaf_accent": _lerp_rgb(pa.leaf_accent, pb.leaf_accent, t),
        "accent_ratio": _lerp_val(pa.accent_ratio, pb.accent_ratio, t),
        "firefly_weight": _lerp_val(pa.firefly_weight, pb.firefly_weight, t),
        "autumn_leaf_weight": _lerp_val(
            pa.autumn_leaf_weight, pb.autumn_leaf_weight, t
        ),
        "snow_weight": _lerp_val(pa.snow_weight, pb.snow_weight, t),
        "petal_weight": _lerp_val(pa.petal_weight, pb.petal_weight, t),
    }
    return idx_a, idx_b, t, params


def _cubic_bezier(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    p3: Tuple[float, float],
    s: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    u = 1.0 - s
    x = (
        (u**3) * p0[0]
        + 3.0 * (u**2) * s * p1[0]
        + 3.0 * u * (s**2) * p2[0]
        + (s**3) * p3[0]
    )
    y = (
        (u**3) * p0[1]
        + 3.0 * (u**2) * s * p1[1]
        + 3.0 * u * (s**2) * p2[1]
        + (s**3) * p3[1]
    )
    return x, y


class SceneGeometry:
    """Precomputes resolution-dependent coordinate grids, static curves, and masks."""

    def __init__(self, ph: int, pw: int, halfblock: bool = True) -> None:
        self.ph = ph
        self.pw = pw
        self.halfblock = halfblock
        # In halfblock mode, 1 column x 2 half-rows is roughly square (1:1);
        # in typographic mode, 1 char cell is ~2x taller than wide.
        self.aspect = (pw * (1.0 if halfblock else 0.5)) / max(ph, 1)

        self.y_1d = np.linspace(0.0, 1.0, ph, dtype=np.float32)[:, None]
        self.x_1d = np.linspace(0.0, 1.0, pw, dtype=np.float32)[None, :]
        self.y_grid = np.broadcast_to(self.y_1d, (ph, pw)).copy()
        self.x_grid = np.broadcast_to(self.x_1d, (ph, pw)).copy()

        self.horizon_y = 0.455
        self.horizon_row = int(round(self.horizon_y * (ph - 1)))

        # Distant shoreline
        x_row = self.x_1d[0]
        shore_wave = (
            0.015 * np.sin(x_row * 8.0 + 0.5)
            + 0.010 * np.sin(x_row * 22.0 + 1.7)
            + 0.006 * np.sin(x_row * 52.0 + 0.3)
            + 0.004 * np.cos(x_row * 95.0)
        )
        self.shore_top_y = (self.horizon_y - 0.028 - np.maximum(0.0, shore_wave))[
            None, :
        ]
        self.shore_mask = (self.y_grid >= self.shore_top_y) & (
            np.arange(ph, dtype=np.int32)[:, None] < self.horizon_row
        )
        self.shore_foliage_mask = self.shore_mask & (
            self.y_grid < (self.horizon_y - 0.008)
        )

        # Foreground grassy / snowy
        bank_curve = (
            0.735
            - 0.020 * np.exp(-((x_row - 0.90) / 0.25) ** 2)
            + 0.015 * np.sin(x_row * 5.2 + 0.6)
            + 0.004 * np.sin(x_row * 19.0)
        )
        self.bank_top_y = np.clip(bank_curve, 0.70, 0.77)[None, :]
        self.bank_mask = self.y_grid >= self.bank_top_y
        self.bank_depth = np.clip(
            (self.y_grid - self.bank_top_y) / np.maximum(1e-4, 1.0 - self.bank_top_y),
            0.0,
            1.0,
        )
        # Organic grass/leaf texture & sunlit dapple patches
        self.bank_noise_a = 0.5 + 0.5 * np.sin(
            self.x_grid * 55.0 + np.sin(self.y_grid * 35.0) * 1.8
        ) * np.cos(self.y_grid * 48.0 - self.x_grid * 16.0)
        self.bank_noise_b = 0.5 + 0.5 * np.sin(
            self.x_grid * 110.0 + self.y_grid * 85.0
        ) * np.sin(self.x_grid * 47.0 - self.y_grid * 69.0)
        self.dapple_field = np.clip(
            0.5
            + 0.5
            * np.sin(self.x_grid * 16.0 + 0.9)
            * np.sin(self.y_grid * 24.0 + self.x_grid * 5.0),
            0.0,
            1.0,
        )
        # Canopy cast
        sh_dx = ((self.x_grid - 0.62) / 0.34)
        sh_dy = ((self.y_grid - 0.855) / 0.115)
        self.canopy_shadow = np.clip(
            1.0 - np.hypot(sh_dx, sh_dy), 0.0, 1.0
        ) ** 1.2

        # Water region
        self.water_mask = (np.arange(ph, dtype=np.int32)[:, None] >= self.horizon_row) & (
            ~self.bank_mask
        )
        self.water_depth = np.clip(
            (self.y_grid - self.horizon_y)
            / np.maximum(1e-4, self.bank_top_y - self.horizon_y),
            0.0,
            1.0,
        )

        # Swing pivot
        self.swing_pivot = (0.56, 0.115)
        self.swing_length = 0.515  # reaches y ~ 0.63 right above shoreline

        self._build_tree_geometry()
        self._build_tendril_anchors()

    def _eval_tapered_curve(
        self,
        p0: Tuple[float, float],
        p1: Tuple[float, float],
        p2: Tuple[float, float],
        p3: Tuple[float, float],
        r_start: float,
        r_end: float,
        samples: int = 90,
        flare_bottom: float = 0.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute min aspect-corrected distance, parameter s, and signed normal side."""
        s_vals = np.linspace(0.0, 1.0, samples, dtype=np.float32)
        cx, cy = _cubic_bezier(p0, p1, p2, p3, s_vals)
        cr = r_start + (r_end - r_start) * (s_vals**0.85)
        if flare_bottom > 0.0:
            cr = cr + flare_bottom * np.exp(-((s_vals / 0.14) ** 2))

        tx = np.gradient(cx) * self.aspect
        ty = np.gradient(cy)
        tlen = np.hypot(tx, ty) + 1e-6
        nx = -ty / tlen
        ny = tx / tlen

        dx = (self.x_grid[:, :, None] - cx[None, None, :]) * self.aspect
        dy = self.y_grid[:, :, None] - cy[None, None, :]
        dist = np.hypot(dx, dy)
        norm_dist = dist / np.maximum(cr[None, None, :], 1e-4)

        best_idx = np.argmin(norm_dist, axis=2)
        iy = np.arange(self.ph)[:, None]
        ix = np.arange(self.pw)[None, :]

        best_norm_dist = norm_dist[iy, ix, best_idx]
        best_s = s_vals[best_idx]

        best_dx = dx[iy, ix, best_idx]
        best_dy = dy[iy, ix, best_idx]
        signed_side = (best_dx * nx[best_idx] + best_dy * ny[best_idx]) / np.maximum(
            cr[best_idx], 1e-4
        )
        return best_norm_dist, best_s, signed_side

    def _build_tree_geometry(self) -> None:
        trunk_d, trunk_s, trunk_side = self._eval_tapered_curve(
            (0.94, 0.78),
            (0.93, 0.54),
            (0.92, 0.28),
            (0.94, -0.04),
            r_start=0.088,
            r_end=0.070,
            samples=90,
            flare_bottom=0.042,
        )

        arch_d, arch_s, arch_side = self._eval_tapered_curve(
            (0.89, 0.24),
            (0.69, 0.08),
            (0.42, 0.08),
            (0.02, 0.26),
            r_start=0.030,
            r_end=0.005,
            samples=110,
        )

        upper_d, upper_s, upper_side = self._eval_tapered_curve(
            (0.90, 0.13),
            (0.69, 0.02),
            (0.38, 0.02),
            (0.04, 0.11),
            r_start=0.024,
            r_end=0.004,
            samples=90,
        )

        fork_l_d, fork_l_s, fork_l_side = self._eval_tapered_curve(
            (0.44, 0.11),
            (0.34, 0.16),
            (0.22, 0.22),
            (0.10, 0.30),
            r_start=0.012,
            r_end=0.003,
            samples=48,
        )

        twig_a_d, twig_a_s, twig_a_side = self._eval_tapered_curve(
            (0.75, 0.16),
            (0.71, 0.22),
            (0.68, 0.28),
            (0.65, 0.32),
            r_start=0.008,
            r_end=0.002,
            samples=32,
        )
        twig_b_d, twig_b_s, twig_b_side = self._eval_tapered_curve(
            (0.62, 0.11),
            (0.64, 0.17),
            (0.62, 0.22),
            (0.58, 0.25),
            r_start=0.007,
            r_end=0.002,
            samples=32,
        )

        curves_d = [trunk_d, arch_d, upper_d, fork_l_d, twig_a_d, twig_b_d]
        curves_s = [trunk_s, arch_s, upper_s, fork_l_s, twig_a_s, twig_b_s]
        curves_side = [trunk_side, arch_side, upper_side, fork_l_side, twig_a_side, twig_b_side]

        d_stack = np.stack(curves_d, axis=0)
        min_d = np.min(d_stack, axis=0)
        self.tree_mask = min_d <= 1.0

        which = np.argmin(d_stack, axis=0)
        s_all = np.stack(curves_s, axis=0)
        side_all = np.stack(curves_side, axis=0)
        iy = np.arange(self.ph)[:, None]
        ix = np.arange(self.pw)[None, :]
        dom_s = s_all[which, iy, ix]
        dom_side = side_all[which, iy, ix]
        bark = 0.5 + 0.5 * np.sin(
            dom_side * 12.0 + np.sin(dom_s * 32.0) * 1.9 + dom_s * 7.0
        )
        lit = np.clip(0.58 - 0.45 * dom_side, 0.10, 1.0)
        self.bark_shade = np.clip(0.22 + 0.65 * bark * lit, 0.0, 1.0)
        self.branch_top_frost = self.tree_mask & (which > 0) & (dom_side < -0.22)
        self.trunk_lower_mask = (trunk_d <= 1.0) & (self.y_grid >= self.bank_top_y - 0.04)

    def _build_tendril_anchors(self) -> None:
        rng = np.random.default_rng(77)
        anchors: List[Tuple[float, float, float, float, bool, float]] = []

        # Left-side lush weeping willow curtain (x = 0.02 .. 0.37), leaving center window open!
        for s in np.linspace(0.46, 0.98, 22):
            bx, by = _cubic_bezier(
                (0.89, 0.24), (0.69, 0.08), (0.42, 0.08), (0.02, 0.26), np.array([s])
            )
            ax, ay = float(bx[0]), float(by[0])
            length = float(rng.uniform(0.32, 0.50)) if ax < 0.30 else float(rng.uniform(0.20, 0.34))
            anchors.append(
                (
                    ax,
                    ay,
                    length,
                    float(rng.uniform(0.0, 2.0 * math.pi)),
                    bool(rng.random() < 0.45),
                    float(rng.uniform(0.0, 1.0)),
                )
            )

        for s in np.linspace(0.45, 0.96, 12):
            bx, by = _cubic_bezier(
                (0.90, 0.13), (0.69, 0.02), (0.38, 0.02), (0.04, 0.11), np.array([s])
            )
            ax, ay = float(bx[0]), float(by[0])
            length = float(rng.uniform(0.28, 0.46)) if ax < 0.34 else float(rng.uniform(0.12, 0.22))
            anchors.append(
                (
                    ax,
                    ay,
                    length,
                    float(rng.uniform(0.0, 2.0 * math.pi)),
                    True,
                    float(rng.uniform(0.0, 1.0)),
                )
            )

        for s in np.linspace(0.08, 0.32, 8):
            bx, by = _cubic_bezier(
                (0.89, 0.24), (0.69, 0.08), (0.42, 0.08), (0.02, 0.26), np.array([s])
            )
            ax, ay = float(bx[0]), float(by[0])
            anchors.append(
                (
                    ax,
                    ay,
                    float(rng.uniform(0.18, 0.34)),
                    float(rng.uniform(0.0, 2.0 * math.pi)),
                    True,
                    float(rng.uniform(0.0, 1.0)),
                )
            )

        self.t_ax = np.array([a[0] for a in anchors], dtype=np.float32)[:, None]
        self.t_ay = np.array([a[1] for a in anchors], dtype=np.float32)[:, None]
        self.t_len = np.array([a[2] for a in anchors], dtype=np.float32)[:, None]
        self.t_phase = np.array([a[3] for a in anchors], dtype=np.float32)[:, None]
        self.t_front = np.array([a[4] for a in anchors], dtype=bool)
        self.t_tint = np.array([a[5] for a in anchors], dtype=np.float32)[:, None]
        self.t_segs = 44
        self.t_s = np.linspace(0.0, 1.0, self.t_segs, dtype=np.float32)[None, :]


class ParticleSystem:
    """Manages seasonal particles: sparkles, fireflies, autumn leaves, 2-layer snow, spring petals."""

    def __init__(self, seed: int = 1234) -> None:
        self.rng = np.random.default_rng(seed)

        self.n_sparkles = 48
        self.sp_x = self.rng.uniform(0.02, 0.84, self.n_sparkles).astype(np.float32)
        self.sp_yf = self.rng.uniform(0.05, 0.94, self.n_sparkles).astype(np.float32)
        self.sp_phase = self.rng.uniform(0, 2 * np.pi, self.n_sparkles).astype(np.float32)
        self.sp_speed = self.rng.uniform(1.8, 4.4, self.n_sparkles).astype(np.float32)

        self.n_fireflies = 26
        self.ff_x = self.rng.uniform(0.04, 0.88, self.n_fireflies).astype(np.float32)
        self.ff_y = self.rng.uniform(0.24, 0.90, self.n_fireflies).astype(np.float32)
        self.ff_phase = self.rng.uniform(0, 2 * np.pi, self.n_fireflies).astype(np.float32)

        self.n_leaves = 46
        self.lf_x = self.rng.uniform(0.0, 0.95, self.n_leaves).astype(np.float32)
        self.lf_y = self.rng.uniform(0.05, 0.98, self.n_leaves).astype(np.float32)
        self.lf_vy = self.rng.uniform(0.08, 0.16, self.n_leaves).astype(np.float32)
        self.lf_phase = self.rng.uniform(0, 2 * np.pi, self.n_leaves).astype(np.float32)
        self.lf_tint = self.rng.uniform(0.0, 1.0, self.n_leaves).astype(np.float32)

        self.n_snow_bg = 65
        self.sb_x = self.rng.uniform(0.0, 1.0, self.n_snow_bg).astype(np.float32)
        self.sb_y = self.rng.uniform(0.0, 1.0, self.n_snow_bg).astype(np.float32)
        self.sb_vy = self.rng.uniform(0.09, 0.16, self.n_snow_bg).astype(np.float32)
        self.sb_phase = self.rng.uniform(0, 2 * np.pi, self.n_snow_bg).astype(np.float32)

        self.n_snow_fg = 26
        self.sf_x = self.rng.uniform(0.0, 1.0, self.n_snow_fg).astype(np.float32)
        self.sf_y = self.rng.uniform(0.0, 1.0, self.n_snow_fg).astype(np.float32)
        self.sf_vy = self.rng.uniform(0.16, 0.25, self.n_snow_fg).astype(np.float32)
        self.sf_phase = self.rng.uniform(0, 2 * np.pi, self.n_snow_fg).astype(np.float32)

        self.n_petals = 40
        self.pt_x = self.rng.uniform(0.0, 1.0, self.n_petals).astype(np.float32)
        self.pt_y = self.rng.uniform(0.0, 1.0, self.n_petals).astype(np.float32)
        self.pt_vy = self.rng.uniform(0.06, 0.12, self.n_petals).astype(np.float32)
        self.pt_phase = self.rng.uniform(0, 2 * np.pi, self.n_petals).astype(np.float32)
        self.pt_tint = self.rng.uniform(0.0, 1.0, self.n_petals).astype(np.float32)

    def step(self, dt: float, t: float) -> None:
        self.sp_x = (self.sp_x + 0.006 * dt) % 0.84

        self.ff_x = (self.ff_x + (0.022 * np.sin(t * 0.9 + self.ff_phase)) * dt) % 0.92
        self.ff_y = np.clip(
            self.ff_y + (0.026 * np.cos(t * 1.3 + self.ff_phase * 1.7)) * dt,
            0.20,
            0.94,
        )

        self.lf_y += self.lf_vy * dt
        self.lf_x = (
            self.lf_x + (-0.032 + 0.055 * np.sin(t * 2.1 + self.lf_phase)) * dt
        ) % 1.0
        wrap = self.lf_y > 0.98
        if np.any(wrap):
            self.lf_y[wrap] = self.rng.uniform(0.04, 0.20, int(np.sum(wrap))).astype(
                np.float32
            )
            self.lf_x[wrap] = self.rng.uniform(0.05, 0.92, int(np.sum(wrap))).astype(
                np.float32
            )

        self.sb_y = (self.sb_y + self.sb_vy * dt) % 1.0
        self.sb_x = (
            self.sb_x + (-0.015 + 0.020 * np.sin(t * 1.4 + self.sb_phase)) * dt
        ) % 1.0

        self.sf_y = (self.sf_y + self.sf_vy * dt) % 1.0
        self.sf_x = (
            self.sf_x + (-0.026 + 0.035 * np.sin(t * 1.9 + self.sf_phase)) * dt
        ) % 1.0

        self.pt_y = (self.pt_y + self.pt_vy * dt) % 1.0
        self.pt_x = (
            self.pt_x + (-0.050 + 0.028 * np.sin(t * 1.7 + self.pt_phase)) * dt
        ) % 1.0


def _draw_segment(
    buf: np.ndarray,
    mask_out: Optional[np.ndarray],
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: np.ndarray,
    thickness_x: int = 1,
    thickness_y: int = 1,
) -> None:
    """Rasterize a line segment in normalized coordinates onto buf (PH x PW x 3)."""
    ph, pw, _ = buf.shape
    steps = max(6, int(max(abs(x1 - x0) * pw, abs(y1 - y0) * ph) * 2.4))
    s = np.linspace(0.0, 1.0, steps, dtype=np.float32)
    xs = np.round((x0 + (x1 - x0) * s) * (pw - 1)).astype(np.int32)
    ys = np.round((y0 + (y1 - y0) * s) * (ph - 1)).astype(np.int32)
    for dy in range(thickness_y):
        yy = ys + dy
        for dx in range(thickness_x):
            xx = xs + dx
            valid = (xx >= 0) & (xx < pw) & (yy >= 0) & (yy < ph)
            vx, vy = xx[valid], yy[valid]
            buf[vy, vx] = color
            if mask_out is not None:
                mask_out[vy, vx] = True


def render_frame(
    geom: SceneGeometry,
    particles: ParticleSystem,
    t: float,
    cycle_phase: float,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """
    Generate a single PH x PW x 3 float32 RGB buffer in [0, 1] and metadata dict.
    """
    ph, pw = geom.ph, geom.pw
    _, _, _, p = compute_season_blend(cycle_phase)

    buf = np.zeros((ph, pw, 3), dtype=np.float32)
    h_row = geom.horizon_row

    # ------------------------------------------------------------------
    # 1. Sky Gradient, Soft Mist/Clouds, Sun Glow & Diagonal Sunbeams
    # ------------------------------------------------------------------
    sky_y = geom.y_grid[:h_row, :] / max(geom.horizon_y, 1e-4)
    sky_x = geom.x_grid[:h_row, :]
    mid_split = 0.50

    top_t = np.clip(sky_y / mid_split, 0.0, 1.0)[:, :, None]
    bot_t = np.clip((sky_y - mid_split) / (1.0 - mid_split), 0.0, 1.0)[:, :, None]

    upper_sky = p["sky_top"][None, None, :] * (1.0 - top_t) + p["sky_mid"][None, None, :] * top_t
    lower_sky = p["sky_mid"][None, None, :] * (1.0 - bot_t) + p["sky_horizon"][None, None, :] * bot_t
    sky_rgb = np.where((sky_y < mid_split)[:, :, None], upper_sky, lower_sky)

    cloud_n = (
        0.55 * np.sin(sky_x * 8.0 + t * 0.12 + np.sin(sky_y * 6.0) * 1.3)
        + 0.30 * np.sin(sky_x * 19.0 - t * 0.08 + sky_y * 12.0)
        + 0.15 * np.cos(sky_x * 33.0 + t * 0.16)
    )
    cloud_band = np.clip((cloud_n - 0.15) * 1.4, 0.0, 1.0) * np.exp(
        -((sky_y - 0.40) / 0.40) ** 2
    )
    cloud_alpha = (cloud_band * float(p["cloud_strength"]))[:, :, None]
    sky_rgb = sky_rgb * (1.0 - cloud_alpha) + p["cloud_color"][None, None, :] * cloud_alpha

    sx, sy = p["sun_pos"]
    sdx = (sky_x - sx) * geom.aspect
    sdy = sky_y * geom.horizon_y - sy
    sdist = np.hypot(sdx, sdy)
    sun_halo = np.exp(-((sdist / 0.24) ** 2)) * 0.42 + np.exp(-((sdist / 0.07) ** 2)) * 0.55
    sky_rgb += p["sun_color"][None, None, :] * (sun_halo[:, :, None] * 0.45)

    buf[:h_row, :] = sky_rgb

    # ------------------------------------------------------------------
    # 2. Distant Shoreline & Treeline Silhouette (Sharp Horizon Anchor)
    # ------------------------------------------------------------------
    shore_sub = geom.shore_mask[:h_row, :]
    fol_sub = geom.shore_foliage_mask[:h_row, :]
    shore_col = p["shore_color"] * 0.82 + p["sky_horizon"] * 0.18
    fol_col = p["shore_foliage"] * 0.85 + p["sky_horizon"] * 0.15
    fol_var = (0.86 + 0.28 * np.sin(sky_x * 85.0) * np.cos(sky_y * 42.0))[:, :, None]

    buf[:h_row, :] = np.where(shore_sub[:, :, None], shore_col[None, None, :], buf[:h_row, :])
    buf[:h_row, :] = np.where(
        fol_sub[:, :, None], fol_col[None, None, :] * fol_var, buf[:h_row, :]
    )

    # ------------------------------------------------------------------
    # 3. Shimmering Lake Water (Reflections + Sun Shimmer Path + Sparkles)
    # ------------------------------------------------------------------
    wy = geom.y_grid[h_row:, :]
    wx = geom.x_grid[h_row:, :]
    w_depth = geom.water_depth[h_row:, :]

    src_y_norm = np.clip((wy - geom.horizon_y) * 1.15 / max(geom.horizon_y, 1e-4), 0.0, 0.99)
    ripple_dy = 0.015 * np.sin(wy * 90.0 - t * 3.0 + wx * 12.0) * (0.25 + 0.75 * w_depth)
    ripple_dx = (
        0.010 * np.sin(wy * 105.0 - t * 2.5 + wx * 16.0)
        + 0.005 * np.cos(wy * 52.0 + t * 1.8 - wx * 28.0)
    ) * (0.2 + 0.8 * w_depth)

    src_iy = np.clip(
        np.round((1.0 - np.clip(src_y_norm + ripple_dy, 0.0, 0.99)) * (h_row - 1)).astype(
            np.int32
        ),
        0,
        h_row - 1,
    )
    src_ix = np.clip(
        np.round((wx + ripple_dx) * (pw - 1)).astype(np.int32), 0, pw - 1
    )

    reflected = buf[src_iy, src_ix] * p["water_reflect_tint"][None, None, :]
    water_base = (
        p["water_shallow"][None, None, :] * (1.0 - w_depth[:, :, None])
        + p["water_deep"][None, None, :] * w_depth[:, :, None]
    )
    fresnel = (float(p["reflect_strength"]) * (0.82 - 0.45 * w_depth))[:, :, None]
    water_rgb = water_base * (1.0 - fresnel) + reflected * fresnel

    # Bright sunlit specular shimmer patch on the lake (center-left of water)
    sun_glare_x = np.exp(-(((wx - 0.34) / 0.16) ** 2))
    sun_glare_y = np.exp(-(((w_depth - 0.52) / 0.36) ** 2))
    wave_bars = 0.55 + 0.45 * np.sin(wy * 115.0 - t * 3.2 + wx * 10.0)
    glare_strength = (0.12 + 0.42 * float(p["sparkle_weight"])) * sun_glare_x * sun_glare_y * wave_bars
    water_rgb += p["sparkle_color"][None, None, :] * glare_strength[:, :, None]

    # Subtle horizontal ripple crest sheen across entire water surface
    crest = np.clip(np.sin(wy * 120.0 - t * 3.3 + wx * 13.0), 0.0, 1.0) ** 4
    water_rgb += (
        p["sparkle_color"][None, None, :]
        * (crest * (0.04 + 0.07 * float(p["sparkle_weight"])))[:, :, None]
    )

    buf[h_row:, :] = water_rgb

    # Active Sparkles on Water Surface
    sparkle_weight = float(p["sparkle_weight"])
    active_sparkles = 0
    if sparkle_weight > 0.02:
        twinkle = 0.5 + 0.5 * np.sin(t * particles.sp_speed + particles.sp_phase)
        vis = twinkle > (1.0 - 0.65 * sparkle_weight)
        if np.any(vis):
            spx = np.round(particles.sp_x[vis] * (pw - 1)).astype(np.int32)
            bank_y_at_x = geom.bank_top_y[0, np.clip(spx, 0, pw - 1)]
            spy_norm = geom.horizon_y + particles.sp_yf[vis] * (
                bank_y_at_x - geom.horizon_y - 0.015
            )
            spy = np.round(spy_norm * (ph - 1)).astype(np.int32)
            valid_sp = (spy >= h_row) & (spy < ph) & (spx >= 0) & (spx < pw)
            spx, spy = spx[valid_sp], spy[valid_sp]
            bright = ((twinkle[vis][valid_sp] - 0.32) / 0.68).clip(0.35, 1.0)[:, None]
            active_sparkles = int(len(spx))
            buf[spy, spx] = np.clip(
                buf[spy, spx] * 0.25 + p["sparkle_color"][None, :] * bright, 0.0, 1.0
            )

    # ------------------------------------------------------------------
    # 4. Foreground Grassy Bank / Tree Shadow / Fallen Leaves / Snowbank
    # ------------------------------------------------------------------
    b_mask = geom.bank_mask
    b_depth = geom.bank_depth
    grass_mix = np.clip(
        0.35 + 0.45 * geom.bank_noise_a + 0.20 * geom.bank_noise_b - 0.22 * b_depth,
        0.0,
        1.0,
    )[:, :, None]
    bank_rgb = (
        p["bank_shadow"][None, None, :] * (1.0 - grass_mix) * 0.35
        + p["bank_base"][None, None, :] * (1.0 - grass_mix * 0.55)
        + p["bank_highlight"][None, None, :] * (grass_mix * 0.65)
    )

    # Compute Swing Angle early so we can also cast a moving shadow on the bank!
    theta_max = 0.27
    omega = 1.65
    theta = theta_max * math.sin(omega * t) + 0.025 * math.sin(omega * 0.43 * t + 0.9)
    swing_angle_deg = math.degrees(theta)

    piv_x, piv_y = geom.swing_pivot
    rope_len = geom.swing_length
    seat_cx = piv_x + (rope_len * math.sin(theta)) / geom.aspect
    seat_cy = piv_y + rope_len * math.cos(theta)

    # Canopy & swing cast shadow on grass/snow (anchors tree & swing into 3D space)
    sw_sh_dx = (geom.x_grid - (seat_cx + 0.02)) / 0.075
    sw_sh_dy = (geom.y_grid - 0.775) / 0.028
    swing_shadow = np.clip(1.0 - np.hypot(sw_sh_dx, sw_sh_dy), 0.0, 1.0) * 0.55
    total_shadow = np.clip(geom.canopy_shadow * 0.72 + swing_shadow, 0.0, 0.80)

    # Dappled sunlight breaks up the canopy shadow in Summer/Spring
    dapple_amt = float(p["dapple_strength"])
    if dapple_amt > 0.01:
        swaying_dapple = np.clip(
            geom.dapple_field + 0.14 * np.sin(t * 1.2 + geom.x_grid * 9.0), 0.0, 1.0
        )
        sun_holes = (swaying_dapple > 0.64).astype(np.float32) * (
            (swaying_dapple - 0.64) / 0.36
        )
        total_shadow = np.clip(total_shadow - sun_holes * dapple_amt * 0.45, 0.0, 0.80)

    bank_rgb = (
        bank_rgb * (1.0 - total_shadow[:, :, None])
        + p["bank_shadow"][None, None, :] * (total_shadow[:, :, None] * 0.85)
    )

    # Fallen autumn leaves on bank
    fallen_amt = float(p["fallen_leaves"])
    if fallen_amt > 0.02:
        leaf_speck = (geom.bank_noise_b > 0.76) & (geom.bank_noise_a > 0.35)
        fallen_col = np.where(
            (geom.bank_noise_a > 0.62)[:, :, None],
            p["leaf_color_b"][None, None, :],
            p["leaf_accent"][None, None, :],
        )
        alpha_f = (leaf_speck.astype(np.float32) * fallen_amt * 0.85)[:, :, None]
        bank_rgb = bank_rgb * (1.0 - alpha_f) + fallen_col * alpha_f

    # Smooth snow blanket
    snow_cov = float(p["snow_cover"])
    if snow_cov > 0.01:
        snow_shade = np.clip(
            0.84 + 0.16 * np.sin(geom.x_grid * 12.0 + b_depth * 3.5), 0.0, 1.0
        )
        snow_rgb = (
            p["bank_base"][None, None, :] * (1.0 - snow_shade[:, :, None])
            + p["bank_highlight"][None, None, :] * snow_shade[:, :, None]
        )
        # Apply subtle cool winter shadow
        w_shadow = np.clip(geom.canopy_shadow * 0.35 + swing_shadow * 0.45, 0.0, 0.55)
        snow_rgb = (
            snow_rgb * (1.0 - w_shadow[:, :, None])
            + p["bank_shadow"][None, None, :] * w_shadow[:, :, None]
        )
        bank_rgb = bank_rgb * (1.0 - snow_cov) + snow_rgb * snow_cov

    buf[b_mask] = np.clip(bank_rgb[b_mask], 0.0, 1.0)

    # Soft bright shoreline
    shore_edge = (np.abs(geom.y_grid - geom.bank_top_y) < (1.2 / ph)) & (geom.x_grid < 0.84)
    buf[shore_edge] = np.clip(buf[shore_edge] * 0.65 + p["bank_highlight"] * 0.42, 0.0, 1.0)

    # ------------------------------------------------------------------
    # 5. Volumetric Diagonal Sunbeams (Across Sky, Water & Open Window)
    # ------------------------------------------------------------------
    sb_strength = float(p["sunbeam_strength"])
    if sb_strength > 0.01:
        sx, sy = p["sun_pos"]
        fdx = (geom.x_grid - sx) * geom.aspect
        fdy = geom.y_grid - sy
        fdist = np.hypot(fdx, fdy)
        # Diagonal beams slanting down-right across the swing & lake
        beam_axis = (fdx * 0.78 - fdy * 0.62) * 14.0
        ray = (
            0.55 * (np.sin(beam_axis + t * 0.22) * 0.5 + 0.5) ** 2.4
            + 0.45 * (np.sin(beam_axis * 1.7 - 0.8 + t * 0.14) * 0.5 + 0.5) ** 3.0
        )
        beam_mask = (
            np.exp(-((geom.x_grid - 0.52) / 0.32) ** 2)
            * np.clip(1.15 - fdist * 0.75, 0.0, 1.0)
            * (geom.y_grid < 0.86)
        )
        buf += p["sun_color"][None, None, :] * (
            (ray * beam_mask * sb_strength * 0.55)[:, :, None]
        )
        np.clip(buf, 0.0, 1.0, out=buf)

    # ------------------------------------------------------------------
    # 6. Weeping Willow Trunk, Branches, Tendrils & Wooden Rope Swing
    # ------------------------------------------------------------------
    bark_rgb = (
        p["trunk_dark"][None, None, :] * (1.0 - geom.bark_shade[:, :, None])
        + p["trunk_light"][None, None, :] * geom.bark_shade[:, :, None]
    )
    frost_amt = float(p["frost_on_bark"])
    if frost_amt > 0.01:
        frost_col = np.array([0.92, 0.96, 1.0], dtype=np.float32)[None, None, :]
        bark_rgb = np.where(
            geom.branch_top_frost[:, :, None],
            bark_rgb * (1.0 - 0.68 * frost_amt) + frost_col * (0.68 * frost_amt),
            bark_rgb,
        )

    wind_base = 0.014 * np.sin(t * 1.1) + 0.007 * np.sin(t * 2.3 + 0.7)
    sway = (
        wind_base + 0.018 * np.sin(t * 1.6 - geom.t_s * 3.2 + geom.t_phase)
    ) * (geom.t_s ** 1.35)
    tx_all = geom.t_ax + sway
    ty_all = geom.t_ay + geom.t_len * geom.t_s

    leaf_density = float(p["leaf_density"])
    accent_ratio = float(p["accent_ratio"])
    stem_col = p["trunk_dark"] * 0.82 + p["trunk_light"] * 0.18

    def _draw_tendrils(front_flag: bool) -> None:
        sel = geom.t_front == front_flag
        if not np.any(sel):
            return
        xs = np.round(tx_all[sel] * (pw - 1)).astype(np.int32)
        ys = np.round(ty_all[sel] * (ph - 1)).astype(np.int32)
        tints = geom.t_tint[sel]

        valid = (xs >= 0) & (xs < pw) & (ys >= 0) & (ys < ph)
        buf[ys[valid], xs[valid]] = stem_col

        if leaf_density <= 0.03:
            return

        n_t, n_s = xs.shape
        seg_hash = np.sin(
            (np.arange(n_t)[:, None] + 1.0) * 12.9898
            + (np.arange(n_s)[None, :] + 1.0) * 78.233
        ) * 43758.5453
        seg_rand = seg_hash - np.floor(seg_hash)
        active = (seg_rand < leaf_density) & (np.arange(n_s)[None, :] >= 2)
        if not np.any(active):
            return

        tint_grid = np.broadcast_to(tints, (n_t, n_s))
        is_accent = seg_rand < (leaf_density * accent_ratio)
        base_col = (
            p["leaf_color_a"][None, None, :] * (1.0 - tint_grid[:, :, None])
            + p["leaf_color_b"][None, None, :] * tint_grid[:, :, None]
        )
        col_grid = np.where(
            is_accent[:, :, None], p["leaf_accent"][None, None, :], base_col
        )
        shade = (0.80 + 0.24 * np.sin(np.arange(n_s)[None, :] * 0.48))[:, :, None]
        col_grid = np.clip(col_grid * shade, 0.0, 1.0)

        lx = xs[active]
        ly = ys[active]
        lc = col_grid[active]

        v = (lx >= 0) & (lx < pw) & (ly >= 0) & (ly < ph)
        buf[ly[v], lx[v]] = lc[v]

        # Plush leafy volume
        if leaf_density > 0.40:
            for dx, mul in ((-1, 0.92), (1, 0.86)):
                nx = lx + dx
                ok = (nx >= 0) & (nx < pw) & (ly >= 0) & (ly < ph)
                buf[ly[ok], nx[ok]] = np.clip(lc[ok] * mul, 0.0, 1.0)
        if leaf_density > 0.75:
            ny = ly + 1
            ok_y = (lx >= 0) & (lx < pw) & (ny >= 0) & (ny < ph)
            buf[ny[ok_y], lx[ok_y]] = np.clip(lc[ok_y] * 0.88, 0.0, 1.0)

    # Back willow tendrils
    _draw_tendrils(False)

    buf[geom.tree_mask] = bark_rgb[geom.tree_mask]

    # Front framing willow tendrils
    _draw_tendrils(True)

    top_spread = 0.042 / max(geom.aspect, 0.5)
    seat_half_w = 0.058 / max(geom.aspect, 0.5)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)

    lx = seat_cx - seat_half_w * cos_t
    ly = seat_cy + (seat_half_w * geom.aspect) * sin_t * 0.45
    rx = seat_cx + seat_half_w * cos_t
    ry = seat_cy - (seat_half_w * geom.aspect) * sin_t * 0.45

    rope_shadow = np.array([0.22, 0.16, 0.10], dtype=np.float32)
    rope_lit = np.array([0.84, 0.72, 0.48], dtype=np.float32)
    seat_dark = np.array([0.22, 0.12, 0.06], dtype=np.float32)
    seat_lit = np.array([0.80, 0.56, 0.32], dtype=np.float32)

    px_step = 1.0 / max(pw - 1, 1)
    py_step = 1.0 / max(ph - 1, 1)

    _draw_segment(buf, None, piv_x - top_spread + px_step, piv_y, lx + px_step, ly, rope_shadow)
    _draw_segment(buf, None, piv_x - top_spread, piv_y, lx, ly, rope_lit)
    _draw_segment(buf, None, piv_x + top_spread + px_step, piv_y, rx + px_step, ry, rope_shadow)
    _draw_segment(buf, None, piv_x + top_spread, piv_y, rx, ry, rope_lit)

    # Solid wooden seat plank (thickened & crisp)
    seat_ty = 2 if geom.halfblock else 1
    _draw_segment(buf, None, lx - px_step, ly + py_step * seat_ty, rx + px_step, ry + py_step * seat_ty, seat_dark, thickness_x=2, thickness_y=1)
    _draw_segment(buf, None, lx - px_step, ly, rx + px_step, ry, seat_lit, thickness_x=2, thickness_y=seat_ty)

    # ------------------------------------------------------------------
    # 7. Seasonal Weather Particles
    # ------------------------------------------------------------------
    active_weather = 0

    # A) Summer Fireflies
    ff_w = float(p["firefly_weight"])
    if ff_w > 0.04:
        pulse = 0.5 + 0.5 * np.sin(t * 3.4 + particles.ff_phase)
        vis = pulse > (1.0 - 0.85 * ff_w)
        if np.any(vis):
            fx = np.round(particles.ff_x[vis] * (pw - 1)).astype(np.int32)
            fy = np.round(particles.ff_y[vis] * (ph - 1)).astype(np.int32)
            ok = (fx >= 0) & (fx < pw) & (fy >= 0) & (fy < ph)
            fx, fy = fx[ok], fy[ok]
            active_weather += int(len(fx))
            glow = (0.60 + 0.40 * pulse[vis][ok])[:, None]
            ff_col = np.array([1.0, 0.96, 0.45], dtype=np.float32)[None, :]
            buf[fy, fx] = np.clip(buf[fy, fx] * 0.15 + ff_col * glow, 0.0, 1.0)

    # B) Autumn Falling Leaves
    lf_w = float(p["autumn_leaf_weight"])
    if lf_w > 0.04:
        count = max(1, int(round(particles.n_leaves * lf_w)))
        lx_p = np.round(particles.lf_x[:count] * (pw - 1)).astype(np.int32)
        ly_p = np.round(particles.lf_y[:count] * (ph - 1)).astype(np.int32)
        ok = (lx_p >= 0) & (lx_p < pw) & (ly_p >= 0) & (ly_p < ph)
        lx_p, ly_p = lx_p[ok], ly_p[ok]
        tints = particles.lf_tint[:count][ok][:, None]
        active_weather += int(len(lx_p))
        col_a = np.array([0.96, 0.48, 0.12], dtype=np.float32)[None, :]
        col_b = np.array([0.86, 0.18, 0.12], dtype=np.float32)[None, :]
        col_c = np.array([1.00, 0.78, 0.20], dtype=np.float32)[None, :]
        l_col = np.where(
            tints < 0.5,
            col_a * (1.0 - tints * 2) + col_b * (tints * 2),
            col_b * (2.0 - tints * 2) + col_c * (tints * 2 - 1.0),
        )
        buf[ly_p, lx_p] = l_col

    sn_w = float(p["snow_weight"])
    if sn_w > 0.04:
        n_bg = max(1, int(round(particles.n_snow_bg * sn_w)))
        bx = np.round(particles.sb_x[:n_bg] * (pw - 1)).astype(np.int32)
        by = np.round(particles.sb_y[:n_bg] * (ph - 1)).astype(np.int32)
        ok_b = (bx >= 0) & (bx < pw) & (by >= 0) & (by < ph)
        bx, by = bx[ok_b], by[ok_b]
        active_weather += int(len(bx))
        snow_bg_col = np.array([0.90, 0.94, 1.00], dtype=np.float32)
        buf[by, bx] = np.clip(buf[by, bx] * 0.25 + snow_bg_col * 0.75, 0.0, 1.0)

        n_fg = max(1, int(round(particles.n_snow_fg * sn_w)))
        fx = np.round(particles.sf_x[:n_fg] * (pw - 2)).astype(np.int32)
        fy = np.round(particles.sf_y[:n_fg] * (ph - 2)).astype(np.int32)
        ok_f = (fx >= 0) & (fx < pw - 1) & (fy >= 0) & (fy < ph - 1)
        fx, fy = fx[ok_f], fy[ok_f]
        active_weather += int(len(fx))
        snow_fg_col = np.array([1.00, 1.00, 1.00], dtype=np.float32)
        buf[fy, fx] = snow_fg_col
        buf[fy, fx + 1] = snow_fg_col
        buf[fy + 1, fx] = snow_fg_col
        buf[fy + 1, fx + 1] = snow_fg_col

    pt_w = float(p["petal_weight"])
    if pt_w > 0.04:
        count = max(1, int(round(particles.n_petals * pt_w)))
        px_p = np.round(particles.pt_x[:count] * (pw - 1)).astype(np.int32)
        py_p = np.round(particles.pt_y[:count] * (ph - 1)).astype(np.int32)
        ok = (px_p >= 0) & (px_p < pw) & (py_p >= 0) & (py_p < ph)
        px_p, py_p = px_p[ok], py_p[ok]
        pt_t = particles.pt_tint[:count][ok][:, None]
        active_weather += int(len(px_p))
        pink = np.array([1.00, 0.72, 0.86], dtype=np.float32)[None, :]
        white = np.array([1.00, 0.95, 0.98], dtype=np.float32)[None, :]
        buf[py_p, px_p] = pink * (1.0 - pt_t) + white * pt_t

    np.clip(buf, 0.0, 1.0, out=buf)

    meta: Dict[str, object] = {
        "sparkles": active_sparkles,
        "weather_particles": active_weather,
        "swing_angle_deg": swing_angle_deg,
    }
    return buf, meta


def encode_frame_halfblock(buf: np.ndarray, quant_step: int = 12) -> str:
    """
    Encode (2*rows, PW, 3) float32 RGB buffer using Unicode Upper Half Block '▀'
    (top pixel = fg 38;2, bottom pixel = bg 48;2) with color-run deduplication
    for crisp square pixels, solid luminance, and high terminal FPS.
    """
    ph, pw, _ = buf.shape
    if ph % 2 == 1:
        buf = buf[:-1]
        ph -= 1

    rgb_u8 = np.clip(np.round(buf * 255.0), 0, 255).astype(np.uint8)
    if quant_step > 1:
        rgb_u8 = ((rgb_u8.astype(np.uint16) + quant_step // 2) // quant_step * quant_step).clip(
            0, 255
        ).astype(np.uint8)

    top_rows = rgb_u8[0::2].tolist()
    bot_rows = rgb_u8[1::2].tolist()

    parts: List[str] = ["\033[H"]
    append = parts.append
    last_fg = (-1, -1, -1)
    last_bg = (-1, -1, -1)

    n_rows = len(top_rows)
    for r_i in range(n_rows):
        t_row = top_rows[r_i]
        b_row = bot_rows[r_i]
        for c_i in range(pw):
            tr, tg, tb = t_row[c_i]
            br, bg, bb = b_row[c_i]
            fg = (tr, tg, tb)
            bgt = (br, bg, bb)
            if fg == bgt:
                if bgt != last_bg:
                    append(f"\033[48;2;{br};{bg};{bb}m")
                    last_bg = bgt
                append(" ")
            else:
                if fg != last_fg:
                    append(f"\033[38;2;{tr};{tg};{tb}m")
                    last_fg = fg
                if bgt != last_bg:
                    append(f"\033[48;2;{br};{bg};{bb}m")
                    last_bg = bgt
                append("▀")
        if r_i < n_rows - 1:
            append("\033[0m\n")
            last_fg = (-1, -1, -1)
            last_bg = (-1, -1, -1)

    return "".join(parts)


def encode_frame_typo(
    buf: np.ndarray, ramp: str = UNICODE_RAMP, quant_step: int = 12
) -> str:
    """
    Convert (PH, PW, 3) float32 RGB buffer into a tinted typographic character grid:
    both background (48;2) and foreground (38;2) carry the scene color so there
    is no harsh black void, while pixel luminance selects characters from `ramp`.
    """
    lum = 0.2126 * buf[:, :, 0] + 0.7152 * buf[:, :, 1] + 0.0722 * buf[:, :, 2]
    ramp_len = len(ramp)
    idx_f = np.power(np.clip(lum, 0.0, 1.0), 0.85) * (ramp_len - 1)
    idx = np.clip(np.round(idx_f).astype(np.int32), 0, ramp_len - 1)
    idx = np.where((lum >= 0.03) & (idx == 0), 1, idx)

    fg_u8 = np.clip(np.round(buf * 255.0), 0, 255).astype(np.uint8)
    bg_u8 = np.clip(np.round(buf * 168.0), 0, 255).astype(np.uint8)
    if quant_step > 1:
        fg_u8 = ((fg_u8.astype(np.uint16) + quant_step // 2) // quant_step * quant_step).clip(
            0, 255
        ).astype(np.uint8)
        bg_u8 = ((bg_u8.astype(np.uint16) + quant_step // 2) // quant_step * quant_step).clip(
            0, 255
        ).astype(np.uint8)

    fg_rows = fg_u8.tolist()
    bg_rows = bg_u8.tolist()
    idx_rows = idx.tolist()

    parts: List[str] = ["\033[H"]
    append = parts.append
    last_fg = (-1, -1, -1)
    last_bg = (-1, -1, -1)

    n_rows = len(fg_rows)
    pw = len(fg_rows[0]) if n_rows > 0 else 0
    for r_i in range(n_rows):
        fg_row = fg_rows[r_i]
        bg_row = bg_rows[r_i]
        idx_row = idx_rows[r_i]
        for c_i in range(pw):
            fr, fg, fb = fg_row[c_i]
            br, bg, bb = bg_row[c_i]
            fgt = (fr, fg, fb)
            bgt = (br, bg, bb)
            if fgt != last_fg:
                append(f"\033[38;2;{fr};{fg};{fb}m")
                last_fg = fgt
            if bgt != last_bg:
                append(f"\033[48;2;{br};{bg};{bb}m")
                last_bg = bgt
            append(ramp[idx_row[c_i]])
        if r_i < n_rows - 1:
            append("\033[0m\n")
            last_fg = (-1, -1, -1)
            last_bg = (-1, -1, -1)

    return "".join(parts)


def format_hud(
    pw: int,
    cycle_phase: float,
    sparkles: int,
    weather_particles: int,
    swing_angle_deg: float,
    fps: float,
    paused: bool,
    auto_cycle: bool,
    style: str,
) -> str:
    idx_a, idx_b, blend_t, _ = compute_season_blend(cycle_phase)
    name_a = SEASON_NAMES[idx_a]
    name_b = SEASON_NAMES[idx_b]

    if blend_t < 0.05:
        season_label = name_a
    elif blend_t > 0.95:
        season_label = name_b
    else:
        pct = int(round(blend_t * 100))
        season_label = f"{name_a}->{name_b} {pct}%"

    dom_idx = idx_a if blend_t < 0.5 else idx_b
    particle_name = ("Fireflies", "Leaves", "Snowflakes", "Petals")[dom_idx]

    flags = []
    if paused:
        flags.append("PAUSED")
    if not auto_cycle:
        flags.append("LOCKED")
    flag_str = f" [{','.join(flags)}]" if flags else ""

    left = (
        f" Season: {season_label}{flag_str} | "
        f"Sparkles: {sparkles:2d} | {particle_name}: {weather_particles:2d} | "
        f"Swing: {swing_angle_deg:+5.1f}° | FPS: {fps:4.1f}"
    )
    right = f"[1-4] Season [M] {style} [Space] Pause [C] Auto [Q] Quit "

    if len(left) + len(right) + 1 <= pw:
        spacer = " " * (pw - len(left) - len(right))
        line = left + spacer + right
    else:
        line = left[:pw].ljust(pw)

    return f"\n\033[0m\033[48;2;18;22;28m\033[38;2;215;224;232m{line}\033[0m"


class TerminalSession:
    """Handles VT100 enabling on Windows, non-blocking key input, and clean teardown."""

    def __init__(self) -> None:
        self._is_win = os.name == "nt"
        self._orig_termios = None
        self._stdin_fd: Optional[int] = None
        self._win_handle = None
        self._win_orig_mode = None

    def __enter__(self) -> "TerminalSession":
        if hasattr(sys.stdout, "reconfigure"):
            try:
                sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

        if self._is_win:
            try:
                kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
                handle = kernel32.GetStdHandle(-11)
                mode = ctypes.c_uint32()
                if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                    self._win_handle = handle
                    self._win_orig_mode = mode.value
                    kernel32.SetConsoleMode(handle, mode.value | 0x0004)
            except Exception:
                pass
        else:
            if sys.stdin.isatty():
                try:
                    import termios
                    import tty

                    self._stdin_fd = sys.stdin.fileno()
                    self._orig_termios = termios.tcgetattr(self._stdin_fd)
                    tty.setcbreak(self._stdin_fd)
                except Exception:
                    self._orig_termios = None

        sys.stdout.write("\033[?25l\033[2J\033[H")
        sys.stdout.flush()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        sys.stdout.write("\033[0m\033[?25h\n")
        sys.stdout.flush()

        if self._is_win and self._win_handle is not None and self._win_orig_mode is not None:
            try:
                ctypes.windll.kernel32.SetConsoleMode(  # type: ignore[attr-defined]
                    self._win_handle, self._win_orig_mode
                )
            except Exception:
                pass
        elif not self._is_win and self._orig_termios is not None and self._stdin_fd is not None:
            try:
                import termios

                termios.tcsetattr(
                    self._stdin_fd, termios.TCSADRAIN, self._orig_termios
                )
            except Exception:
                pass

    def poll_key(self) -> Optional[str]:
        if self._is_win:
            import msvcrt

            if msvcrt.kbhit():
                ch = msvcrt.getch()
                if ch in (b"\x00", b"\xe0"):
                    if msvcrt.kbhit():
                        msvcrt.getch()
                    return None
                try:
                    return ch.decode("utf-8", errors="ignore")
                except Exception:
                    return None
            return None
        else:
            if not sys.stdin.isatty():
                return None
            import select

            rlist, _, _ = select.select([sys.stdin], [], [], 0.0)
            if rlist:
                return sys.stdin.read(1)
            return None


def run_headless_test(
    pw: int, ph: int, frames: int, ramp: str, style: str
) -> int:
    """Verify frame generation & serialization across all 4 seasons with zero NaNs/shape errors."""
    halfblock = style == "block"
    pixel_h = ph * 2 if halfblock else ph
    geom = SceneGeometry(pixel_h, pw, halfblock=halfblock)
    particles = ParticleSystem()
    t0 = time.perf_counter()

    for i in range(frames):
        cycle_phase = (i / max(frames, 1)) * 4.0
        t = i * (1.0 / 30.0)
        particles.step(1.0 / 30.0, t)
        buf, meta = render_frame(geom, particles, t, cycle_phase)
        assert buf.shape == (pixel_h, pw, 3), f"Unexpected shape: {buf.shape}"
        assert buf.dtype == np.float32, f"Unexpected dtype: {buf.dtype}"
        assert not np.isnan(buf).any(), "NaN detected in pixel buffer"
        assert float(buf.min()) >= 0.0 and float(buf.max()) <= 1.0, "Out-of-range pixel values"
        frame_str = (
            encode_frame_halfblock(buf)
            if halfblock
            else encode_frame_typo(buf, ramp=ramp)
        )
        assert ("\033[38;2;" in frame_str or "\033[48;2;" in frame_str), "Missing TrueColor ANSI codes"
        _ = format_hud(
            pw,
            cycle_phase,
            int(meta["sparkles"]),
            int(meta["weather_particles"]),
            float(meta["swing_angle_deg"]),
            30.0,
            paused=False,
            auto_cycle=True,
            style=style,
        )

    elapsed = time.perf_counter() - t0
    gen_fps = frames / max(elapsed, 1e-6)
    print(
        f"Headless test ({style}) PASSED: {frames} frames at {pw}x{pixel_h} "
        f"in {elapsed:.3f}s ({gen_fps:.1f} FPS equivalent)."
    )
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Procedural TrueColor lakeside terminal animation across four seasons."
    )
    parser.add_argument("--width", type=int, default=0, help="Fixed terminal columns (0 = auto-detect)")
    parser.add_argument("--height", type=int, default=0, help="Fixed terminal rows (0 = auto-detect)")
    parser.add_argument("--fps", type=float, default=35.0, help="Target frames per second (default: 35)")
    parser.add_argument(
        "--cycle-seconds",
        type=float,
        default=52.0,
        help="Full Summer->Autumn->Winter->Spring loop duration in seconds (default: 52)",
    )
    parser.add_argument(
        "--season",
        type=str,
        choices=["summer", "autumn", "winter", "spring"],
        default=None,
        help="Start in a specific season (locks auto-cycle unless C is pressed)",
    )
    parser.add_argument(
        "--style",
        type=str,
        choices=["block", "typo"],
        default="block",
        help="Render style: 'block' (2x vertical square pixels, default) or 'typo' (tinted character ramp)",
    )
    parser.add_argument(
        "--ascii",
        action="store_true",
        help="Use strict 7-bit ASCII ramp in typo mode",
    )
    parser.add_argument(
        "--headless-test",
        type=int,
        default=0,
        metavar="N",
        help="Run N headless frames across all seasons and exit with performance report",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ramp = ASCII_RAMP if args.ascii else UNICODE_RAMP
    style = args.style

    if args.headless_test > 0:
        pw = args.width if args.width > 0 else 120
        ph = args.height if args.height > 0 else 36
        return run_headless_test(pw, ph, args.headless_test, ramp, style)

    fixed_size = args.width > 0 and args.height > 0
    term_w, term_h = shutil.get_terminal_size((120, 36))
    pw = max(48, args.width if args.width > 0 else term_w)
    term_rows = max(18, (args.height if args.height > 0 else term_h) - 1)

    halfblock = style == "block"
    geom = SceneGeometry(term_rows * 2 if halfblock else term_rows, pw, halfblock=halfblock)
    particles = ParticleSystem()

    season_map = {"summer": 0.0, "autumn": 1.0, "winter": 2.0, "spring": 3.0}
    if args.season is not None:
        cycle_phase = season_map[args.season]
        auto_cycle = False
    else:
        cycle_phase = 0.0
        auto_cycle = True

    paused = False
    target_phase = cycle_phase
    gliding = False

    sim_t = 0.0
    target_dt = 1.0 / max(args.fps, 1.0)
    fps_ema = args.fps
    last_time = time.perf_counter()

    try:
        with TerminalSession() as term:
            while True:
                now = time.perf_counter()
                real_dt = min(now - last_time, 0.1)
                last_time = now

                if not fixed_size:
                    nw, nh = shutil.get_terminal_size((pw, term_rows + 1))
                    new_pw = max(48, args.width if args.width > 0 else nw)
                    new_rows = max(18, (args.height if args.height > 0 else nh) - 1)
                    if new_pw != pw or new_rows != term_rows:
                        pw, term_rows = new_pw, new_rows
                        geom = SceneGeometry(
                            term_rows * 2 if halfblock else term_rows,
                            pw,
                            halfblock=halfblock,
                        )
                        sys.stdout.write("\033[2J\033[H")

                while True:
                    key = term.poll_key()
                    if key is None:
                        break
                    k = key.lower()
                    if k in ("q", "\x1b"):
                        return 0
                    elif k == " ":
                        paused = not paused
                    elif k == "c":
                        auto_cycle = not auto_cycle
                        gliding = False
                    elif k == "m":
                        style = "typo" if style == "block" else "block"
                        halfblock = style == "block"
                        geom = SceneGeometry(
                            term_rows * 2 if halfblock else term_rows,
                            pw,
                            halfblock=halfblock,
                        )
                        sys.stdout.write("\033[2J\033[H")
                    elif k in ("1", "2", "3", "4"):
                        target_phase = float(int(k) - 1)
                        auto_cycle = False
                        gliding = True

                if not paused:
                    sim_t += real_dt
                    particles.step(real_dt, sim_t)
                    if gliding:
                        diff = target_phase - cycle_phase
                        if diff > 2.0:
                            diff -= 4.0
                        elif diff < -2.0:
                            diff += 4.0
                        if abs(diff) < 0.015:
                            cycle_phase = target_phase
                            gliding = False
                        else:
                            cycle_phase = (cycle_phase + diff * min(1.0, real_dt * 4.5)) % 4.0
                    elif auto_cycle:
                        cycle_phase = (
                            cycle_phase + (4.0 / max(args.cycle_seconds, 4.0)) * real_dt
                        ) % 4.0

                buf, meta = render_frame(geom, particles, sim_t, cycle_phase)
                frame_str = (
                    encode_frame_halfblock(buf)
                    if halfblock
                    else encode_frame_typo(buf, ramp=ramp)
                )
                hud_str = format_hud(
                    pw=pw,
                    cycle_phase=cycle_phase,
                    sparkles=int(meta["sparkles"]),
                    weather_particles=int(meta["weather_particles"]),
                    swing_angle_deg=float(meta["swing_angle_deg"]),
                    fps=fps_ema,
                    paused=paused,
                    auto_cycle=auto_cycle,
                    style=style,
                )

                sys.stdout.write(frame_str + hud_str)
                sys.stdout.flush()

                frame_cost = time.perf_counter() - now
                sleep_time = target_dt - frame_cost
                if sleep_time > 0.001:
                    time.sleep(sleep_time)

                total_frame_dt = max(time.perf_counter() - now, 1e-6)
                inst_fps = 1.0 / total_frame_dt
                fps_ema = fps_ema * 0.88 + inst_fps * 0.12
    except KeyboardInterrupt:
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
