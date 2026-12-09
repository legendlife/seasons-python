#!/usr/bin/env python3
"""
lakeside_pine.py — Procedural 24-bit TrueColor Terminal Animation (Pine / Christmas Tree Edition)

Renders a scenic lakeside landscape with a layered evergreen pine tree on the
right bank, an animated meadow bunny with its lakeside rabbit hole, shimmering
day & night water reflections, and smooth continuous seasonal + day/night cycles:
  - Seasons: Summer -> Autumn -> Winter -> Spring (Christmas tree & burrowing bunny in Winter)
  - Day / Night: Sun & flying birds by day; twinkling stars, random shooting stars,
    moonlight reflections, and Winter Aurora Borealis by night.

Zero external assets: every frame is generated mathematically with NumPy.
"""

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
    pine_dark: Tuple[float, float, float]
    pine_mid: Tuple[float, float, float]
    pine_tip: Tuple[float, float, float]
    pine_tip_strength: float
    christmas_weight: float
    winter_burrow: float
    aurora_weight: float
    firefly_weight: float
    autumn_leaf_weight: float
    snow_weight: float
    petal_weight: float


SEASON_PALETTES: Tuple[SeasonPalette, ...] = (
    # 0: Summer
    SeasonPalette(
        sky_top=(0.22, 0.55, 0.85),
        sky_mid=(0.48, 0.78, 0.92),
        sky_horizon=(0.84, 0.94, 0.85),
        cloud_color=(0.98, 0.99, 0.95),
        cloud_strength=0.22,
        sun_pos=(0.24, 0.11),
        sun_color=(1.00, 0.95, 0.72),
        sunbeam_strength=0.38,
        shore_color=(0.12, 0.30, 0.28),
        shore_foliage=(0.15, 0.38, 0.24),
        water_deep=(0.08, 0.35, 0.50),
        water_shallow=(0.24, 0.62, 0.70),
        water_reflect_tint=(0.82, 0.94, 0.96),
        reflect_strength=0.62,
        sparkle_color=(1.00, 0.99, 0.88),
        sparkle_weight=1.00,
        bank_base=(0.42, 0.75, 0.22),
        bank_highlight=(0.74, 0.92, 0.34),
        bank_shadow=(0.14, 0.32, 0.12),
        snow_cover=0.00,
        dapple_strength=0.80,
        fallen_leaves=0.00,
        trunk_dark=(0.18, 0.10, 0.06),
        trunk_light=(0.40, 0.24, 0.14),
        pine_dark=(0.05, 0.22, 0.12),
        pine_mid=(0.11, 0.42, 0.20),
        pine_tip=(0.30, 0.64, 0.28),
        pine_tip_strength=0.45,
        christmas_weight=0.00,
        winter_burrow=0.00,
        aurora_weight=0.00,
        firefly_weight=1.00,
        autumn_leaf_weight=0.00,
        snow_weight=0.00,
        petal_weight=0.00,
    ),
    # 1: Autumn
    SeasonPalette(
        sky_top=(0.34, 0.26, 0.50),
        sky_mid=(0.78, 0.48, 0.36),
        sky_horizon=(0.98, 0.76, 0.46),
        cloud_color=(1.00, 0.82, 0.58),
        cloud_strength=0.28,
        sun_pos=(0.22, 0.18),
        sun_color=(1.00, 0.76, 0.38),
        sunbeam_strength=0.25,
        shore_color=(0.34, 0.18, 0.16),
        shore_foliage=(0.72, 0.32, 0.14),
        water_deep=(0.18, 0.22, 0.34),
        water_shallow=(0.58, 0.40, 0.32),
        water_reflect_tint=(0.98, 0.78, 0.58),
        reflect_strength=0.68,
        sparkle_color=(1.00, 0.86, 0.54),
        sparkle_weight=0.65,
        bank_base=(0.56, 0.42, 0.16),
        bank_highlight=(0.82, 0.60, 0.22),
        bank_shadow=(0.24, 0.16, 0.08),
        snow_cover=0.00,
        dapple_strength=0.32,
        fallen_leaves=1.00,
        trunk_dark=(0.16, 0.09, 0.06),
        trunk_light=(0.36, 0.22, 0.14),
        pine_dark=(0.06, 0.19, 0.11),
        pine_mid=(0.14, 0.34, 0.16),
        pine_tip=(0.46, 0.48, 0.18),
        pine_tip_strength=0.25,
        christmas_weight=0.00,
        winter_burrow=0.00,
        aurora_weight=0.00,
        firefly_weight=0.00,
        autumn_leaf_weight=1.00,
        snow_weight=0.00,
        petal_weight=0.00,
    ),
    # 2: Winter (Christmas tree in snow, Aurora Borealis on winter nights)
    SeasonPalette(
        sky_top=(0.48, 0.62, 0.80),
        sky_mid=(0.68, 0.78, 0.90),
        sky_horizon=(0.86, 0.91, 0.96),
        cloud_color=(0.94, 0.96, 1.00),
        cloud_strength=0.24,
        sun_pos=(0.24, 0.16),
        sun_color=(1.00, 0.96, 0.88),
        sunbeam_strength=0.10,
        shore_color=(0.20, 0.28, 0.38),
        shore_foliage=(0.30, 0.38, 0.50),
        water_deep=(0.12, 0.22, 0.36),
        water_shallow=(0.28, 0.42, 0.58),
        water_reflect_tint=(0.84, 0.90, 0.98),
        reflect_strength=0.58,
        sparkle_color=(0.96, 0.99, 1.00),
        sparkle_weight=0.40,
        bank_base=(0.86, 0.91, 0.98),
        bank_highlight=(0.98, 0.99, 1.00),
        bank_shadow=(0.54, 0.64, 0.78),
        snow_cover=1.00,
        dapple_strength=0.04,
        fallen_leaves=0.00,
        trunk_dark=(0.16, 0.11, 0.08),
        trunk_light=(0.34, 0.24, 0.18),
        pine_dark=(0.04, 0.17, 0.10),
        pine_mid=(0.08, 0.32, 0.18),
        pine_tip=(0.18, 0.46, 0.26),
        pine_tip_strength=0.25,
        christmas_weight=1.00,
        winter_burrow=1.00,
        aurora_weight=1.00,
        firefly_weight=0.00,
        autumn_leaf_weight=0.00,
        snow_weight=1.00,
        petal_weight=0.00,
    ),
    # 3: Spring
    SeasonPalette(
        sky_top=(0.30, 0.62, 0.90),
        sky_mid=(0.56, 0.82, 0.96),
        sky_horizon=(0.94, 0.90, 0.88),
        cloud_color=(1.00, 0.97, 0.98),
        cloud_strength=0.25,
        sun_pos=(0.24, 0.11),
        sun_color=(1.00, 0.96, 0.86),
        sunbeam_strength=0.24,
        shore_color=(0.18, 0.36, 0.32),
        shore_foliage=(0.28, 0.52, 0.36),
        water_deep=(0.12, 0.38, 0.56),
        water_shallow=(0.30, 0.64, 0.74),
        water_reflect_tint=(0.88, 0.92, 0.98),
        reflect_strength=0.62,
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
        pine_dark=(0.06, 0.24, 0.14),
        pine_mid=(0.14, 0.48, 0.22),
        pine_tip=(0.48, 0.84, 0.34),
        pine_tip_strength=0.75,
        christmas_weight=0.00,
        winter_burrow=0.00,
        aurora_weight=0.00,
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


def compute_day_night_weights(day_phase: float) -> Tuple[float, float, str]:
    """
    Given day_phase in [0, 1) where 0.0 = noon/day, 0.25 = dusk, 0.50 = midnight, 0.75 = dawn:
    Return (night_weight, twilight_weight, label).
    """
    p = day_phase % 1.0
    raw = 0.5 - 0.5 * math.cos(2.0 * math.pi * p)
    # Gentle plateau at pure day and pure night
    u = min(1.0, max(0.0, (raw - 0.10) / 0.80))
    night_w = u * u * (3.0 - 2.0 * u)
    twilight_w = math.sin(math.pi * night_w) ** 1.35

    if night_w < 0.15:
        label = "Day"
    elif night_w > 0.85:
        label = "Night"
    elif p < 0.5:
        label = "Dusk"
    else:
        label = "Dawn"
    return night_w, twilight_w, label


def compute_season_blend(
    cycle_phase: float,
) -> Tuple[int, int, float, Dict[str, object]]:
    """Interpolate palettes smoothly across Summer -> Autumn -> Winter -> Spring."""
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
        "pine_dark": _lerp_rgb(pa.pine_dark, pb.pine_dark, t),
        "pine_mid": _lerp_rgb(pa.pine_mid, pb.pine_mid, t),
        "pine_tip": _lerp_rgb(pa.pine_tip, pb.pine_tip, t),
        "pine_tip_strength": _lerp_val(pa.pine_tip_strength, pb.pine_tip_strength, t),
        "christmas_weight": _lerp_val(pa.christmas_weight, pb.christmas_weight, t),
        "winter_burrow": _lerp_val(pa.winter_burrow, pb.winter_burrow, t),
        "aurora_weight": _lerp_val(pa.aurora_weight, pb.aurora_weight, t),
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
    """Precomputes coordinate grids, distant shore, bank, pine tree, rabbit hole, and Christmas decor."""

    def __init__(self, ph: int, pw: int, halfblock: bool = True) -> None:
        self.ph = ph
        self.pw = pw
        self.halfblock = halfblock
        self.aspect = (pw * (1.0 if halfblock else 0.5)) / max(ph, 1)

        self.y_1d = np.linspace(0.0, 1.0, ph, dtype=np.float32)[:, None]
        self.x_1d = np.linspace(0.0, 1.0, pw, dtype=np.float32)[None, :]
        self.y_grid = np.broadcast_to(self.y_1d, (ph, pw)).copy()
        self.x_grid = np.broadcast_to(self.x_1d, (ph, pw)).copy()

        self.horizon_y = 0.455
        self.horizon_row = int(round(self.horizon_y * (ph - 1)))

        x_row = self.x_1d[0]
        shore_wave = (
            0.015 * np.sin(x_row * 7.5 + 0.3)
            + 0.010 * np.sin(x_row * 24.0 + 1.8)
            + 0.007 * np.abs(np.sin(x_row * 68.0))
        )
        self.shore_top_y = (self.horizon_y - 0.026 - np.maximum(0.0, shore_wave))[
            None, :
        ]
        self.shore_mask = (self.y_grid >= self.shore_top_y) & (
            np.arange(ph, dtype=np.int32)[:, None] < self.horizon_row
        )
        self.shore_foliage_mask = self.shore_mask & (
            self.y_grid < (self.horizon_y - 0.008)
        )

        bank_curve = (
            0.745
            - 0.032 * np.exp(-((x_row - 0.80) / 0.24) ** 2)
            + 0.012 * np.sin(x_row * 5.0 + 0.5)
            + 0.004 * np.sin(x_row * 18.0)
        )
        self.bank_top_y = np.clip(bank_curve, 0.70, 0.77)[None, :]
        self.bank_mask = self.y_grid >= self.bank_top_y
        self.bank_depth = np.clip(
            (self.y_grid - self.bank_top_y) / np.maximum(1e-4, 1.0 - self.bank_top_y),
            0.0,
            1.0,
        )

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

        sh_dx = (self.x_grid - 0.78) / 0.24
        sh_dy = (self.y_grid - 0.81) / 0.10
        self.pine_shadow = np.clip(1.0 - np.hypot(sh_dx, sh_dy), 0.0, 1.0) ** 1.2

        self.water_mask = (np.arange(ph, dtype=np.int32)[:, None] >= self.horizon_row) & (
            ~self.bank_mask
        )
        self.water_depth = np.clip(
            (self.y_grid - self.horizon_y)
            / np.maximum(1e-4, self.bank_top_y - self.horizon_y),
            0.0,
            1.0,
        )

        self.tree_cx = 0.78
        self.tree_apex_y = 0.11
        self.tree_base_y = 0.69

        self.hole_x = 0.36
        self.hole_y = 0.845
        h_dx = ((self.x_grid - self.hole_x) * self.aspect) / 0.068
        h_dy = (self.y_grid - self.hole_y) / 0.024
        hole_dist = np.hypot(h_dx, h_dy)
        self.burrow_mound_mask = (hole_dist <= 1.45) & (hole_dist > 0.95)
        self.burrow_open_mask = hole_dist <= 0.95
        self.burrow_clip_y = self.hole_y + 0.014

        self._build_pine_geometry()
        self._build_christmas_decor()

    def _eval_tapered_curve(
        self,
        p0: Tuple[float, float],
        p1: Tuple[float, float],
        p2: Tuple[float, float],
        p3: Tuple[float, float],
        r_start: float,
        r_end: float,
        samples: int = 60,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        s_vals = np.linspace(0.0, 1.0, samples, dtype=np.float32)
        cx, cy = _cubic_bezier(p0, p1, p2, p3, s_vals)
        cr = r_start + (r_end - r_start) * (s_vals**0.85)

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

    def _build_pine_geometry(self) -> None:
        trunk_d, trunk_s, trunk_side = self._eval_tapered_curve(
            (self.tree_cx, 0.785),
            (self.tree_cx, 0.66),
            (self.tree_cx, 0.52),
            (self.tree_cx, 0.35),
            r_start=0.028,
            r_end=0.015,
            samples=50,
        )
        self.wood_mask = trunk_d <= 1.0
        bark = 0.5 + 0.5 * np.sin(trunk_side * 10.0 + np.sin(trunk_s * 24.0) * 1.5)
        lit = np.clip(0.55 - 0.40 * trunk_side, 0.15, 1.0)
        self.bark_shade = np.clip(0.25 + 0.60 * bark * lit, 0.0, 1.0)

        self.pine_mask = np.zeros((self.ph, self.pw), dtype=bool)
        self.pine_snow_mask = np.zeros((self.ph, self.pw), dtype=bool)
        self.pine_tip_mask = np.zeros((self.ph, self.pw), dtype=bool)
        self.pine_shade = np.zeros((self.ph, self.pw), dtype=np.float32)

        dx_c = (self.x_grid - self.tree_cx) * self.aspect
        n_tiers = 6
        tiers: List[Tuple[float, float, float]] = []
        for k in range(n_tiers):
            frac0 = k / n_tiers
            frac1 = (k + 1.38) / n_tiers
            y0 = self.tree_apex_y + frac0 * (self.tree_base_y - self.tree_apex_y) * 0.88
            y1 = self.tree_apex_y + min(1.06, frac1) * (self.tree_base_y - self.tree_apex_y)
            w_max = 0.050 + 0.255 * ((k + 1) / n_tiers) ** 0.94
            tiers.append((y0, y1, w_max))

        for k, (y0, y1, w_max) in enumerate(tiers):
            tier_h = max(y1 - y0, 1e-4)
            rel_x = np.abs(dx_c) / max(w_max, 1e-4)
            y_eff = self.y_grid - 0.022 * (np.clip(rel_x, 0.0, 1.3) ** 1.35)
            u = (y_eff - y0) / tier_h

            scallop = 0.024 * np.sin(dx_c * 72.0 + k * 2.1) + 0.012 * np.cos(
                self.y_grid * 95.0 + dx_c * 35.0
            )
            half_w = w_max * (0.14 + 0.86 * np.clip(u, 0.0, 1.1)) + scallop

            fringe_y = 1.0 - 0.14 * np.abs(np.sin(dx_c * 58.0 + k * 1.4))
            in_tier = (u >= 0.0) & (u <= fringe_y) & (np.abs(dx_c) <= half_w)

            needle_tex = 0.5 + 0.5 * np.sin(
                dx_c * 95.0 + self.y_grid * 80.0 + k * 1.7
            ) * np.cos(dx_c * 42.0 - self.y_grid * 65.0)
            left_lit = np.clip(0.58 - 0.35 * (dx_c / np.maximum(half_w, 1e-4)), 0.18, 1.0)
            tier_shade = np.clip(
                (0.28 + 0.58 * left_lit * (1.0 - 0.35 * u)) * (0.72 + 0.36 * needle_tex),
                0.08,
                1.0,
            )

            snow_edge = in_tier & (
                (u < 0.25 + 0.10 * needle_tex)
                | ((np.abs(dx_c) > half_w * 0.74) & (u < 0.58))
            )
            tip_edge = in_tier & ((np.abs(dx_c) > half_w * 0.68) | (u > fringe_y - 0.22))

            self.pine_mask |= in_tier
            self.pine_shade = np.where(in_tier, tier_shade, self.pine_shade)
            self.pine_snow_mask = np.where(in_tier, snow_edge, self.pine_snow_mask)
            self.pine_tip_mask = np.where(in_tier, tip_edge, self.pine_tip_mask)

    def _build_christmas_decor(self) -> None:
        garland_x: List[np.ndarray] = []
        garland_y: List[np.ndarray] = []
        bulb_coords: List[Tuple[float, float, int, float, float]] = []
        rng = np.random.default_rng(2026)

        festoon_specs = [
            (0.20, 0.068),
            (0.31, 0.110),
            (0.42, 0.154),
            (0.53, 0.195),
            (0.64, 0.228),
        ]
        for f_idx, (y_base, half_span) in enumerate(festoon_specs):
            s = np.linspace(-0.86, 0.86, 26, dtype=np.float32)
            gx = self.tree_cx + (s * half_span) / max(self.aspect, 0.4)
            sag = 0.032 * (1.0 - s * s) + 0.014 * s
            gy = y_base + sag
            garland_x.append(gx)
            garland_y.append(gy)

            n_bulbs = 5 + f_idx * 2
            b_idx = np.linspace(1, len(s) - 2, n_bulbs, dtype=int)
            for bi in b_idx:
                bx, by = float(gx[bi]), float(gy[bi])
                color_idx = int((bi + f_idx) % 5)
                phase = float(rng.uniform(0.0, 2.0 * math.pi))
                speed = float(rng.uniform(2.6, 5.2))
                bulb_coords.append((bx, by, color_idx, phase, speed))

        self.garland_x = np.concatenate(garland_x)
        self.garland_y = np.concatenate(garland_y)

        self.bulb_x = np.array([b[0] for b in bulb_coords], dtype=np.float32)
        self.bulb_y = np.array([b[1] for b in bulb_coords], dtype=np.float32)
        self.bulb_cidx = np.array([b[2] for b in bulb_coords], dtype=np.int32)
        self.bulb_phase = np.array([b[3] for b in bulb_coords], dtype=np.float32)
        self.bulb_speed = np.array([b[4] for b in bulb_coords], dtype=np.float32)
        self.n_bulbs = len(bulb_coords)

        self.star_pos = (self.tree_cx, self.tree_apex_y - 0.012)

        self.gifts = [
            (
                self.tree_cx - 0.072,
                0.752,
                self.tree_cx - 0.025,
                0.796,
                np.array([0.85, 0.16, 0.18], dtype=np.float32),
                np.array([0.98, 0.84, 0.28], dtype=np.float32),
            ),
            (
                self.tree_cx + 0.024,
                0.756,
                self.tree_cx + 0.070,
                0.798,
                np.array([0.16, 0.42, 0.86], dtype=np.float32),
                np.array([0.96, 0.96, 0.98], dtype=np.float32),
            ),
            (
                self.tree_cx - 0.022,
                0.774,
                self.tree_cx + 0.022,
                0.812,
                np.array([0.92, 0.68, 0.14], dtype=np.float32),
                np.array([0.82, 0.12, 0.16], dtype=np.float32),
            ),
        ]


class ParticleSystem:
    """Manages weather particles, daytime birds, night stars, and shooting stars."""

    def __init__(self, seed: int = 2026) -> None:
        self.rng = np.random.default_rng(seed)

        # Water sparkles
        self.n_sparkles = 38
        self.sp_x = self.rng.uniform(0.02, 0.70, self.n_sparkles).astype(np.float32)
        self.sp_yf = self.rng.uniform(0.05, 0.94, self.n_sparkles).astype(np.float32)
        self.sp_phase = self.rng.uniform(0, 2 * np.pi, self.n_sparkles).astype(np.float32)
        self.sp_speed = self.rng.uniform(1.8, 4.4, self.n_sparkles).astype(np.float32)

        # Summer fireflies
        self.n_fireflies = 24
        self.ff_x = self.rng.uniform(0.04, 0.92, self.n_fireflies).astype(np.float32)
        self.ff_y = self.rng.uniform(0.24, 0.90, self.n_fireflies).astype(np.float32)
        self.ff_phase = self.rng.uniform(0, 2 * np.pi, self.n_fireflies).astype(np.float32)

        # Autumn leaves
        self.n_leaves = 44
        self.lf_x = self.rng.uniform(0.0, 0.95, self.n_leaves).astype(np.float32)
        self.lf_y = self.rng.uniform(0.05, 0.98, self.n_leaves).astype(np.float32)
        self.lf_vy = self.rng.uniform(0.08, 0.16, self.n_leaves).astype(np.float32)
        self.lf_phase = self.rng.uniform(0, 2 * np.pi, self.n_leaves).astype(np.float32)
        self.lf_tint = self.rng.uniform(0.0, 1.0, self.n_leaves).astype(np.float32)

        # Winter snow (background 1x1 + foreground 2x2)
        self.n_snow_bg = 56
        self.sb_x = self.rng.uniform(0.0, 1.0, self.n_snow_bg).astype(np.float32)
        self.sb_y = self.rng.uniform(0.0, 1.0, self.n_snow_bg).astype(np.float32)
        self.sb_vy = self.rng.uniform(0.09, 0.16, self.n_snow_bg).astype(np.float32)
        self.sb_phase = self.rng.uniform(0, 2 * np.pi, self.n_snow_bg).astype(np.float32)

        self.n_snow_fg = 22
        self.sf_x = self.rng.uniform(0.0, 1.0, self.n_snow_fg).astype(np.float32)
        self.sf_y = self.rng.uniform(0.0, 1.0, self.n_snow_fg).astype(np.float32)
        self.sf_vy = self.rng.uniform(0.16, 0.25, self.n_snow_fg).astype(np.float32)
        self.sf_phase = self.rng.uniform(0, 2 * np.pi, self.n_snow_fg).astype(np.float32)

        # Spring petals
        self.n_petals = 34
        self.pt_x = self.rng.uniform(0.0, 1.0, self.n_petals).astype(np.float32)
        self.pt_y = self.rng.uniform(0.0, 1.0, self.n_petals).astype(np.float32)
        self.pt_vy = self.rng.uniform(0.06, 0.12, self.n_petals).astype(np.float32)
        self.pt_phase = self.rng.uniform(0, 2 * np.pi, self.n_petals).astype(np.float32)
        self.pt_tint = self.rng.uniform(0.0, 1.0, self.n_petals).astype(np.float32)

        # Daytime birds (flocking across sky)
        self.n_birds = 7
        self.bd_x = np.array([0.12, 0.16, 0.20, 0.24, 0.55, 0.59, 0.63], dtype=np.float32)
        self.bd_y = np.array([0.16, 0.13, 0.15, 0.18, 0.22, 0.19, 0.23], dtype=np.float32)
        self.bd_vx = np.array([0.055, 0.055, 0.055, 0.055, 0.045, 0.045, 0.045], dtype=np.float32)
        self.bd_phase = self.rng.uniform(0, 2 * np.pi, self.n_birds).astype(np.float32)

        # Night stars
        self.n_stars = 64
        self.st_x = self.rng.uniform(0.01, 0.99, self.n_stars).astype(np.float32)
        self.st_y = self.rng.uniform(0.02, 0.40, self.n_stars).astype(np.float32)
        self.st_phase = self.rng.uniform(0, 2 * np.pi, self.n_stars).astype(np.float32)
        self.st_speed = self.rng.uniform(1.4, 3.8, self.n_stars).astype(np.float32)
        self.st_tint = self.rng.uniform(0.0, 1.0, self.n_stars).astype(np.float32)

        # Shooting stars (2 independent random meteor slots)
        self.meteors: List[Dict[str, float]] = [
            {"active": 0.0, "x": 0.0, "y": 0.0, "vx": 0.0, "vy": 0.0, "life": 0.0, "max_life": 1.0, "cooldown": 1.4},
            {"active": 0.0, "x": 0.0, "y": 0.0, "vx": 0.0, "vy": 0.0, "life": 0.0, "max_life": 1.0, "cooldown": 3.8},
        ]

    def step(self, dt: float, t: float, night_w: float) -> None:
        self.sp_x = (self.sp_x + 0.006 * dt) % 0.70

        self.ff_x = (self.ff_x + (0.022 * np.sin(t * 0.9 + self.ff_phase)) * dt) % 0.95
        self.ff_y = np.clip(
            self.ff_y + (0.026 * np.cos(t * 1.3 + self.ff_phase * 1.7)) * dt,
            0.20,
            0.94,
        )

        self.lf_y += self.lf_vy * dt
        self.lf_x = (
            self.lf_x + (0.032 + 0.055 * np.sin(t * 2.1 + self.lf_phase)) * dt
        ) % 1.0
        wrap = self.lf_y > 0.98
        if np.any(wrap):
            self.lf_y[wrap] = self.rng.uniform(0.04, 0.25, int(np.sum(wrap))).astype(
                np.float32
            )
            self.lf_x[wrap] = self.rng.uniform(0.02, 0.75, int(np.sum(wrap))).astype(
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
            self.pt_x + (0.045 + 0.028 * np.sin(t * 1.7 + self.pt_phase)) * dt
        ) % 1.0

        # Daytime birds glide across sky
        self.bd_x = (self.bd_x + self.bd_vx * dt) % 1.08
        wrap_b = self.bd_x > 1.04
        if np.any(wrap_b):
            self.bd_x[wrap_b] -= 1.08

        # Random shooting stars at night
        for m in self.meteors:
            if m["active"] > 0.5:
                m["x"] += m["vx"] * dt
                m["y"] += m["vy"] * dt
                m["life"] += dt
                if m["life"] >= m["max_life"] or m["y"] > 0.42 or m["x"] < -0.05 or m["x"] > 1.05:
                    m["active"] = 0.0
                    m["cooldown"] = float(self.rng.uniform(2.2, 6.0))
            else:
                if night_w > 0.35:
                    m["cooldown"] -= dt
                    if m["cooldown"] <= 0.0:
                        m["active"] = 1.0
                        from_right = bool(self.rng.random() < 0.6)
                        m["x"] = float(self.rng.uniform(0.35, 0.92) if from_right else self.rng.uniform(0.08, 0.55))
                        m["y"] = float(self.rng.uniform(0.03, 0.16))
                        speed_x = float(self.rng.uniform(0.36, 0.54))
                        m["vx"] = -speed_x if from_right else speed_x
                        m["vy"] = float(self.rng.uniform(0.14, 0.24))
                        m["life"] = 0.0
                        m["max_life"] = float(self.rng.uniform(0.65, 1.05))


CHRISTMAS_BULB_COLORS = np.array(
    [
        [1.00, 0.18, 0.20],
        [1.00, 0.84, 0.22],
        [0.18, 0.96, 0.42],
        [0.26, 0.64, 1.00],
        [1.00, 0.36, 0.86],
    ],
    dtype=np.float32,
)


def _draw_ground_details(buf, geom, palette, ambient_mul):
    detail_weight = max(float(palette["firefly_weight"]), float(palette["petal_weight"]))
    detail_weight *= 1.0 - max(float(palette["fallen_leaves"]), float(palette["snow_cover"]))
    if detail_weight <= 0.02:
        return

    ph, pw = geom.ph, geom.pw

    def paint(x, y, color):
        if 0 <= x < pw and 0 <= y < ph and geom.bank_mask[y, x]:
            color = color * ambient_mul
            buf[y, x] = buf[y, x] * (1.0 - detail_weight) + color * detail_weight

    stem = np.array([0.18, 0.34, 0.12], dtype=np.float32)
    centers = (
        (0.07, 0.82, np.array([0.98, 0.50, 0.72], dtype=np.float32)),
        (0.14, 0.88, np.array([1.00, 0.78, 0.24], dtype=np.float32)),
        (0.50, 0.84, np.array([0.66, 0.48, 0.96], dtype=np.float32)),
        (0.56, 0.90, np.array([0.98, 0.48, 0.62], dtype=np.float32)),
        (0.63, 0.82, np.array([1.00, 0.78, 0.24], dtype=np.float32)),
        (0.68, 0.89, np.array([0.70, 0.52, 0.96], dtype=np.float32)),
    )
    stem_height = max(2, int(round(ph * 0.025)))
    center_color = np.array([1.00, 0.90, 0.38], dtype=np.float32)

    for x, y, petal_color in centers:
        px = int(round(x * (pw - 1)))
        py = int(round(y * (ph - 1)))
        for offset in range(1, stem_height + 1):
            paint(px, py + offset, stem)
        paint(px - 1, py + stem_height - 1, stem)
        paint(px + 1, py + stem_height, stem)
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            paint(px + dx, py + dy, petal_color)
        paint(px, py, center_color)

    mushroom_cap = np.array([0.72, 0.25, 0.15], dtype=np.float32)
    mushroom_stem = np.array([0.92, 0.82, 0.62], dtype=np.float32)
    for x, y in ((0.11, 0.93), (0.59, 0.95)):
        px = int(round(x * (pw - 1)))
        py = int(round(y * (ph - 1)))
        paint(px, py, mushroom_cap)
        paint(px - 1, py + 1, mushroom_cap)
        paint(px, py + 1, mushroom_cap)
        paint(px + 1, py + 1, mushroom_cap)
        paint(px, py + 2, mushroom_stem)

    stone = np.array([0.42, 0.40, 0.34], dtype=np.float32)
    stone_highlight = np.array([0.58, 0.54, 0.44], dtype=np.float32)
    for x, y in ((0.22, 0.95), (0.48, 0.96), (0.66, 0.95)):
        px = int(round(x * (pw - 1)))
        py = int(round(y * (ph - 1)))
        paint(px - 1, py, stone)
        paint(px, py - 1, stone_highlight)
        paint(px, py, stone)
        paint(px + 1, py, stone)


def _draw_bunny_and_hole(
    buf: np.ndarray,
    geom: SceneGeometry,
    t: float,
    winter_burrow: float,
    snow_cover: float,
    ambient_mul: np.ndarray,
) -> str:
    mound_col = (
        np.array([0.42, 0.30, 0.18], dtype=np.float32) * (1.0 - snow_cover)
        + np.array([0.82, 0.88, 0.96], dtype=np.float32) * snow_cover
    ) * ambient_mul
    burrow_dark = np.array([0.05, 0.04, 0.04], dtype=np.float32)

    buf[geom.burrow_mound_mask] = (
        buf[geom.burrow_mound_mask] * 0.25 + mound_col * 0.75
    )
    buf[geom.burrow_open_mask] = burrow_dark

    hop_cycle = t * 1.45
    hop_phase = hop_cycle % math.pi
    hop_arc = math.sin(hop_phase) ** 0.85
    wander_s = math.sin(t * 0.48)
    wander_vel = math.cos(t * 0.48)
    free_x = 0.30 + 0.13 * wander_s
    free_y = 0.845 - 0.032 * hop_arc
    facing = 1.0 if wander_vel >= 0.0 else -1.0

    if winter_burrow <= 0.04:
        bx, by = free_x, free_y
        sink_t = 0.0
        status = "Hopping"
    elif winter_burrow < 0.38:
        u = (winter_burrow - 0.04) / 0.34
        u = u * u * (3.0 - 2.0 * u)
        bx = free_x + (geom.hole_x - free_x) * u
        by = free_y + ((geom.hole_y - 0.006) - free_y) * u
        facing = 1.0 if (geom.hole_x - free_x) >= 0.0 else -1.0
        sink_t = 0.0
        status = "To Burrow"
    else:
        bx = geom.hole_x
        sink_t = min(1.0, (winter_burrow - 0.38) / 0.54)
        by = (geom.hole_y - 0.006) + 0.092 * sink_t
        facing = -1.0
        status = "In Burrow" if sink_t >= 0.92 else "Entering Hole"

    if sink_t >= 0.98:
        return status

    sh_alpha = max(0.0, (1.0 - hop_arc * 0.45) * (1.0 - sink_t * 1.4)) * 0.45
    if sh_alpha > 0.03:
        s_dx = ((geom.x_grid - bx) * geom.aspect) / 0.026
        s_dy = (geom.y_grid - (0.855 if winter_burrow < 0.38 else geom.hole_y)) / 0.010
        sh_mask = (np.hypot(s_dx, s_dy) <= 1.0) & (geom.y_grid <= geom.burrow_clip_y)
        buf[sh_mask] = buf[sh_mask] * (1.0 - sh_alpha)

    fur_light = np.array([0.96, 0.92, 0.86], dtype=np.float32) * ambient_mul
    fur_mid = np.array([0.84, 0.78, 0.71], dtype=np.float32) * ambient_mul
    ear_pink = np.array([0.96, 0.68, 0.74], dtype=np.float32) * ambient_mul
    eye_col = np.array([0.10, 0.08, 0.08], dtype=np.float32)

    if winter_burrow >= 0.30:
        clip_mask = geom.y_grid <= geom.burrow_clip_y
    else:
        clip_mask = np.ones((geom.ph, geom.pw), dtype=bool)

    dx_a = (geom.x_grid - bx) * geom.aspect
    dy_a = geom.y_grid - by

    body_d = np.hypot(dx_a / 0.025, (dy_a + 0.018) / 0.021)
    body_mask = (body_d <= 1.0) & clip_mask

    tail_x = -facing * 0.024
    tail_d = np.hypot((dx_a - tail_x) / 0.011, (dy_a + 0.014) / 0.011)
    tail_mask = (tail_d <= 1.0) & clip_mask

    head_x = facing * 0.019
    head_d = np.hypot((dx_a - head_x) / 0.017, (dy_a + 0.036) / 0.017)
    head_mask = (head_d <= 1.0) & clip_mask

    ear_wig = 0.003 * math.sin(t * 4.5)
    ear1_d = np.hypot(
        (dx_a - (head_x - facing * 0.005 + ear_wig)) / 0.0055,
        (dy_a + 0.062) / 0.020,
    )
    ear2_d = np.hypot(
        (dx_a - (head_x + facing * 0.005 - ear_wig * 0.5)) / 0.0055,
        (dy_a + 0.060) / 0.019,
    )
    ears_mask = ((ear1_d <= 1.0) | (ear2_d <= 1.0)) & clip_mask
    inner_ear_mask = ((ear1_d <= 0.50) | (ear2_d <= 0.50)) & clip_mask

    fur_col_grid = np.where(
        (dy_a[:, :, None] < -0.015),
        fur_light[None, None, :],
        fur_mid[None, None, :],
    )

    buf[ears_mask] = fur_mid
    buf[inner_ear_mask] = ear_pink
    buf[body_mask] = fur_col_grid[body_mask]
    buf[tail_mask] = fur_light
    buf[head_mask] = fur_light

    ph, pw, _ = buf.shape
    eye_px = int(round((bx + (head_x + facing * 0.007) / geom.aspect) * (pw - 1)))
    eye_py = int(round((by - 0.039) * (ph - 1)))
    if (
        0 <= eye_px < pw
        and 0 <= eye_py < ph
        and (winter_burrow < 0.30 or (by - 0.039) <= geom.burrow_clip_y)
    ):
        buf[eye_py, eye_px] = eye_col

    nose_px = int(round((bx + (head_x + facing * 0.014) / geom.aspect) * (pw - 1)))
    nose_py = int(round((by - 0.033) * (ph - 1)))
    if (
        0 <= nose_px < pw
        and 0 <= nose_py < ph
        and (winter_burrow < 0.30 or (by - 0.033) <= geom.burrow_clip_y)
    ):
        buf[nose_py, nose_px] = ear_pink

    return status


def render_frame(
    geom: SceneGeometry,
    particles: ParticleSystem,
    t: float,
    cycle_phase: float,
    day_phase: float,
) -> Tuple[np.ndarray, Dict[str, object]]:
    ph, pw = geom.ph, geom.pw
    _, _, _, p = compute_season_blend(cycle_phase)
    night_w, twilight_w, tod_label = compute_day_night_weights(day_phase)
    day_w = 1.0 - night_w

    # Ambient light multiplier for non-emissive terrain/tree/bunny at night (moonlit blue-silver)
    ambient_mul = np.array(
        [
            1.0 - 0.66 * night_w,
            1.0 - 0.58 * night_w,
            1.0 - 0.40 * night_w,
        ],
        dtype=np.float32,
    )

    buf = np.zeros((ph, pw, 3), dtype=np.float32)
    h_row = geom.horizon_row

    # ------------------------------------------------------------------
    # 1. Sky Gradient (Day -> Dusk/Dawn -> Starry Night) + Aurora + Sun/Moon + Birds
    # ------------------------------------------------------------------
    sky_y = geom.y_grid[:h_row, :] / max(geom.horizon_y, 1e-4)
    sky_x = geom.x_grid[:h_row, :]
    mid_split = 0.50

    top_t = np.clip(sky_y / mid_split, 0.0, 1.0)[:, :, None]
    bot_t = np.clip((sky_y - mid_split) / (1.0 - mid_split), 0.0, 1.0)[:, :, None]

    # Blend season sky with deep starry night sky
    night_top = np.array([0.02, 0.04, 0.11], dtype=np.float32)
    night_mid = np.array([0.06, 0.10, 0.22], dtype=np.float32)
    night_hor = np.array([0.12, 0.18, 0.32], dtype=np.float32)

    sky_top_col = p["sky_top"] * day_w + night_top * night_w
    sky_mid_col = p["sky_mid"] * day_w + night_mid * night_w
    sky_hor_col = p["sky_horizon"] * day_w + night_hor * night_w

    # Warm dusk/dawn glow along horizon & mid sky
    if twilight_w > 0.02:
        dusk_mid = np.array([0.64, 0.34, 0.48], dtype=np.float32)
        dusk_hor = np.array([0.96, 0.54, 0.36], dtype=np.float32)
        sky_mid_col = sky_mid_col * (1.0 - 0.55 * twilight_w) + dusk_mid * (0.55 * twilight_w)
        sky_hor_col = sky_hor_col * (1.0 - 0.72 * twilight_w) + dusk_hor * (0.72 * twilight_w)

    upper_sky = sky_top_col[None, None, :] * (1.0 - top_t) + sky_mid_col[None, None, :] * top_t
    lower_sky = sky_mid_col[None, None, :] * (1.0 - bot_t) + sky_hor_col[None, None, :] * bot_t
    sky_rgb = np.where((sky_y < mid_split)[:, :, None], upper_sky, lower_sky)

    # Clouds (lit during day, tinted warm at twilight, faint dark wisps at night)
    cloud_n = (
        0.55 * np.sin(sky_x * 8.0 + t * 0.12 + np.sin(sky_y * 6.0) * 1.3)
        + 0.30 * np.sin(sky_x * 19.0 - t * 0.08 + sky_y * 12.0)
        + 0.15 * np.cos(sky_x * 33.0 + t * 0.16)
    )
    cloud_band = np.clip((cloud_n - 0.15) * 1.4, 0.0, 1.0) * np.exp(
        -((sky_y - 0.40) / 0.40) ** 2
    )
    cloud_col = p["cloud_color"] * day_w + np.array([0.16, 0.22, 0.36], dtype=np.float32) * night_w
    if twilight_w > 0.02:
        cloud_col = cloud_col * (1.0 - 0.65 * twilight_w) + np.array([1.0, 0.64, 0.46], dtype=np.float32) * (0.65 * twilight_w)
    cloud_alpha = (cloud_band * float(p["cloud_strength"]) * (0.35 + 0.65 * day_w))[:, :, None]
    sky_rgb = sky_rgb * (1.0 - cloud_alpha) + cloud_col[None, None, :] * cloud_alpha

    # Twinkling Night Stars
    active_stars = 0
    if night_w > 0.12:
        star_twinkle = 0.55 + 0.45 * np.sin(t * particles.st_speed + particles.st_phase)
        stx = np.round(particles.st_x * (pw - 1)).astype(np.int32)
        sty = np.round(particles.st_y * (ph - 1)).astype(np.int32)
        ok_st = (stx >= 0) & (stx < pw) & (sty >= 0) & (sty < h_row)
        stx, sty = stx[ok_st], sty[ok_st]
        active_stars = int(len(stx))
        st_b = (star_twinkle[ok_st] * night_w)[:, None]
        tints = particles.st_tint[ok_st][:, None]
        cool_s = np.array([0.78, 0.88, 1.00], dtype=np.float32)[None, :]
        warm_s = np.array([1.00, 0.94, 0.78], dtype=np.float32)[None, :]
        s_col = cool_s * (1.0 - tints) + warm_s * tints
        sky_rgb[sty, stx] = np.clip(sky_rgb[sty, stx] + s_col * st_b * 0.90, 0.0, 1.0)

    # Winter Night Aurora Borealis (curtains rippling across sky + reflected in lake!)
    aurora_str = float(p["aurora_weight"]) * night_w
    if aurora_str > 0.04:
        # Sweeping curtain wave across upper sky
        ribbon_y = (
            0.34
            + 0.12 * np.sin(sky_x * 6.5 + t * 0.45)
            + 0.06 * np.cos(sky_x * 13.0 - t * 0.32)
        )
        curtain_env = np.exp(-(((sky_y - ribbon_y) / 0.24) ** 2))
        rays = (0.45 + 0.55 * np.sin(sky_x * 38.0 + t * 1.15 + np.sin(sky_y * 6.0) * 1.8) ** 2)
        shimmer = np.clip(curtain_env * rays * aurora_str * 0.85, 0.0, 1.0)
        height_blend = np.clip((ribbon_y - sky_y + 0.15) / 0.40, 0.0, 1.0)

        aur_green = np.array([0.14, 0.96, 0.56], dtype=np.float32)[None, None, :]
        aur_cyan = np.array([0.16, 0.84, 0.94], dtype=np.float32)[None, None, :]
        aur_violet = np.array([0.66, 0.26, 0.94], dtype=np.float32)[None, None, :]
        aur_col = np.where(
            height_blend[:, :, None] < 0.5,
            aur_green * (1.0 - height_blend[:, :, None] * 2.0) + aur_cyan * (height_blend[:, :, None] * 2.0),
            aur_cyan * (2.0 - height_blend[:, :, None] * 2.0) + aur_violet * (height_blend[:, :, None] * 2.0 - 1.0),
        )
        sky_rgb = np.clip(sky_rgb + aur_col * shimmer[:, :, None] * 0.72, 0.0, 1.0)

    # Random Shooting Stars at Night
    if night_w > 0.20:
        for m in particles.meteors:
            if m["active"] > 0.5:
                fade = math.sin(math.pi * min(1.0, m["life"] / max(m["max_life"], 0.1)))
                tail_steps = 8
                for k in range(tail_steps):
                    frac = k / float(tail_steps)
                    mx = m["x"] - m["vx"] * 0.09 * frac
                    my = m["y"] - m["vy"] * 0.09 * frac
                    ix = int(round(mx * (pw - 1)))
                    iy = int(round(my * (ph - 1)))
                    if 0 <= ix < pw and 0 <= iy < h_row:
                        w_m = (1.0 - frac) ** 1.4 * fade * night_w
                        sky_rgb[iy, ix] = np.clip(
                            sky_rgb[iy, ix] + np.array([0.85, 0.95, 1.00], dtype=np.float32) * w_m,
                            0.0,
                            1.0,
                        )

    # Daytime Sun Disc + Halo (fades out at dusk/night)
    sx, sy = p["sun_pos"]
    # Gently dip sun slightly toward horizon during dusk/dawn
    sun_y_eff = sy + 0.10 * twilight_w + 0.22 * night_w
    if day_w > 0.04 or twilight_w > 0.04:
        sdx = (sky_x - sx) * geom.aspect
        sdy = sky_y * geom.horizon_y - sun_y_eff
        sdist = np.hypot(sdx, sdy)
        sun_disc = np.exp(-((sdist / 0.028) ** 2))
        sun_halo = np.exp(-((sdist / 0.14) ** 2)) * 0.42
        sun_vis = max(day_w, twilight_w * 0.65) * (1.0 - night_w * 0.9)
        sun_c = p["sun_color"] * (1.0 - 0.35 * twilight_w) + np.array([1.0, 0.55, 0.25], dtype=np.float32) * (0.35 * twilight_w)
        sky_rgb = np.clip(
            sky_rgb + sun_c[None, None, :] * ((sun_disc * 0.95 + sun_halo) * sun_vis)[:, :, None],
            0.0,
            1.0,
        )

    # Nighttime Glowing Crescent Moon + Halo
    moon_x, moon_y = 0.26, 0.13
    if night_w > 0.10:
        mdx = (sky_x - moon_x) * geom.aspect
        mdy = sky_y * geom.horizon_y - moon_y
        mdist = np.hypot(mdx, mdy)
        moon_disc = (mdist <= 0.028).astype(np.float32)
        # Carve soft crescent bite
        bite_d = np.hypot((sky_x - (moon_x + 0.011 / geom.aspect)) * geom.aspect, sky_y * geom.horizon_y - (moon_y - 0.005))
        crescent = np.clip(moon_disc - (bite_d <= 0.023).astype(np.float32), 0.0, 1.0)
        moon_halo = np.exp(-((mdist / 0.11) ** 2)) * 0.28
        moon_col = np.array([0.94, 0.96, 1.00], dtype=np.float32)[None, None, :]
        sky_rgb = np.clip(
            sky_rgb + moon_col * ((crescent * 0.95 + moon_halo) * night_w)[:, :, None],
            0.0,
            1.0,
        )

    # Daytime Flying Birds (visible during Day, fading at Dusk)
    active_birds = 0
    if day_w > 0.22:
        bird_col = np.array([0.12, 0.15, 0.20], dtype=np.float32) * (0.75 + 0.25 * day_w)
        for bi in range(particles.n_birds):
            bx_n = float(particles.bd_x[bi])
            by_n = float(particles.bd_y[bi])
            if 0.02 <= bx_n <= 0.96 and 0.04 <= by_n <= 0.38:
                ix = int(round(bx_n * (pw - 1)))
                iy = int(round(by_n * (ph - 1)))
                flap = int(round(math.sin(t * 7.5 + float(particles.bd_phase[bi]))))
                active_birds += 1
                for dx, dy in ((0, 0), (-1, -flap), (1, -flap)):
                    px_b, py_b = ix + dx, iy + dy
                    if 0 <= px_b < pw and 0 <= py_b < h_row:
                        sky_rgb[py_b, px_b] = sky_rgb[py_b, px_b] * (1.0 - day_w) + bird_col * day_w

    buf[:h_row, :] = sky_rgb

    # ------------------------------------------------------------------
    # 2. Distant Shoreline & Treeline Silhouette
    # ------------------------------------------------------------------
    shore_sub = geom.shore_mask[:h_row, :]
    fol_sub = geom.shore_foliage_mask[:h_row, :]
    shore_col = (p["shore_color"] * ambient_mul) * 0.82 + sky_hor_col * 0.18
    fol_col = (p["shore_foliage"] * ambient_mul) * 0.85 + sky_hor_col * 0.15
    fol_var = (0.86 + 0.28 * np.sin(sky_x * 85.0) * np.cos(sky_y * 42.0))[:, :, None]

    buf[:h_row, :] = np.where(shore_sub[:, :, None], shore_col[None, None, :], buf[:h_row, :])
    buf[:h_row, :] = np.where(
        fol_sub[:, :, None], fol_col[None, None, :] * fol_var, buf[:h_row, :]
    )

    # ------------------------------------------------------------------
    # 3. Shimmering Lake Water (Day Sun & Night Moon/Stars/Aurora Reflections)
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

    refl_tint = p["water_reflect_tint"] * day_w + np.array([0.82, 0.88, 0.98], dtype=np.float32) * night_w
    reflected = buf[src_iy, src_ix] * refl_tint[None, None, :]
    water_base = (
        p["water_shallow"][None, None, :] * (1.0 - w_depth[:, :, None])
        + p["water_deep"][None, None, :] * w_depth[:, :, None]
    ) * ambient_mul[None, None, :]
    # Reflections remain vivid at both Day and Night!
    refl_base_str = float(p["reflect_strength"]) * (1.0 - 0.1 * night_w) + 0.72 * night_w
    fresnel = (refl_base_str * (0.85 - 0.42 * w_depth))[:, :, None]
    water_rgb = water_base * (1.0 - fresnel) + reflected * fresnel

    # Sun reflection path in Day, Moon reflection path at Night
    glare_cx = sx * day_w + moon_x * night_w
    sun_glare_x = np.exp(-(((wx - glare_cx) / 0.14) ** 2))
    sun_glare_y = np.exp(-(((w_depth - 0.50) / 0.36) ** 2))
    wave_bars = 0.55 + 0.45 * np.sin(wy * 115.0 - t * 3.2 + wx * 10.0)
    glare_col = p["sparkle_color"] * day_w + np.array([0.88, 0.93, 1.00], dtype=np.float32) * night_w
    glare_strength = (0.12 + 0.38 * max(float(p["sparkle_weight"]), 0.75 * night_w)) * sun_glare_x * sun_glare_y * wave_bars
    water_rgb += glare_col[None, None, :] * glare_strength[:, :, None]

    xmas_w = float(p["christmas_weight"])
    if xmas_w > 0.04:
        xmas_refl_x = np.exp(-(((wx - 0.62) / 0.14) ** 2))
        xmas_refl_y = np.exp(-(((w_depth - 0.65) / 0.30) ** 2))
        warm_wave = 0.5 + 0.5 * np.sin(wy * 95.0 - t * 2.8 + wx * 18.0)
        warm_col = np.array([1.00, 0.72, 0.32], dtype=np.float32)[None, None, :]
        # Christmas reflection shines even brighter at night
        water_rgb += warm_col * ((xmas_refl_x * xmas_refl_y * warm_wave * xmas_w * (0.20 + 0.22 * night_w))[:, :, None])

    crest = np.clip(np.sin(wy * 120.0 - t * 3.3 + wx * 13.0), 0.0, 1.0) ** 4
    water_rgb += (
        glare_col[None, None, :]
        * (crest * (0.04 + 0.07 * max(float(p["sparkle_weight"]), 0.6 * night_w)))[:, :, None]
    )
    buf[h_row:, :] = water_rgb

    # Active Sparkles on Water Surface (Sun sparkles by day, Moonlight sparkles by night)
    sparkle_weight = max(float(p["sparkle_weight"]), 0.55 * night_w)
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
                buf[spy, spx] * 0.25 + glare_col[None, :] * bright, 0.0, 1.0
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

    total_shadow = np.clip(geom.pine_shadow * 0.72, 0.0, 0.75)

    dapple_amt = float(p["dapple_strength"]) * day_w
    if dapple_amt > 0.01:
        swaying_dapple = np.clip(
            geom.dapple_field + 0.14 * np.sin(t * 1.2 + geom.x_grid * 9.0), 0.0, 1.0
        )
        sun_holes = (swaying_dapple > 0.64).astype(np.float32) * (
            (swaying_dapple - 0.64) / 0.36
        )
        total_shadow = np.clip(total_shadow - sun_holes * dapple_amt * 0.45, 0.0, 0.75)

    bank_rgb = (
        bank_rgb * (1.0 - total_shadow[:, :, None])
        + p["bank_shadow"][None, None, :] * (total_shadow[:, :, None] * 0.85)
    )

    fallen_amt = float(p["fallen_leaves"])
    if fallen_amt > 0.02:
        leaf_speck = (geom.bank_noise_b > 0.76) & (geom.bank_noise_a > 0.35)
        leaf_col_a = np.array([0.88, 0.32, 0.12], dtype=np.float32)[None, None, :]
        leaf_col_b = np.array([0.96, 0.68, 0.18], dtype=np.float32)[None, None, :]
        fallen_col = np.where((geom.bank_noise_a > 0.62)[:, :, None], leaf_col_a, leaf_col_b)
        alpha_f = (leaf_speck.astype(np.float32) * fallen_amt * 0.85)[:, :, None]
        bank_rgb = bank_rgb * (1.0 - alpha_f) + fallen_col * alpha_f

    bank_rgb = bank_rgb * ambient_mul[None, None, :]

    snow_cov = float(p["snow_cover"])
    if snow_cov > 0.01:
        snow_shade = np.clip(
            0.84 + 0.16 * np.sin(geom.x_grid * 12.0 + b_depth * 3.5), 0.0, 1.0
        )
        snow_rgb = (
            p["bank_base"][None, None, :] * (1.0 - snow_shade[:, :, None])
            + p["bank_highlight"][None, None, :] * snow_shade[:, :, None]
        )
        w_shadow = np.clip(geom.pine_shadow * 0.40, 0.0, 0.45)
        snow_rgb = (
            snow_rgb * (1.0 - w_shadow[:, :, None])
            + p["bank_shadow"][None, None, :] * w_shadow[:, :, None]
        ) * ambient_mul[None, None, :]

        if xmas_w > 0.04:
            pool_d = np.hypot((geom.x_grid - geom.tree_cx) * geom.aspect, (geom.y_grid - 0.78) * 1.8)
            pool_glow = np.exp(-((pool_d / 0.18) ** 2)) * ((0.26 + 0.22 * night_w) * xmas_w)
            snow_rgb = np.clip(
                snow_rgb + np.array([1.0, 0.82, 0.42], dtype=np.float32)[None, None, :] * pool_glow[:, :, None],
                0.0,
                1.0,
            )
        bank_rgb = bank_rgb * (1.0 - snow_cov) + snow_rgb * snow_cov

    buf[b_mask] = np.clip(bank_rgb[b_mask], 0.0, 1.0)

    shore_edge = (np.abs(geom.y_grid - geom.bank_top_y) < (1.2 / ph)) & (geom.x_grid < 0.66)
    buf[shore_edge] = np.clip(buf[shore_edge] * 0.65 + (p["bank_highlight"] * ambient_mul) * 0.42, 0.0, 1.0)

    _draw_ground_details(buf, geom, p, ambient_mul)

    # ------------------------------------------------------------------
    # 5. Daytime Volumetric Sunbeams
    # ------------------------------------------------------------------
    sb_strength = float(p["sunbeam_strength"]) * day_w
    if sb_strength > 0.01:
        fdx = (geom.x_grid - sx) * geom.aspect
        fdy = geom.y_grid - sun_y_eff
        fdist = np.hypot(fdx, fdy)
        beam_axis = (fdx * 0.78 - fdy * 0.62) * 14.0
        ray = (
            0.55 * (np.sin(beam_axis + t * 0.22) * 0.5 + 0.5) ** 2.4
            + 0.45 * (np.sin(beam_axis * 1.7 - 0.8 + t * 0.14) * 0.5 + 0.5) ** 3.0
        )
        beam_mask = (
            np.exp(-((geom.x_grid - 0.36) / 0.30) ** 2)
            * np.clip(1.15 - fdist * 0.75, 0.0, 1.0)
            * (geom.y_grid < 0.86)
        )
        buf += p["sun_color"][None, None, :] * (
            (ray * beam_mask * sb_strength * 0.55)[:, :, None]
        )
        np.clip(buf, 0.0, 1.0, out=buf)

    # ------------------------------------------------------------------
    # 6. Bunny & Rabbit Hole on Foreground Meadow
    # ------------------------------------------------------------------
    bunny_status = _draw_bunny_and_hole(
        buf, geom, t, float(p["winter_burrow"]), snow_cov, ambient_mul
    )

    # ------------------------------------------------------------------
    # 7. Pine Tree Trunk & Layered Evergreen Needles
    # ------------------------------------------------------------------
    bark_rgb = (
        p["trunk_dark"][None, None, :] * (1.0 - geom.bark_shade[:, :, None])
        + p["trunk_light"][None, None, :] * geom.bark_shade[:, :, None]
    ) * ambient_mul[None, None, :]
    buf[geom.wood_mask] = bark_rgb[geom.wood_mask]

    pine_rgb = (
        p["pine_dark"][None, None, :] * (1.0 - geom.pine_shade[:, :, None])
        + p["pine_mid"][None, None, :] * geom.pine_shade[:, :, None]
    )
    tip_s = float(p["pine_tip_strength"])
    if tip_s > 0.02:
        pine_rgb = np.where(
            geom.pine_tip_mask[:, :, None],
            pine_rgb * (1.0 - tip_s * 0.65) + p["pine_tip"][None, None, :] * (tip_s * 0.65),
            pine_rgb,
        )
    pine_rgb = pine_rgb * ambient_mul[None, None, :]
    if snow_cov > 0.04:
        snow_needle_col = (np.array([0.93, 0.96, 1.00], dtype=np.float32) * ambient_mul)[None, None, :]
        pine_rgb = np.where(
            geom.pine_snow_mask[:, :, None],
            pine_rgb * (1.0 - 0.82 * snow_cov) + snow_needle_col * (0.82 * snow_cov),
            pine_rgb,
        )

    buf[geom.pine_mask] = pine_rgb[geom.pine_mask]

    # ------------------------------------------------------------------
    # 8. Christmas Tree Lights, Star & Gifts (Emissive lights pop at Night!)
    # ------------------------------------------------------------------
    active_lights = 0
    if xmas_w > 0.03:
        gx = np.round(geom.garland_x * (pw - 1)).astype(np.int32)
        gy = np.round(geom.garland_y * (ph - 1)).astype(np.int32)
        g_ok = (gx >= 0) & (gx < pw) & (gy >= 0) & (gy < ph)
        gx, gy = gx[g_ok], gy[g_ok]
        tinsel_col = np.array([0.88, 0.76, 0.34], dtype=np.float32) * (0.55 + 0.45 * day_w)
        buf[gy, gx] = buf[gy, gx] * (1.0 - 0.55 * xmas_w) + tinsel_col * (0.55 * xmas_w)

        pulse = 0.5 + 0.5 * np.sin(t * geom.bulb_speed + geom.bulb_phase)
        lit_mask = pulse > 0.22
        if np.any(lit_mask):
            bx = np.round(geom.bulb_x[lit_mask] * (pw - 1)).astype(np.int32)
            by = np.round(geom.bulb_y[lit_mask] * (ph - 1)).astype(np.int32)
            b_ok = (bx >= 1) & (bx < pw - 1) & (by >= 1) & (by < ph - 1)
            bx, by = bx[b_ok], by[b_ok]
            active_lights = int(len(bx))
            b_cols = CHRISTMAS_BULB_COLORS[geom.bulb_cidx[lit_mask][b_ok]]
            b_amp = (0.45 + 0.55 * pulse[lit_mask][b_ok])[:, None] * xmas_w

            halo = b_cols * b_amp * (0.36 + 0.18 * night_w)
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                buf[by + dy, bx + dx] = np.clip(buf[by + dy, bx + dx] + halo, 0.0, 1.0)
            buf[by, bx] = np.clip(
                buf[by, bx] * (1.0 - xmas_w) + (b_cols * (0.6 + 0.4 * b_amp) + 0.15) * xmas_w,
                0.0,
                1.0,
            )

        st_x, st_y = geom.star_pos
        sdx_s = (geom.x_grid - st_x) * geom.aspect
        sdy_s = geom.y_grid - st_y
        s_dist = np.hypot(sdx_s, sdy_s)
        star_glow = np.exp(-((s_dist / 0.038) ** 2)) * (0.70 + 0.20 * night_w)
        cross_ray = (
            np.exp(-((np.abs(sdx_s) / 0.006) ** 2)) * np.exp(-((np.abs(sdy_s) / 0.034) ** 2))
            + np.exp(-((np.abs(sdy_s) / 0.006) ** 2)) * np.exp(-((np.abs(sdx_s) / 0.034) ** 2))
        )
        star_twinkle = 0.85 + 0.15 * math.sin(t * 4.2)
        star_intensity = np.clip((star_glow + cross_ray * 0.95) * xmas_w * star_twinkle, 0.0, 1.0)
        star_col = np.array([1.00, 0.92, 0.42], dtype=np.float32)[None, None, :]
        buf = np.clip(buf + star_col * star_intensity[:, :, None], 0.0, 1.0)

        for x0, y0, x1, y1, bcol, rcol in geom.gifts:
            ix0 = max(0, int(round(x0 * (pw - 1))))
            ix1 = min(pw - 1, int(round(x1 * (pw - 1))))
            iy0 = max(0, int(round(y0 * (ph - 1))))
            iy1 = min(ph - 1, int(round(y1 * (ph - 1))))
            if ix1 > ix0 and iy1 > iy0:
                gift_lit = 0.60 + 0.40 * day_w
                if iy1 < ph:
                    buf[iy1 : iy1 + 1, ix0:ix1] *= 1.0 - 0.35 * xmas_w
                buf[iy0:iy1, ix0:ix1] = (
                    buf[iy0:iy1, ix0:ix1] * (1.0 - xmas_w) + (bcol * gift_lit) * xmas_w
                )
                mid_x = (ix0 + ix1) // 2
                mid_y = (iy0 + iy1) // 2
                buf[iy0:iy1, mid_x : mid_x + 1] = (
                    buf[iy0:iy1, mid_x : mid_x + 1] * (1.0 - xmas_w) + (rcol * gift_lit) * xmas_w
                )
                buf[mid_y : mid_y + 1, ix0:ix1] = (
                    buf[mid_y : mid_y + 1, ix0:ix1] * (1.0 - xmas_w) + (rcol * gift_lit) * xmas_w
                )
                if iy0 >= 1:
                    bx_l = max(0, mid_x - 1)
                    bx_r = min(pw, mid_x + 2)
                    buf[iy0 - 1 : iy0, bx_l:bx_r] = (
                        buf[iy0 - 1 : iy0, bx_l:bx_r] * (1.0 - xmas_w) + (rcol * gift_lit) * xmas_w
                    )

    # ------------------------------------------------------------------
    # 9. Seasonal Weather Particles (Fireflies glow brighter at Dusk/Night!)
    # ------------------------------------------------------------------
    active_weather = 0

    ff_w = float(p["firefly_weight"]) * (0.65 + 0.55 * night_w + 0.25 * twilight_w)
    if ff_w > 0.04:
        pulse = 0.5 + 0.5 * np.sin(t * 3.4 + particles.ff_phase)
        vis = pulse > (1.0 - min(0.95, 0.80 * ff_w))
        if np.any(vis):
            fx = np.round(particles.ff_x[vis] * (pw - 1)).astype(np.int32)
            fy = np.round(particles.ff_y[vis] * (ph - 1)).astype(np.int32)
            ok = (fx >= 0) & (fx < pw) & (fy >= 0) & (fy < ph)
            fx, fy = fx[ok], fy[ok]
            active_weather += int(len(fx))
            glow = (0.60 + 0.40 * pulse[vis][ok])[:, None]
            ff_col = np.array([1.0, 0.96, 0.45], dtype=np.float32)[None, :]
            buf[fy, fx] = np.clip(buf[fy, fx] * 0.15 + ff_col * glow, 0.0, 1.0)

    lf_w = float(p["autumn_leaf_weight"])
    if lf_w > 0.04:
        count = max(1, int(round(particles.n_leaves * lf_w)))
        lx_p = np.round(particles.lf_x[:count] * (pw - 1)).astype(np.int32)
        ly_p = np.round(particles.lf_y[:count] * (ph - 1)).astype(np.int32)
        ok = (lx_p >= 0) & (lx_p < pw) & (ly_p >= 0) & (ly_p < ph)
        lx_p, ly_p = lx_p[ok], ly_p[ok]
        tints = particles.lf_tint[:count][ok][:, None]
        active_weather += int(len(lx_p))
        col_a = np.array([0.96, 0.48, 0.12], dtype=np.float32)[None, :] * ambient_mul[None, :]
        col_b = np.array([0.86, 0.18, 0.12], dtype=np.float32)[None, :] * ambient_mul[None, :]
        col_c = np.array([1.00, 0.78, 0.20], dtype=np.float32)[None, :] * ambient_mul[None, :]
        l_col = np.where(
            tints < 0.5,
            col_a * (1.0 - tints * 2) + col_b * (tints * 2),
            col_b * (2.0 - tints * 2) + col_c * (tints * 2 - 1.0),
        )
        buf[ly_p, lx_p] = l_col

    sn_w = float(p["snow_weight"])
    if sn_w > 0.04:
        n_bg = max(1, int(round(particles.n_snow_bg * sn_w)))
        bx_s = np.round(particles.sb_x[:n_bg] * (pw - 1)).astype(np.int32)
        by_s = np.round(particles.sb_y[:n_bg] * (ph - 1)).astype(np.int32)
        ok_b = (bx_s >= 0) & (bx_s < pw) & (by_s >= 0) & (by_s < ph)
        bx_s, by_s = bx_s[ok_b], by_s[ok_b]
        active_weather += int(len(bx_s))
        snow_bg_col = np.array([0.90, 0.94, 1.00], dtype=np.float32) * (0.72 + 0.28 * day_w)
        buf[by_s, bx_s] = np.clip(buf[by_s, bx_s] * 0.25 + snow_bg_col * 0.75, 0.0, 1.0)

        n_fg = max(1, int(round(particles.n_snow_fg * sn_w)))
        fx_s = np.round(particles.sf_x[:n_fg] * (pw - 2)).astype(np.int32)
        fy_s = np.round(particles.sf_y[:n_fg] * (ph - 2)).astype(np.int32)
        ok_f = (fx_s >= 0) & (fx_s < pw - 1) & (fy_s >= 0) & (fy_s < ph - 1)
        fx_s, fy_s = fx_s[ok_f], fy_s[ok_f]
        active_weather += int(len(fx_s))
        snow_fg_col = np.array([1.00, 1.00, 1.00], dtype=np.float32) * (0.78 + 0.22 * day_w)
        buf[fy_s, fx_s] = snow_fg_col
        buf[fy_s, fx_s + 1] = snow_fg_col
        buf[fy_s + 1, fx_s] = snow_fg_col
        buf[fy_s + 1, fx_s + 1] = snow_fg_col

    pt_w = float(p["petal_weight"])
    if pt_w > 0.04:
        count = max(1, int(round(particles.n_petals * pt_w)))
        px_p = np.round(particles.pt_x[:count] * (pw - 1)).astype(np.int32)
        py_p = np.round(particles.pt_y[:count] * (ph - 1)).astype(np.int32)
        ok = (px_p >= 0) & (px_p < pw) & (py_p >= 0) & (py_p < ph)
        px_p, py_p = px_p[ok], py_p[ok]
        pt_t = particles.pt_tint[:count][ok][:, None]
        active_weather += int(len(px_p))
        pink = np.array([1.00, 0.72, 0.86], dtype=np.float32)[None, :] * (0.72 + 0.28 * day_w)
        white = np.array([1.00, 0.95, 0.98], dtype=np.float32)[None, :] * (0.72 + 0.28 * day_w)
        buf[py_p, px_p] = pink * (1.0 - pt_t) + white * pt_t

    np.clip(buf, 0.0, 1.0, out=buf)

    meta: Dict[str, object] = {
        "sparkles": active_sparkles,
        "weather_particles": active_weather,
        "lights": active_lights,
        "birds": active_birds,
        "stars": active_stars,
        "aurora": float(aurora_str),
        "tod": tod_label,
        "bunny_status": bunny_status,
    }
    return buf, meta


def encode_frame_halfblock(buf: np.ndarray, quant_step: int = 12) -> str:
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
    meta: Dict[str, object],
    fps: float,
    paused: bool,
    auto_cycle: bool,
    auto_day_night: bool,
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
        flags.append("SLOCK")
    if not auto_day_night:
        flags.append("TLOCK")
    flag_str = f" [{','.join(flags)}]" if flags else ""

    lights = int(meta["lights"])
    aurora = float(meta["aurora"])
    extras = []
    if lights > 0:
        extras.append(f"Lights:{lights:2d}")
    if aurora > 0.2:
        extras.append("Aurora")
    extra_str = f" | {' '.join(extras)}" if extras else ""

    left = (
        f" Pine: {season_label} ({meta['tod']}){flag_str} | "
        f"Sparkles: {int(meta['sparkles']):2d} | {particle_name}: {int(meta['weather_particles']):2d}"
        f"{extra_str} | Bunny: {meta['bunny_status']} | FPS: {fps:4.1f}"
    )
    right = f"[1-4] Season [N] Day/Night [D] Cycle [M] {style} [Space] Pause [C] Auto [Q] Quit "
    short_right = "[1-4] [N] Day/Night [D] Cycle [M] [Space] [C] [Q] "

    if len(left) + len(right) + 1 <= pw:
        line = left + (" " * (pw - len(left) - len(right))) + right
    elif len(left) + len(short_right) + 1 <= pw:
        line = left + (" " * (pw - len(left) - len(short_right))) + short_right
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
    halfblock = style == "block"
    pixel_h = ph * 2 if halfblock else ph
    geom = SceneGeometry(pixel_h, pw, halfblock=halfblock)
    particles = ParticleSystem()
    t0 = time.perf_counter()

    for i in range(frames):
        cycle_phase = (i / max(frames, 1)) * 4.0
        day_phase = (i / max(frames, 1)) * 2.0  # 2 full day/night loops across the year
        night_w, _, _ = compute_day_night_weights(day_phase)
        t = i * (1.0 / 30.0)
        particles.step(1.0 / 30.0, t, night_w)
        buf, meta = render_frame(geom, particles, t, cycle_phase, day_phase)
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
            meta,
            30.0,
            paused=False,
            auto_cycle=True,
            auto_day_night=True,
            style=style,
        )

    feature_particles = ParticleSystem()
    day_buf, day_meta = render_frame(geom, feature_particles, 0.0, 0.0, 0.0)
    assert int(day_meta["birds"]) > 0, "Daytime birds were not rendered"

    night_buf, night_meta = render_frame(geom, feature_particles, 0.0, 0.0, 0.5)
    assert int(night_meta["stars"]) > 0, "Night stars were not rendered"
    assert not np.array_equal(
        day_buf[geom.horizon_row :], night_buf[geom.horizon_row :]
    ), "Day and night lake reflections did not differ"

    _, winter_night_meta = render_frame(geom, feature_particles, 0.0, 2.0, 0.5)
    assert float(winter_night_meta["aurora"]) > 0.9, "Winter night aurora was not enabled"

    clear_particles = ParticleSystem()
    feature_particles = ParticleSystem()
    feature_particles.meteors[0]["cooldown"] = 0.0
    feature_particles.step(0.01, 0.01, 1.0)
    clear_particles.step(0.01, 0.01, 1.0)
    assert feature_particles.meteors[0]["active"] > 0.5, "Shooting star did not spawn at night"
    feature_particles.step(0.1, 0.11, 1.0)
    clear_particles.step(0.1, 0.11, 1.0)
    meteor_buf, _ = render_frame(geom, feature_particles, 0.11, 2.0, 0.5)
    clear_buf, _ = render_frame(geom, clear_particles, 0.11, 2.0, 0.5)
    assert not np.array_equal(
        meteor_buf[: geom.horizon_row], clear_buf[: geom.horizon_row]
    ), "Shooting star was not rendered"

    elapsed = time.perf_counter() - t0
    gen_fps = frames / max(elapsed, 1e-6)
    print(
        f"Headless test (pine/{style}) PASSED: {frames} frames at {pw}x{pixel_h} "
        f"in {elapsed:.3f}s ({gen_fps:.1f} FPS equivalent)."
    )
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Procedural TrueColor lakeside pine & Christmas tree animation with day/night cycle."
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
        "--day-seconds",
        type=float,
        default=28.0,
        help="Full Day->Dusk->Night->Dawn loop duration in seconds (default: 28)",
    )
    parser.add_argument(
        "--season",
        type=str,
        choices=["summer", "autumn", "winter", "spring"],
        default=None,
        help="Start in a specific season (locks auto-cycle unless C is pressed)",
    )
    parser.add_argument(
        "--time",
        type=str,
        choices=["auto", "day", "night"],
        default="auto",
        help="Start in auto day/night cycle, locked day, or locked night (default: auto)",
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
        help="Run N headless frames across all seasons and day/night phases",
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

    if args.time == "day":
        day_phase = 0.0
        auto_day_night = False
    elif args.time == "night":
        day_phase = 0.5
        auto_day_night = False
    else:
        day_phase = 0.0
        auto_day_night = True

    paused = False
    target_phase = cycle_phase
    gliding = False

    target_day = day_phase
    gliding_day = False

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
                    elif k == "d":
                        auto_day_night = not auto_day_night
                        gliding_day = False
                    elif k == "n":
                        # Toggle smoothly between Day (0.0) and Night (0.5)
                        night_now, _, _ = compute_day_night_weights(day_phase)
                        target_day = 0.0 if night_now >= 0.5 else 0.5
                        auto_day_night = False
                        gliding_day = True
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

                night_w, _, _ = compute_day_night_weights(day_phase)
                if not paused:
                    sim_t += real_dt
                    particles.step(real_dt, sim_t, night_w)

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

                    if gliding_day:
                        ddiff = target_day - day_phase
                        if ddiff > 0.5:
                            ddiff -= 1.0
                        elif ddiff < -0.5:
                            ddiff += 1.0
                        if abs(ddiff) < 0.01:
                            day_phase = target_day
                            gliding_day = False
                        else:
                            day_phase = (day_phase + ddiff * min(1.0, real_dt * 3.5)) % 1.0
                    elif auto_day_night:
                        day_phase = (
                            day_phase + real_dt / max(args.day_seconds, 4.0)
                        ) % 1.0

                buf, meta = render_frame(geom, particles, sim_t, cycle_phase, day_phase)
                frame_str = (
                    encode_frame_halfblock(buf)
                    if halfblock
                    else encode_frame_typo(buf, ramp=ramp)
                )
                hud_str = format_hud(
                    pw=pw,
                    cycle_phase=cycle_phase,
                    meta=meta,
                    fps=fps_ema,
                    paused=paused,
                    auto_cycle=auto_cycle,
                    auto_day_night=auto_day_night,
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
