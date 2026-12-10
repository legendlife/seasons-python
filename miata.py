#!/usr/bin/env python3
"""A procedural, seasonal, TrueColor terminal drive in a first-generation Miata."""

from __future__ import annotations

import argparse
import ctypes
import math
import os
import shutil
import sys
import time
from typing import Optional, Sequence

import numpy as np

SEASONS = ("Summer", "Autumn", "Winter", "Spring")
UNICODE_RAMP = " ·.:-=+*#%@"
ASCII_RAMP = " .:-=+*#%@"
DAY_SECONDS = 28.0
SEASON_SECONDS = 52.0


def _mix(a: Sequence[float], b: Sequence[float], amount: float) -> tuple[float, ...]:
    t = min(1.0, max(0.0, amount))
    return tuple(x + (y - x) * t for x, y in zip(a, b))


def _smoothstep(value: float) -> float:
    t = min(1.0, max(0.0, value))
    return t * t * (3.0 - 2.0 * t)


def _season_color(season: float, colors: Sequence[Sequence[float]]) -> tuple[float, ...]:
    position = season % 4.0
    index = int(position)
    return _mix(colors[index], colors[(index + 1) % 4], _smoothstep(position - index))


def _ellipse(
    image: np.ndarray,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    color: Sequence[float],
) -> None:
    height, width, _ = image.shape
    if rx <= 0 or ry <= 0:
        return
    y0 = max(0, math.ceil(cy - ry))
    y1 = min(height, math.floor(cy + ry) + 1)
    for y in range(y0, y1):
        relative_y = (y - cy) / ry
        span = rx * math.sqrt(max(0.0, 1.0 - relative_y * relative_y))
        x0 = max(0, math.ceil(cx - span))
        x1 = min(width, math.floor(cx + span) + 1)
        if x0 < x1:
            image[y, x0:x1] = color


def _polygon(image: np.ndarray, points: Sequence[tuple[float, float]], color: Sequence[float]) -> None:
    height, width, _ = image.shape
    x0 = max(0, int(min(point[0] for point in points)))
    x1 = min(width, int(max(point[0] for point in points)) + 1)
    y0 = max(0, int(min(point[1] for point in points)))
    y1 = min(height, int(max(point[1] for point in points)) + 1)
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1]
    inside = np.zeros(xx.shape, dtype=bool)
    previous_x, previous_y = points[-1]
    for current_x, current_y in points:
        crosses = (current_y > yy) != (previous_y > yy)
        edge_x = (previous_x - current_x) * (yy - current_y) / (
            previous_y - current_y + 1e-12
        ) + current_x
        inside ^= crosses & (xx < edge_x)
        previous_x, previous_y = current_x, current_y
    image[y0:y1, x0:x1][inside] = color


def _line(
    image: np.ndarray,
    start: tuple[float, float],
    end: tuple[float, float],
    color: Sequence[float],
    thickness: float = 1.0,
) -> None:
    x0, y0 = start
    x1, y1 = end
    radius = max(0.65, thickness)
    height, width, _ = image.shape
    steps = max(1, int(max(abs(x1 - x0), abs(y1 - y0)) * 1.5))
    for step in range(steps + 1):
        t = step / steps
        x = int(round(x0 + (x1 - x0) * t))
        y = int(round(y0 + (y1 - y0) * t))
        if 0 <= x < width and 0 <= y < height:
            if radius <= 0.9:
                image[y, x] = color
            else:
                _ellipse(image, x, y, radius, radius, color)


def _draw_sky(
    image: np.ndarray, horizon: int, time_phase: float, season: float, now: float
) -> float:
    height, width, _ = image.shape
    daylight = 0.5 + 0.5 * math.cos(2.0 * math.pi * time_phase)
    sunset = min(
        1.0,
        math.exp(-((time_phase - 0.25) / 0.11) ** 2)
        + math.exp(-((time_phase - 0.75) / 0.11) ** 2),
    )
    day_top = _season_color(
        season,
        ((0.12, 0.43, 0.78), (0.27, 0.31, 0.50), (0.55, 0.69, 0.83), (0.28, 0.54, 0.85)),
    )
    day_mid = _season_color(
        season,
        ((0.39, 0.67, 0.88), (0.76, 0.43, 0.36), (0.68, 0.78, 0.88), (0.62, 0.78, 0.91)),
    )
    day_horizon = _season_color(
        season,
        ((0.91, 0.77, 0.60), (0.97, 0.57, 0.30), (0.83, 0.88, 0.96), (0.96, 0.76, 0.80)),
    )
    night_top = (0.018, 0.027, 0.095)
    night_mid = (0.045, 0.065, 0.18)
    night_horizon = (0.13, 0.14, 0.25)
    top = np.asarray(_mix(night_top, day_top, daylight), dtype=np.float32)
    mid = np.asarray(_mix(night_mid, day_mid, daylight), dtype=np.float32)
    bottom = np.asarray(_mix(night_horizon, day_horizon, daylight), dtype=np.float32)
    sunset_tint = np.asarray((1.0, 0.39, 0.19), dtype=np.float32)
    mid = mid * (1.0 - sunset * 0.32) + sunset_tint * sunset * 0.32
    bottom = bottom * (1.0 - sunset * 0.68) + sunset_tint * sunset * 0.68
    y = np.linspace(0.0, 1.0, max(1, horizon), dtype=np.float32)[:, None, None]
    split = 0.53
    upper_t = np.clip(y / split, 0.0, 1.0)
    lower_t = np.clip((y - split) / (1.0 - split), 0.0, 1.0)
    upper = top * (1.0 - upper_t) + mid * upper_t
    lower = mid * (1.0 - lower_t) + bottom * lower_t
    image[:horizon] = np.where(y < split, upper, lower)

    x = np.arange(width, dtype=np.float32)[None, :]
    sky_y = np.arange(horizon, dtype=np.float32)[:, None]
    cloud_field = (
        0.58 * np.sin(x * 0.044 + now * 0.11 + np.sin(sky_y * 0.08) * 1.4)
        + 0.28 * np.sin(x * 0.102 - now * 0.07 + sky_y * 0.15)
        + 0.14 * np.cos(x * 0.19 + sky_y * 0.05)
    )
    cloud_alpha = np.clip((cloud_field - 0.20) * 0.72, 0.0, 0.38)
    cloud_alpha *= np.exp(-((sky_y / max(1.0, horizon) - 0.48) / 0.42) ** 2)
    cloud_color = np.asarray(_mix((0.30, 0.36, 0.56), (0.96, 0.94, 0.87), daylight), dtype=np.float32)
    image[:horizon] = image[:horizon] * (1.0 - cloud_alpha[:, :, None]) + cloud_color * cloud_alpha[:, :, None]

    # A low sun glow and a layered mountain ridge anchor the distant horizon.
    sun_x = width * (0.72 if time_phase < 0.5 else 0.28)
    sun_y = horizon * (0.17 + sunset * 0.57)
    if daylight > 0.08:
        dx = (x - sun_x) / max(1.0, width * 0.26)
        dy = (sky_y - sun_y) / max(1.0, horizon * 0.30)
        glow = np.exp(-(dx * dx + dy * dy) * 2.2) * daylight * (0.10 + sunset * 0.27)
        image[:horizon] = np.clip(
            image[:horizon] + glow[:, :, None] * np.asarray((1.0, 0.67, 0.37), dtype=np.float32),
            0.0,
            1.0,
        )
        _ellipse(
            image,
            sun_x,
            sun_y,
            max(1.5, width * 0.018),
            max(1.0, height * 0.026),
            _mix((1.0, 0.76, 0.43), (1.0, 0.91, 0.69), daylight),
        )

    xline = np.linspace(0.0, 2.0 * math.pi, width, dtype=np.float32)
    distant_ridge = horizon - height * (
        0.055 + 0.025 * np.sin(xline * 2.3 + 0.4) + 0.012 * np.sin(xline * 6.7)
    )
    near_ridge = horizon - height * (
        0.022 + 0.014 * np.sin(xline * 3.8 + 1.5) + 0.008 * np.sin(xline * 11.0)
    )
    for row in range(max(0, int(horizon - height * 0.09)), min(height, horizon + 2)):
        far_mask = row >= distant_ridge
        near_mask = row >= near_ridge
        far_color = _mix((0.20, 0.32, 0.31), (0.32, 0.36, 0.40), daylight)
        near_color = _mix((0.08, 0.22, 0.13), (0.23, 0.31, 0.24), daylight)
        image[row, far_mask] = far_color
        image[row, near_mask] = near_color

    # Distant clouds, trees, and terrain dissolve gently into atmospheric haze.
    haze = np.asarray(_mix((0.12, 0.16, 0.24), (0.60, 0.62, 0.56), daylight), dtype=np.float32)
    for row in range(max(0, horizon - 1), min(height, horizon + 5)):
        image[row] = image[row] * 0.84 + haze * 0.16

    night_amount = 1.0 - daylight
    if night_amount > 0.18:
        rng = np.random.default_rng(413)
        for i in range(24):
            sx = int(rng.integers(1, max(2, width - 1)))
            sy = int(rng.integers(1, max(2, horizon - 2)))
            pulse = 0.5 + 0.5 * math.sin(now * 3.2 + i * 2.1)
            if pulse > 0.35 and sy < horizon - 3:
                star = (0.68 + pulse * 0.32, 0.75 + pulse * 0.25, 1.0)
                image[sy, sx] = _mix(image[sy, sx], star, night_amount)
                if i % 4 == 0:
                    image[sy, max(0, sx - 1)] = _mix(image[sy, max(0, sx - 1)], star, night_amount * 0.7)
                    image[sy, min(width - 1, sx + 1)] = _mix(image[sy, min(width - 1, sx + 1)], star, night_amount * 0.7)
                    image[max(0, sy - 1), sx] = _mix(image[max(0, sy - 1), sx], star, night_amount * 0.7)
                    image[min(horizon - 1, sy + 1), sx] = _mix(image[min(horizon - 1, sy + 1), sx], star, night_amount * 0.7)
        winter_night = max(0.0, 1.0 - abs(season % 4.0 - 2.0) / 0.78) * night_amount
        if winter_night > 0.04:
            sky_x = x / max(1.0, width - 1.0)
            sky_y_norm = sky_y / max(1.0, horizon)
            ribbon_y = (
                0.34
                + 0.12 * np.sin(sky_x * 6.5 + now * 0.45)
                + 0.06 * np.cos(sky_x * 13.0 - now * 0.32)
            )
            curtain = np.exp(-(((sky_y_norm - ribbon_y) / 0.24) ** 2))
            rays = 0.45 + 0.55 * np.sin(
                sky_x * 38.0 + now * 1.15 + np.sin(sky_y_norm * 6.0) * 1.8
            ) ** 2
            shimmer = np.clip(curtain * rays * winter_night * 0.85, 0.0, 1.0)
            height_blend = np.clip(
                (ribbon_y - sky_y_norm + 0.15) / 0.40, 0.0, 1.0
            )
            green = np.asarray((0.14, 0.96, 0.56), dtype=np.float32)
            cyan = np.asarray((0.16, 0.84, 0.94), dtype=np.float32)
            violet = np.asarray((0.66, 0.26, 0.94), dtype=np.float32)
            blend = height_blend[:, :, None]
            aurora = np.where(
                blend < 0.5,
                green * (1.0 - blend * 2.0) + cyan * (blend * 2.0),
                cyan * (2.0 - blend * 2.0) + violet * (blend * 2.0 - 1.0),
            )
            image[:horizon] = np.clip(
                image[:horizon] + aurora * shimmer[:, :, None] * 0.72,
                0.0,
                1.0,
            )
        mx, my = int(width * 0.84), max(3, int(horizon * 0.22))
        _ellipse(image, mx, my, max(2, width * 0.022), max(1.5, height * 0.037), (0.93, 0.91, 0.77))
        _ellipse(image, mx + width * 0.012, my - 1, max(2, width * 0.020), max(1.5, height * 0.034), night_top)
    return daylight


def _draw_roadside_tree(
    image: np.ndarray,
    x: float,
    base_y: float,
    scale: float,
    species: str,
    season_phase: float,
    winter_amount: float,
) -> None:
    if species == "pine":
        crown_top = base_y - scale * 2.45
        trunk = (0.24, 0.15, 0.09)
        evergreen = _season_color(
            season_phase,
            (
                (0.08, 0.30, 0.14),
                (0.11, 0.25, 0.13),
                (0.09, 0.24, 0.17),
                (0.10, 0.36, 0.18),
            ),
        )
        _line(
            image,
            (x, base_y),
            (x, crown_top + scale * 0.55),
            trunk,
            max(0.7, scale * 0.12),
        )
        for tier in range(4):
            top = crown_top + scale * tier * 0.28
            bottom = crown_top + scale * (1.08 + tier * 0.28)
            half_width = scale * (0.29 + tier * 0.14)
            tier_color = _mix(evergreen, (0.025, 0.10, 0.07), tier * 0.10)
            _polygon(
                image,
                (
                    (x, top),
                    (x - half_width * 0.43, top + scale * 0.34),
                    (x - half_width, bottom - scale * 0.16),
                    (x - half_width * 0.42, bottom - scale * 0.22),
                    (x, bottom),
                    (x + half_width * 0.45, bottom - scale * 0.20),
                    (x + half_width, bottom - scale * 0.16),
                    (x + half_width * 0.40, top + scale * 0.34),
                ),
                tier_color,
            )
            if winter_amount > 0.14:
                _line(
                    image,
                    (x - half_width * 0.67, bottom - scale * 0.18),
                    (x + half_width * 0.66, bottom - scale * 0.18),
                    _mix(tier_color, (0.88, 0.94, 1.0), winter_amount * 0.82),
                    max(0.55, scale * 0.035),
                )
        return

    crown_y = base_y - scale * (2.05 if species == "birch" else 1.82)
    if species == "birch":
        trunk = (0.78, 0.79, 0.73)
        trunk_shadow = (0.20, 0.23, 0.23)
        leaf_colors = (
            (0.19, 0.43, 0.16),
            (0.84, 0.54, 0.12),
            (0.36, 0.41, 0.47),
            (0.49, 0.68, 0.28),
        )
    elif species == "willow":
        trunk = (0.27, 0.20, 0.12)
        trunk_shadow = (0.13, 0.13, 0.12)
        leaf_colors = (
            (0.13, 0.40, 0.19),
            (0.71, 0.48, 0.13),
            (0.38, 0.43, 0.49),
            (0.34, 0.63, 0.29),
        )
    else:
        trunk = (0.30, 0.19, 0.12)
        trunk_shadow = (0.15, 0.13, 0.11)
        leaf_colors = (
            (0.15, 0.39, 0.15),
            (0.87, 0.36, 0.08),
            (0.34, 0.39, 0.46),
            (0.31, 0.61, 0.25),
        )

    _line(
        image,
        (x, base_y),
        (x, crown_y + scale * 0.25),
        trunk,
        max(0.8, scale * (0.13 if species == "willow" else 0.10)),
    )
    if species == "birch":
        for stem_side in (-1.0, 1.0):
            _line(
                image,
                (x + stem_side * scale * 0.20, base_y),
                (x + stem_side * scale * 0.10, crown_y + scale * 0.65),
                _mix(trunk, (0.91, 0.91, 0.84), 0.35),
                max(0.6, scale * 0.055),
            )
        for band in range(4):
            band_y = base_y - scale * (0.42 + band * 0.31)
            _line(
                image,
                (x - scale * 0.09, band_y),
                (x + scale * 0.08, band_y + scale * 0.035),
                trunk_shadow,
                max(0.55, scale * 0.035),
            )

    leaf_color = _season_color(season_phase, leaf_colors)
    leaf_scale = scale * (1.0 - winter_amount * 0.34)
    if species == "willow":
        if winter_amount < 0.82:
            _polygon(
                image,
                (
                    (x - leaf_scale * 0.24, crown_y - leaf_scale * 0.42),
                    (x + leaf_scale * 0.28, crown_y - leaf_scale * 0.36),
                    (x + leaf_scale * 0.62, crown_y - leaf_scale * 0.12),
                    (x + leaf_scale * 0.82, crown_y + leaf_scale * 0.18),
                    (x + leaf_scale * 0.63, crown_y + leaf_scale * 0.66),
                    (x + leaf_scale * 0.27, crown_y + leaf_scale * 0.45),
                    (x, crown_y + leaf_scale * 0.77),
                    (x - leaf_scale * 0.31, crown_y + leaf_scale * 0.46),
                    (x - leaf_scale * 0.70, crown_y + leaf_scale * 0.70),
                    (x - leaf_scale * 0.84, crown_y + leaf_scale * 0.16),
                    (x - leaf_scale * 0.60, crown_y - leaf_scale * 0.16),
                ),
                _mix(leaf_color, (0.035, 0.14, 0.08), 0.35),
            )
        for branch in range(7):
            offset = (branch - 3) / 3.0
            end_x = x + offset * leaf_scale * 1.02
            end_y = crown_y + leaf_scale * (0.70 + abs(offset) * 0.34)
            _line(
                image,
                (x + offset * leaf_scale * 0.30, crown_y + scale * 0.18),
                (end_x, end_y),
                trunk,
                max(0.6, scale * 0.045),
            )
            if winter_amount < 0.82:
                _ellipse(
                    image,
                    end_x,
                    end_y - leaf_scale * 0.15,
                    leaf_scale * 0.19,
                    leaf_scale * 0.39,
                    _mix(leaf_color, (0.035, 0.14, 0.08), 0.22 + branch % 3 * 0.06),
                )
                if branch % 2 == 0:
                    _ellipse(
                        image,
                        end_x - leaf_scale * 0.05,
                        end_y - leaf_scale * 0.30,
                        leaf_scale * 0.09,
                        leaf_scale * 0.17,
                        _mix(leaf_color, (0.78, 0.82, 0.43), 0.18),
                    )
        if winter_amount < 0.82:
            _ellipse(
                image,
                x,
                crown_y + leaf_scale * 0.05,
                leaf_scale * 0.62,
                leaf_scale * 0.43,
                _mix(leaf_color, (0.045, 0.16, 0.09), 0.38),
            )
    else:
        branch_count = 5 if species == "birch" else 6
        for branch in range(branch_count):
            side = -1.0 if branch % 2 == 0 else 1.0
            level = branch // 2
            start_y = crown_y + scale * (0.24 + level * 0.24)
            if species == "birch":
                branch_x = x + side * scale * (0.38 + 0.08 * level)
                branch_y = start_y - scale * (0.64 - 0.06 * level)
            else:
                branch_x = x + side * scale * (0.48 + 0.12 * level)
                branch_y = start_y - scale * (0.48 - 0.05 * level)
            _line(
                image,
                (x, start_y),
                (branch_x, branch_y),
                trunk,
                max(0.55, scale * 0.045),
            )
        if winter_amount < 0.82:
            if species == "birch":
                crown_points = (
                    (x - leaf_scale * 0.12, crown_y - leaf_scale * 0.96),
                    (x + leaf_scale * 0.18, crown_y - leaf_scale * 0.82),
                    (x + leaf_scale * 0.42, crown_y - leaf_scale * 0.54),
                    (x + leaf_scale * 0.31, crown_y - leaf_scale * 0.18),
                    (x + leaf_scale * 0.48, crown_y + leaf_scale * 0.22),
                    (x + leaf_scale * 0.16, crown_y + leaf_scale * 0.46),
                    (x - leaf_scale * 0.20, crown_y + leaf_scale * 0.35),
                    (x - leaf_scale * 0.44, crown_y + leaf_scale * 0.05),
                    (x - leaf_scale * 0.30, crown_y - leaf_scale * 0.42),
                )
            else:
                crown_points = (
                    (x - leaf_scale * 0.12, crown_y - leaf_scale * 0.76),
                    (x + leaf_scale * 0.23, crown_y - leaf_scale * 0.70),
                    (x + leaf_scale * 0.48, crown_y - leaf_scale * 0.48),
                    (x + leaf_scale * 0.82, crown_y - leaf_scale * 0.24),
                    (x + leaf_scale * 0.69, crown_y + leaf_scale * 0.08),
                    (x + leaf_scale * 0.85, crown_y + leaf_scale * 0.34),
                    (x + leaf_scale * 0.45, crown_y + leaf_scale * 0.47),
                    (x + leaf_scale * 0.10, crown_y + leaf_scale * 0.40),
                    (x - leaf_scale * 0.20, crown_y + leaf_scale * 0.48),
                    (x - leaf_scale * 0.53, crown_y + leaf_scale * 0.25),
                    (x - leaf_scale * 0.85, crown_y + leaf_scale * 0.20),
                    (x - leaf_scale * 0.74, crown_y - leaf_scale * 0.12),
                    (x - leaf_scale * 0.82, crown_y - leaf_scale * 0.40),
                    (x - leaf_scale * 0.43, crown_y - leaf_scale * 0.49),
                )
            _polygon(
                image,
                crown_points,
                _mix(leaf_color, (0.035, 0.14, 0.08), 0.34),
            )
            if species == "birch":
                offsets = (
                    (-0.30, 0.28, 0.31),
                    (-0.24, -0.07, 0.37),
                    (-0.12, -0.39, 0.35),
                    (0.14, -0.25, 0.38),
                    (0.30, 0.12, 0.34),
                    (0.04, 0.35, 0.32),
                )
            else:
                offsets = (
                    (-0.67, 0.18, 0.35),
                    (-0.43, -0.13, 0.40),
                    (-0.14, -0.37, 0.41),
                    (0.20, -0.29, 0.43),
                    (0.54, -0.08, 0.40),
                    (0.69, 0.22, 0.33),
                    (0.04, 0.22, 0.45),
                )
            bloom = max(
                0.0,
                1.0
                - min(abs(season_phase - 3.0), 4.0 - abs(season_phase - 3.0))
                / 0.62,
            )
            if species == "cherry":
                leaf_color = _mix(leaf_color, (0.98, 0.62, 0.78), bloom * 0.88)
            for cluster_index, (dx, dy, size) in enumerate(offsets):
                cluster_color = _mix(
                    leaf_color,
                    (0.035, 0.14, 0.08),
                    0.20 + (cluster_index % 4) * 0.035,
                )
                crown_width = size * (0.78 if species == "birch" else 1.0)
                crown_height = size * (1.0 if species == "birch" else 0.77)
                _ellipse(
                    image,
                    x + dx * leaf_scale,
                    crown_y + dy * leaf_scale,
                    leaf_scale * crown_width,
                    leaf_scale * crown_height,
                    cluster_color,
                )
            for dx, dy, size in (
                (-0.30, -0.18, 0.22),
                (0.18, -0.37, 0.20),
                (0.54, 0.10, 0.16),
            ):
                _ellipse(
                    image,
                    x + dx * leaf_scale,
                    crown_y + dy * leaf_scale,
                    leaf_scale * size,
                    leaf_scale * size * 0.72,
                    _mix(leaf_color, (0.94, 0.88, 0.53), 0.14),
                )


def render_frame(
    width: int = 100,
    height: int = 36,
    now: float = 0.0,
    season: float = 0.0,
    time_phase: float = 0.12,
    headlights: float | None = None,
) -> np.ndarray:
    """Render a single RGB frame as float32 values in [0, 1]."""
    if width < 40 or height < 20:
        raise ValueError("Frame dimensions must be at least 40x20")
    image = np.zeros((height, width, 3), dtype=np.float32)
    horizon = int(height * 0.36)
    daylight = _draw_sky(image, horizon, time_phase % 1.0, season, now)
    night = 1.0 - daylight
    headlight_level = night if headlights is None else min(1.0, max(0.0, headlights))
    yy, xx = np.mgrid[0:height, 0:width]
    depth = np.clip((yy - horizon) / max(1.0, height - horizon), 0.0, 1.0)
    road_center = width * (0.5 + 0.018 * np.sin(depth * 5.2 + now * 0.16))
    road_half = width * (0.035 + 0.41 * depth**0.88)
    left = road_center - road_half
    right = road_center + road_half
    road = (yy >= horizon) & (xx >= left) & (xx <= right)

    season_phase = season % 4.0
    winter_amount = max(0.0, 1.0 - abs(season_phase - 2.0) / 0.78)
    ground = np.asarray(
        _season_color(
            season,
            ((0.15, 0.35, 0.12), (0.36, 0.23, 0.13), (0.66, 0.74, 0.83), (0.20, 0.40, 0.21)),
        ),
        dtype=np.float32,
    )
    terrain_noise = (
        0.032 * np.sin(xx * 0.21 + yy * 0.13)
        + 0.018 * np.sin(xx * 0.51 - yy * 0.28 + now * 0.1)
        + 0.012 * np.cos(xx * 0.09 + yy * 0.36)
    )
    terrain_noise *= (0.35 + depth * 0.65) * (1.0 - winter_amount * 0.55)
    ground_rgb = np.clip(ground[None, None, :] + terrain_noise[:, :, None], 0.0, 1.0)
    ground_rgb *= (0.90 + 0.10 * depth[:, :, None]) * (0.68 + 0.32 * daylight)
    image[horizon:] = ground_rgb[horizon:]
    if winter_amount > 0.02:
        snow_noise = (
            0.018 * np.sin(xx[horizon:] * 0.29 + yy[horizon:] * 0.18)
            + 0.010 * np.cos(xx[horizon:] * 0.10 - yy[horizon:] * 0.32)
        )
        snow = np.asarray((0.84, 0.90, 0.97), dtype=np.float32)
        image[horizon:] = (
            image[horizon:] * (1.0 - winter_amount * 0.38)
            + np.clip(snow[None, None, :] + snow_noise[:, :, None], 0.0, 1.0)
            * winter_amount
            * 0.38
        )

    asphalt = np.asarray(
        _mix((0.25, 0.27, 0.30), (0.035, 0.045, 0.085), night * 0.62),
        dtype=np.float32,
    )
    road_noise = (
        0.018 * np.sin(yy * 0.65 + now * 7.0)
        + 0.012 * np.sin(xx * 0.45 + yy * 0.22)
        + 0.007 * np.cos(xx * 0.13 - yy * 0.51)
    )
    road_rgb = np.clip(
        asphalt[None, None, :] + road_noise[:, :, None] + depth[:, :, None] * 0.025,
        0.0,
        1.0,
    )
    image[road] = road_rgb[road]

    # Reflective edge paint and short shoulder rumble bands converge at the horizon.
    edge_width = np.maximum(0.65, depth * 1.4)
    solid_edges = (np.abs(xx - left) <= edge_width) | (np.abs(xx - right) <= edge_width)
    image[solid_edges & road] = _mix((0.68, 0.70, 0.68), (0.91, 0.88, 0.72), daylight)
    stripe_phase = np.floor(depth * 34.0 - now * 9.0)
    curb = ((xx >= left - road_half * 0.045) & (xx < left)) | (
        (xx <= right + road_half * 0.045) & (xx > right)
    )
    curb_stripe = ((stripe_phase.astype(int) % 2) == 0) & (yy >= horizon)
    curb_color = np.asarray(
        _season_color(
            season,
            ((0.88, 0.82, 0.59), (0.94, 0.51, 0.16), (0.87, 0.94, 1.0), (0.93, 0.73, 0.82)),
        ),
        dtype=np.float32,
    )
    image[curb & curb_stripe] = curb_color
    lane = np.abs(xx - road_center) <= np.maximum(0.55, depth * 1.25)
    lane_mark = (np.mod(np.floor(depth * 19.0 - now * 5.0), 2.0) == 0.0) & (yy > horizon + 1)
    image[lane & lane_mark & road] = _mix((0.84, 0.86, 0.83), (0.98, 0.78, 0.42), night * 0.42)

    # Headlamp spill fades into the road rather than forming opaque triangular decals.
    if headlight_level > 0.02:
        beam_center = np.abs(xx - road_center)
        beam_width = width * (0.025 + depth * 0.18)
        beam_strength = np.clip(1.0 - beam_center / np.maximum(1.0, beam_width), 0.0, 1.0)
        beam_strength *= np.clip((height * 0.84 - yy) / max(1.0, height * 0.84 - horizon), 0.0, 1.0)
        beam_strength *= headlight_level * road
        warm = np.asarray((1.0, 0.73, 0.38), dtype=np.float32)
        image[:] = image * (1.0 - beam_strength[:, :, None] * 0.28) + warm * beam_strength[:, :, None] * 0.28

    # Perspective-scaled tree rows recede into haze and scroll toward the camera.
    tree_species = ("pine", "birch", "willow", "maple", "pine", "birch", "cherry", "willow")
    for side in (-1.0, 1.0):
        for i in range(8):
            z = (
                i / 8.0
                - now * 0.20
                + 0.025 * math.sin(i * 2.37 + side * 1.8)
            ) % 1.0
            distance = z * z
            y = horizon + distance * (height - horizon)
            d = (y - horizon) / max(1.0, height - horizon)
            center = width * (0.5 + 0.018 * math.sin(d * 5.2 + now * 0.16))
            half = width * (0.035 + 0.41 * d**0.88)
            scale = max(
                1.0,
                width
                * (0.020 + 0.14 * d)
                * (0.90 + 0.16 * math.sin(i * 2.1 + side)),
            )
            tree_x = center + side * (
                half
                + width * (0.010 + 0.018 * d + 0.006 * math.sin(i * 3.1))
                + scale * 0.80
            )
            species = tree_species[(i + (2 if side > 0 else 0)) % len(tree_species)]
            _draw_roadside_tree(
                image, tree_x, y, scale, species, season_phase, winter_amount
            )

    # Small roadside reflectors reinforce speed and depth without crowding the lanes.
    for side in (-1.0, 1.0):
        for i in range(5):
            z = ((i / 5.0 + now * 0.29) % 1.0)
            d = z * z
            y = horizon + d * (height - horizon)
            center = width * (0.5 + 0.018 * math.sin(d * 5.2 + now * 0.16))
            half = width * (0.035 + 0.41 * d**0.88)
            marker_x = center + side * (half + width * (0.015 + 0.025 * d))
            marker_h = max(1.0, height * (0.006 + 0.024 * d))
            _line(
                image,
                (marker_x, y),
                (marker_x, y - marker_h),
                _mix((0.76, 0.80, 0.82), (1.0, 0.81, 0.42), night * 0.7),
                max(0.55, d * 1.2),
            )

    # Leaves, snow, and blossom petals drift across the windshield and road.
    particle_count = 18
    indices = np.arange(particle_count, dtype=np.float32)
    px = (indices * 0.618 + 0.14 + np.sin(now * 1.7 + indices) * 0.035) % 1.0 * width
    py = horizon + ((indices * 0.381 + now * 0.12) % 1.0) * (height - horizon)
    leaf_weight = max(0.0, 1.0 - abs(season_phase - 1.0) / 0.72)
    snow_weight = winter_amount
    petal_weight = max(0.0, 1.0 - min(abs(season_phase - 3.0), 4.0 - abs(season_phase - 3.0)) / 0.72)
    for i in range(particle_count):
        x, y = float(px[i]), float(py[i])
        if leaf_weight > 0.05 and i % 2 == 0:
            leaf_color = _mix((0.94, 0.56, 0.12), (0.71, 0.18, 0.08), (i % 4) / 3.0)
            _ellipse(image, x, y, 1.1 + leaf_weight, 0.6 + leaf_weight * 0.25, leaf_color)
        if snow_weight > 0.08 and i % 2 == 0:
            flake = (0.91, 0.96, 1.0)
            _line(image, (x - 1.0, y), (x + 1.0, y), flake, 0.55)
            _line(image, (x, y - 1.0), (x, y + 1.0), flake, 0.55)
        if petal_weight > 0.05 and i % 2 == 1:
            _ellipse(image, x, y, 1.0 + petal_weight, 0.65, (0.99, 0.72, 0.82))

    # Preserve the night ambience in the scenery while keeping the lamps luminous.
    image[:] = np.clip(image * (0.66 + 0.34 * daylight), 0.0, 1.0)
    _draw_miata(image, now, headlight_level, daylight)
    return image


def _draw_miata(
    image: np.ndarray, now: float, headlights: float, daylight: float
) -> None:
    height, width, _ = image.shape
    cx = width * 0.5 + math.sin(now * 2.1) * width * 0.002
    perspective_scale = 0.82
    width *= 0.80 * perspective_scale
    height *= perspective_scale
    bounce = math.sin(now * 8.0) * height * 0.0025
    cy = height * 0.815 + bounce
    red = _mix((0.39, 0.035, 0.045), (0.78, 0.045, 0.052), daylight)
    red_lit = _mix((0.52, 0.045, 0.052), (0.94, 0.13, 0.095), daylight)
    red_shadow = (0.27, 0.025, 0.035)
    black = (0.025, 0.032, 0.043)
    glass = _mix((0.055, 0.095, 0.17), (0.15, 0.32, 0.43), daylight)
    chrome = (0.70, 0.74, 0.75)

    # Narrow tires and rotating alloy spokes remain partly visible below the fenders.
    wheel_y = cy + height * 0.036
    for side in (-1.0, 1.0):
        wheel_x = cx + side * width * 0.168
        _ellipse(image, wheel_x, wheel_y, width * 0.025, height * 0.078, black)
        _ellipse(image, wheel_x, wheel_y, width * 0.015, height * 0.050, (0.57, 0.61, 0.63))
        _ellipse(image, wheel_x, wheel_y, width * 0.006, height * 0.018, (0.19, 0.22, 0.25))
        spin = now * 11.0
        for spoke in range(4):
            angle = spin + spoke * math.pi / 2.0
            _line(
                image,
                (wheel_x, wheel_y),
                (
                    wheel_x + math.cos(angle) * width * 0.012,
                    wheel_y + math.sin(angle) * height * 0.034,
                ),
                (0.22, 0.25, 0.27),
                0.6,
            )

    # Open cockpit, dark windshield, and restrained chrome A-pillars.
    windshield = (
        (cx - width * 0.137, cy - height * 0.135),
        (cx - width * 0.105, cy - height * 0.300),
        (cx + width * 0.105, cy - height * 0.300),
        (cx + width * 0.137, cy - height * 0.135),
    )
    _polygon(
        image,
        (
            (cx - width * 0.185, cy - height * 0.105),
            (cx - width * 0.153, cy - height * 0.175),
            (cx + width * 0.153, cy - height * 0.175),
            (cx + width * 0.185, cy - height * 0.105),
        ),
        red_shadow,
    )
    _polygon(image, windshield, glass)
    _polygon(
        image,
        (
            (cx - width * 0.116, cy - height * 0.287),
            (cx - width * 0.099, cy - height * 0.286),
            (cx - width * 0.128, cy - height * 0.151),
            (cx - width * 0.143, cy - height * 0.145),
        ),
        chrome,
    )
    _polygon(
        image,
        (
            (cx + width * 0.099, cy - height * 0.286),
            (cx + width * 0.116, cy - height * 0.287),
            (cx + width * 0.143, cy - height * 0.145),
            (cx + width * 0.128, cy - height * 0.151),
        ),
        chrome,
    )
    _line(
        image,
        (cx - width * 0.13, cy - height * 0.145),
        (cx + width * 0.13, cy - height * 0.145),
        red_lit,
        0.9,
    )

    driver_x = cx - width * 0.052
    passenger_x = cx + width * 0.052
    head_y = cy - height * 0.255
    skin = _mix((0.68, 0.46, 0.37), (0.96, 0.75, 0.62), daylight)
    skin_shadow = _mix((0.40, 0.25, 0.22), (0.72, 0.48, 0.40), daylight)
    dark_hair = (0.025, 0.022, 0.035)
    blue = _mix((0.18, 0.32, 0.43), (0.48, 0.69, 0.80), daylight)
    blue_shadow = _mix((0.09, 0.19, 0.30), (0.25, 0.43, 0.55), daylight)

    # Driver: shaped jacket, neck, hairline, face, and small visible features.
    _polygon(
        image,
        (
            (driver_x - width * 0.074, head_y + height * 0.125),
            (driver_x - width * 0.060, head_y + height * 0.083),
            (driver_x - width * 0.031, head_y + height * 0.067),
            (driver_x + width * 0.022, head_y + height * 0.067),
            (driver_x + width * 0.058, head_y + height * 0.091),
            (driver_x + width * 0.076, head_y + height * 0.125),
            (driver_x + width * 0.070, cy - height * 0.125),
            (driver_x - width * 0.071, cy - height * 0.125),
        ),
        _mix((0.055, 0.09, 0.16), (0.16, 0.23, 0.34), daylight),
    )
    _polygon(
        image,
        (
            (driver_x - width * 0.027, head_y + height * 0.076),
            (driver_x + width * 0.021, head_y + height * 0.076),
            (driver_x + width * 0.010, head_y + height * 0.111),
            (driver_x - width * 0.016, head_y + height * 0.111),
        ),
        blue,
    )
    _ellipse(
        image,
        driver_x,
        head_y + height * 0.052,
        width * 0.016,
        height * 0.027,
        skin_shadow,
    )
    _ellipse(image, driver_x, head_y, width * 0.033, height * 0.054, (0.055, 0.042, 0.038))
    _ellipse(
        image,
        driver_x,
        head_y + height * 0.008,
        width * 0.025,
        height * 0.040,
        skin,
    )
    _ellipse(image, driver_x, cy - height * 0.135, width * 0.042, height * 0.012, black)
    _line(
        image,
        (driver_x - width * 0.030, cy - height * 0.139),
        (driver_x + width * 0.030, cy - height * 0.139),
        chrome,
        0.55,
    )

    # Passenger: shoulder-length wavy hair, pale face, choker, and a blue V-neck top.
    wind = math.sin(now * 5.0) * width * 0.004
    _ellipse(
        image,
        passenger_x + wind * 0.15,
        head_y + height * 0.014,
        width * 0.050,
        height * 0.073,
        dark_hair,
    )
    _ellipse(
        image,
        passenger_x,
        head_y + height * 0.008,
        width * 0.026,
        height * 0.042,
        skin,
    )
    _polygon(
        image,
        (
            (passenger_x - width * 0.026, head_y - height * 0.004),
            (passenger_x - width * 0.020, head_y - height * 0.037),
            (passenger_x - width * 0.004, head_y - height * 0.053),
            (passenger_x + width * 0.017, head_y - height * 0.041),
            (passenger_x + width * 0.027, head_y - height * 0.010),
            (passenger_x + width * 0.014, head_y - height * 0.001),
            (passenger_x - width * 0.015, head_y - height * 0.008),
        ),
        dark_hair,
    )
    for side in (-1.0, 1.0):
        lock_x = passenger_x + side * width * 0.022 + wind * 0.22
        _ellipse(
            image,
            lock_x,
            head_y + height * 0.027,
            width * 0.010,
            height * 0.036,
            dark_hair,
        )
        _ellipse(
            image,
            lock_x - side * width * 0.003,
            head_y + height * 0.052,
            width * 0.009,
            height * 0.013,
            dark_hair,
        )
    _polygon(
        image,
        (
            (passenger_x - width * 0.052, head_y + height * 0.066),
            (passenger_x - width * 0.028, head_y + height * 0.052),
            (passenger_x + width * 0.026, head_y + height * 0.052),
            (passenger_x + width * 0.057, head_y + height * 0.071),
            (passenger_x + width * 0.078, cy - height * 0.115),
            (passenger_x - width * 0.075, cy - height * 0.115),
        ),
        blue,
    )
    _polygon(
        image,
        (
            (passenger_x - width * 0.050, head_y + height * 0.072),
            (passenger_x - width * 0.068, head_y + height * 0.088),
            (passenger_x - width * 0.080 + wind * 0.2, cy - height * 0.121),
            (passenger_x - width * 0.060, cy - height * 0.125),
        ),
        blue_shadow,
    )
    _polygon(
        image,
        (
            (passenger_x + width * 0.047, head_y + height * 0.072),
            (passenger_x + width * 0.068, head_y + height * 0.089),
            (passenger_x + width * 0.080 + wind * 0.2, cy - height * 0.121),
            (passenger_x + width * 0.061, cy - height * 0.125),
        ),
        blue_shadow,
    )
    _line(
        image,
        (passenger_x - width * 0.010, head_y + height * 0.061),
        (passenger_x, head_y + height * 0.079),
        (0.12, 0.23, 0.34),
        0.7,
    )
    _line(
        image,
        (passenger_x + width * 0.010, head_y + height * 0.061),
        (passenger_x, head_y + height * 0.079),
        (0.12, 0.23, 0.34),
        0.7,
    )
    _line(
        image,
        (passenger_x - width * 0.010, head_y + height * 0.052),
        (passenger_x + width * 0.010, head_y + height * 0.052),
        (0.08, 0.055, 0.065),
        0.7,
    )

    # Oval mirrors and the compact rounded nose of the NA body.
    for side in (-1.0, 1.0):
        stem_start = (cx + side * width * 0.151, cy - height * 0.142)
        stem_end = (cx + side * width * 0.197, cy - height * 0.164)
        _line(image, stem_start, stem_end, red_shadow, 1.0)
        _ellipse(image, stem_end[0], stem_end[1], width * 0.014, height * 0.014, red_lit)
    _ellipse(image, cx, cy, width * 0.205, height * 0.126, red_shadow)
    _ellipse(image, cx, cy - height * 0.014, width * 0.198, height * 0.111, red)
    _polygon(
        image,
        (
            (cx - width * 0.181, cy - height * 0.072),
            (cx - width * 0.158, cy - height * 0.122),
            (cx - width * 0.112, cy - height * 0.141),
            (cx + width * 0.112, cy - height * 0.141),
            (cx + width * 0.158, cy - height * 0.122),
            (cx + width * 0.181, cy - height * 0.072),
        ),
        red_lit,
    )
    _ellipse(
        image,
        cx,
        cy - height * 0.075,
        width * 0.105,
        height * 0.009,
        _mix((0.59, 0.16, 0.16), (1.0, 0.28, 0.23), daylight),
    )
    _line(
        image,
        (cx - width * 0.156, cy - height * 0.116),
        (cx, cy - height * 0.137),
        (1.0, 0.32, 0.23),
        0.75,
    )
    _line(
        image,
        (cx, cy - height * 0.137),
        (cx + width * 0.156, cy - height * 0.116),
        (1.0, 0.32, 0.23),
        0.75,
    )

    # The lids hinge upright from flush hood seams and expose round sealed beams.
    for side in (-1.0, 1.0):
        lamp_x = cx + side * width * 0.092
        hinge_y = cy - height * 0.113
        angle = headlights * math.pi * 0.5
        half_w, half_h = width * 0.031, height * 0.010
        center_y = hinge_y - height * 0.020 * headlights
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        corners = []
        for dx, dy in ((-half_w, -half_h), (half_w, -half_h), (half_w, half_h), (-half_w, half_h)):
            corners.append(
                (
                    lamp_x + dx * cos_a - dy * sin_a,
                    center_y + dx * sin_a + dy * cos_a,
                )
            )
        lid_color = red_shadow if headlights > 0.18 else _mix(red_lit, red_shadow, 0.04)
        _polygon(image, corners, lid_color)
        if headlights > 0.18:
            _ellipse(
                image,
                lamp_x,
                center_y,
                width * 0.014,
                height * 0.020,
                (1.0, 0.73, 0.34),
            )
            _ellipse(
                image,
                lamp_x,
                center_y,
                width * 0.008,
                height * 0.012,
                (1.0, 0.95, 0.76),
            )
        else:
            _line(
                image,
                (lamp_x - half_w * 0.8, hinge_y),
                (lamp_x + half_w * 0.8, hinge_y),
                (0.44, 0.025, 0.035),
                0.6,
            )

    # Amber indicator pods, the oval smiling grille, and a restrained bumper lip.
    for side in (-1.0, 1.0):
        signal_x = cx + side * width * 0.164
        signal_y = cy + height * 0.014
        _ellipse(image, signal_x, signal_y, width * 0.021, height * 0.021, (0.92, 0.36, 0.08))
        _ellipse(image, signal_x, signal_y, width * 0.014, height * 0.012, (1.0, 0.76, 0.32))
    grille_y = cy + height * 0.047
    _ellipse(image, cx, grille_y, width * 0.096, height * 0.046, chrome)
    _ellipse(image, cx, grille_y, width * 0.087, height * 0.038, black)
    _ellipse(image, cx, grille_y - height * 0.028, width * 0.080, height * 0.027, red)
    for line in range(2):
        mesh_y = grille_y + height * (0.010 + line * 0.014)
        _line(
            image,
            (cx - width * 0.060, mesh_y),
            (cx + width * 0.060, mesh_y),
            (0.21, 0.25, 0.28),
            0.45,
        )
    _line(
        image,
        (cx - width * 0.186, cy + height * 0.083),
        (cx + width * 0.186, cy + height * 0.083),
        (0.74, 0.77, 0.77),
        0.9,
    )
    _line(
        image,
        (cx - width * 0.151, cy + height * 0.097),
        (cx + width * 0.151, cy + height * 0.097),
        red_shadow,
        1.4,
    )


def encode_frame_halfblock(image: np.ndarray, quant_step: int = 12) -> str:
    """Encode two RGB rows per terminal row with foreground/background TrueColor."""
    pixel_height, width, _ = image.shape
    if pixel_height % 2:
        image = image[:-1]
        pixel_height -= 1
    rgb = np.clip(np.round(image * 255.0), 0, 255).astype(np.uint8)
    if quant_step > 1:
        rgb = (
            (rgb.astype(np.uint16) + quant_step // 2) // quant_step * quant_step
        ).clip(0, 255).astype(np.uint8)

    top_rows = rgb[0::2].tolist()
    bottom_rows = rgb[1::2].tolist()
    parts = ["\033[H"]
    append = parts.append
    last_fg = (-1, -1, -1)
    last_bg = (-1, -1, -1)
    for row_index, (top, bottom) in enumerate(zip(top_rows, bottom_rows)):
        for column in range(width):
            tr, tg, tb = top[column]
            br, bgreen, bb = bottom[column]
            fg = (tr, tg, tb)
            bg = (br, bgreen, bb)
            if fg == bg:
                if bg != last_bg:
                    append(f"\033[48;2;{br};{bgreen};{bb}m")
                    last_bg = bg
                append(" ")
            else:
                if fg != last_fg:
                    append(f"\033[38;2;{tr};{tg};{tb}m")
                    last_fg = fg
                if bg != last_bg:
                    append(f"\033[48;2;{br};{bgreen};{bb}m")
                    last_bg = bg
                append("▀")
        if row_index < pixel_height // 2 - 1:
            append("\033[0m\n")
            last_fg = (-1, -1, -1)
            last_bg = (-1, -1, -1)
    return "".join(parts)


def encode_frame_typo(
    image: np.ndarray, ramp: str = UNICODE_RAMP, quant_step: int = 12
) -> str:
    """Encode an RGB buffer as a tinted character grid."""
    luminance = (
        0.2126 * image[:, :, 0] + 0.7152 * image[:, :, 1] + 0.0722 * image[:, :, 2]
    )
    index = np.clip(
        np.round(np.power(np.clip(luminance, 0.0, 1.0), 0.85) * (len(ramp) - 1)),
        0,
        len(ramp) - 1,
    ).astype(np.int32)
    index = np.where((luminance >= 0.03) & (index == 0), 1, index)
    fg = np.clip(np.round(image * 255.0), 0, 255).astype(np.uint8)
    bg = np.clip(np.round(image * 168.0), 0, 255).astype(np.uint8)
    if quant_step > 1:
        fg = ((fg.astype(np.uint16) + quant_step // 2) // quant_step * quant_step).clip(
            0, 255
        ).astype(np.uint8)
        bg = ((bg.astype(np.uint16) + quant_step // 2) // quant_step * quant_step).clip(
            0, 255
        ).astype(np.uint8)

    fg_rows, bg_rows, index_rows = fg.tolist(), bg.tolist(), index.tolist()
    parts = ["\033[H"]
    append = parts.append
    last_fg = (-1, -1, -1)
    last_bg = (-1, -1, -1)
    height, width = index.shape
    for row in range(height):
        for column in range(width):
            fr, fgreen, fb = fg_rows[row][column]
            br, bgreen, bb = bg_rows[row][column]
            fg_color = (fr, fgreen, fb)
            bg_color = (br, bgreen, bb)
            if fg_color != last_fg:
                append(f"\033[38;2;{fr};{fgreen};{fb}m")
                last_fg = fg_color
            if bg_color != last_bg:
                append(f"\033[48;2;{br};{bgreen};{bb}m")
                last_bg = bg_color
            append(ramp[index_rows[row][column]])
        if row < height - 1:
            append("\033[0m\n")
            last_fg = (-1, -1, -1)
            last_bg = (-1, -1, -1)
    return "".join(parts)


def format_hud(
    width: int,
    season: float,
    time_phase: float,
    headlights: float,
    fps: float,
    paused: bool,
    style: str,
    auto_season: bool,
    auto_time: bool,
) -> str:
    season_position = season % 4.0
    season_a = int(season_position)
    season_b = (season_a + 1) % 4
    blend = season_position - season_a
    if blend < 0.05:
        season_label = SEASONS[season_a]
    elif blend > 0.95:
        season_label = SEASONS[season_b]
    else:
        season_label = f"{SEASONS[season_a]}->{SEASONS[season_b]} {int(blend * 100):02d}%"

    daylight = 0.5 + 0.5 * math.cos(2.0 * math.pi * time_phase)
    time_label = "Night" if daylight < 0.5 else "Day"
    flags = []
    if paused:
        flags.append("PAUSED")
    if not auto_season:
        flags.append("SLOCK")
    if not auto_time:
        flags.append("TLOCK")
    flag_text = f" [{','.join(flags)}]" if flags else ""
    left = (
        f" Miata: {season_label} ({time_label}){flag_text} | "
        f"HEADLIGHTS: {'UP' if headlights >= 0.5 else 'DOWN'} | FPS: {fps:4.1f}"
    )
    right = f"[1-4] Season [N] Day/Night [D] Cycle [H] Lights [M] {style} [Space] Pause [Q] Quit "
    short_right = "[1-4] [N] [D] [H] [M] [Space] [Q] "
    if len(left) + len(right) + 1 <= width:
        line = left + " " * (width - len(left) - len(right)) + right
    elif len(left) + len(short_right) + 1 <= width:
        line = left + " " * (width - len(left) - len(short_right)) + short_right
    else:
        line = left[:width].ljust(width)
    return (
        f"\n\033[0m\033[48;2;18;22;28m\033[38;2;215;224;232m"
        f"{line}\033[0m"
    )


class TerminalSession:
    """Enable interactive terminal input and restore terminal settings on exit."""

    def __init__(self) -> None:
        self._is_windows = os.name == "nt"
        self._stdin_fd: Optional[int] = None
        self._original_termios = None
        self._windows_handle = None
        self._windows_mode = None

    def __enter__(self) -> "TerminalSession":
        if hasattr(sys.stdout, "reconfigure"):
            try:
                sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass

        if self._is_windows:
            try:
                kernel32 = ctypes.windll.kernel32
                handle = kernel32.GetStdHandle(-11)
                mode = ctypes.c_uint32()
                if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                    self._windows_handle = handle
                    self._windows_mode = mode.value
                    kernel32.SetConsoleMode(handle, mode.value | 0x0004)
            except (AttributeError, OSError):
                pass
        elif sys.stdin.isatty():
            try:
                import termios
                import tty

                self._stdin_fd = sys.stdin.fileno()
                self._original_termios = termios.tcgetattr(self._stdin_fd)
                tty.setcbreak(self._stdin_fd)
            except (ImportError, OSError):
                self._original_termios = None

        sys.stdout.write("\033[?25l\033[2J\033[H")
        sys.stdout.flush()
        return self

    def __exit__(self, _exc_type, _exc_value, _traceback) -> None:
        del _exc_type, _exc_value, _traceback
        sys.stdout.write("\033[0m\033[?25h\n")
        sys.stdout.flush()
        if self._is_windows and self._windows_handle is not None and self._windows_mode is not None:
            try:
                ctypes.windll.kernel32.SetConsoleMode(
                    self._windows_handle, self._windows_mode
                )
            except (AttributeError, OSError):
                pass
        elif self._original_termios is not None and self._stdin_fd is not None:
            try:
                import termios

                termios.tcsetattr(
                    self._stdin_fd, termios.TCSADRAIN, self._original_termios
                )
            except (ImportError, OSError):
                pass

    def poll_key(self) -> Optional[str]:
        if self._is_windows:
            import msvcrt

            if msvcrt.kbhit():
                value = msvcrt.getch()
                if value in (b"\x00", b"\xe0"):
                    if msvcrt.kbhit():
                        msvcrt.getch()
                    return None
                return value.decode("utf-8", errors="ignore").lower()
            return None
        if not sys.stdin.isatty():
            return None
        import select

        ready, _, _ = select.select([sys.stdin], [], [], 0.0)
        return sys.stdin.read(1).lower() if ready else None


def run_headless_test(
    width: int, rows: int, frames: int, ramp: str, style: str
) -> int:
    """Validate RGB rendering and the selected terminal encoder across all seasons."""
    if frames < 1:
        raise ValueError("Headless frame count must be positive")
    halfblock = style == "block"
    pixel_height = rows * 2 if halfblock else rows
    started = time.perf_counter()
    for index in range(frames):
        season = (index / frames) * 4.0
        time_phase = (index / frames) % 1.0
        frame = render_frame(
            width, pixel_height, index / 30.0, season, time_phase
        )
        if frame.shape != (pixel_height, width, 3):
            raise RuntimeError(f"Unexpected frame shape: {frame.shape}")
        if frame.dtype != np.float32 or not np.isfinite(frame).all():
            raise RuntimeError("Frame must contain finite float32 RGB values")
        if float(frame.min()) < 0.0 or float(frame.max()) > 1.0:
            raise RuntimeError("Frame values must remain in [0, 1]")
        encoded = (
            encode_frame_halfblock(frame)
            if halfblock
            else encode_frame_typo(frame, ramp=ramp)
        )
        if "\033[38;2;" not in encoded and "\033[48;2;" not in encoded:
            raise RuntimeError(f"TrueColor encoding failed for style '{style}'")
        if halfblock and "▀" not in encoded:
            raise RuntimeError("Unicode half-block encoding check failed")
    elapsed = time.perf_counter() - started
    print(
        f"Headless test ({style}) passed: {frames} frames at "
        f"{width}x{pixel_height} pixels in {elapsed:.3f}s "
        f"({frames / max(elapsed, 1e-6):.1f} FPS equivalent)."
    )
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Procedural TrueColor Miata drive through four seasons and the day/night cycle."
    )
    parser.add_argument("--width", type=int, default=0, help="terminal columns (0 = auto-detect)")
    parser.add_argument("--height", type=int, default=0, help="terminal rows (0 = auto-detect)")
    parser.add_argument("--fps", type=float, default=35.0, help="target frame rate (default: 35)")
    parser.add_argument(
        "--cycle-seconds",
        type=float,
        default=SEASON_SECONDS,
        help="full four-season cycle duration in seconds",
    )
    parser.add_argument(
        "--day-seconds",
        type=float,
        default=DAY_SECONDS,
        help="full day/night cycle duration in seconds",
    )
    parser.add_argument(
        "--season",
        choices=("summer", "autumn", "winter", "spring"),
        default=None,
        help="initial season; locks the season cycle until C is pressed",
    )
    parser.add_argument(
        "--time",
        choices=("auto", "day", "night"),
        default="auto",
        help="initial time-of-day mode",
    )
    parser.add_argument(
        "--style",
        choices=("block", "typo"),
        default="block",
        help="block (Unicode half-block pixels) or typo (tinted character ramp)",
    )
    parser.add_argument("--ascii", action="store_true", help="use an ASCII ramp in typo mode")
    parser.add_argument(
        "--headless-test",
        type=int,
        default=0,
        metavar="N",
        help="render and validate N frames, then exit",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not 1.0 <= args.fps <= 60.0:
        raise ValueError("FPS must be between 1 and 60")
    if args.cycle_seconds < 4.0 or args.day_seconds < 4.0:
        raise ValueError("Cycle durations must be at least 4 seconds")
    if args.width < 0 or args.height < 0 or args.headless_test < 0:
        raise ValueError("Width, height, and headless frame count cannot be negative")
    ramp = ASCII_RAMP if args.ascii else UNICODE_RAMP
    style = args.style

    if args.headless_test > 0:
        width = args.width if args.width > 0 else 120
        rows = args.height if args.height > 0 else 36
        return run_headless_test(width, rows, args.headless_test, ramp, style)

    if not sys.stdout.isatty():
        print(
            "miata.py needs an interactive TrueColor terminal; "
            "use --headless-test N to validate rendering.",
            file=sys.stderr,
        )
        return 2

    fixed_size = args.width > 0 and args.height > 0
    terminal_width, terminal_height = shutil.get_terminal_size((120, 36))
    width = max(48, args.width if args.width > 0 else terminal_width)
    rows = max(20, (args.height if args.height > 0 else terminal_height) - 1)
    halfblock = style == "block"
    pixel_height = rows * 2 if halfblock else rows

    season_map = {"summer": 0.0, "autumn": 1.0, "winter": 2.0, "spring": 3.0}
    if args.season is None:
        season = 0.0
        target_season = season
        auto_season = True
    else:
        season = season_map[args.season]
        target_season = season
        auto_season = False
    if args.time == "night":
        time_phase = target_time = 0.5
        auto_time = False
    else:
        time_phase = target_time = 0.0
        auto_time = args.time == "auto"

    paused = False
    gliding_season = False
    gliding_time = False
    manual_headlights: Optional[float] = None
    headlights = 1.0 if args.time == "night" else 0.0
    simulation_time = 0.0
    target_frame_time = 1.0 / args.fps
    fps_ema = args.fps
    last_time = time.perf_counter()

    try:
        with TerminalSession() as terminal:
            while True:
                now = time.perf_counter()
                delta = min(now - last_time, 0.1)
                last_time = now

                if not fixed_size:
                    new_width, new_terminal_height = shutil.get_terminal_size(
                        (width, rows + 1)
                    )
                    new_width = max(48, new_width)
                    new_rows = max(20, new_terminal_height - 1)
                    if new_width != width or new_rows != rows:
                        width, rows = new_width, new_rows
                        pixel_height = rows * 2 if halfblock else rows
                        sys.stdout.write("\033[2J\033[H")

                while True:
                    key = terminal.poll_key()
                    if key is None:
                        break
                    if key in ("q", "\x1b"):
                        return 0
                    if key == " ":
                        paused = not paused
                    elif key == "c":
                        auto_season = not auto_season
                        gliding_season = False
                    elif key == "d":
                        auto_time = not auto_time
                        gliding_time = False
                    elif key == "n":
                        daylight = 0.5 + 0.5 * math.cos(2.0 * math.pi * time_phase)
                        target_time = 0.5 if daylight >= 0.5 else 0.0
                        auto_time = False
                        gliding_time = True
                    elif key == "h":
                        automatic_lights = _smoothstep(
                            ((1.0 - (0.5 + 0.5 * math.cos(2.0 * math.pi * time_phase))) - 0.35)
                            / 0.45
                        )
                        current_lights = (
                            manual_headlights
                            if manual_headlights is not None
                            else automatic_lights
                        )
                        manual_headlights = 0.0 if current_lights >= 0.5 else 1.0
                    elif key == "m":
                        style = "typo" if style == "block" else "block"
                        halfblock = style == "block"
                        pixel_height = rows * 2 if halfblock else rows
                        sys.stdout.write("\033[2J\033[H")
                    elif key in ("1", "2", "3", "4"):
                        target_season = float(int(key) - 1)
                        auto_season = False
                        gliding_season = True

                if not paused:
                    simulation_time += delta
                    if gliding_season:
                        difference = (target_season - season + 2.0) % 4.0 - 2.0
                        if abs(difference) < 0.015:
                            season = target_season
                            gliding_season = False
                        else:
                            season = (season + difference * min(1.0, delta * 4.5)) % 4.0
                    elif auto_season:
                        season = (
                            season + 4.0 * delta / max(args.cycle_seconds, 4.0)
                        ) % 4.0

                    if gliding_time:
                        difference = (target_time - time_phase + 0.5) % 1.0 - 0.5
                        if abs(difference) < 0.01:
                            time_phase = target_time
                            gliding_time = False
                        else:
                            time_phase = (
                                time_phase + difference * min(1.0, delta * 3.5)
                            ) % 1.0
                    elif auto_time:
                        time_phase = (
                            time_phase + delta / max(args.day_seconds, 4.0)
                        ) % 1.0

                    daylight = 0.5 + 0.5 * math.cos(2.0 * math.pi * time_phase)
                    automatic_lights = _smoothstep(((1.0 - daylight) - 0.35) / 0.45)
                    target_lights = (
                        manual_headlights
                        if manual_headlights is not None
                        else automatic_lights
                    )
                    headlights += (target_lights - headlights) * min(1.0, delta * 2.5)

                frame_started = now
                frame = render_frame(
                    width,
                    pixel_height,
                    simulation_time,
                    season,
                    time_phase,
                    headlights,
                )
                frame_text = (
                    encode_frame_halfblock(frame)
                    if halfblock
                    else encode_frame_typo(frame, ramp=ramp)
                )
                hud = format_hud(
                    width,
                    season,
                    time_phase,
                    headlights,
                    fps_ema,
                    paused,
                    style,
                    auto_season,
                    auto_time,
                )
                sys.stdout.write(frame_text + hud)
                sys.stdout.flush()
                frame_cost = time.perf_counter() - frame_started
                sleep_time = target_frame_time - frame_cost
                if sleep_time > 0.001:
                    time.sleep(sleep_time)
                total_frame_time = max(time.perf_counter() - frame_started, 1e-6)
                fps_ema = fps_ema * 0.88 + (1.0 / total_frame_time) * 0.12
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())