# flour-bouquet
public 
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pygame


WIDTH, HEIGHT = 1080, 1920
BACKGROUND = (5, 5, 5)
SEED = 7

TULIPS = ((0.05, -1.05), (-1.00, -0.85), (0.98, -0.72), (-1.60, -0.15), (1.55, -0.15), (-0.52, -0.20),
          (0.55, -0.15), (-1.12, 0.62), (1.08, 0.66), (0.08, 0.62), (-0.45, 1.25), (0.62, 1.30))
TULIP_HEIGHT = 1.24
TULIP_WIDTH = 1.16
DEW_PER_PETAL = 3
LEAF_COUNT = 20
SPRAY_COUNT = 40
BLOSSOMS_PER_SPRAY = 11

TURN_ANGLE = -22.77  # buketin kameraya göre dönüş açısı (derece)
SWAY = 0.05
LEAN = 4.570  # çiçeklerin eğildiği yönün açısı (radyan)
BREATH = 0.22
CAMERA_TILT = 20.0
CAMERA_DISTANCE = 17.0
VIEW_WIDTH = 5.7
CENTER_HEIGHT = -0.55

SUN_SHADOW = 0.30
SUN_SHIFT = -0.891
DUST_COUNT = 70
DUST_SIZE = 24
RAY_LIGHT = 0.30

PETAL_COUNT = 30
PETAL_SIZE = (0.17, 0.30)

CHAR_SIZE = 9
LINE_HEIGHT = 0.95
BOLD = True
CELL_FILL = 0.56
BRIGHTNESS = 1.55
OUTLINE = 0.52
OCCLUSION = 0.62
TRANSLUCENCY = 0.42

PETAL_PINK, PETAL_DEEP, PETAL_PALE = (246, 112, 146), (206, 30, 86), (255, 230, 226)
PETAL_BASE = (244, 226, 170)
STEM_COLOR = (112, 150, 70)
LEAF_LIGHT, LEAF_DARK = (116, 160, 66), (22, 56, 26)
TWIG_COLOR = (116, 136, 60)
BLOSSOM_COLORS = ((255, 246, 224), (255, 246, 224), (236, 150, 168), (188, 196, 134))
PAPER_LIGHT, PAPER_DARK = (250, 228, 196), (150, 108, 76)
RIBBON_LIGHT, RIBBON_DARK = (255, 176, 180), (176, 78, 92)
SUN_COLOR, SHADE_COLOR = (255, 232, 198), (228, 184, 170)
DUST_COLOR = (255, 206, 130)
RAY_COLOR = (255, 176, 104)
ANTHER_COLOR, PISTIL_COLOR = (92, 62, 40), (222, 218, 132)

USERNAME = "diamondart.dev"
HUD_SIZE = 25
HUD_MARGIN = 56
HUD_COLOR = (190, 190, 190)
HUD_DIM = (130, 130, 130)
FONT_NAMES = "consolas,jetbrainsmono,couriernew,dejavusansmono,menlo,monospace"


EMPTY_M, TULIP_M, STEM_M, LEAF_M, BLOSSOM_M, PAPER_M, RIBBON_M, PETAL_M = range(8)
TOKENS = (
    (" ", " ", " "),
    ("(;)", "tulip()", "tulip{}bloom()"),
    ("|;", "stem|", "stem()"),
    (";,", "leaf;", "leaf()"),
    ("*", "*o", "@*"),
    (":;", "wrap=", "paper[]="),
    ("=-", "bow()", "ribbon[]"),
    ("~", "petal", "petal"),
)

TAU = math.tau
KNOT = np.array([0.0, -2.30, 0.0])
KEY_LIGHT = np.array([-0.62, 0.55, 0.56]) / np.linalg.norm([-0.62, 0.55, 0.56])


def rgb(color) -> np.ndarray:
    return np.array(color, dtype=np.float32)


def normalize(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def smoothstep(lo, hi, x):
    x = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def mix(a, b, t):
    return a + (b - a) * np.asarray(t)[..., None]


def flower_frame(axis: np.ndarray, spin: float) -> np.ndarray:
    ref = np.array([0.0, 0.0, 1.0]) if abs(axis[1]) > 0.9 else np.array([0.0, 1.0, 0.0])
    side = normalize(np.cross(ref, axis))
    other = np.cross(side, axis)
    c, s = math.cos(spin), math.sin(spin)
    return np.stack([c * side + s * other, axis, c * other - s * side])


def bezier(points, n: int) -> np.ndarray:
    p = np.asarray(points, float)
    t = np.linspace(0, 1, n)[:, None]
    return ((1 - t) ** 3 * p[0] + 3 * t * (1 - t) ** 2 * p[1]
            + 3 * t ** 2 * (1 - t) * p[2] + t ** 3 * p[3])


def resample(path: np.ndarray, n: int) -> np.ndarray:
    old = np.linspace(0, 1, len(path))
    return np.stack([np.interp(np.linspace(0, 1, n), old, path[:, k]) for k in range(3)], axis=1)


def path_length(path: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


def sheet_normals(grid: np.ndarray) -> np.ndarray:
    return normalize(np.cross(np.gradient(grid, axis=0), np.gradient(grid, axis=1)))


def tube(path: np.ndarray, radius, spacing: float):
    n = max(3, int(path_length(path) / spacing))
    center = resample(path, n)
    profile = np.atleast_1d(radius)
    r = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(profile)), profile)
    m = max(6, int(TAU * r.max() / spacing))
    tangent = normalize(np.gradient(center, axis=0))
    side = normalize(np.cross(tangent, [0.31, 0.22, 0.92]))
    up = np.cross(side, tangent)
    a = np.linspace(0, TAU, m, endpoint=False)[None, :, None]
    nrm = side[:, None] * np.cos(a) + up[:, None] * np.sin(a)
    return center[:, None] + nrm * r[:, None, None], nrm


def surface_grid(x, y, z) -> np.ndarray:
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


def box_blur(field: np.ndarray, radius: int, axis: int) -> np.ndarray:
    widths = [(radius + 1, radius) if k == axis else (0, 0) for k in range(2)]
    total = np.cumsum(np.pad(field, widths, mode="edge"), axis=axis, dtype=np.float64)
    size, span = field.shape[axis], 2 * radius + 1
    return (np.take(total, np.arange(span, span + size), axis) - np.take(total, np.arange(size), axis)) / span


def dome_height(x: float, z: float) -> float:
    return 1.55 - 0.24 * x * x - 0.62 * z


class Bouquet:
    def __init__(self, spacing: float):
        self.spacing = spacing
        self.rng = np.random.default_rng(SEED)
        self.grain = np.random.default_rng(SEED + 2)
        self.parts: list[tuple[np.ndarray, ...]] = []
        self.kinds: list[int] = []
        self._paper()
        self._ribbon()
        for x, z in TULIPS:
            self._tulip(np.array([x, dome_height(x, z), z]))
        for k in range(LEAF_COUNT):
            self._leaf(k)
        for k in range(SPRAY_COUNT):
            self._spray(k)
        fields = (np.concatenate(f) for f in zip(*self.parts))
        self.offset, self.local, self.opening, self.nrm, self.nrm_open, self.color, self.material, self.item = fields
        self.kind = np.array(self.kinds)
        # Her parçanın kendi eğilme yönü: lale açıklığı ve rüzgâr eğimi buna göre biraz değişir.
        angle = self.rng.uniform(0, TAU, len(self.kind))
        self.open = 1.0 - BREATH * (0.5 - 0.5 * np.cos(LEAN + angle * 0.3))
        self.lean = (SWAY * np.stack([np.sin(2 * LEAN + angle), 0 * angle, np.cos(LEAN + angle)], axis=1)).astype(np.float32)
        self.bend = np.where(np.isin(self.material, (TULIP_M, STEM_M, LEAF_M, BLOSSOM_M)),
                             np.clip(self.offset[:, 1] / 4.0, 0, 1.3) ** 2, 0.0).astype(np.float32)

    def _item(self, kind: int) -> None:
        self.kinds.append(kind)

    def _add(self, offset, local, nrm, color, material, opened=None, nrm_open=None, keep=None):
        nrm = np.asarray(nrm, np.float32).reshape(-1, 3)
        n = len(nrm)
        full = [np.broadcast_to((np.zeros(3) + a).reshape(-1, 3).astype(np.float32), (n, 3)) for a in (offset, local, color)]
        opening = full[1] * 0 if opened is None else np.asarray(opened, np.float32).reshape(-1, 3) - full[1]
        nrm_open = nrm if nrm_open is None else np.asarray(nrm_open, np.float32).reshape(-1, 3)
        part = (full[0], full[1], opening, nrm, nrm_open, full[2], np.full(n, material, np.int8),
                np.full(n, len(self.kinds) - 1))
        self.parts.append(part if keep is None else tuple(f[keep.ravel()] for f in part))

    def _paper(self) -> None:
        self._item(PAPER_M)
        for layer, (corners, turn) in enumerate(((5, 0.5), (7, 0.1))):
            a = np.linspace(-math.pi, math.pi, int(TAU * 2.6 / self.spacing), endpoint=False)[None]
            s = np.linspace(0, 1, int(5.8 / self.spacing))[:, None]
            side = np.abs(a) / math.pi
            wedge = np.abs(((a / TAU * corners + turn) % 1.0) * 2 - 1)
            limit = 0.35 + 0.50 * smoothstep(0.0, 0.55, side) + 0.10 * smoothstep(0.5, 1.0, side)
            q = s * (limit + 0.12 * wedge * smoothstep(0.05, 0.3, side) - 0.05 * layer)
            fold = np.sin(a * 9 + 1.4 * layer) + 0.5 * np.sin(a * 16 + 2.0)
            lip = smoothstep(0.80, 1.0, s) * (1.0 - smoothstep(0.35, 0.75, side))
            r = 0.30 + 2.35 * q ** 0.80 + 0.10 * layer * smoothstep(0.1, 0.5, q) + 0.14 * lip
            r = r + 0.055 * fold * smoothstep(0.0, 0.2, q) * (1 - 0.6 * q)
            y = 5.0 * q - 0.16 * lip ** 2
            grid = surface_grid(r * np.sin(a), y, r * np.cos(a))
            tone = 0.66 + 0.16 * fold * (1 - 0.6 * q) + 0.10 * s - 0.35 * np.exp(-(q / 0.07) ** 2)
            color = mix(rgb(PAPER_DARK), rgb(PAPER_LIGHT), np.clip(tone, 0, 1))
            color = mix(color, rgb((255, 244, 216)), 0.8 * smoothstep(0.975, 0.99, s))
            hidden = (layer == 1) & (side > 0.62) & (s < 0.80) & np.ones(y.shape, bool)
            self._add(grid, 0, sheet_normals(grid), color, PAPER_M, keep=~hidden)
        a = np.linspace(0, TAU, int(TAU * 1.4 / self.spacing), endpoint=False)[None]
        s = np.linspace(0, 1, int(2.5 / self.spacing))[:, None]
        fold = np.sin(a * 7) + 0.5 * np.sin(a * 12 + 1.0)
        r = (0.30 + 0.72 * np.sin(math.pi / 2 * s ** 0.8)) * (1 + 0.10 * fold * (1 - 0.4 * s))
        grid = surface_grid(r * np.sin(a), -1.75 * s + 0.05 * fold * s, r * np.cos(a))
        color = mix(rgb(PAPER_DARK), rgb(PAPER_LIGHT), np.clip(0.55 + 0.26 * fold + 0.15 * s, 0, 1))
        self._add(grid, 0, sheet_normals(grid), color, PAPER_M, keep=(np.cos(a) > -0.55) & (s >= 0))

    def _ribbon(self) -> None:
        self._item(RIBBON_M)
        a = np.linspace(0, TAU, int(TAU * 0.5 / self.spacing), endpoint=False)[None]
        h = np.linspace(-1, 1, max(6, int(0.30 / self.spacing)))[:, None]
        band = surface_grid(0.40 * np.sin(a), 0.13 * h * np.ones_like(a), 0.40 * np.cos(a))
        tone = 0.6 + 0.3 * np.cos(h * 7) * np.ones_like(a)
        self._add(0, band, sheet_normals(band), mix(rgb(RIBBON_DARK), rgb(RIBBON_LIGHT), tone), RIBBON_M)
        front = np.array([0.0, 0.02, 0.46])
        for sign in (-1, 1):
            loop = bezier([(0, 0, 0), (sign * 1.25, 0.95, 0.20), (sign * 1.75, -0.70, 0.34), (0, 0, 0.10)], 80)
            tail = bezier([(0, 0, 0.05), (sign * 0.35, -0.50, 0.42), (sign * 0.50, -1.15, 0.75),
                           (sign * 1.05, -2.05, 0.80)], 60)
            for path, width in ((loop, 0.14), (tail, 0.15)):
                n = int(path_length(path) / self.spacing * 1.2)
                t = np.linspace(0, 1, n)
                center = resample(path, n)
                flat = normalize(np.cross(np.gradient(center, axis=0), [0.0, 0.0, 1.0]))
                across = normalize(0.8 * flat + [0.0, 0.0, 0.5])
                v = np.linspace(-1, 1, max(7, int(2 * width / self.spacing * 1.2)))
                w = width * (0.35 + 0.65 * smoothstep(0, 0.2, t))
                grid = front + center[:, None] + across[:, None] * (w[:, None] * v[None])[..., None]
                tone = np.clip(0.55 + 0.35 * np.sin(9 * t + sign)[:, None] + 0.25 * np.abs(v)[None] ** 4, 0, 1)
                self._add(0, grid, sheet_normals(grid), mix(rgb(RIBBON_DARK), rgb(RIBBON_LIGHT), tone), RIBBON_M)
        ball = normalize(self.grain.normal(0, 1, (900, 3)))
        self._add(0, front + (0, 0, 0.08) + ball * (0.15, 0.14, 0.10), ball, RIBBON_LIGHT, RIBBON_M)

    def _stem(self, end: np.ndarray, radius: float, color, material: int) -> np.ndarray:
        end = end - KNOT
        path = bezier([(0, 0, 0), end * (0.15, 0.35, 0.15), end * (0.75, 0.68, 0.75), end], 40)
        pos, nrm = tube(path, radius, self.spacing)
        self._add(pos, 0, nrm, color, material)
        return path

    def _tulip(self, base: np.ndarray) -> None:
        self._item(TULIP_M)
        rng = self.rng
        size, deep, loose = rng.uniform(0.88, 1.10), rng.uniform(0.0, 0.55), rng.uniform(0.35, 1.0)
        path = self._stem(base, 0.055, STEM_COLOR, STEM_M)
        axis = normalize(normalize(path[-1] - path[-6]) + rng.uniform(-0.20, 0.20, 3) + (0, 0, 0.12))
        frame = flower_frame(axis, rng.uniform(0, TAU))
        knots = np.array((0.0, 0.14, 0.42, 0.75, 1.0))
        closed = np.array((0.04, 0.25, 0.35, 0.27, 0.08))
        opened = closed + loose * (np.array((0.04, 0.29, 0.43, 0.41, 0.35)) - closed)
        s = np.linspace(0, 1, int(1.25 * TULIP_HEIGHT / self.spacing))[:, None]
        u = np.linspace(-1, 1, int(1.15 / self.spacing))[None]
        outline = np.sin(math.pi * (0.15 + 0.62 * s)) ** 0.65 * (1 - s ** 6) ** 0.55
        for petal in range(6):
            outer = petal % 2 == 0
            turn, tall, lean, wave = rng.uniform(-0.10, 0.10), rng.uniform(0.93, 1.06), rng.uniform(-0.03, 0.05), rng.uniform(0, TAU)
            angle = TAU * petal / 6 + turn + math.radians(62) * outline * u
            grids = []
            for profile, flare in ((closed, 0.0), (opened, loose)):
                r = np.polyval(np.polyfit(knots, profile, 4), s) * TULIP_WIDTH
                r = r * ((1.07 if outer else 0.90) + 0.060 * u - 0.07 * u ** 2)
                r = r + lean * flare * s ** 2 + 0.020 * np.exp(-(u / 0.10) ** 2) * np.sin(math.pi * s)
                r = r + 0.010 * np.cos(u * 11) * np.sin(math.pi * s)
                r = r + (0.012 * np.sin(5 * u + wave) * np.abs(u) + 0.05 * flare * (1 - u ** 2)) * s ** 5
                height = TULIP_HEIGHT * tall * s * (1.0 if outer else 1.04) - 0.035 * flare * s ** 6
                grids.append(surface_grid(r * np.cos(angle), height, r * np.sin(angle)) * size @ frame)
            border = 0.70 + 0.07 * np.sin(17 * s + wave) + 0.05 * np.sin(31 * s + 2 * wave * np.sign(u)) - 0.30 * smoothstep(0.55, 1.0, s)
            flame = smoothstep(border + 0.20, border - 0.22, np.abs(u))
            color = mix(rgb(PETAL_PALE), rgb(PETAL_PINK), flame * (0.55 + 0.45 * smoothstep(1.0, 0.6, s)))
            heart = np.exp(-(u / (0.48 - 0.22 * s)) ** 2) * smoothstep(0.98, 0.40, s)
            color = mix(color, rgb(PETAL_DEEP), np.clip(0.72 * heart + deep * 0.45 * flame, 0, 1))
            vein = (0.5 + 0.5 * np.cos(u * 14 * (1 - 0.2 * s) + 0.5 * np.sin(5 * s + wave))) ** 3
            color = mix(color, rgb(PETAL_DEEP), 0.30 * vein * flame)
            color = mix(color, rgb(PETAL_PALE), 0.35 * np.exp(-(u / 0.07) ** 2) * smoothstep(0.95, 0.5, s) * smoothstep(0.1, 0.3, s))
            color = mix(color, rgb(PETAL_BASE), 0.85 * smoothstep(0.22, 0.02, s) * np.ones_like(u))
            if not outer:
                color = color * (0.92 - 0.34 * smoothstep(0.35, 0.95, np.abs(u)) * smoothstep(0.98, 0.70, s))[..., None]
            for _ in range(DEW_PER_PETAL if outer else 0):
                ds = (s - rng.uniform(0.25, 0.85)) * TULIP_HEIGHT
                du = (u - rng.uniform(-0.7, 0.7)) * 0.42
                drop = rng.uniform(0.026, 0.040)
                color = color * (1.0 - 0.30 * np.exp(-((ds + 0.9 * drop) ** 2 + du ** 2) / drop ** 2))[..., None]
                color = mix(color, rgb((255, 255, 255)), 0.92 * np.exp(-(ds ** 2 + du ** 2) / (0.75 * drop) ** 2))
            self._add(path[-1], grids[0], sheet_normals(grids[0]), color, TULIP_M, grids[1], sheet_normals(grids[1]))
        for j in range(7):
            out = np.array([math.cos(TAU * j / 6), 0.0, math.sin(TAU * j / 6)]) * (0.0 if j == 6 else 0.13)
            tall = 0.46 if j == 6 else 0.50
            line = np.array([out * 0.4, out + (0, tall * 0.5, 0), out * 1.15 + (0, tall, 0)]) * size @ frame
            pos, nrm = tube(line, (0.05, 0.05, 0.07) if j == 6 else (0.014, 0.018, 0.036), self.spacing)
            tint = np.where(np.linspace(0, 1, len(pos))[:, None, None] > 0.45, rgb(ANTHER_COLOR), rgb(PISTIL_COLOR))
            tint = rgb(PISTIL_COLOR) if j == 6 else tint
            self._add(path[-1], pos, nrm, np.broadcast_to(tint, pos.shape), STEM_M)

    def _leaf(self, k: int) -> None:
        rng = self.rng
        azimuth = TAU * k * 0.618
        reach = rng.uniform(0.7, 1.75)
        x, z = reach * math.sin(azimuth), reach * math.cos(azimuth) * 0.8
        end = np.array([x, dome_height(x, z) - rng.uniform(0.0, 0.55), z]) - KNOT
        self._item(LEAF_M)
        path = resample(bezier([(0, 0, 0), end * (0.2, 0.35, 0.2), end * (0.6, 0.75, 0.6), end], 60),
                        int(5.0 / self.spacing))
        t = np.linspace(0, 1, len(path))[:, None]
        v = np.linspace(-1, 1, int(0.55 / self.spacing))[None]
        out = normalize(np.array([x, 0.0, z]) + 1e-6)
        side = normalize(np.cross([0.0, 1.0, 0.0], out) + rng.uniform(-0.5, 0.5) * out)
        width = rng.uniform(0.17, 0.25) * np.sin(math.pi * np.clip(t, 0.0, 1.0) ** 1.5) ** 0.8
        grid = path[:, None] + side * (width * v)[..., None] + out * (0.10 * v ** 2 * np.ones_like(t))[..., None]
        tone = np.clip(0.20 + 0.60 * t - 0.30 * np.exp(-(v / 0.16) ** 2) + 0.12 * np.cos(v * 16), 0, 1)
        self._add(grid, 0, sheet_normals(grid), mix(rgb(LEAF_DARK), rgb(LEAF_LIGHT), tone), LEAF_M)

    def _spray(self, k: int) -> None:
        rng = self.rng
        azimuth, reach = TAU * k * 0.618, 1.85 * math.sqrt((k + 0.5) / SPRAY_COUNT)
        x, z = reach * math.sin(azimuth), reach * math.cos(azimuth) * (0.55 if math.cos(azimuth) > 0 else 0.85)
        x *= 0.82 if z > 0 else 1.0
        lift = 0.75 + 0.35 * rng.random() if z < -0.3 else 0.30 * rng.random() + 0.42
        end = np.array([x, dome_height(x, z) + lift, z])
        self._item(BLOSSOM_M)
        path = self._stem(end, 0.014, TWIG_COLOR, STEM_M)
        color = rgb(BLOSSOM_COLORS[rng.integers(len(BLOSSOM_COLORS))])
        ball = normalize(self.grain.normal(0, 1, (max(30, int(0.10 / self.spacing ** 2)), 3)))
        for j in range(BLOSSOMS_PER_SPRAY):
            root = path[int(len(path) * rng.uniform(0.80, 0.99))]
            end = root + normalize(rng.normal(0, 1, 3) + (0, 0.9, 0)) * rng.uniform(0.16, 0.44)
            twig = root + (end - root) * np.linspace(0, 1, max(4, int(0.5 / self.spacing)))[:, None]
            self._add(twig, 0, np.broadcast_to([0.0, 0.5, 0.8], twig.shape), rgb(TWIG_COLOR) * 0.9, STEM_M)
            self._add(end, ball * rng.uniform(0.032, 0.054), ball, color * rng.uniform(0.85, 1.05), BLOSSOM_M)

    def positions(self) -> tuple[np.ndarray, np.ndarray]:
        opened = self.open.astype(np.float32)[self.item][:, None]
        pos = KNOT.astype(np.float32) + self.offset + (self.local + self.opening * opened)
        pos += self.lean[self.item] * self.bend[:, None]
        return pos.astype(np.float32), opened


class Petals:
    ROWS, COLS = 13, 10

    def __init__(self):
        rng = np.random.default_rng(SEED + 3)
        n = PETAL_COUNT
        s, u = np.linspace(0, 1, self.ROWS)[:, None], np.linspace(-1, 1, self.COLS)[None]
        width = 0.40 * np.sin(math.pi * (0.10 + 0.82 * s)) ** 0.7
        grid = surface_grid(width * u, 0.16 * u ** 2 + 0.22 * (s - 0.5) ** 2, s - 0.5)
        self.shape = grid.reshape(-1, 3).astype(np.float32)
        self.normal = sheet_normals(grid).reshape(-1, 3).astype(np.float32)
        tone = mix(rgb(PETAL_BASE), rgb(PETAL_PINK), smoothstep(0.0, 0.35, s) * np.ones_like(u))
        tone = mix(tone, rgb(PETAL_PALE), 0.7 * np.abs(u) ** 2 * np.ones_like(s)).reshape(-1, 3)
        self.color = (tone[None] * rng.uniform(0.82, 1.05, (n, 1, 1))).reshape(-1, 3).astype(np.float32)
        self.size = rng.uniform(*PETAL_SIZE, n)
        self.axis = normalize(rng.normal(0, 1, (n, 3)))
        self.angle = rng.uniform(0, TAU, n)
        self.level = (np.arange(n) * 0.618) % 1.0
        side = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
        self.home = side * rng.uniform(0.2, 1.0, n) ** 0.6 * VIEW_WIDTH * 0.52
        self.depth = np.where(np.arange(n) % 4 == 0, 2.7, -3.2)

    def points(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pos = np.stack([self.home, 5.7 - 11.6 * self.level, self.depth], axis=1)
        size = self.size * smoothstep(0.0, 0.03, self.level) * smoothstep(1.0, 0.97, self.level)
        size = size * (1.0 - smoothstep(0.2, -0.5, pos[:, 0]) * smoothstep(-4.0, -4.7, pos[:, 1]))
        pick = np.flatnonzero(size > 0.01)
        axis, c, s = self.axis[pick], np.cos(self.angle[pick])[:, None, None], np.sin(self.angle[pick])[:, None, None]
        zero = np.zeros(len(pick))
        cross = np.array([[zero, -axis[:, 2], axis[:, 1]], [axis[:, 2], zero, -axis[:, 0]],
                          [-axis[:, 1], axis[:, 0], zero]]).transpose(2, 0, 1)
        spin = np.eye(3) * c + cross * s + axis[:, :, None] * axi
