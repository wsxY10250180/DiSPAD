#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Mine qualitative anomaly-detection heatmap examples where your method is visibly better than baselines.

Expected heatmap layout:
    heatmap/<method>/<dataset>/<category>/test/<anomaly_type>/<xxx>.tiff
    heatmap/<method>/<dataset>/seed=<n>/<category>/test/<anomaly_type>/<xxx>.tiff
    A single seed folder is detected automatically. With multiple seeds, select
    one using --heatmap-seed.

Expected dataset layout when using the unified --data-root / --dataset-root argument:
    <data-root>/<category>/test/<anomaly_type>/<xxx>.<ext>
    <data-root>/<category>/ground_truth/<anomaly_type>/<xxx>.<ext>

If --data-root points to a parent folder containing multiple datasets, this is also supported:
    <data-root>/<dataset>/<category>/test/<anomaly_type>/<xxx>.<ext>
    <data-root>/<dataset>/<category>/ground_truth/<anomaly_type>/<xxx>.<ext>

In other words, one dataset root is used for both RGB images and GT masks.

Normal folders named "good" or "ok" are excluded by default.

Selection strategies:
    --selection-strategy visual (default): rank by the existing visual quality margin.
    --selection-strategy pixel: rank by the mean of per-image P-AUROC, pixel AP,
        and AU-PRO, relative to the best baseline. Use --pixel-metrics to select
        a subset. AU-PRO uses 8-connected GT regions and FPR <= 0.3 by default.
        Pixel metrics use raw scores resized to GT resolution; --norm only affects
        their display. These are per-image metrics for selecting examples.

Important matching behavior in this v3 fixed version:
    - Your method's heatmap tree is the canonical sample list.
    - Baseline heatmaps are matched only in the exact same dataset/category/anomaly folder.
    - Ambiguous same-stem files are skipped by default instead of silently overwritten.
    - RGB/GT recursive fallback matching is disabled by default.
    - RGB/GT extension matching is case-insensitive (e.g. VisA .JPG is supported).
    - Overlays preserve the original RGB geometry.

Outputs:
    - path_audit.csv                 exact RGB / GT / heatmap files actually used
    - all_method_metrics.csv        per-sample, per-method metrics
    - ranked_samples.csv            samples ranked by ours - best_baseline margin
    - top_by_category.csv           top candidates per dataset/category
    - contact_sheets/*.png          visual sheets for quick manual review
    - missing_masks.txt / missing_methods.txt

Example:
    python mine_qualitative_cases.py \
        --heatmap-root heatmap \
        --data-root /path/to/dataset \
        --ours Ours \
        --out-dir qual_mining \
        --top-per-category 10 \
        --top-global 100

To select using common pixel metrics, append:
    --selection-strategy pixel --pixel-metrics auroc ap aupro
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    def tqdm(x, **kwargs):
        return x

try:
    from sklearn.metrics import average_precision_score
except Exception:  # pragma: no cover
    average_precision_score = None

try:
    import matplotlib.cm as cm
except Exception:  # pragma: no cover
    cm = None


IMAGE_EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp", ".webp", ".npy"}
MASK_EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp", ".webp", ".npy"}

# Pillow changed resampling constants in newer versions. These aliases keep the
# script compatible while using high-quality interpolation for clear sheets.
try:  # Pillow >= 9
    RESAMPLE_NEAREST = Image.Resampling.NEAREST
    RESAMPLE_BILINEAR = Image.Resampling.BILINEAR
    RESAMPLE_LANCZOS = Image.Resampling.LANCZOS
except AttributeError:  # pragma: no cover - older Pillow
    RESAMPLE_NEAREST = Image.NEAREST
    RESAMPLE_BILINEAR = Image.BILINEAR
    RESAMPLE_LANCZOS = Image.LANCZOS


@dataclass(frozen=True)
class SampleKey:
    dataset: str
    category: str
    anomaly_type: str
    stem: str

    @property
    def short_id(self) -> str:
        return f"{self.dataset}/{self.category}/{self.anomaly_type}/{self.stem}"

    @property
    def safe_id(self) -> str:
        return sanitize_filename(self.short_id.replace("/", "__"))


@dataclass
class SamplePack:
    key: SampleKey
    method_paths: Dict[str, Path]
    mask_path: Optional[Path] = None
    image_path: Optional[Path] = None


@dataclass
class MethodMetric:
    method: str
    quality: float
    ap: float
    dice: float
    iou: float
    contrast: float
    cnr: float
    fg_mean: float
    bg_mean: float
    bg_p95: float
    top_precision: float
    top_cover: float
    auroc: float = float("nan")
    aupro: float = float("nan")


def sanitize_filename(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)


def parse_weights(s: str) -> Dict[str, float]:
    """
    Parse weight string like: ap=1,dice=0.7,contrast=0.3,cover=0.3,bg=0.2
    Supported keys: ap, dice, contrast, cnr, top_precision, cover, bg.
    """
    defaults = {
        "ap": 1.0,
        "dice": 0.7,
        "contrast": 0.3,
        "cnr": 0.0,
        "top_precision": 0.25,
        "cover": 0.25,
        "bg": 0.2,
    }
    if not s:
        return defaults
    out = defaults.copy()
    for item in s.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Invalid weight item: {item!r}. Use key=value.")
        k, v = item.split("=", 1)
        k = k.strip()
        if k not in defaults:
            raise ValueError(f"Unsupported weight key: {k}. Supported: {sorted(defaults)}")
        out[k] = float(v)
    return out


def list_method_names(heatmap_root: Path, user_methods: Optional[Sequence[str]]) -> List[str]:
    if user_methods:
        return list(user_methods)
    methods = [p.name for p in sorted(heatmap_root.iterdir()) if p.is_dir()]
    if not methods:
        raise FileNotFoundError(f"No method folders found under {heatmap_root}")
    return methods



HEATMAP_EXT_PRIORITY = [".npy", ".tiff", ".tif", ".png", ".bmp", ".webp", ".jpg", ".jpeg"]
DATA_IMAGE_EXT_PRIORITY = [".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".webp"]


def _ext_rank(path: Path, priority: Sequence[str]) -> int:
    try:
        return list(priority).index(path.suffix.lower())
    except ValueError:
        return len(priority)


def _choose_unique_file(candidates: Sequence[Path], priority: Sequence[str]) -> Tuple[Optional[Path], List[Path]]:
    """Return a deterministic candidate and the full ambiguity set.

    A single candidate is always safe. Multiple candidates are considered ambiguous;
    the first value is only a deterministic suggestion and should not be used in
    strict mode without an explicit opt-in.
    """
    uniq = sorted({p.resolve() for p in candidates if p.is_file()}, key=lambda p: (_ext_rank(p, priority), str(p)))
    if not uniq:
        return None, []
    return uniq[0], uniq


def resolve_heatmap_dataset_root(dataset_root: Path, seed: Optional[int] = None) -> Path:
    """Locate category folders directly or under one explicitly selected seed."""
    if not dataset_root.is_dir():
        return dataset_root
    subdirs = [path for path in dataset_root.iterdir() if path.is_dir()]
    if any((path / "test").is_dir() for path in subdirs):
        return dataset_root
    seed_dirs = [path for path in subdirs if re.fullmatch(r"seed=\d+", path.name)]
    if not seed_dirs:
        return dataset_root
    if seed is not None:
        selected = dataset_root / f"seed={seed}"
        if not selected.is_dir():
            raise FileNotFoundError(f"Selected heatmap seed folder does not exist: {selected}")
        return selected
    if len(seed_dirs) == 1:
        return seed_dirs[0]
    raise ValueError(
        f"Multiple heatmap seed folders under {dataset_root}; select one with --heatmap-seed."
    )


def scan_heatmaps_strict(
    heatmap_root: Path,
    methods: Sequence[str],
    ours: str,
    exclude_types: Sequence[str],
    dataset_filter: Optional[Sequence[str]] = None,
    category_filter: Optional[Sequence[str]] = None,
    allow_ambiguous: bool = False,
    heatmap_seed: Optional[int] = None,
) -> Tuple[Dict[SampleKey, Dict[str, Path]], List[str]]:
    """Strictly align heatmaps using the *ours* tree as the canonical sample list.

    Unlike the old union-by-stem scanner, this never silently overwrites duplicate
    stems and never searches a different category/anomaly folder.  For each ours
    sample, every baseline must come from exactly:

        heatmap/<method>/<dataset>/<category>/test/<anomaly_type>/

    with the same stem.  Exact same filename is preferred.  Multiple files with the
    same stem are reported as ambiguous and skipped unless --allow-ambiguous-heatmaps
    is explicitly enabled.
    """
    exclude_set = {x.lower() for x in exclude_types}
    dataset_set = set(dataset_filter) if dataset_filter else None
    category_set = set(category_filter) if category_filter else None
    ambiguities: List[str] = []
    samples: Dict[SampleKey, Dict[str, Path]] = {}

    ours_root = heatmap_root / ours
    if not ours_root.is_dir():
        raise FileNotFoundError(f"Ours heatmap folder not found: {ours_root}")

    # Canonical samples come only from ours.
    for dataset_dir in sorted(p for p in ours_root.iterdir() if p.is_dir()):
        dataset = dataset_dir.name
        if dataset_set and dataset not in dataset_set:
            continue
        category_root = resolve_heatmap_dataset_root(dataset_dir, heatmap_seed)
        for category_dir in sorted(p for p in category_root.iterdir() if p.is_dir()):
            category = category_dir.name
            if category_set and category not in category_set:
                continue
            test_dir = category_dir / "test"
            if not test_dir.is_dir():
                continue
            for anomaly_dir in sorted(p for p in test_dir.iterdir() if p.is_dir()):
                anomaly_type = anomaly_dir.name
                if anomaly_type.lower() in exclude_set:
                    continue
                by_stem: Dict[str, List[Path]] = defaultdict(list)
                for hp in sorted(anomaly_dir.iterdir()):
                    if hp.is_file() and hp.suffix.lower() in IMAGE_EXTS:
                        by_stem[hp.stem].append(hp)
                for stem, cands in by_stem.items():
                    chosen, all_cands = _choose_unique_file(cands, HEATMAP_EXT_PRIORITY)
                    if chosen is None:
                        continue
                    key = SampleKey(dataset, category, anomaly_type, stem)
                    if len(all_cands) > 1:
                        ambiguities.append(
                            f"OURS {key.short_id}: multiple heatmaps: " + " | ".join(map(str, all_cands))
                        )
                        if not allow_ambiguous:
                            continue
                    samples[key] = {ours: chosen}

    baseline_roots = {}
    for dataset in sorted({key.dataset for key in samples}):
        for method in methods:
            if method != ours:
                baseline_roots[(method, dataset)] = resolve_heatmap_dataset_root(
                    heatmap_root / method / dataset, heatmap_seed,
                )

    # Resolve each baseline only inside the exact corresponding folder.
    for key, paths in samples.items():
        ours_path = paths[ours]
        for method in methods:
            if method == ours:
                continue
            d = baseline_roots[(method, key.dataset)] / key.category / "test" / key.anomaly_type
            if not d.is_dir():
                continue
            exact = d / ours_path.name
            if exact.is_file() and exact.suffix.lower() in IMAGE_EXTS:
                paths[method] = exact
                continue
            cands = [p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS and p.stem == key.stem]
            chosen, all_cands = _choose_unique_file(cands, HEATMAP_EXT_PRIORITY)
            if chosen is None:
                continue
            if len(all_cands) > 1:
                ambiguities.append(
                    f"{method} {key.short_id}: multiple heatmaps: " + " | ".join(map(str, all_cands))
                )
                if not allow_ambiguous:
                    continue
            paths[method] = chosen

    return samples, ambiguities


def _stem_variants_for_data(stem: str, mask: bool = False) -> List[str]:
    """Generate conservative filename-stem variants for RGB/mask matching."""
    variants: List[str] = []
    def add(x: str) -> None:
        if x and x not in variants:
            variants.append(x)
    add(stem)
    # Heatmaps are occasionally saved as e.g. 000.png.tiff -> hp.stem == '000.png'.
    lower = stem.lower()
    for ext in DATA_IMAGE_EXT_PRIORITY:
        if lower.endswith(ext):
            add(stem[:-len(ext)])
    if stem.endswith("_mask"):
        add(stem[:-5])
    if mask:
        for base in list(variants):
            add(base + "_mask")
    return variants


def resolve_data_path_strict(
    root: Path,
    key: SampleKey,
    kind: str,
    mask_exts: Sequence[str],
    allow_ambiguous: bool = False,
) -> Tuple[Optional[Path], List[Path]]:
    """Resolve RGB or GT only inside the exact expected directory.

    Important: matching is case-insensitive for file extensions. This is required for
    VisA, where RGB files are commonly stored as ``.JPG`` while many scripts search
    only for ``.jpg``. We inspect the exact directory instead of constructing only
    lowercase filenames, so ``000.JPG`` correctly matches heatmap stem ``000``.

    The directory itself remains strict, preventing accidental cross-category/sample
    matches such as another ``000.JPG`` elsewhere in the dataset.
    """
    if kind not in {"image", "mask"}:
        raise ValueError(kind)

    if kind == "image":
        middle = "test"
        exts = DATA_IMAGE_EXT_PRIORITY
        stems = _stem_variants_for_data(key.stem, mask=False)
    else:
        middle = "ground_truth"
        exts = list(mask_exts)
        stems = _stem_variants_for_data(key.stem, mask=True)

    allowed_exts = {
        (str(ext).lower() if str(ext).startswith(".") else "." + str(ext).lower())
        for ext in exts
    }
    stem_set = set(stems)
    stem_set_lower = {x.lower() for x in stems}

    prefixes = [
        root / key.category / middle / key.anomaly_type,
        root / key.dataset / key.category / middle / key.anomaly_type,
    ]

    cands: List[Path] = []
    seen_dirs = set()
    for prefix in prefixes:
        try:
            rp = prefix.resolve()
        except Exception:
            rp = prefix
        if rp in seen_dirs or not prefix.is_dir():
            continue
        seen_dirs.add(rp)

        # Scan only this exact directory. p.suffix.lower() makes .JPG/.PNG etc work.
        for p in prefix.iterdir():
            if not p.is_file() or p.suffix.lower() not in allowed_exts:
                continue
            if p.stem in stem_set or p.stem.lower() in stem_set_lower:
                cands.append(p)

    priority = DATA_IMAGE_EXT_PRIORITY if kind == "image" else list(mask_exts)
    chosen, all_cands = _choose_unique_file(cands, priority)
    if len(all_cands) > 1 and not allow_ambiguous:
        return None, all_cands
    return chosen, all_cands

def scan_heatmaps(
    heatmap_root: Path,
    methods: Sequence[str],
    exclude_types: Sequence[str],
    dataset_filter: Optional[Sequence[str]] = None,
    category_filter: Optional[Sequence[str]] = None,
) -> Dict[SampleKey, Dict[str, Path]]:
    """Scan heatmap/<method>/<dataset>/<category>/test/<anomaly_type>/<file>."""
    exclude_set = {x.lower() for x in exclude_types}
    dataset_set = set(dataset_filter) if dataset_filter else None
    category_set = set(category_filter) if category_filter else None

    samples: Dict[SampleKey, Dict[str, Path]] = defaultdict(dict)

    for method in methods:
        method_root = heatmap_root / method
        if not method_root.is_dir():
            print(f"[WARN] method folder not found: {method_root}", file=sys.stderr)
            continue
        for dataset_dir in sorted([p for p in method_root.iterdir() if p.is_dir()]):
            dataset = dataset_dir.name
            if dataset_set and dataset not in dataset_set:
                continue
            for category_dir in sorted([p for p in dataset_dir.iterdir() if p.is_dir()]):
                category = category_dir.name
                if category_set and category not in category_set:
                    continue
                test_dir = category_dir / "test"
                if not test_dir.is_dir():
                    continue
                for anomaly_dir in sorted([p for p in test_dir.iterdir() if p.is_dir()]):
                    anomaly_type = anomaly_dir.name
                    if anomaly_type.lower() in exclude_set:
                        continue
                    for hp in sorted(anomaly_dir.iterdir()):
                        if not hp.is_file() or hp.suffix.lower() not in IMAGE_EXTS:
                            continue
                        stem = hp.stem
                        key = SampleKey(dataset, category, anomaly_type, stem)
                        samples[key][method] = hp
    return dict(samples)


def candidate_mask_paths(mask_root: Path, key: SampleKey, mask_exts: Optional[Sequence[str]] = None) -> List[Path]:
    """Common MVTec/VisA-like mask path candidates."""
    stems = [key.stem, f"{key.stem}_mask", key.stem.replace("_mask", "")]
    rel_prefixes = [
        # Most common when the provided root is the dataset folder itself:
        #   root/category/ground_truth/anomaly_type/file.ext
        Path(key.category) / "ground_truth" / key.anomaly_type,
        Path(key.category) / "gt" / key.anomaly_type,
        Path(key.category) / "mask" / key.anomaly_type,
        Path(key.category) / "masks" / key.anomaly_type,
        Path(key.category) / "test" / key.anomaly_type,
        # Also support a parent folder that contains dataset folders:
        #   root/dataset/category/ground_truth/anomaly_type/file.ext
        Path(key.dataset) / key.category / "ground_truth" / key.anomaly_type,
        Path(key.dataset) / key.category / "gt" / key.anomaly_type,
        Path(key.dataset) / key.category / "mask" / key.anomaly_type,
        Path(key.dataset) / key.category / "masks" / key.anomaly_type,
        Path(key.dataset) / key.category / "test" / key.anomaly_type,
        Path(key.dataset) / "ground_truth" / key.category / key.anomaly_type,
        Path(key.dataset) / "masks" / key.category / key.anomaly_type,
        Path("ground_truth") / key.dataset / key.category / key.anomaly_type,
        Path("masks") / key.dataset / key.category / key.anomaly_type,
    ]
    exts = list(mask_exts) if mask_exts is not None else list(MASK_EXTS)
    out: List[Path] = []
    for prefix in rel_prefixes:
        for stem in stems:
            for ext in exts:
                out.append(mask_root / prefix / f"{stem}{ext}")
    return out


def candidate_mask_paths_in_dir(mask_dir: Path, key: SampleKey, mask_exts: Optional[Sequence[str]] = None) -> List[Path]:
    """Candidates when user explicitly points to one or more mask directories."""
    stems = [key.stem, f"{key.stem}_mask", key.stem.replace("_mask", "")]
    exts = list(mask_exts) if mask_exts is not None else list(MASK_EXTS)
    rel_prefixes = [
        Path("."),
        Path(key.anomaly_type),
        Path(key.category) / key.anomaly_type,
        Path(key.category) / "ground_truth" / key.anomaly_type,
        Path(key.category) / "gt" / key.anomaly_type,
        Path(key.category) / "mask" / key.anomaly_type,
        Path(key.category) / "masks" / key.anomaly_type,
        Path(key.category) / "test" / key.anomaly_type,
        Path(key.dataset) / key.category / key.anomaly_type,
        Path(key.dataset) / key.category / "ground_truth" / key.anomaly_type,
        Path(key.dataset) / key.category / "gt" / key.anomaly_type,
        Path(key.dataset) / key.category / "mask" / key.anomaly_type,
        Path(key.dataset) / key.category / "masks" / key.anomaly_type,
        Path(key.dataset) / key.category / "test" / key.anomaly_type,
    ]
    out: List[Path] = []
    for prefix in rel_prefixes:
        for stem in stems:
            for ext in exts:
                out.append(mask_dir / prefix / f"{stem}{ext}")
    return out


def normalize_exts(exts: Optional[Sequence[str]]) -> List[str]:
    if not exts:
        return sorted(MASK_EXTS)
    out = []
    for ext in exts:
        ext = ext.strip().lower()
        if not ext:
            continue
        if not ext.startswith("."):
            ext = "." + ext
        out.append(ext)
    return sorted(set(out))


def candidate_image_paths(image_root: Path, key: SampleKey) -> List[Path]:
    stems = [key.stem, key.stem.replace("_mask", "")]
    rel_prefixes = [
        # Most common when the provided root is the dataset folder itself:
        #   root/category/test/anomaly_type/file.ext
        Path(key.category) / "test" / key.anomaly_type,
        # Also support a parent folder that contains dataset folders:
        #   root/dataset/category/test/anomaly_type/file.ext
        Path(key.dataset) / key.category / "test" / key.anomaly_type,
        Path(key.dataset) / "test" / key.category / key.anomaly_type,
        Path("images") / key.dataset / key.category / "test" / key.anomaly_type,
    ]
    out: List[Path] = []
    for prefix in rel_prefixes:
        for stem in stems:
            for ext in IMAGE_EXTS - {".npy"}:
                out.append(image_root / prefix / f"{stem}{ext}")
    return out


def find_existing(candidates: Sequence[Path]) -> Optional[Path]:
    for p in candidates:
        if p.is_file():
            return p
    return None


def fallback_glob(root: Path, key: SampleKey, exts: Sequence[str], kind: str) -> Optional[Path]:
    """Last-resort search. Slower, but helps when dataset layout differs."""
    if not root.is_dir():
        return None
    stem_variants = {key.stem, f"{key.stem}_mask", key.stem.replace("_mask", "")}
    # Prefer paths containing dataset/category/anomaly_type.
    candidates: List[Tuple[int, Path]] = []
    for ext in exts:
        for stem in stem_variants:
            for p in root.rglob(f"{stem}{ext}"):
                path_str = str(p).replace(os.sep, "/")
                score = 0
                for token in [key.dataset, key.category, key.anomaly_type]:
                    if f"/{token}/" in f"/{path_str}/":
                        score += 1
                if kind == "mask" and ("ground_truth" in path_str or "mask" in path_str or "gt" in path_str):
                    score += 2
                if kind == "image" and "/test/" in path_str:
                    score += 2
                candidates.append((score, p))
    if not candidates:
        return None
    candidates.sort(key=lambda x: (-x[0], len(str(x[1]))))
    return candidates[0][1]


def load_array(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        arr = np.load(path)
    else:
        try:
            with Image.open(path) as img:
                arr = np.asarray(img)
        except OSError:
            if path.suffix.lower() not in {".tif", ".tiff"}:
                raise
            # AnomalyDINO writes float64 TIFFs, which Pillow cannot decode.
            try:
                from tifffile import imread
            except ImportError as exc:
                raise ImportError(f"Reading {path} requires tifffile; install it with pip install tifffile.") from exc
            arr = imread(path)
    arr = np.asarray(arr)
    if arr.ndim == 3:
        # If a heatmap was saved as RGB/colormap, convert to luminance.
        # Ranking is most reliable when raw grayscale heatmaps are provided.
        arr = arr[..., :3].astype(np.float32)
        arr = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    elif arr.ndim > 3:
        arr = np.squeeze(arr)
        if arr.ndim == 3:
            arr = arr[..., 0]
    arr = arr.astype(np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr


def load_mask(path: Path) -> np.ndarray:
    arr = load_array(path)
    if arr.max() > 1.0:
        return arr > 0
    return arr > 0.5


def resize_array(arr: np.ndarray, shape_hw: Tuple[int, int], nearest: bool = False) -> np.ndarray:
    h, w = shape_hw
    if arr.shape[:2] == (h, w):
        return arr
    mode = RESAMPLE_NEAREST if nearest else RESAMPLE_BILINEAR
    img = Image.fromarray(arr.astype(np.float32))
    img = img.resize((w, h), resample=mode)
    return np.asarray(img).astype(np.float32)


def normalize_single(arr: np.ndarray, low_pct: float, high_pct: float) -> np.ndarray:
    vmin = np.percentile(arr, low_pct)
    vmax = np.percentile(arr, high_pct)
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin + 1e-12:
        mn, mx = float(np.min(arr)), float(np.max(arr))
        if mx <= mn + 1e-12:
            return np.zeros_like(arr, dtype=np.float32)
        vmin, vmax = mn, mx
    out = (arr - vmin) / (vmax - vmin + 1e-12)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def normalize_heatmaps(
    heatmaps: Dict[str, np.ndarray],
    mode: str,
    low_pct: float,
    high_pct: float,
) -> Dict[str, np.ndarray]:
    if mode == "none":
        return {m: h.astype(np.float32) for m, h in heatmaps.items()}
    if mode == "per_heatmap":
        return {m: normalize_single(h, low_pct, high_pct) for m, h in heatmaps.items()}
    if mode == "sample_joint":
        vals = np.concatenate([h.ravel() for h in heatmaps.values()])
        vmin = np.percentile(vals, low_pct)
        vmax = np.percentile(vals, high_pct)
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin + 1e-12:
            vmin, vmax = float(np.min(vals)), float(np.max(vals))
        if vmax <= vmin + 1e-12:
            return {m: np.zeros_like(h, dtype=np.float32) for m, h in heatmaps.items()}
        return {m: np.clip((h - vmin) / (vmax - vmin + 1e-12), 0.0, 1.0).astype(np.float32)
                for m, h in heatmaps.items()}
    raise ValueError(f"Unknown norm mode: {mode}")


def fallback_average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = y_true.astype(np.uint8).ravel()
    y_score = y_score.astype(np.float64).ravel()
    pos = int(y_true.sum())
    if pos == 0:
        return float("nan")
    order = np.argsort(-y_score, kind="mergesort")
    y = y_true[order]
    sorted_scores = y_score[order]
    # Evaluate complete tied-score groups, as average_precision_score does.
    ends = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(y) - 1]
    tp = np.cumsum(y)[ends]
    precision = tp / (ends + 1)
    recall_steps = np.diff(np.r_[0, tp]) / pos
    return float(np.sum(precision * recall_steps))


def compute_average_precision(gt: np.ndarray, score: np.ndarray) -> float:
    y_true = gt.astype(np.uint8).ravel()
    y_score = score.astype(np.float64).ravel()
    if y_true.sum() == 0:
        return float("nan")
    if average_precision_score is not None:
        return float(average_precision_score(y_true, y_score))
    return fallback_average_precision(y_true, y_score)


def compute_pixel_auc_metrics(
    gt: np.ndarray, score: np.ndarray, pro_fpr_limit: float = 0.3,
) -> Tuple[float, float]:
    """Return per-image pixel AUROC and normalized AU-PRO over all score thresholds.

    Each 8-connected GT region contributes equal total weight to PRO. Tied scores
    enter the prediction together. Interpolation clips the PRO curve exactly at
    the requested FPR limit, including when the first FPR step exceeds that limit.
    """
    from scipy.ndimage import label

    foreground = np.asarray(gt, dtype=bool)
    scores = np.asarray(score, dtype=np.float64)
    if foreground.shape != scores.shape or foreground.ndim != 2:
        raise ValueError("Pixel metrics require matching 2D GT and score arrays.")
    if not np.isfinite(scores).all():
        raise ValueError("Pixel metrics require finite anomaly scores.")
    if not 0 < pro_fpr_limit <= 1:
        raise ValueError("PRO FPR limit must be in (0, 1].")
    positives = int(foreground.sum())
    negatives = foreground.size - positives
    if positives == 0 or negatives == 0:
        return float("nan"), float("nan")

    regions, count = label(foreground, structure=np.ones((3, 3), dtype=np.uint8))
    region_sizes = np.bincount(regions.ravel())
    region_weights = np.zeros(count + 1, dtype=np.float64)
    region_weights[1:] = 1.0 / (count * region_sizes[1:])

    order = np.argsort(-scores.ravel(), kind="mergesort")
    sorted_scores = scores.ravel()[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_scores)), scores.size - 1]
    true_positives = np.cumsum(foreground.ravel()[order], dtype=np.float64)[ends]
    fprs = np.r_[0.0, (ends + 1 - true_positives) / negatives]
    tprs = np.r_[0.0, true_positives / positives]
    region_hits = np.cumsum(region_weights[regions.ravel()[order]])[ends]
    pros = np.r_[0.0, region_hits]
    auroc = np.sum(np.diff(fprs) * (tprs[:-1] + tprs[1:]) * 0.5)

    cut = np.searchsorted(fprs, pro_fpr_limit, side="right")
    clipped_fprs = np.r_[fprs[:cut], pro_fpr_limit]
    clipped_pros = np.r_[pros[:cut], np.interp(pro_fpr_limit, fprs, pros)]
    aupro = np.sum(np.diff(clipped_fprs) * (clipped_pros[:-1] + clipped_pros[1:]) * 0.5)
    return float(np.clip(auroc, 0, 1)), float(np.clip(aupro / pro_fpr_limit, 0, 1))


def best_dice_iou(gt: np.ndarray, score: np.ndarray) -> Tuple[float, float]:
    y = gt.astype(bool).ravel()
    s = score.astype(np.float64).ravel()
    pos = int(y.sum())
    if pos == 0:
        return float("nan"), float("nan")
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted).astype(np.float64)
    pred_pos = np.arange(1, len(y_sorted) + 1, dtype=np.float64)
    fp = pred_pos - tp
    fn = pos - tp
    dice = (2.0 * tp) / np.maximum(2.0 * tp + fp + fn, 1e-12)
    iou = tp / np.maximum(tp + fp + fn, 1e-12)
    best_idx = int(np.argmax(dice))
    return float(dice[best_idx]), float(iou[best_idx])


def top_region_metrics(gt: np.ndarray, score: np.ndarray, top_ratio: float) -> Tuple[float, float]:
    y = gt.astype(bool).ravel()
    s = score.ravel()
    pos = int(y.sum())
    if pos == 0:
        return float("nan"), float("nan")
    k = max(1, int(round(len(s) * top_ratio)))
    k = min(k, len(s))
    idx = np.argpartition(-s, kth=k - 1)[:k]
    hits = int(y[idx].sum())
    precision = hits / k
    cover = hits / pos
    return float(precision), float(cover)


def compute_metric(
    gt: np.ndarray, score: np.ndarray, method: str, weights: Dict[str, float], top_ratio: float,
    *, selection_strategy: str = "visual", pixel_metrics: Sequence[str] = ("auroc", "ap", "aupro"),
    pro_fpr_limit: float = 0.3,
) -> MethodMetric:
    fg = score[gt]
    bg = score[~gt]
    if len(fg) == 0:
        return MethodMetric(method, *(float("nan"),) * 11)
    if len(bg) == 0:
        bg = np.array([0.0], dtype=np.float32)
    ap = compute_average_precision(gt, score)
    dice, iou = best_dice_iou(gt, score)
    fg_mean = float(np.mean(fg))
    bg_mean = float(np.mean(bg))
    contrast = fg_mean - bg_mean
    cnr = contrast / (float(np.std(bg)) + 1e-6)
    # Avoid one noisy CNR term dominating the quality score.
    cnr_squashed = math.tanh(cnr / 3.0)
    bg_p95 = float(np.percentile(bg, 95))
    top_precision, top_cover = top_region_metrics(gt, score, top_ratio)
    auroc, aupro = float("nan"), float("nan")
    if selection_strategy == "pixel":
        auroc, aupro = compute_pixel_auc_metrics(gt, score, pro_fpr_limit)
        metric_values = {"auroc": auroc, "ap": ap, "aupro": aupro}
        quality = float(np.mean([metric_values[name] for name in pixel_metrics]))
    else:
        quality = (
            weights["ap"] * ap
            + weights["dice"] * dice
            + weights["contrast"] * contrast
            + weights["cnr"] * cnr_squashed
            + weights["top_precision"] * top_precision
            + weights["cover"] * top_cover
            - weights["bg"] * bg_p95
        )
    return MethodMetric(
        method=method,
        quality=float(quality),
        ap=float(ap),
        dice=float(dice),
        iou=float(iou),
        contrast=float(contrast),
        cnr=float(cnr),
        fg_mean=float(fg_mean),
        bg_mean=float(bg_mean),
        bg_p95=float(bg_p95),
        top_precision=float(top_precision),
        top_cover=float(top_cover),
        auroc=auroc,
        aupro=aupro,
    )


def read_heatmaps_for_sample(pack: SamplePack, methods_order: Sequence[str], target_shape: Tuple[int, int]) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for m in methods_order:
        if m not in pack.method_paths:
            continue
        arr = load_array(pack.method_paths[m])
        arr = resize_array(arr, target_shape, nearest=False)
        out[m] = arr
    return out


def write_csv(path: Path, rows: List[dict], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def format_float(x: float) -> str:
    if x is None or not np.isfinite(x):
        return "nan"
    return f"{x:.6f}"


def method_metric_to_row(key: SampleKey, metric: MethodMetric, mask_area: int, path: Path) -> dict:
    return {
        "dataset": key.dataset,
        "category": key.category,
        "anomaly_type": key.anomaly_type,
        "stem": key.stem,
        "sample_id": key.short_id,
        "method": metric.method,
        "mask_area": mask_area,
        "quality": format_float(metric.quality),
        "auroc": format_float(metric.auroc),
        "aupro": format_float(metric.aupro),
        "ap": format_float(metric.ap),
        "dice": format_float(metric.dice),
        "iou": format_float(metric.iou),
        "contrast": format_float(metric.contrast),
        "cnr": format_float(metric.cnr),
        "fg_mean": format_float(metric.fg_mean),
        "bg_mean": format_float(metric.bg_mean),
        "bg_p95": format_float(metric.bg_p95),
        "top_precision": format_float(metric.top_precision),
        "top_cover": format_float(metric.top_cover),
        "heatmap_path": str(path),
    }


def summary_row(
    key: SampleKey,
    metrics: Dict[str, MethodMetric],
    ours: str,
    baselines: Sequence[str],
    mask_area: int,
    mask_path: Path,
    image_path: Optional[Path],
) -> dict:
    ours_m = metrics[ours]
    valid_baselines = [m for m in baselines if m in metrics and np.isfinite(metrics[m].quality)]
    if valid_baselines:
        best_m_name = max(valid_baselines, key=lambda m: metrics[m].quality)
        best_m = metrics[best_m_name]
    else:
        best_m_name = ""
        best_m = None

    def val(method_metric: Optional[MethodMetric], attr: str) -> float:
        return getattr(method_metric, attr) if method_metric is not None else float("nan")

    row = {
        "dataset": key.dataset,
        "category": key.category,
        "anomaly_type": key.anomaly_type,
        "stem": key.stem,
        "sample_id": key.short_id,
        "mask_area": mask_area,
        "best_baseline": best_m_name,
        "ours_quality": format_float(ours_m.quality),
        "best_baseline_quality": format_float(val(best_m, "quality")),
        "margin_quality": format_float(ours_m.quality - val(best_m, "quality")),
        "ours_auroc": format_float(ours_m.auroc),
        "best_baseline_auroc": format_float(val(best_m, "auroc")),
        "delta_auroc": format_float(ours_m.auroc - val(best_m, "auroc")),
        "ours_aupro": format_float(ours_m.aupro),
        "best_baseline_aupro": format_float(val(best_m, "aupro")),
        "delta_aupro": format_float(ours_m.aupro - val(best_m, "aupro")),
        "ours_ap": format_float(ours_m.ap),
        "best_baseline_ap": format_float(val(best_m, "ap")),
        "delta_ap": format_float(ours_m.ap - val(best_m, "ap")),
        "ours_dice": format_float(ours_m.dice),
        "best_baseline_dice": format_float(val(best_m, "dice")),
        "delta_dice": format_float(ours_m.dice - val(best_m, "dice")),
        "ours_contrast": format_float(ours_m.contrast),
        "best_baseline_contrast": format_float(val(best_m, "contrast")),
        "delta_contrast": format_float(ours_m.contrast - val(best_m, "contrast")),
        "ours_bg_p95": format_float(ours_m.bg_p95),
        "best_baseline_bg_p95": format_float(val(best_m, "bg_p95")),
        "delta_bg_p95": format_float(ours_m.bg_p95 - val(best_m, "bg_p95")),
        "ours_top_cover": format_float(ours_m.top_cover),
        "best_baseline_top_cover": format_float(val(best_m, "top_cover")),
        "delta_top_cover": format_float(ours_m.top_cover - val(best_m, "top_cover")),
        "mask_path": str(mask_path),
        "image_path": str(image_path) if image_path else "",
    }
    return row


def as_float(row: dict, key: str, default: float = float("nan")) -> float:
    try:
        return float(row.get(key, default))
    except Exception:
        return default


def colorize_heatmap(h: np.ndarray, cmap_name: str = "jet", renormalize: bool = False) -> Image.Image:
    h = h.astype(np.float32)
    # IMPORTANT: sample_joint/per_heatmap normalization has already happened in
    # normalize_heatmaps().  Re-normalizing here would silently turn every map
    # back into per-heatmap normalization and make --norm visually incorrect.
    if renormalize:
        h = normalize_single(h, 0, 100)
    else:
        h = np.clip(h, 0.0, 1.0)
    if cm is not None:
        cmap = cm.get_cmap(cmap_name)
        rgba = cmap(h)
        rgb = (rgba[..., :3] * 255).astype(np.uint8)
        return Image.fromarray(rgb)
    gray = (h * 255).astype(np.uint8)
    return Image.fromarray(gray).convert("RGB")


def resize_pil(img: Image.Image, size: int) -> Image.Image:
    img = img.convert("RGB")
    img.thumbnail((size, size), RESAMPLE_LANCZOS)
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    x = (size - img.width) // 2
    y = (size - img.height) // 2
    canvas.paste(img, (x, y))
    return canvas


def mask_to_image(mask: np.ndarray) -> Image.Image:
    arr = np.zeros((*mask.shape, 3), dtype=np.uint8)
    arr[mask] = (255, 0, 0)
    return Image.fromarray(arr)


def overlay_heatmap_on_image(img: Image.Image, heatmap_img: Image.Image, alpha: float) -> Image.Image:
    # Preserve the original RGB geometry.  A low-resolution heatmap is resized to
    # the RGB image, not the other way around.  This avoids aspect-ratio distortion.
    base = img.convert("RGB")
    hm = heatmap_img.convert("RGB").resize(base.size, RESAMPLE_BILINEAR)
    return Image.blend(base, hm, alpha)

def overlay_mask_on_image(img: Image.Image, mask: np.ndarray, alpha: float = 0.35) -> Image.Image:
    base = img.convert("RGB")
    bw, bh = base.size
    mask_u8 = (mask.astype(np.uint8) * 255)
    mask_img = Image.fromarray(mask_u8).resize((bw, bh), RESAMPLE_NEAREST)
    mask_rs = np.asarray(mask_img) > 0
    overlay = np.zeros((bh, bw, 3), dtype=np.uint8)
    overlay[mask_rs] = (255, 0, 0)
    overlay_img = Image.fromarray(overlay)
    return Image.blend(base, overlay_img, alpha)


def get_default_font(size: int = 16) -> ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    ]
    for fp in candidates:
        if Path(fp).is_file():
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def save_subfigure_image(img: Image.Image, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def draw_wrapped_text(draw: ImageDraw.ImageDraw, xy: Tuple[int, int], text: str, font: ImageFont.ImageFont, fill=(0, 0, 0), max_chars: int = 28, line_spacing: int = 3) -> int:
    x, y = xy
    lines: List[str] = []
    for raw_line in text.split("\n"):
        line = raw_line
        while len(line) > max_chars:
            lines.append(line[:max_chars])
            line = line[max_chars:]
        lines.append(line)
    for line in lines:
        draw.text((x, y), line, fill=fill, font=font)
        bbox = draw.textbbox((x, y), line, font=font)
        y += (bbox[3] - bbox[1]) + line_spacing
    return y


def create_contact_sheets(
    packs_by_id: Dict[str, SamplePack],
    selected_rows: List[dict],
    metrics_by_sample_method: Dict[Tuple[str, str], MethodMetric],
    methods_order: Sequence[str],
    out_dir: Path,
    norm_mode: str,
    low_pct: float,
    high_pct: float,
    thumb_size: int,
    rows_per_sheet: int,
    cmap_name: str,
    overlay: bool,
    overlay_alpha: float,
    title_prefix: str,
    save_subfigures: bool = True,
    method_vis_mode: str = "auto",
    page_dpi: int = 220,
) -> None:
    """Create high-resolution contact sheets and save raw subplot images separately.

    When RGB originals are available, the sheet includes RGB and RGB+GT columns.
    Saved subfigures contain only the underlying image, without the contact-sheet
    caption, border, or white padding. The text-only sample-label cell is not saved.
    The per-method visualization can be controlled by method_vis_mode:
        - auto: both heatmap and RGB overlay if RGB exists; otherwise heatmap only
        - heatmap: heatmap only
        - overlay: RGB overlay only, requires RGB originals
        - both: heatmap and RGB overlay, requires RGB originals for overlay columns
    """
    if not selected_rows:
        return
    out_dir.mkdir(parents=True, exist_ok=True)

    # Larger defaults and PNG output make the sheet readable in papers and when zoomed.
    font = get_default_font(max(18, thumb_size // 13))
    small_font = get_default_font(max(15, thumb_size // 18))
    label_w = max(420, int(thumb_size * 1.75))
    cell_w = thumb_size
    header_h = max(62, int(thumb_size * 0.22))
    text_h = max(86, int(thumb_size * 0.36))
    row_h = thumb_size + text_h

    any_image = any(row.get("image_path") for row in selected_rows)
    resolved_vis_mode = method_vis_mode
    if resolved_vis_mode == "auto":
        resolved_vis_mode = "both" if any_image else "heatmap"
    if resolved_vis_mode in {"overlay", "both"} and not any_image:
        resolved_vis_mode = "heatmap"

    # Column specs: (internal_name, display_title, width)
    columns: List[Tuple[str, str, int]] = [("sample", "Sample", label_w)]
    if any_image:
        columns.append(("rgb", "RGB", cell_w))
        columns.append(("rgb_gt", "RGB + GT", cell_w))
    columns.append(("gt", "GT", cell_w))

    for method in methods_order:
        if resolved_vis_mode == "both":
            columns.append((f"{method}__heatmap", f"{method}\nHeatmap", cell_w))
            columns.append((f"{method}__overlay", f"{method}\nRGB overlay", cell_w))
        elif resolved_vis_mode == "overlay":
            columns.append((f"{method}__overlay", f"{method}\nRGB overlay", cell_w))
        else:
            columns.append((f"{method}__heatmap", f"{method}\nHeatmap", cell_w))

    sheet_w = sum(w for _, _, w in columns)

    def make_label_cell(label: str) -> Image.Image:
        cell = Image.new("RGB", (label_w, row_h), (255, 255, 255))
        d = ImageDraw.Draw(cell)
        d.rectangle([0, 0, label_w - 1, row_h - 1], outline=(205, 205, 205))
        draw_wrapped_text(d, (10, 10), label, small_font, max_chars=52, line_spacing=5)
        return cell

    def make_image_cell(thumb: Optional[Image.Image], caption: str, width: int = cell_w) -> Image.Image:
        cell = Image.new("RGB", (width, row_h), (255, 255, 255))
        d = ImageDraw.Draw(cell)
        d.rectangle([0, 0, width - 1, row_h - 1], outline=(205, 205, 205))
        if thumb is not None:
            # Center in the visual area in case the image has a non-square aspect ratio.
            thumb = resize_pil(thumb, thumb_size)
            x = (width - thumb.width) // 2
            cell.paste(thumb, (x, 0))
        else:
            d.rectangle([8, 8, width - 9, thumb_size - 8], outline=(220, 220, 220), fill=(248, 248, 248))
            d.text((16, 20), "missing", fill=(150, 0, 0), font=small_font)
        draw_wrapped_text(d, (8, thumb_size + 8), caption, small_font, max_chars=max(18, width // 12), line_spacing=4)
        return cell

    def paste_and_save_cell(
        sheet: Image.Image,
        cell: Image.Image,
        x: int,
        y: int,
        row_dir: Path,
        filename: str,
        raw_subfigure: Optional[Image.Image] = None,
    ) -> None:
        sheet.paste(cell, (x, y))
        if save_subfigures and raw_subfigure is not None:
            save_subfigure_image(raw_subfigure, row_dir / filename)

    for page_idx in range(0, len(selected_rows), rows_per_sheet):
        page_rows = selected_rows[page_idx: page_idx + rows_per_sheet]
        sheet_h = header_h + row_h * len(page_rows)
        sheet = Image.new("RGB", (sheet_w, sheet_h), (255, 255, 255))
        draw = ImageDraw.Draw(sheet)

        x = 0
        for _, title, w in columns:
            draw.rectangle([x, 0, x + w - 1, header_h - 1], fill=(235, 235, 235), outline=(185, 185, 185))
            draw_wrapped_text(draw, (x + 10, 10), title, font, fill=(0, 0, 0), max_chars=max(12, w // 13), line_spacing=4)
            x += w

        page_no = page_idx // rows_per_sheet + 1
        page_stem = f"{sanitize_filename(title_prefix)}_page_{page_no:03d}"
        page_path = out_dir / f"{page_stem}.png"
        page_subdir = out_dir / page_stem
        if save_subfigures:
            page_subdir.mkdir(parents=True, exist_ok=True)

        for r, row in enumerate(page_rows):
            y0 = header_h + r * row_h
            sample_id = row["sample_id"]
            pack = packs_by_id[sample_id]
            mask = load_mask(pack.mask_path)  # type: ignore[arg-type]
            target_shape = mask.shape
            heatmaps_raw = read_heatmaps_for_sample(pack, methods_order, target_shape)
            heatmaps = normalize_heatmaps(heatmaps_raw, norm_mode, low_pct, high_pct)

            img_pil: Optional[Image.Image] = None
            if pack.image_path and pack.image_path.is_file():
                try:
                    img_pil = Image.open(pack.image_path).convert("RGB")
                except Exception:
                    img_pil = None

            # Folder where the raw image behind every visual subplot in this row is
            # saved. Captions, borders, white padding, and the text-only label cell
            # remain exclusive to the contact sheet.
            row_dir = page_subdir / f"row_{r+1:02d}_{sanitize_filename(sample_id)}"
            if save_subfigures:
                row_dir.mkdir(parents=True, exist_ok=True)

            label = (
                f"{sample_id}\n"
                f"margin={as_float(row, 'margin_quality'):.3f}  best={row.get('best_baseline','')}\n"
                f"ΔAP={as_float(row, 'delta_ap'):.3f}  ΔDice={as_float(row, 'delta_dice'):.3f}\n"
                f"ΔCtr={as_float(row, 'delta_contrast'):.3f}  ΔBG95={as_float(row, 'delta_bg_p95'):.3f}"
            )

            if row.get("selection_strategy") == "pixel":
                label = (
                    f"{sample_id}\n"
                    f"margin={as_float(row, 'margin_quality'):.3f}  best={row.get('best_baseline','')}\n"
                    f"dAUROC={as_float(row, 'delta_auroc'):.3f}  dAP={as_float(row, 'delta_ap'):.3f}\n"
                    f"dAUPRO={as_float(row, 'delta_aupro'):.3f}\n"
                    f"metrics={row.get('selection_metrics', '')}"
                )

            x = 0
            cell_counter = 0
            label_cell = make_label_cell(label)
            paste_and_save_cell(sheet, label_cell, x, y0, row_dir, f"{cell_counter:02d}_sample_label.png")
            x += label_w

            if any_image:
                rgb_caption = "RGB original" if img_pil is not None else "RGB missing"
                if pack.image_path is not None:
                    rgb_caption += f"\n{pack.image_path.name}"
                rgb_cell = make_image_cell(img_pil, rgb_caption)
                paste_and_save_cell(
                    sheet,
                    rgb_cell,
                    x,
                    y0,
                    row_dir,
                    f"{cell_counter:02d}_rgb_original.png",
                    raw_subfigure=img_pil,
                )
                x += cell_w
                cell_counter += 1

                gt_overlay_img = overlay_mask_on_image(img_pil, mask) if img_pil is not None else None
                rgb_gt_caption = f"RGB + GT\nGT area={int(mask.sum())}" if img_pil is not None else "RGB + GT missing"
                rgb_gt_cell = make_image_cell(gt_overlay_img, rgb_gt_caption)
                paste_and_save_cell(
                    sheet,
                    rgb_gt_cell,
                    x,
                    y0,
                    row_dir,
                    f"{cell_counter:02d}_rgb_gt.png",
                    raw_subfigure=gt_overlay_img,
                )
                x += cell_w
                cell_counter += 1

            gt_img = mask_to_image(mask)
            gt_cell = make_image_cell(gt_img, f"GT mask\narea={int(mask.sum())}")
            paste_and_save_cell(
                sheet,
                gt_cell,
                x,
                y0,
                row_dir,
                f"{cell_counter:02d}_gt_mask.png",
                raw_subfigure=gt_img,
            )
            x += cell_w
            cell_counter += 1

            for method in methods_order:
                metric = metrics_by_sample_method.get((sample_id, method))
                metric_caption = ""
                if metric is not None:
                    metric_caption = f"Q={metric.quality:.2f}  AP={metric.ap:.2f}\nDice={metric.dice:.2f}  BG95={metric.bg_p95:.2f}"
                    if row.get("selection_strategy") == "pixel":
                        metric_caption = (
                            f"Q={metric.quality:.2f}  P-AUROC={metric.auroc:.2f}\n"
                            f"P-AP={metric.ap:.2f}  AU-PRO={metric.aupro:.2f}"
                        )

                if method in heatmaps:
                    hm_img = colorize_heatmap(heatmaps[method], cmap_name=cmap_name, renormalize=(norm_mode == "none"))
                else:
                    hm_img = None

                if resolved_vis_mode in {"both", "heatmap"}:
                    caption = f"{method} heatmap"
                    if metric_caption:
                        caption += "\n" + metric_caption
                    heatmap_cell = make_image_cell(hm_img, caption)
                    paste_and_save_cell(
                        sheet,
                        heatmap_cell,
                        x,
                        y0,
                        row_dir,
                        f"{cell_counter:02d}_{sanitize_filename(method)}_heatmap.png",
                        raw_subfigure=hm_img,
                    )
                    x += cell_w
                    cell_counter += 1

                if resolved_vis_mode in {"both", "overlay"}:
                    overlay_img = None
                    if hm_img is not None and img_pil is not None:
                        overlay_img = overlay_heatmap_on_image(img_pil, hm_img, alpha=overlay_alpha)
                    caption = f"{method} RGB overlay"
                    if metric_caption:
                        caption += "\n" + metric_caption
                    overlay_cell = make_image_cell(overlay_img, caption)
                    paste_and_save_cell(
                        sheet,
                        overlay_cell,
                        x,
                        y0,
                        row_dir,
                        f"{cell_counter:02d}_{sanitize_filename(method)}_rgb_overlay.png",
                        raw_subfigure=overlay_img,
                    )
                    x += cell_w
                    cell_counter += 1

        # PNG is lossless. compress_level=0 avoids blurry viewer previews caused by
        # repeated decoding/compression and keeps fine heatmap details intact.
        sheet.save(page_path, compress_level=0, dpi=(page_dpi, page_dpi))

def main() -> None:
    parser = argparse.ArgumentParser(description="Mine qualitative heatmap examples for anomaly detection papers.")
    parser.add_argument("--heatmap-root", type=Path, required=True, help="Root: heatmap/<method>/<dataset>/<category>/test/<anomaly_type>/<xxx>.tiff")
    parser.add_argument("--heatmap-seed", type=int, default=None,
                        help="Select seed=<n> under method/dataset when present. A single seed folder is detected automatically.")
    parser.add_argument("--data-root", "--dataset-root", dest="data_root", type=Path, default=None, help="Unified dataset root used for both RGB images and GT masks. Expected: root/category/test/anomaly_type/file and root/category/ground_truth/anomaly_type/file. A parent folder containing root/dataset/category/... is also supported.")
    parser.add_argument("--mask-root", type=Path, default=None, help="Legacy optional mask root override. Normally do not use it; --data-root/--dataset-root is used for both masks and RGB images.")
    parser.add_argument("--mask-dir", type=Path, action="append", default=[], help="Legacy explicit GT mask directory override. Can be provided multiple times and is searched before --mask-root/--data-root.")
    parser.add_argument("--mask-exts", nargs="*", default=None, help="GT mask suffixes to try, e.g. .png .tif .tiff .bmp .jpg .npy. Default: common image suffixes plus .npy.")
    parser.add_argument("--image-root", type=Path, default=None, help="Legacy optional image root override. Normally do not use it; --data-root/--dataset-root is used for RGB originals and RGB+GT comparison.")
    parser.add_argument("--ours", type=str, required=True, help="Method folder name of your method under heatmap-root.")
    parser.add_argument("--methods", nargs="*", default=None, help="Methods to compare. Default: all method folders under heatmap-root.")
    parser.add_argument("--datasets", nargs="*", default=None, help="Optional dataset name filter.")
    parser.add_argument("--categories", nargs="*", default=None, help="Optional category name filter.")
    parser.add_argument("--exclude-types", nargs="*", default=["good", "ok"], help="Normal anomaly_type folders to exclude.")
    parser.add_argument("--out-dir", type=Path, default=Path("qualitative_mining_out"), help="Output directory.")
    parser.add_argument("--selection-strategy", choices=["visual", "pixel"], default="visual",
                        help="Rank by the visual quality margin (default), or the mean pixel-metric margin.")
    parser.add_argument("--pixel-metrics", nargs="+", choices=["auroc", "ap", "aupro"],
                        default=["auroc", "ap", "aupro"],
                        help="Equally weighted per-image metrics for the pixel strategy. Uses raw scores; default: auroc ap aupro.")
    parser.add_argument("--pro-fpr-limit", type=float, default=0.3,
                        help="AU-PRO integration limit in (0, 1], normalized by this limit (default: 0.3).")

    parser.add_argument("--norm", choices=["sample_joint", "per_heatmap", "none"], default="sample_joint", help="Normalization used for visual metrics and sheets. Pixel-strategy metrics always use raw scores.")
    parser.add_argument("--low-pct", type=float, default=1.0, help="Lower percentile for normalization.")
    parser.add_argument("--high-pct", type=float, default=99.0, help="Upper percentile for normalization.")
    parser.add_argument("--top-ratio", type=float, default=0.01, help="Top heatmap area ratio used for top_precision/top_cover.")
    parser.add_argument("--weights", type=str, default="", help="Visual-strategy weights: ap=1,dice=0.7,contrast=0.3,cnr=0,top_precision=0.25,cover=0.25,bg=0.2")

    parser.add_argument("--require-all-methods", action="store_true", help="Skip a sample if any selected method is missing.")
    parser.add_argument("--allow-ambiguous-heatmaps", action="store_true", help="Allow multiple same-stem heatmaps in one method/sample folder; a deterministic extension priority is used. Default is to skip ambiguous samples.")
    parser.add_argument("--allow-fallback-search", action="store_true", help="Allow recursive fallback search for RGB/GT when strict dataset/category/anomaly matching fails. Disabled by default because repeated stems such as 000 can match the wrong sample.")
    parser.add_argument("--allow-ambiguous-data", action="store_true", help="Allow multiple RGB/GT candidates for one sample; deterministic extension priority is used. Default is to skip ambiguous matches.")
    parser.add_argument("--min-mask-area", type=int, default=10, help="Skip masks with fewer positive pixels.")
    parser.add_argument("--min-margin", type=float, default=None, help="Optional filter for contact sheets: margin_quality >= min_margin.")
    parser.add_argument("--min-delta-ap", type=float, default=None, help="Optional filter for contact sheets: delta_ap >= min_delta_ap.")
    parser.add_argument("--min-delta-dice", type=float, default=None, help="Optional filter for contact sheets: delta_dice >= min_delta_dice.")

    parser.add_argument("--top-global", type=int, default=100, help="Number of global top candidates for contact sheets.")
    parser.add_argument("--top-per-category", type=int, default=10, help="Number of candidates kept per dataset/category.")
    parser.add_argument("--sheet-rows", type=int, default=4, help="Rows per contact sheet page. Fewer rows improve readability.")
    parser.add_argument("--thumb-size", type=int, default=360, help="Thumbnail size in contact sheets. Larger values produce clearer pages.")
    parser.add_argument("--cmap", type=str, default="jet", help="Matplotlib colormap name, e.g., jet, turbo, magma.")
    parser.add_argument("--overlay", action="store_true", help="Backward-compatible shortcut: show only RGB overlays for method columns when --method-vis-mode is auto.")
    parser.add_argument("--method-vis-mode", choices=["auto", "heatmap", "overlay", "both"], default="auto", help="Method columns in contact sheets. auto shows heatmap+RGB overlay when RGB images are available; otherwise heatmap only.")
    parser.add_argument("--overlay-alpha", type=float, default=0.45, help="Heatmap overlay alpha.")
    parser.add_argument("--page-dpi", type=int, default=220, help="DPI metadata for saved contact-sheet PNGs.")
    parser.add_argument("--save-subfigures", dest="save_subfigures", action="store_true", default=True, help="Save each subplot's raw image (without captions, borders, or white padding) into a same-name folder next to the contact-sheet page image.")
    parser.add_argument("--no-save-subfigures", dest="save_subfigures", action="store_false", help="Disable saving individual subplot cells.")

    args = parser.parse_args()
    if not 0 < args.pro_fpr_limit <= 1:
        parser.error("--pro-fpr-limit must be in (0, 1].")
    if len(set(args.pixel_metrics)) != len(args.pixel_metrics):
        parser.error("--pixel-metrics must not contain duplicate metrics.")
    weights = parse_weights(args.weights)
    mask_exts = normalize_exts(args.mask_exts)
    selection_info = {
        "selection_strategy": args.selection_strategy,
        "selection_metrics": ",".join(args.pixel_metrics) if args.selection_strategy == "pixel" else "visual_quality",
        "pro_fpr_limit": args.pro_fpr_limit if args.selection_strategy == "pixel" else "",
    }

    # --data-root / --dataset-root is the preferred single dataset argument.
    # It is used for both GT masks and RGB images with the expected layout:
    #   root[/dataset]/category/test/anomaly_type/file
    #   root[/dataset]/category/ground_truth/anomaly_type/file
    # The old --mask-root / --mask-dir / --image-root arguments are kept only as
    # compatibility overrides for non-standard layouts.
    mask_search_root: Optional[Path] = args.mask_root if args.mask_root is not None else args.data_root
    image_search_root: Optional[Path] = args.image_root if args.image_root is not None else args.data_root

    if mask_search_root is None and not args.mask_dir:
        raise ValueError("Provide --data-root, --mask-root, or --mask-dir to locate GT masks.")

    heatmap_root: Path = args.heatmap_root
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    methods = list_method_names(heatmap_root, args.methods)
    if args.ours not in methods:
        raise ValueError(f"--ours {args.ours!r} is not in selected methods: {methods}")
    methods_order = [args.ours] + [m for m in methods if m != args.ours]
    baselines = [m for m in methods_order if m != args.ours]

    print(f"[INFO] methods: {methods_order}")
    print(f"[INFO] selection: {selection_info}")
    print(f"[INFO] unified data root:  {args.data_root}")
    print(f"[INFO] mask search root:  {mask_search_root}")
    print(f"[INFO] image search root: {image_search_root}")
    samples_raw, ambiguous_heatmaps = scan_heatmaps_strict(
        heatmap_root=heatmap_root,
        methods=methods_order,
        ours=args.ours,
        exclude_types=args.exclude_types,
        dataset_filter=args.datasets,
        category_filter=args.categories,
        allow_ambiguous=args.allow_ambiguous_heatmaps,
        heatmap_seed=args.heatmap_seed,
    )
    print(f"[INFO] strictly aligned anomalous samples: {len(samples_raw)}")
    if ambiguous_heatmaps:
        (out_dir / "ambiguous_heatmaps.txt").write_text("\n".join(ambiguous_heatmaps), encoding="utf-8")
        print(f"[WARN] ambiguous heatmap matches: {len(ambiguous_heatmaps)}; see {out_dir / 'ambiguous_heatmaps.txt'}")

    all_method_rows: List[dict] = []
    summary_rows: List[dict] = []
    top_rows_by_category: List[dict] = []
    missing_masks: List[str] = []
    missing_images: List[str] = []
    missing_methods: List[str] = []
    ambiguous_data: List[str] = []
    path_audit_rows: List[dict] = []
    packs_by_id: Dict[str, SamplePack] = {}
    metrics_by_sample_method: Dict[Tuple[str, str], MethodMetric] = {}

    for key, method_paths in tqdm(samples_raw.items(), desc="Scoring samples"):
        if args.ours not in method_paths:
            continue
        missing = [m for m in methods_order if m not in method_paths]
        if missing:
            missing_methods.append(f"{key.short_id}: missing {missing}")
            if args.require_all_methods:
                continue
        if not any(m in method_paths for m in baselines):
            continue

        mask_path = None
        # Explicit mask-dir remains supported, but strict matching is preferred.
        mask_roots = list(args.mask_dir) + ([mask_search_root] if mask_search_root is not None else [])
        for mr in mask_roots:
            cand, amb = resolve_data_path_strict(mr, key, "mask", mask_exts, allow_ambiguous=args.allow_ambiguous_data)
            if amb and len(amb) > 1:
                ambiguous_data.append(f"MASK {key.short_id}: " + " | ".join(map(str, amb)))
            if cand is not None:
                mask_path = cand
                break
            if args.allow_fallback_search:
                cand = fallback_glob(mr, key, mask_exts, kind="mask")
                if cand is not None:
                    mask_path = cand
                    break
        if mask_path is None:
            missing_masks.append(key.short_id)
            continue

        image_path = None
        if image_search_root is not None:
            cand, amb = resolve_data_path_strict(image_search_root, key, "image", DATA_IMAGE_EXT_PRIORITY, allow_ambiguous=args.allow_ambiguous_data)
            if amb and len(amb) > 1:
                ambiguous_data.append(f"IMAGE {key.short_id}: " + " | ".join(map(str, amb)))
            image_path = cand
            if image_path is None and args.allow_fallback_search:
                image_path = fallback_glob(image_search_root, key, DATA_IMAGE_EXT_PRIORITY, kind="image")
            if image_path is None:
                missing_images.append(key.short_id)

        try:
            mask = load_mask(mask_path)
        except Exception as e:
            missing_masks.append(f"{key.short_id}: failed to read mask {mask_path} ({e})")
            continue
        mask_area = int(mask.sum())
        if mask_area < args.min_mask_area:
            continue

        pack = SamplePack(key=key, method_paths=method_paths, mask_path=mask_path, image_path=image_path)
        packs_by_id[key.short_id] = pack
        audit_row = {
            "sample_id": key.short_id,
            "dataset": key.dataset,
            "category": key.category,
            "anomaly_type": key.anomaly_type,
            "stem": key.stem,
            "image_path": str(image_path) if image_path else "",
            "mask_path": str(mask_path),
        }
        for _m in methods_order:
            audit_row[f"heatmap::{_m}"] = str(method_paths.get(_m, ""))
        path_audit_rows.append(audit_row)

        try:
            heatmaps_raw = read_heatmaps_for_sample(pack, methods_order, mask.shape)
            heatmaps = normalize_heatmaps(heatmaps_raw, args.norm, args.low_pct, args.high_pct)
        except Exception as e:
            print(f"[WARN] failed to read heatmaps for {key.short_id}: {e}", file=sys.stderr)
            continue

        metrics: Dict[str, MethodMetric] = {}
        for method, hm in heatmaps.items():
            score = heatmaps_raw[method] if args.selection_strategy == "pixel" else hm
            metric = compute_metric(
                mask, score, method=method, weights=weights, top_ratio=args.top_ratio,
                selection_strategy=args.selection_strategy, pixel_metrics=args.pixel_metrics,
                pro_fpr_limit=args.pro_fpr_limit,
            )
            if args.selection_strategy == "pixel" and not np.isfinite(metric.quality):
                print(f"[WARN] undefined pixel metrics for {key.short_id}, method {method}; skipping.")
                continue
            metrics[method] = metric
            metrics_by_sample_method[(key.short_id, method)] = metric
            all_method_rows.append({
                **method_metric_to_row(key, metric, mask_area, method_paths[method]), **selection_info,
            })

        if args.ours not in metrics:
            continue
        if args.require_all_methods and any(method not in metrics for method in methods_order):
            continue
        if not any(m in metrics for m in baselines):
            continue
        summary_rows.append({
            **summary_row(key, metrics, args.ours, baselines, mask_area, mask_path, image_path),
            **selection_info,
        })

    # Rank by quality margin, descending.
    summary_rows.sort(key=lambda r: as_float(r, "margin_quality"), reverse=True)

    method_fields = [
        "dataset", "category", "anomaly_type", "stem", "sample_id", "method", "mask_area",
        "quality", "ap", "dice", "iou", "contrast", "cnr", "fg_mean", "bg_mean", "bg_p95",
        "top_precision", "top_cover", "heatmap_path",
        "auroc", "aupro",
        "selection_strategy", "selection_metrics", "pro_fpr_limit",
    ]
    summary_fields = [
        "dataset", "category", "anomaly_type", "stem", "sample_id", "mask_area", "best_baseline",
        "ours_quality", "best_baseline_quality", "margin_quality",
        "ours_ap", "best_baseline_ap", "delta_ap",
        "ours_dice", "best_baseline_dice", "delta_dice",
        "ours_contrast", "best_baseline_contrast", "delta_contrast",
        "ours_bg_p95", "best_baseline_bg_p95", "delta_bg_p95",
        "ours_top_cover", "best_baseline_top_cover", "delta_top_cover",
        "mask_path", "image_path",
        "ours_auroc", "best_baseline_auroc", "delta_auroc",
        "ours_aupro", "best_baseline_aupro", "delta_aupro",
        "selection_strategy", "selection_metrics", "pro_fpr_limit",
    ]

    write_csv(out_dir / "all_method_metrics.csv", all_method_rows, method_fields)
    write_csv(out_dir / "ranked_samples.csv", summary_rows, summary_fields)
    audit_fields = ["sample_id", "dataset", "category", "anomaly_type", "stem", "image_path", "mask_path"] + [f"heatmap::{m}" for m in methods_order]
    write_csv(out_dir / "path_audit.csv", path_audit_rows, audit_fields)
    if ambiguous_data:
        (out_dir / "ambiguous_data_matches.txt").write_text("\n".join(ambiguous_data), encoding="utf-8")

    # Top per dataset/category.
    grouped: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    for row in summary_rows:
        grouped[(row["dataset"], row["category"])].append(row)
    for _, rows in sorted(grouped.items()):
        top_rows_by_category.extend(rows[: args.top_per_category])
    write_csv(out_dir / "top_by_category.csv", top_rows_by_category, summary_fields)

    with (out_dir / "missing_masks.txt").open("w", encoding="utf-8") as f:
        for item in missing_masks:
            f.write(str(item) + "\n")
    with (out_dir / "missing_images.txt").open("w", encoding="utf-8") as f:
        for item in missing_images:
            f.write(str(item) + "\n")
    with (out_dir / "missing_methods.txt").open("w", encoding="utf-8") as f:
        for item in missing_methods:
            f.write(str(item) + "\n")

    def apply_filters(rows: List[dict]) -> List[dict]:
        out = []
        for row in rows:
            if args.min_margin is not None and as_float(row, "margin_quality") < args.min_margin:
                continue
            if args.min_delta_ap is not None and as_float(row, "delta_ap") < args.min_delta_ap:
                continue
            if args.min_delta_dice is not None and as_float(row, "delta_dice") < args.min_delta_dice:
                continue
            out.append(row)
        return out

    global_selected = apply_filters(summary_rows)[: args.top_global]
    category_selected = apply_filters(top_rows_by_category)

    sheets_dir = out_dir / "contact_sheets"
    create_contact_sheets(
        packs_by_id=packs_by_id,
        selected_rows=global_selected,
        metrics_by_sample_method=metrics_by_sample_method,
        methods_order=methods_order,
        out_dir=sheets_dir,
        norm_mode=args.norm,
        low_pct=args.low_pct,
        high_pct=args.high_pct,
        thumb_size=args.thumb_size,
        rows_per_sheet=args.sheet_rows,
        cmap_name=args.cmap,
        overlay=args.overlay,
        overlay_alpha=args.overlay_alpha,
        title_prefix="global_top",
        save_subfigures=args.save_subfigures,
        method_vis_mode=("overlay" if args.overlay and args.method_vis_mode == "auto" else args.method_vis_mode),
        page_dpi=args.page_dpi,
    )
    create_contact_sheets(
        packs_by_id=packs_by_id,
        selected_rows=category_selected,
        metrics_by_sample_method=metrics_by_sample_method,
        methods_order=methods_order,
        out_dir=sheets_dir,
        norm_mode=args.norm,
        low_pct=args.low_pct,
        high_pct=args.high_pct,
        thumb_size=args.thumb_size,
        rows_per_sheet=args.sheet_rows,
        cmap_name=args.cmap,
        overlay=args.overlay,
        overlay_alpha=args.overlay_alpha,
        title_prefix="top_by_category",
        save_subfigures=args.save_subfigures,
        method_vis_mode=("overlay" if args.overlay and args.method_vis_mode == "auto" else args.method_vis_mode),
        page_dpi=args.page_dpi,
    )

    print("\n[DONE]")
    print(f"  valid ranked samples: {len(summary_rows)}")
    print(f"  per-method rows:      {len(all_method_rows)}")
    print(f"  missing masks:        {len(missing_masks)} -> {out_dir / 'missing_masks.txt'}")
    print(f"  missing methods:      {len(missing_methods)} -> {out_dir / 'missing_methods.txt'}")
    print(f"  ranked CSV:           {out_dir / 'ranked_samples.csv'}")
    print(f"  category CSV:         {out_dir / 'top_by_category.csv'}")
    print(f"  contact sheets:       {sheets_dir}")
    print("\nTip: inspect contact sheets first, then open ranked_samples.csv/top_by_category.csv to locate exact file names.")


if __name__ == "__main__":
    main()
