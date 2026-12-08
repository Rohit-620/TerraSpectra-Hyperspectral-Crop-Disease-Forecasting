"""Leakage-free hyperspectral preprocessing, spatial splitting, and scaling."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import scipy.ndimage as ndi
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from terraspectra.data_audit import (
    INDIAN_PINES_CLASSES,
    load_mat_array,
)

# 1-based band indices removed from raw 220-band AVIRIS Indian Pines cube
WATER_ABSORPTION_BANDS_1BASED: Tuple[int, ...] = tuple(
    list(range(104, 109)) + list(range(150, 164)) + [220]
)


def get_indian_pines_wavelengths(proc_dir: Optional[str] = None) -> np.ndarray:
    """Return the 200 retained center wavelengths (nm) for Indian Pines Corrected."""
    if proc_dir is not None:
        wl_csv = os.path.join(proc_dir, "indian_pines_wavelengths.csv")
        if os.path.exists(wl_csv):
            df_wl = pd.read_csv(wl_csv)
            clean_wl = df_wl[df_wl["status"] == "Retained (Clean Signal)"][
                "wavelength_nm"
            ].to_numpy(dtype=np.float64)
            if len(clean_wl) == 200:
                return clean_wl

    nominal_220 = np.linspace(400.0, 2450.0, 220, dtype=np.float64)
    water_set = set(WATER_ABSORPTION_BANDS_1BASED)
    retained = [
        float(round(nominal_220[idx - 1], 2))
        for idx in range(1, 221)
        if idx not in water_set
    ]
    return np.asarray(retained, dtype=np.float64)


def scale_reflectance(
    arr: np.ndarray,
    dn_scale: float = 10000.0,
    clip_range: Tuple[float, float] = (0.0, 1.0),
) -> np.ndarray:
    """Convert raw DN array to clipped surface reflectance float32 in [0, 1]."""
    arr_f = np.asarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(arr_f)):
        raise ValueError("Input spectrum/cube contains NaN or Inf values.")
    if dn_scale <= 0:
        raise ValueError("dn_scale must be strictly positive.")
    scaled = arr_f / np.float32(dn_scale)
    low, high = clip_range
    return np.clip(scaled, np.float32(low), np.float32(high))


def load_indian_pines(
    raw_dir: str,
    proc_dir: Optional[str] = None,
    dn_scale: float = 10000.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load calibrated Indian Pines reflectance cube (H, W, 200), GT (H, W), and wavelengths."""
    cube_raw = load_mat_array(
        os.path.join(raw_dir, "Indian_pines_corrected.mat"), "indian_pines_corrected"
    )
    gt = load_mat_array(
        os.path.join(raw_dir, "Indian_pines_gt.mat"), "indian_pines_gt"
    ).astype(np.int32)
    cube_refl = scale_reflectance(cube_raw, dn_scale=dn_scale)
    wavelengths = get_indian_pines_wavelengths(proc_dir=proc_dir)
    if cube_refl.shape[2] != len(wavelengths):
        raise ValueError(
            f"Band mismatch: cube has {cube_refl.shape[2]} bands, "
            f"wavelengths has {len(wavelengths)}."
        )
    return cube_refl, gt, wavelengths


def _split_parcel_spatially(
    coords: np.ndarray,
    ratios: Tuple[float, float, float],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Partition a single contiguous parcel into 3 contiguous spatial sub-blocks
    along its dominant spatial axis (row or col) so all 3 splits receive samples
    without random pixel intermixing.
    """
    n = len(coords)
    if n < 3:
        raise ValueError(f"Parcel too small ({n} px) to partition into 3 splits.")

    row_span = int(coords[:, 0].max() - coords[:, 0].min())
    col_span = int(coords[:, 1].max() - coords[:, 1].min())
    primary_axis = 0 if row_span >= col_span else 1
    secondary_axis = 1 - primary_axis

    order = np.lexsort((coords[:, secondary_axis], coords[:, primary_axis]))
    sorted_coords = coords[order]

    # Interleave order or contiguous blocks: [Train | Val | Test]
    # Ensure at least 1 pixel in Val and Test, rest in Train
    n_val = max(1, int(round(n * ratios[1])))
    n_test = max(1, int(round(n * ratios[2])))
    while n_val + n_test >= n:
        if n_val >= n_test and n_val > 1:
            n_val -= 1
        elif n_test > 1:
            n_test -= 1
        else:
            break
    n_train = n - n_val - n_test

    train_coords = sorted_coords[:n_train]
    val_coords = sorted_coords[n_train:n_train + n_val]
    test_coords = sorted_coords[n_train + n_val:]
    return train_coords, val_coords, test_coords


def _split_two_parcels_into_three(
    parcel_coords_list: List[np.ndarray],
    ratios: Tuple[float, float, float],
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """
    Handle classes with exactly 2 connected parcels: assign smaller parcel to
    val+test (spatially split into val and test sub-blocks) or split largest
    parcel into train+val and assign second parcel to test.
    """
    p_sorted = sorted(parcel_coords_list, key=len, reverse=True)
    larger, smaller = p_sorted[0], p_sorted[1]

    # Split larger into Train and Val; assign smaller to Test if large enough,
    # or split larger into Train/Val/Test if smaller is tiny.
    if len(smaller) >= 2 and len(larger) >= 4:
        # Split larger into train + val proportionally
        val_frac = ratios[1] / max(ratios[0] + ratios[1], 1e-6)
        row_span = int(larger[:, 0].max() - larger[:, 0].min())
        col_span = int(larger[:, 1].max() - larger[:, 1].min())
        ax = 0 if row_span >= col_span else 1
        order = np.lexsort((larger[:, 1 - ax], larger[:, ax]))
        larger_s = larger[order]
        n_val = max(1, int(round(len(larger_s) * val_frac)))
        n_val = min(n_val, len(larger_s) - 1)
        train_c = larger_s[:-n_val]
        val_c = larger_s[-n_val:]
        test_c = smaller
        return [train_c], [val_c], [test_c]

    all_coords = np.vstack([larger, smaller])
    tr, va, te = _split_parcel_spatially(all_coords, ratios)
    return [tr], [va], [te]


def build_disjoint_parcel_splits(
    gt: np.ndarray,
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
    test_ratio: float = 0.20,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Build a leakage-free 3-way (Train / Val / Test) spatial partition for all classes.

    - Classes with >= 3 8-connected parcels assign whole intact parcels to Train, Val,
      and Test, balancing pixel counts toward target ratios.
    - Classes with 1 or 2 parcels (identified in the data quality audit) are split via contiguous
      spatial strip sub-blocking so every class is present in Train, Val, and Test
      without scattered random pixel overlap.
    """
    total_r = train_ratio + val_ratio + test_ratio
    if not np.isclose(total_r, 1.0, atol=1e-5):
        raise ValueError(f"Split ratios must sum to 1.0, got {total_r}.")

    H, W = gt.shape
    train_mask = np.zeros((H, W), dtype=bool)
    val_mask = np.zeros((H, W), dtype=bool)
    test_mask = np.zeros((H, W), dtype=bool)

    struct_8 = ndi.generate_binary_structure(2, 2)
    rng = np.random.default_rng(random_state)

    class_ids = sorted(int(c) for c in np.unique(gt) if c > 0)
    per_class_report: List[Dict[str, Any]] = []

    for cls_id in class_ids:
        cls_mask = gt == cls_id
        lbl_map, n_parcels = ndi.label(cls_mask, structure=struct_8)
        parcels = [np.argwhere(lbl_map == pid) for pid in range(1, n_parcels + 1)]

        if n_parcels >= 3:
            split_strategy = "whole_disjoint_parcels"
            # Sort parcels descending with tiny deterministic tie-break via rng
            indices = list(range(n_parcels))
            rng.shuffle(indices)
            indices.sort(key=lambda idx: len(parcels[idx]), reverse=True)

            # Seed one parcel per split: largest -> train, next smallest -> val/test
            # so val and test get genuine held-out parcels while train keeps majority.
            assigned: Dict[str, List[np.ndarray]] = {"train": [], "val": [], "test": []}
            counts = {"train": 0, "val": 0, "test": 0}
            total_px = sum(len(p) for p in parcels)

            # Largest parcel goes to train; assign two distinct parcels to val and test first
            assigned["train"].append(parcels[indices[0]])
            counts["train"] += len(parcels[indices[0]])

            # Pick val and test from remaining parcels (smallest/medium ones first)
            rem = indices[1:]
            # Sort remaining ascending so val/test don't starve train when n_parcels == 3
            rem_asc = sorted(rem, key=lambda idx: len(parcels[idx]))
            assigned["test"].append(parcels[rem_asc[0]])
            counts["test"] += len(parcels[rem_asc[0]])
            assigned["val"].append(parcels[rem_asc[1]])
            counts["val"] += len(parcels[rem_asc[1]])

            target = {
                "train": train_ratio * total_px,
                "val": val_ratio * total_px,
                "test": test_ratio * total_px,
            }
            for idx in rem_asc[2:]:
                p_len = len(parcels[idx])
                # Choose split with largest positive deficit relative to target
                best_split = max(
                    ("train", "val", "test"),
                    key=lambda s: (target[s] - counts[s]) / max(target[s], 1.0),
                )
                assigned[best_split].append(parcels[idx])
                counts[best_split] += p_len

            tr_list, va_list, te_list = assigned["train"], assigned["val"], assigned["test"]

        elif n_parcels == 2:
            split_strategy = "2_parcel_spatial_subblock"
            tr_list, va_list, te_list = _split_two_parcels_into_three(
                parcels, (train_ratio, val_ratio, test_ratio)
            )
        else:
            split_strategy = "1_parcel_spatial_strip_subblock"
            tr_c, va_c, te_c = _split_parcel_spatially(
                parcels[0], (train_ratio, val_ratio, test_ratio)
            )
            tr_list, va_list, te_list = [tr_c], [va_c], [te_c]

        for coords in tr_list:
            train_mask[coords[:, 0], coords[:, 1]] = True
        for coords in va_list:
            val_mask[coords[:, 0], coords[:, 1]] = True
        for coords in te_list:
            test_mask[coords[:, 0], coords[:, 1]] = True

        n_tr = sum(len(c) for c in tr_list)
        n_va = sum(len(c) for c in va_list)
        n_te = sum(len(c) for c in te_list)
        per_class_report.append({
            "class_id": cls_id,
            "class_name": INDIAN_PINES_CLASSES.get(cls_id, f"Class_{cls_id}"),
            "total_pixels": n_tr + n_va + n_te,
            "parcels_8conn": n_parcels,
            "split_strategy": split_strategy,
            "train_pixels": int(n_tr),
            "val_pixels": int(n_va),
            "test_pixels": int(n_te),
        })

    # Verify strict disjointness
    assert not np.any(train_mask & val_mask), "Train and Val masks overlap!"
    assert not np.any(train_mask & test_mask), "Train and Test masks overlap!"
    assert not np.any(val_mask & test_mask), "Val and Test masks overlap!"

    return {
        "split_name": "disjoint_parcel_3way",
        "train_mask": train_mask,
        "val_mask": val_mask,
        "test_mask": test_mask,
        "per_class_report": per_class_report,
        "summary": {
            "train_pixels": int(train_mask.sum()),
            "val_pixels": int(val_mask.sum()),
            "test_pixels": int(test_mask.sum()),
            "total_labeled_pixels": int((gt > 0).sum()),
            "num_classes_in_train": len(np.unique(gt[train_mask])),
            "num_classes_in_val": len(np.unique(gt[val_mask])),
            "num_classes_in_test": len(np.unique(gt[test_mask])),
        },
    }


def build_random_splits(
    gt: np.ndarray,
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
    test_ratio: float = 0.20,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Build a stratified random pixel-level 3-way split (retained strictly as a
    leakage-reference baseline to contrast against the Disjoint Parcel Split).
    """
    total_r = train_ratio + val_ratio + test_ratio
    if not np.isclose(total_r, 1.0, atol=1e-5):
        raise ValueError(f"Split ratios must sum to 1.0, got {total_r}.")

    H, W = gt.shape
    coords = np.argwhere(gt > 0)
    labels = gt[coords[:, 0], coords[:, 1]]

    holdout_ratio = val_ratio + test_ratio
    idx_all = np.arange(len(labels))
    idx_train, idx_holdout = train_test_split(
        idx_all, test_size=holdout_ratio, random_state=random_state, stratify=labels
    )
    rel_test = test_ratio / holdout_ratio
    idx_val, idx_test = train_test_split(
        idx_holdout,
        test_size=rel_test,
        random_state=random_state,
        stratify=labels[idx_holdout],
    )

    train_mask = np.zeros((H, W), dtype=bool)
    val_mask = np.zeros((H, W), dtype=bool)
    test_mask = np.zeros((H, W), dtype=bool)

    tr_c = coords[idx_train]
    va_c = coords[idx_val]
    te_c = coords[idx_test]
    train_mask[tr_c[:, 0], tr_c[:, 1]] = True
    val_mask[va_c[:, 0], va_c[:, 1]] = True
    test_mask[te_c[:, 0], te_c[:, 1]] = True

    return {
        "split_name": "random_stratified_3way",
        "train_mask": train_mask,
        "val_mask": val_mask,
        "test_mask": test_mask,
        "summary": {
            "train_pixels": int(train_mask.sum()),
            "val_pixels": int(val_mask.sum()),
            "test_pixels": int(test_mask.sum()),
            "total_labeled_pixels": int((gt > 0).sum()),
            "num_classes_in_train": len(np.unique(gt[train_mask])),
            "num_classes_in_val": len(np.unique(gt[val_mask])),
            "num_classes_in_test": len(np.unique(gt[test_mask])),
        },
    }


def extract_split_pixels(
    cube_refl: np.ndarray,
    gt: np.ndarray,
    split_dict: Dict[str, Any],
    zero_indexed: bool = False,
) -> Dict[str, np.ndarray]:
    """Extract (X, y) arrays for train, val, and test masks."""
    offset = 1 if zero_indexed else 0
    tr_m = split_dict["train_mask"]
    va_m = split_dict["val_mask"]
    te_m = split_dict["test_mask"]
    return {
        "X_train": cube_refl[tr_m].astype(np.float32),
        "y_train": gt[tr_m].astype(np.int64) - offset,
        "X_val": cube_refl[va_m].astype(np.float32),
        "y_val": gt[va_m].astype(np.int64) - offset,
        "X_test": cube_refl[te_m].astype(np.float32),
        "y_test": gt[te_m].astype(np.int64) - offset,
    }


class SpectralPreprocessor(BaseEstimator, TransformerMixin):
    """
    Leakage-free hyperspectral preprocessor.

    Fits StandardScaler and optional PCA strictly on training spectra,
    and transforms both 2D pixel matrices (N, B) and 3D cubes (H, W, B).
    """

    def __init__(
        self,
        use_scaler: bool = True,
        pca_components: Optional[int] = None,
        whiten_pca: bool = False,
        random_state: int = 42,
    ) -> None:
        self.use_scaler = use_scaler
        self.pca_components = pca_components
        self.whiten_pca = whiten_pca
        self.random_state = random_state

    def _validate_2d(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array (N, B), got shape {arr.shape}.")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Input contains NaN or Inf values.")
        return arr

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "SpectralPreprocessor":
        arr = self._validate_2d(X)
        self.n_features_in_ = arr.shape[1]

        self.scaler_: Optional[StandardScaler] = None
        self.pca_: Optional[PCA] = None

        work = arr
        if self.use_scaler:
            self.scaler_ = StandardScaler()
            work = self.scaler_.fit_transform(work)

        if self.pca_components is not None:
            n_comp = min(int(self.pca_components), work.shape[0], work.shape[1])
            self.pca_ = PCA(
                n_components=n_comp,
                whiten=self.whiten_pca,
                random_state=self.random_state,
            )
            self.pca_.fit(work)

        self.is_fitted_ = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not getattr(self, "is_fitted_", False):
            raise RuntimeError("SpectralPreprocessor must be fitted before calling transform.")
        arr = self._validate_2d(X)
        if arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, got {arr.shape[1]}."
            )
        work = arr
        if self.scaler_ is not None:
            work = self.scaler_.transform(work)
        if self.pca_ is not None:
            work = self.pca_.transform(work)
        return work.astype(np.float32)

    def transform_cube(self, cube_refl: np.ndarray) -> np.ndarray:
        """Transform a 3D hyperspectral cube (H, W, B) using fitted scaler/PCA."""
        cube_arr = np.asarray(cube_refl, dtype=np.float32)
        if cube_arr.ndim != 3:
            raise ValueError(f"Expected 3D cube (H, W, B), got shape {cube_arr.shape}.")
        H, W, B = cube_arr.shape
        flat = cube_arr.reshape(-1, B)
        transformed = self.transform(flat)
        return transformed.reshape(H, W, transformed.shape[1])

    def explained_variance_ratio_sum(self) -> Optional[float]:
        if getattr(self, "pca_", None) is None:
            return None
        return float(np.sum(self.pca_.explained_variance_ratio_))

    def to_config_dict(self) -> Dict[str, Any]:
        return {
            "use_scaler": self.use_scaler,
            "pca_components": self.pca_components,
            "whiten_pca": self.whiten_pca,
            "random_state": self.random_state,
            "n_features_in": getattr(self, "n_features_in_", None),
            "pca_explained_variance_sum": self.explained_variance_ratio_sum(),
        }

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str) -> "SpectralPreprocessor":
        obj = joblib.load(path)
        if not isinstance(obj, cls):
            raise TypeError(f"Loaded object is {type(obj)}, expected {cls}.")
        return obj


def save_preprocessing_config(config: Dict[str, Any], path: str) -> None:
    """Persist preprocessing & split metadata as JSON."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
