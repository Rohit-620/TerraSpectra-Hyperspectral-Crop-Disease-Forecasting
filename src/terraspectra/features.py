"""Biophysical vegetation indices, Red-Edge derivatives, and leakage-free band selection."""

from __future__ import annotations

import os
from typing import Any, Dict, Literal, Optional, Sequence, Tuple, Union

import joblib
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import StandardScaler

from terraspectra.preprocessing import SpectralPreprocessor

BIOPHYSICAL_FEATURE_NAMES: Tuple[str, ...] = (
    "NDVI",
    "NDRE",
    "PRI",
    "PSRI",
    "WBI",
    "NDWI",
    "MCARI",
    "SAVI",
    "REIP",
    "Max_RE_Deriv",
)

REPRESENTATION_MODES: Tuple[str, ...] = (
    "raw_200",
    "pca_30",
    "topk_30",
    "indices_10",
    "topk_plus_indices",
    "raw_plus_indices",
)


def get_nearest_band_idx(target_nm: float, wavelengths: np.ndarray) -> int:
    """Return 0-based band index closest to target_nm."""
    wl = np.asarray(wavelengths, dtype=np.float64)
    return int(np.argmin(np.abs(wl - float(target_nm))))


def compute_biophysical_indices(
    reflectance: np.ndarray,
    wavelengths: np.ndarray,
) -> Dict[str, Union[float, np.ndarray]]:
    """
    Compute 8 narrowband biophysical vegetation indices plus REIP and Max Red-Edge
    first derivative from calibrated reflectance spectra.

    Supports 1D (B,), 2D (N, B), and 3D (H, W, B) arrays.
    Note: These indices serve as auxiliary spectral stress / canopy vigor indicators
    and do not constitute verified pathogen diagnoses on single-date datasets.
    """
    arr = np.asarray(reflectance, dtype=np.float64)
    wl = np.asarray(wavelengths, dtype=np.float64)
    if arr.ndim not in (1, 2, 3):
        raise ValueError(f"Expected 1D, 2D, or 3D array, got shape {arr.shape}.")
    if arr.shape[-1] != len(wl):
        raise ValueError(
            f"Spectral band count mismatch: got {arr.shape[-1]}, expected {len(wl)}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Reflectance input contains NaN or Inf values.")

    lead_shape = arr.shape[:-1]
    flat = arr.reshape(-1, len(wl))
    eps = 1e-7

    def band(nm: float) -> np.ndarray:
        return flat[:, get_nearest_band_idx(nm, wl)]

    r500 = band(500.0)
    r531 = band(531.0)
    r550 = band(550.0)
    r570 = band(570.0)
    r670 = band(670.0)
    r680 = band(680.0)
    r700 = band(700.0)
    r720 = band(720.0)
    r740 = band(740.0)
    r750 = band(750.0)
    r780 = band(780.0)
    r790 = band(790.0)
    r800 = band(800.0)
    r860 = band(860.0)
    r900 = band(900.0)
    r970 = band(970.0)
    r1240 = band(1240.0)

    ndvi = np.clip((r800 - r670) / (r800 + r670 + eps), -1.0, 1.0)
    ndre = np.clip((r790 - r720) / (r790 + r720 + eps), -1.0, 1.0)
    pri = np.clip((r531 - r570) / (r531 + r570 + eps), -1.0, 1.0)
    psri = np.clip((r680 - r500) / (r750 + eps), -1.0, 2.0)
    wbi = np.clip(r900 / (r970 + eps), 0.0, 3.0)
    ndwi = np.clip((r860 - r1240) / (r860 + r1240 + eps), -1.0, 1.0)
    mcari = np.clip(
        ((r700 - r670) - 0.2 * (r700 - r550)) * (r700 / (r670 + eps)),
        -2.0,
        2.0,
    )
    savi = np.clip(1.5 * (r800 - r670) / (r800 + r670 + 0.5 + eps), -1.0, 1.0)

    # Lagrangian Red-Edge Inflection Point (700-740 nm)
    reip_num = 0.5 * (r670 + r780) - r700
    reip_den = r740 - r700 + eps
    reip = 700.0 + 40.0 * np.clip(reip_num / reip_den, 0.0, 1.0)

    # Maximum first derivative dR/d(lambda) across Red-Edge window [690, 750] nm
    idx_start = get_nearest_band_idx(690.0, wl)
    idx_end = get_nearest_band_idx(750.0, wl) + 1
    if idx_end - idx_start >= 2:
        re_wl = wl[idx_start:idx_end]
        d_wl = np.gradient(re_wl)
        re_spec = flat[:, idx_start:idx_end]
        first_deriv = np.gradient(re_spec, axis=1) / (d_wl.reshape(1, -1) + eps)
        max_re_deriv = np.max(first_deriv, axis=1)
    else:
        max_re_deriv = np.zeros(flat.shape[0], dtype=np.float64)

    raw_map = {
        "NDVI": ndvi,
        "NDRE": ndre,
        "PRI": pri,
        "PSRI": psri,
        "WBI": wbi,
        "NDWI": ndwi,
        "MCARI": mcari,
        "SAVI": savi,
        "REIP": reip,
        "Max_RE_Deriv": max_re_deriv,
    }

    if lead_shape == ():
        return {k: float(v[0]) for k, v in raw_map.items()}
    return {k: v.reshape(lead_shape).astype(np.float32) for k, v in raw_map.items()}


class BiophysicalIndexTransformer(BaseEstimator, TransformerMixin):
    """Sklearn transformer converting (N, B) reflectance spectra into 10 biophysical features."""

    def __init__(
        self,
        wavelengths: Sequence[float],
        feature_names: Sequence[str] = BIOPHYSICAL_FEATURE_NAMES,
    ) -> None:
        self.wavelengths = np.asarray(wavelengths, dtype=np.float64)
        self.feature_names = tuple(feature_names)

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "BiophysicalIndexTransformer":
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array (N, B), got shape {arr.shape}.")
        if arr.shape[1] != len(self.wavelengths):
            raise ValueError(
                f"Expected {len(self.wavelengths)} bands, got {arr.shape[1]}."
            )
        self.n_features_in_ = arr.shape[1]
        self.is_fitted_ = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        idx_map = compute_biophysical_indices(arr, self.wavelengths)
        cols = [np.asarray(idx_map[name], dtype=np.float32) for name in self.feature_names]
        return np.column_stack(cols).astype(np.float32)

    def get_feature_names_out(self, input_features: Optional[Sequence[str]] = None) -> np.ndarray:
        return np.asarray(self.feature_names, dtype=object)


class TopKBandSelector(BaseEstimator, TransformerMixin):
    """
    Leakage-free Top-K spectral band selector fitted strictly on (X_train, y_train).

    Supports:
    - 'mutual_info': sklearn mutual_info_classif
    - 'rf_importance': RandomForestClassifier Gini feature importance
    - 'hybrid': min-max normalized average of mutual_info + rf_importance
    """

    def __init__(
        self,
        k: int = 30,
        method: Literal["mutual_info", "rf_importance", "hybrid"] = "mutual_info",
        wavelengths: Optional[Sequence[float]] = None,
        random_state: int = 42,
    ) -> None:
        self.k = k
        self.method = method
        self.wavelengths = None if wavelengths is None else np.asarray(wavelengths, dtype=np.float64)
        self.random_state = random_state

    @staticmethod
    def _minmax(vec: np.ndarray) -> np.ndarray:
        span = float(np.max(vec) - np.min(vec))
        if span <= 1e-12:
            return np.zeros_like(vec, dtype=np.float64)
        return (vec - np.min(vec)) / span

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TopKBandSelector":
        arr = np.asarray(X, dtype=np.float32)
        labels = np.asarray(y)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array (N, B), got shape {arr.shape}.")
        if len(arr) != len(labels):
            raise ValueError("X and y must have identical sample counts.")
        if not np.all(np.isfinite(arr)):
            raise ValueError("X contains NaN or Inf values.")

        n_bands = arr.shape[1]
        k_eff = max(1, min(int(self.k), n_bands))

        if self.method == "mutual_info":
            scores = mutual_info_classif(arr, labels, random_state=self.random_state)
        elif self.method == "rf_importance":
            rf = RandomForestClassifier(
                n_estimators=100,
                class_weight="balanced",
                n_jobs=-1,
                random_state=self.random_state,
            )
            rf.fit(arr, labels)
            scores = rf.feature_importances_
        elif self.method == "hybrid":
            mi = mutual_info_classif(arr, labels, random_state=self.random_state)
            rf = RandomForestClassifier(
                n_estimators=100,
                class_weight="balanced",
                n_jobs=-1,
                random_state=self.random_state,
            )
            rf.fit(arr, labels)
            scores = 0.5 * self._minmax(mi) + 0.5 * self._minmax(rf.feature_importances_)
        else:
            raise ValueError(f"Unknown selection method: {self.method}")

        self.n_features_in_ = n_bands
        self.band_scores_ = np.asarray(scores, dtype=np.float64)
        top_desc = np.argsort(self.band_scores_)[::-1][:k_eff]
        # Keep selected indices in ascending spectral order for interpretability
        self.selected_indices_ = np.sort(top_desc).astype(np.int64)
        if self.wavelengths is not None and len(self.wavelengths) == n_bands:
            self.selected_wavelengths_ = self.wavelengths[self.selected_indices_]
        else:
            self.selected_wavelengths_ = None
        self.is_fitted_ = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not getattr(self, "is_fitted_", False):
            raise RuntimeError("TopKBandSelector must be fitted before transform.")
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} bands, got {arr.shape[1]}."
            )
        return arr[:, self.selected_indices_].astype(np.float32)

    def get_feature_names_out(self, input_features: Optional[Sequence[str]] = None) -> np.ndarray:
        if self.selected_wavelengths_ is not None:
            return np.asarray(
                [f"band_{idx}_{wl:.1f}nm" for idx, wl in zip(self.selected_indices_, self.selected_wavelengths_)],
                dtype=object,
            )
        return np.asarray([f"band_{idx}" for idx in self.selected_indices_], dtype=object)


class SpectralFeaturePipeline(BaseEstimator, TransformerMixin):
    """
    Unified, leakage-free feature engineering pipeline supporting multiple
    representations built strictly from training data:
      - 'raw_200': 200 scaled reflectance bands + StandardScaler
      - 'pca_30': StandardScaler -> PCA(n_components)
      - 'topk_30': Top-K selected bands -> StandardScaler
      - 'indices_10': 10 biophysical & Red-Edge derivative features -> StandardScaler
      - 'topk_plus_indices': Top-K bands + 10 biophysical features -> StandardScaler
      - 'raw_plus_indices': 200 bands + 10 biophysical features -> StandardScaler
    """

    def __init__(
        self,
        mode: str = "raw_plus_indices",
        wavelengths: Optional[Sequence[float]] = None,
        pca_components: int = 30,
        top_k: int = 30,
        band_selection_method: Literal["mutual_info", "rf_importance", "hybrid"] = "mutual_info",
        random_state: int = 42,
    ) -> None:
        if mode not in REPRESENTATION_MODES:
            raise ValueError(f"Unsupported mode '{mode}'. Choose from {REPRESENTATION_MODES}.")
        self.mode = mode
        self.wavelengths = None if wavelengths is None else np.asarray(wavelengths, dtype=np.float64)
        self.pca_components = pca_components
        self.top_k = top_k
        self.band_selection_method = band_selection_method
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "SpectralFeaturePipeline":
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array (N, B), got shape {arr.shape}.")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Input X contains NaN or Inf values.")

        self.n_features_in_ = arr.shape[1]
        self.preprocessor_: Optional[SpectralPreprocessor] = None
        self.band_selector_: Optional[TopKBandSelector] = None
        self.bio_transformer_: Optional[BiophysicalIndexTransformer] = None
        self.output_scaler_: Optional[StandardScaler] = None

        needs_bio = self.mode in ("indices_10", "topk_plus_indices", "raw_plus_indices")
        if needs_bio:
            if self.wavelengths is None:
                raise ValueError(f"wavelengths must be provided for mode '{self.mode}'.")
            self.bio_transformer_ = BiophysicalIndexTransformer(self.wavelengths)
            self.bio_transformer_.fit(arr)

        if self.mode == "pca_30":
            self.preprocessor_ = SpectralPreprocessor(
                use_scaler=True,
                pca_components=self.pca_components,
                random_state=self.random_state,
            )
            self.preprocessor_.fit(arr)
            self.feature_names_out_ = tuple(
                f"pca_{i + 1}" for i in range(self.preprocessor_.pca_.n_components_)
            )
        elif self.mode == "raw_200":
            self.preprocessor_ = SpectralPreprocessor(
                use_scaler=True, pca_components=None, random_state=self.random_state
            )
            self.preprocessor_.fit(arr)
            self.feature_names_out_ = tuple(f"band_{i}" for i in range(self.n_features_in_))
        elif self.mode == "topk_30":
            if y is None:
                raise ValueError("y must be provided to fit TopKBandSelector.")
            self.band_selector_ = TopKBandSelector(
                k=self.top_k,
                method=self.band_selection_method,
                wavelengths=self.wavelengths,
                random_state=self.random_state,
            )
            selected = self.band_selector_.fit_transform(arr, y)
            self.output_scaler_ = StandardScaler().fit(selected)
            self.feature_names_out_ = tuple(self.band_selector_.get_feature_names_out())
        elif self.mode == "indices_10":
            bio = self.bio_transformer_.transform(arr)
            self.output_scaler_ = StandardScaler().fit(bio)
            self.feature_names_out_ = tuple(self.bio_transformer_.get_feature_names_out())
        elif self.mode == "topk_plus_indices":
            if y is None:
                raise ValueError("y must be provided to fit TopKBandSelector.")
            self.band_selector_ = TopKBandSelector(
                k=self.top_k,
                method=self.band_selection_method,
                wavelengths=self.wavelengths,
                random_state=self.random_state,
            )
            selected = self.band_selector_.fit_transform(arr, y)
            bio = self.bio_transformer_.transform(arr)
            combined = np.hstack([selected, bio])
            self.output_scaler_ = StandardScaler().fit(combined)
            self.feature_names_out_ = tuple(self.band_selector_.get_feature_names_out()) + tuple(
                self.bio_transformer_.get_feature_names_out()
            )
        elif self.mode == "raw_plus_indices":
            bio = self.bio_transformer_.transform(arr)
            combined = np.hstack([arr, bio])
            self.output_scaler_ = StandardScaler().fit(combined)
            self.feature_names_out_ = tuple(f"band_{i}" for i in range(self.n_features_in_)) + tuple(
                self.bio_transformer_.get_feature_names_out()
            )

        self.n_features_out_ = len(self.feature_names_out_)
        self.is_fitted_ = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not getattr(self, "is_fitted_", False):
            raise RuntimeError("SpectralFeaturePipeline must be fitted before transform.")
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2 or arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected shape (N, {self.n_features_in_}), got {arr.shape}."
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("Input X contains NaN or Inf values.")

        if self.mode in ("pca_30", "raw_200"):
            return self.preprocessor_.transform(arr)
        if self.mode == "topk_30":
            return self.output_scaler_.transform(self.band_selector_.transform(arr)).astype(np.float32)
        if self.mode == "indices_10":
            return self.output_scaler_.transform(self.bio_transformer_.transform(arr)).astype(np.float32)
        if self.mode == "topk_plus_indices":
            combined = np.hstack([self.band_selector_.transform(arr), self.bio_transformer_.transform(arr)])
            return self.output_scaler_.transform(combined).astype(np.float32)
        if self.mode == "raw_plus_indices":
            combined = np.hstack([arr, self.bio_transformer_.transform(arr)])
            return self.output_scaler_.transform(combined).astype(np.float32)
        raise ValueError(f"Unsupported mode '{self.mode}'.")

    def get_feature_names_out(self, input_features: Optional[Sequence[str]] = None) -> np.ndarray:
        return np.asarray(self.feature_names_out_, dtype=object)

    def to_config_dict(self) -> Dict[str, Any]:
        cfg: Dict[str, Any] = {
            "mode": self.mode,
            "n_features_in": getattr(self, "n_features_in_", None),
            "n_features_out": getattr(self, "n_features_out_", None),
            "pca_components": self.pca_components if self.mode == "pca_30" else None,
            "top_k": self.top_k if "topk" in self.mode else None,
            "band_selection_method": self.band_selection_method if "topk" in self.mode else None,
            "random_state": self.random_state,
        }
        if self.preprocessor_ is not None:
            cfg["preprocessor"] = self.preprocessor_.to_config_dict()
        if self.band_selector_ is not None:
            cfg["selected_band_indices"] = [int(i) for i in self.band_selector_.selected_indices_]
            if self.band_selector_.selected_wavelengths_ is not None:
                cfg["selected_wavelengths_nm"] = [
                    round(float(w), 2) for w in self.band_selector_.selected_wavelengths_
                ]
        return cfg

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str) -> "SpectralFeaturePipeline":
        obj = joblib.load(path)
        if not isinstance(obj, cls):
            raise TypeError(f"Loaded object is {type(obj)}, expected {cls}.")
        return obj
