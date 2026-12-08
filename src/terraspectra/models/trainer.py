"""Leakage-free PyTorch CNN training, validation checkpointing, evaluation, and persistence."""

from __future__ import annotations

import copy
import json
import os
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Type

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset

from terraspectra.baselines import compute_classification_metrics
from terraspectra.data_audit import INDIAN_PINES_CLASSES
from terraspectra.models.cnn import (
    Spatial2DCNN,
    Spectral1DCNN,
    compute_balanced_class_weights,
    extract_spatial_patches,
)
from terraspectra.models.spatial_spectral import (
    HybridSN,
    SpatialSpectral3DCNN,
    SpectralFormer,
)
from terraspectra.preprocessing import SpectralPreprocessor, extract_split_pixels

CNN_DISPLAY_NAMES: Dict[str, str] = {
    "spectral_1dcnn_balanced": "Spectral 1D-CNN (Weighted)",
    "spectral_1dcnn_unweighted": "Spectral 1D-CNN (Unweighted)",
    "spatial_2dcnn_balanced": "Spatial 2D-CNN (Weighted)",
    "spatial_2dcnn_unweighted": "Spatial 2D-CNN (Unweighted)",
}

DL_DISPLAY_NAMES: Dict[str, str] = {
    "spatial_spectral_3dcnn_balanced": "Spatial-Spectral 3D-CNN (Weighted)",
    "hybridsn_balanced": "HybridSN 3D-2D (Weighted)",
    "spectral_former_balanced": "SpectralFormer ViT (Weighted)",
    "spatial_spectral_3dcnn_unweighted": "Spatial-Spectral 3D-CNN (Unweighted)",
    "hybridsn_unweighted": "HybridSN 3D-2D (Unweighted)",
    "spectral_former_unweighted": "SpectralFormer ViT (Unweighted)",
}

MODEL_REGISTRY: Dict[str, Type[nn.Module]] = {
    "Spectral1DCNN": Spectral1DCNN,
    "Spatial2DCNN": Spatial2DCNN,
    "SpatialSpectral3DCNN": SpatialSpectral3DCNN,
    "HybridSN": HybridSN,
    "SpectralFormer": SpectralFormer,
}


def _set_deterministic_seed(random_state: int) -> None:
    np.random.seed(random_state)
    torch.manual_seed(random_state)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(random_state)


def _predict_in_batches(
    model: nn.Module,
    X_arr: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> Tuple[np.ndarray, float]:
    """Run batched inference and return (predicted_zero_indices, ms_per_sample)."""
    model.eval()
    tensor_x = torch.from_numpy(np.asarray(X_arr, dtype=np.float32))
    loader = DataLoader(TensorDataset(tensor_x), batch_size=batch_size, shuffle=False)
    preds: List[np.ndarray] = []

    t0 = time.perf_counter()
    with torch.no_grad():
        for (bx,) in loader:
            logits = model(bx.to(device))
            preds.append(logits.argmax(dim=1).cpu().numpy())
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    y_pred_idx = np.concatenate(preds, axis=0) if preds else np.empty((0,), dtype=np.int64)
    ms_per_sample = elapsed_ms / max(len(X_arr), 1)
    return y_pred_idx, ms_per_sample


def _evaluate_split_indices(
    model: nn.Module,
    X_arr: np.ndarray,
    y_true_ids: np.ndarray,
    idx_to_id: Mapping[int, int],
    class_ids: Sequence[int],
    class_names: Mapping[int, str],
    batch_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate a PyTorch classifier on one split using canonical metric definitions."""
    pred_idx, ms_per_sample = _predict_in_batches(model, X_arr, batch_size=batch_size, device=device)
    pred_ids = np.asarray([idx_to_id[int(i)] for i in pred_idx], dtype=np.int64)
    metrics = compute_classification_metrics(
        y_true=y_true_ids,
        y_pred=pred_ids,
        class_ids=class_ids,
        class_names=class_names,
    )
    metrics["inference_ms_per_sample"] = round(float(ms_per_sample), 4)
    return metrics


def train_torch_classifier(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_ids: Sequence[int],
    class_names: Mapping[int, str],
    epochs: int = 35,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    class_weight_mode: str = "balanced",
    random_state: int = 42,
    device: Optional[str] = None,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Train a PyTorch classifier with class-weighted CrossEntropyLoss and strict
    Validation-only checkpointing (Test split is never accessed during training).
    """
    _set_deterministic_seed(random_state)
    resolved_device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    labels_list = [int(c) for c in class_ids]
    zero_labels = list(range(len(labels_list)))
    id_to_idx = {cid: idx for idx, cid in enumerate(labels_list)}
    idx_to_id = {idx: cid for idx, cid in enumerate(labels_list)}
    num_classes = len(labels_list)

    y_tr_idx = np.asarray([id_to_idx[int(c)] for c in y_train], dtype=np.int64)
    y_va_idx = np.asarray([id_to_idx[int(c)] for c in y_val], dtype=np.int64)

    class_weights_np = compute_balanced_class_weights(
        y_tr_idx, num_classes=num_classes, mode=class_weight_mode
    )
    weight_tensor = torch.from_numpy(class_weights_np).to(resolved_device)

    model = model.to(resolved_device)
    param_count = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

    train_ds = TensorDataset(
        torch.from_numpy(np.asarray(X_train, dtype=np.float32)),
        torch.from_numpy(y_tr_idx),
    )
    val_ds = TensorDataset(
        torch.from_numpy(np.asarray(X_val, dtype=np.float32)),
        torch.from_numpy(y_va_idx),
    )

    gen = torch.Generator()
    gen.manual_seed(random_state)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=gen)
    val_loader = DataLoader(val_ds, batch_size=max(batch_size, 128), shuffle=False)

    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1), eta_min=lr * 0.01
    )

    history: Dict[str, List[float | int]] = {
        "epoch": [],
        "train_loss": [],
        "train_oa": [],
        "train_macro_f1": [],
        "val_loss": [],
        "val_oa": [],
        "val_macro_f1": [],
        "lr": [],
    }

    best_score = (-1.0, -1.0, float("-inf"))
    best_epoch = 1
    best_state_dict = copy.deepcopy(model.state_dict())

    t_fit0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_preds: List[np.ndarray] = []
        tr_targets: List[np.ndarray] = []

        for bx, by in train_loader:
            bx_d = bx.to(resolved_device)
            by_d = by.to(resolved_device)
            optimizer.zero_grad()
            logits = model(bx_d)
            loss = criterion(logits, by_d)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            tr_loss_sum += float(loss.item()) * len(by_d)
            tr_preds.append(logits.argmax(dim=1).detach().cpu().numpy())
            tr_targets.append(by_d.detach().cpu().numpy())

        scheduler.step()

        tr_loss = tr_loss_sum / max(len(y_tr_idx), 1)
        tr_pred_cat = np.concatenate(tr_preds)
        tr_targ_cat = np.concatenate(tr_targets)
        tr_oa = float(accuracy_score(tr_targ_cat, tr_pred_cat))
        tr_macro_f1 = float(
            f1_score(tr_targ_cat, tr_pred_cat, labels=zero_labels, average="macro", zero_division=0)
        )

        # Validation pass only — test split is never touched here
        model.eval()
        va_loss_sum = 0.0
        va_preds: List[np.ndarray] = []
        va_targets: List[np.ndarray] = []
        with torch.no_grad():
            for bx, by in val_loader:
                bx_d = bx.to(resolved_device)
                by_d = by.to(resolved_device)
                logits = model(bx_d)
                loss = criterion(logits, by_d)
                va_loss_sum += float(loss.item()) * len(by_d)
                va_preds.append(logits.argmax(dim=1).cpu().numpy())
                va_targets.append(by_d.cpu().numpy())

        va_loss = va_loss_sum / max(len(y_va_idx), 1)
        va_pred_cat = np.concatenate(va_preds)
        va_targ_cat = np.concatenate(va_targets)
        val_oa = float(accuracy_score(va_targ_cat, va_pred_cat))
        val_macro_f1 = float(
            f1_score(va_targ_cat, va_pred_cat, labels=zero_labels, average="macro", zero_division=0)
        )
        score_tuple = (val_macro_f1, val_oa, -va_loss)
        if score_tuple > best_score:
            best_score = score_tuple
            best_epoch = ep
            best_state_dict = copy.deepcopy(model.state_dict())

        history["epoch"].append(ep)
        history["train_loss"].append(round(tr_loss, 4))
        history["train_oa"].append(round(tr_oa, 4))
        history["train_macro_f1"].append(round(tr_macro_f1, 4))
        history["val_loss"].append(round(va_loss, 4))
        history["val_oa"].append(round(val_oa, 4))
        history["val_macro_f1"].append(round(val_macro_f1, 4))
        history["lr"].append(round(float(scheduler.get_last_lr()[0]), 6))
        if verbose and (ep == 1 or ep % 5 == 0 or ep == epochs):
            print(
                f"    ep {ep:02d}/{epochs} | tr_loss={tr_loss:.4f} val_loss={va_loss:.4f} "
                f"val_oa={val_oa:.4f} val_f1={val_macro_f1:.4f}",
                flush=True,
            )

    fit_seconds = time.perf_counter() - t_fit0

    # Restore best Validation checkpoint before final split evaluations
    model.load_state_dict(best_state_dict)
    model_cpu = model.to("cpu")
    model_cpu.eval()

    eval_device = torch.device("cpu")
    eval_bs = max(batch_size, 128)
    train_eval = _evaluate_split_indices(
        model_cpu, X_train, np.asarray(y_train, dtype=np.int64),
        idx_to_id, labels_list, class_names, eval_bs, eval_device,
    )
    val_eval = _evaluate_split_indices(
        model_cpu, X_val, np.asarray(y_val, dtype=np.int64),
        idx_to_id, labels_list, class_names, eval_bs, eval_device,
    )
    test_eval = _evaluate_split_indices(
        model_cpu, X_test, np.asarray(y_test, dtype=np.int64),
        idx_to_id, labels_list, class_names, eval_bs, eval_device,
    )

    return {
        "model": model_cpu,
        "parameter_count": param_count,
        "best_epoch": best_epoch,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "class_weight_mode": class_weight_mode,
        "class_weights": [round(float(w), 4) for w in class_weights_np],
        "fit_time_seconds": round(fit_seconds, 4),
        "history": history,
        "train": train_eval,
        "val": val_eval,
        "test": test_eval,
    }


def train_and_evaluate_cnn_suite(
    cube_refl: np.ndarray,
    gt: np.ndarray,
    split_dict: Mapping[str, Any],
    patch_size: int = 9,
    pca_components: int = 30,
    epochs: int = 35,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    weighted_mode: str = "balanced",
    include_unweighted: bool = True,
    class_ids: Optional[Sequence[int]] = None,
    class_names: Optional[Mapping[int, str]] = None,
    random_state: int = 42,
    device: Optional[str] = None,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Fit train-only preprocessors (1D standard scaler and 2D PCA-30), extract
    spatial patches, train Spectral1DCNN and Spatial2DCNN, and evaluate on train/val/test.
    """
    raw_pixels = extract_split_pixels(cube_refl, gt, dict(split_dict), zero_indexed=False)
    y_train = raw_pixels["y_train"]
    y_val = raw_pixels["y_val"]
    y_test = raw_pixels["y_test"]

    resolved_class_ids = (
        [int(c) for c in class_ids]
        if class_ids is not None
        else sorted(int(c) for c in np.unique(np.concatenate([y_train, y_val, y_test])))
    )
    resolved_names = class_names if class_names is not None else INDIAN_PINES_CLASSES
    num_classes = len(resolved_class_ids)
    n_bands = int(cube_refl.shape[2])

    # 1. Leakage-free 1D standard scaler fitted strictly on X_train
    prep_1d = SpectralPreprocessor(
        use_scaler=True, pca_components=None, random_state=random_state
    )
    X_tr_1d = prep_1d.fit_transform(raw_pixels["X_train"])
    X_va_1d = prep_1d.transform(raw_pixels["X_val"])
    X_te_1d = prep_1d.transform(raw_pixels["X_test"])

    # 2. Leakage-free 2D PCA preprocessor fitted strictly on X_train
    actual_pca = min(int(pca_components), raw_pixels["X_train"].shape[0], n_bands)
    prep_2d = SpectralPreprocessor(
        use_scaler=True, pca_components=actual_pca, random_state=random_state
    )
    prep_2d.fit(raw_pixels["X_train"])
    cube_pca = prep_2d.transform_cube(cube_refl)

    X_tr_2d = extract_spatial_patches(
        cube_pca, split_dict["train_mask"], patch_size=patch_size, channels_first=True
    )
    X_va_2d = extract_spatial_patches(
        cube_pca, split_dict["val_mask"], patch_size=patch_size, channels_first=True
    )
    X_te_2d = extract_spatial_patches(
        cube_pca, split_dict["test_mask"], patch_size=patch_size, channels_first=True
    )

    specs: List[Dict[str, Any]] = [
        {
            "model_key": "spectral_1dcnn_balanced",
            "architecture": "Spectral1DCNN",
            "model_kwargs": {"in_bands": n_bands, "num_classes": num_classes, "dropout": 0.35},
            "input_type": "spectral_1d",
            "patch_size": None,
            "preprocessor_key": "1d",
            "class_weight_mode": weighted_mode,
            "X_tr": X_tr_1d,
            "X_va": X_va_1d,
            "X_te": X_te_1d,
        },
        {
            "model_key": "spatial_2dcnn_balanced",
            "architecture": "Spatial2DCNN",
            "model_kwargs": {"in_channels": actual_pca, "num_classes": num_classes, "dropout": 0.35},
            "input_type": "spatial_patch_2d",
            "patch_size": patch_size,
            "preprocessor_key": "2d_pca",
            "class_weight_mode": weighted_mode,
            "X_tr": X_tr_2d,
            "X_va": X_va_2d,
            "X_te": X_te_2d,
        },
    ]
    if include_unweighted:
        specs.extend([
            {
                "model_key": "spectral_1dcnn_unweighted",
                "architecture": "Spectral1DCNN",
                "model_kwargs": {"in_bands": n_bands, "num_classes": num_classes, "dropout": 0.35},
                "input_type": "spectral_1d",
                "patch_size": None,
                "preprocessor_key": "1d",
                "class_weight_mode": "none",
                "X_tr": X_tr_1d,
                "X_va": X_va_1d,
                "X_te": X_te_1d,
            },
            {
                "model_key": "spatial_2dcnn_unweighted",
                "architecture": "Spatial2DCNN",
                "model_kwargs": {"in_channels": actual_pca, "num_classes": num_classes, "dropout": 0.35},
                "input_type": "spatial_patch_2d",
                "patch_size": patch_size,
                "preprocessor_key": "2d_pca",
                "class_weight_mode": "none",
                "X_tr": X_tr_2d,
                "X_va": X_va_2d,
                "X_te": X_te_2d,
            },
        ])

    trained_models, results, best_val_key = _run_model_specs(
        specs=specs,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        resolved_class_ids=resolved_class_ids,
        resolved_names=resolved_names,
        display_names=CNN_DISPLAY_NAMES,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        random_state=random_state,
        device=device,
        verbose=verbose,
    )

    return {
        "patch_size": patch_size,
        "pca_components": actual_pca,
        "pca_explained_variance_sum": round(float(prep_2d.explained_variance_ratio_sum() or 0.0), 4),
        "preprocessors": {
            "1d": prep_1d,
            "2d_pca": prep_2d,
        },
        "preprocessor_filenames": {
            "1d": "preprocessor_1d.joblib",
            "2d_pca": f"preprocessor_2d_pca{actual_pca}.joblib",
        },
        "preprocessor_configs": {
            "1d": prep_1d.to_config_dict(),
            "2d_pca": prep_2d.to_config_dict(),
        },
        "class_ids": resolved_class_ids,
        "class_names": {str(cid): resolved_names.get(cid, f"Class_{cid}") for cid in resolved_class_ids},
        "trained_models": trained_models,
        "results": results,
        "best_val_model_key": best_val_key,
    }


def _run_model_specs(
    specs: Sequence[Mapping[str, Any]],
    y_train: np.ndarray,
    y_val: np.ndarray,
    y_test: np.ndarray,
    resolved_class_ids: Sequence[int],
    resolved_names: Mapping[int, str],
    display_names: Mapping[str, str],
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    random_state: int,
    device: Optional[str],
    verbose: bool,
) -> Tuple[Dict[str, nn.Module], Dict[str, Dict[str, Any]], str]:
    """Train and evaluate a list of model specs on identical splits."""
    trained_models: Dict[str, nn.Module] = {}
    results: Dict[str, Dict[str, Any]] = {}

    for spec in specs:
        key = spec["model_key"]
        if verbose:
            print(
                f"  -> Training {key} ({spec['architecture']}, weight={spec['class_weight_mode']})...",
                flush=True,
            )
        arch_cls = MODEL_REGISTRY[spec["architecture"]]
        model_inst = arch_cls(**spec["model_kwargs"])

        run_res = train_torch_classifier(
            model=model_inst,
            X_train=spec["X_tr"],
            y_train=y_train,
            X_val=spec["X_va"],
            y_val=y_val,
            X_test=spec["X_te"],
            y_test=y_test,
            class_ids=resolved_class_ids,
            class_names=resolved_names,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            class_weight_mode=spec["class_weight_mode"],
            random_state=random_state,
            device=device,
            verbose=verbose,
        )

        trained_models[key] = run_res.pop("model")
        results[key] = {
            "model_key": key,
            "display_name": display_names.get(key, key),
            "architecture": spec["architecture"],
            "model_kwargs": spec["model_kwargs"],
            "input_type": spec["input_type"],
            "patch_size": spec["patch_size"],
            "preprocessor_key": spec["preprocessor_key"],
            **run_res,
        }

    best_val_key = max(
        results.keys(),
        key=lambda k: (results[k]["val"]["macro_f1"], results[k]["val"]["overall_accuracy_oa"]),
    )
    return trained_models, results, best_val_key


def train_and_evaluate_dl_suite(
    cube_refl: np.ndarray,
    gt: np.ndarray,
    split_dict: Mapping[str, Any],
    patch_size: int = 9,
    pca_components: int = 30,
    epochs: int = 20,
    batch_size: int = 128,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-4,
    weighted_mode: str = "balanced",
    include_unweighted: bool = False,
    class_ids: Optional[Sequence[int]] = None,
    class_names: Optional[Mapping[int, str]] = None,
    random_state: int = 42,
    device: Optional[str] = None,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Fit train-only PCA-30 preprocessor, extract 3D spatial-spectral patches,
    and train SpatialSpectral3DCNN, HybridSN, and SpectralFormer on identical splits.
    """
    raw_pixels = extract_split_pixels(cube_refl, gt, dict(split_dict), zero_indexed=False)
    y_train = raw_pixels["y_train"]
    y_val = raw_pixels["y_val"]
    y_test = raw_pixels["y_test"]

    resolved_class_ids = (
        [int(c) for c in class_ids]
        if class_ids is not None
        else sorted(int(c) for c in np.unique(np.concatenate([y_train, y_val, y_test])))
    )
    resolved_names = class_names if class_names is not None else INDIAN_PINES_CLASSES
    num_classes = len(resolved_class_ids)
    n_bands = int(cube_refl.shape[2])

    actual_pca = min(int(pca_components), raw_pixels["X_train"].shape[0], n_bands)
    prep_pca = SpectralPreprocessor(
        use_scaler=True, pca_components=actual_pca, random_state=random_state
    )
    prep_pca.fit(raw_pixels["X_train"])
    cube_pca = prep_pca.transform_cube(cube_refl)

    X_tr_patch = extract_spatial_patches(
        cube_pca, split_dict["train_mask"], patch_size=patch_size, channels_first=True
    )
    X_va_patch = extract_spatial_patches(
        cube_pca, split_dict["val_mask"], patch_size=patch_size, channels_first=True
    )
    X_te_patch = extract_spatial_patches(
        cube_pca, split_dict["test_mask"], patch_size=patch_size, channels_first=True
    )

    modes = [weighted_mode, "none"] if include_unweighted else [weighted_mode]
    specs: List[Dict[str, Any]] = []
    for w_mode in modes:
        suffix = "balanced" if w_mode != "none" else "unweighted"
        specs.extend([
            {
                "model_key": f"spatial_spectral_3dcnn_{suffix}",
                "architecture": "SpatialSpectral3DCNN",
                "model_kwargs": {
                    "in_channels": 1,
                    "spectral_bands": actual_pca,
                    "num_classes": num_classes,
                    "dropout": 0.35,
                },
                "input_type": "spatial_spectral_3d",
                "patch_size": patch_size,
                "preprocessor_key": "dl_pca",
                "class_weight_mode": w_mode,
                "X_tr": X_tr_patch,
                "X_va": X_va_patch,
                "X_te": X_te_patch,
            },
            {
                "model_key": f"hybridsn_{suffix}",
                "architecture": "HybridSN",
                "model_kwargs": {
                    "in_channels": 1,
                    "spectral_bands": actual_pca,
                    "num_classes": num_classes,
                    "dropout": 0.35,
                },
                "input_type": "spatial_spectral_3d",
                "patch_size": patch_size,
                "preprocessor_key": "dl_pca",
                "class_weight_mode": w_mode,
                "X_tr": X_tr_patch,
                "X_va": X_va_patch,
                "X_te": X_te_patch,
            },
            {
                "model_key": f"spectral_former_{suffix}",
                "architecture": "SpectralFormer",
                "model_kwargs": {
                    "in_channels": actual_pca,
                    "patch_size": patch_size,
                    "patchlet_size": 3 if patch_size % 3 == 0 else 1,
                    "embed_dim": 64,
                    "num_layers": 3,
                    "num_heads": 4,
                    "num_classes": num_classes,
                    "dropout": 0.25,
                },
                "input_type": "spatial_spectral_tokens",
                "patch_size": patch_size,
                "preprocessor_key": "dl_pca",
                "class_weight_mode": w_mode,
                "X_tr": X_tr_patch,
                "X_va": X_va_patch,
                "X_te": X_te_patch,
            },
        ])

    trained_models, results, best_val_key = _run_model_specs(
        specs=specs,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        resolved_class_ids=resolved_class_ids,
        resolved_names=resolved_names,
        display_names=DL_DISPLAY_NAMES,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        random_state=random_state,
        device=device,
        verbose=verbose,
    )

    return {
        "patch_size": patch_size,
        "pca_components": actual_pca,
        "pca_explained_variance_sum": round(float(prep_pca.explained_variance_ratio_sum() or 0.0), 4),
        "preprocessors": {"dl_pca": prep_pca},
        "preprocessor_filenames": {"dl_pca": f"preprocessor_dl_pca{actual_pca}.joblib"},
        "preprocessor_configs": {"dl_pca": prep_pca.to_config_dict()},
        "class_ids": resolved_class_ids,
        "class_names": {str(cid): resolved_names.get(cid, f"Class_{cid}") for cid in resolved_class_ids},
        "trained_models": trained_models,
        "results": results,
        "best_val_model_key": best_val_key,
    }


def save_torch_artifacts(
    run_output: Mapping[str, Any],
    output_dir: str,
    metadata_filename: str = "cnn_metadata.json",
    split_name: str = "disjoint_parcel_3way",
    dataset_name: str = "Indian Pines Corrected (145x145x200)",
) -> str:
    """Persist train-only preprocessors (.joblib), PyTorch weights (.pt), and metadata JSON."""
    os.makedirs(output_dir, exist_ok=True)

    prep_filenames = dict(run_output.get("preprocessor_filenames") or {
        "1d": "preprocessor_1d.joblib",
        "2d_pca": f"preprocessor_2d_pca{run_output['pca_components']}.joblib",
    })
    for pkey, pfile in prep_filenames.items():
        run_output["preprocessors"][pkey].save(os.path.join(output_dir, pfile))

    model_entries: Dict[str, Dict[str, Any]] = {}
    for model_key, model in run_output["trained_models"].items():
        res = run_output["results"][model_key]
        pt_filename = f"{model_key}.pt"
        pt_path = os.path.join(output_dir, pt_filename)
        prep_file = prep_filenames[res["preprocessor_key"]]

        metric_keys = (
            "overall_accuracy_oa",
            "average_accuracy_aa",
            "cohens_kappa",
            "macro_f1",
            "weighted_f1",
            "inference_ms_per_sample",
        )
        val_summary = {k: res["val"][k] for k in metric_keys}
        test_summary = {k: res["test"][k] for k in metric_keys}

        checkpoint = {
            "model_key": model_key,
            "display_name": res["display_name"],
            "architecture": res["architecture"],
            "model_kwargs": res["model_kwargs"],
            "input_type": res["input_type"],
            "patch_size": res["patch_size"],
            "preprocessor_filename": prep_file,
            "class_ids": run_output["class_ids"],
            "class_names": run_output["class_names"],
            "best_epoch": res["best_epoch"],
            "epochs": res["epochs"],
            "class_weight_mode": res["class_weight_mode"],
            "class_weights": res["class_weights"],
            "parameter_count": res["parameter_count"],
            "val_metrics": val_summary,
            "test_metrics": test_summary,
            "history": res["history"],
            "state_dict": model.state_dict(),
        }
        torch.save(checkpoint, pt_path)

        model_entries[model_key] = {
            "display_name": res["display_name"],
            "architecture": res["architecture"],
            "artifact_filename": pt_filename,
            "preprocessor_filename": prep_file,
            "input_type": res["input_type"],
            "patch_size": res["patch_size"],
            "model_kwargs": res["model_kwargs"],
            "parameter_count": res["parameter_count"],
            "best_epoch": res["best_epoch"],
            "epochs": res["epochs"],
            "class_weight_mode": res["class_weight_mode"],
            "fit_time_seconds": res["fit_time_seconds"],
            "val_metrics": val_summary,
            "test_metrics": test_summary,
        }

    metadata = {
        "dataset": dataset_name,
        "split_name": split_name,
        "patch_size": run_output["patch_size"],
        "pca_components": run_output["pca_components"],
        "pca_explained_variance_sum": run_output["pca_explained_variance_sum"],
        "preprocessors": prep_filenames,
        "preprocessor_configs": run_output["preprocessor_configs"],
        "class_ids": run_output["class_ids"],
        "class_names": run_output["class_names"],
        "best_val_model_key": run_output["best_val_model_key"],
        "models": model_entries,
    }
    metadata_path = os.path.join(output_dir, metadata_filename)
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    return metadata_path


def save_cnn_artifacts(
    run_output: Mapping[str, Any],
    output_dir: str,
    split_name: str = "disjoint_parcel_3way",
    dataset_name: str = "Indian Pines Corrected (145x145x200)",
) -> str:
    """Persist CNN checkpoints, preprocessors, and cnn_metadata.json."""
    return save_torch_artifacts(
        run_output=run_output,
        output_dir=output_dir,
        metadata_filename="cnn_metadata.json",
        split_name=split_name,
        dataset_name=dataset_name,
    )


def save_dl_artifacts(
    run_output: Mapping[str, Any],
    output_dir: str,
    split_name: str = "disjoint_parcel_3way",
    dataset_name: str = "Indian Pines Corrected (145x145x200)",
) -> str:
    """Persist advanced DL checkpoints, preprocessors, and dl_metadata.json."""
    return save_torch_artifacts(
        run_output=run_output,
        output_dir=output_dir,
        metadata_filename="dl_metadata.json",
        split_name=split_name,
        dataset_name=dataset_name,
    )


def load_torch_bundle(
    output_dir: str,
    model_key: Optional[str] = None,
    metadata_filename: str = "cnn_metadata.json",
    map_location: str = "cpu",
) -> Tuple[nn.Module, SpectralPreprocessor, Dict[str, Any], Dict[str, Any]]:
    """Load persisted PyTorch model, corresponding SpectralPreprocessor, and metadata."""
    metadata_path = os.path.join(output_dir, metadata_filename)
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    resolved_key = model_key if model_key is not None else metadata["best_val_model_key"]
    if resolved_key not in metadata["models"]:
        raise KeyError(f"Model key '{resolved_key}' not found in {metadata_path}.")

    entry = metadata["models"][resolved_key]
    pt_path = os.path.join(output_dir, entry["artifact_filename"])
    prep_path = os.path.join(output_dir, entry["preprocessor_filename"])

    checkpoint = torch.load(pt_path, map_location=map_location, weights_only=False)
    arch_name = checkpoint["architecture"]
    if arch_name not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model architecture '{arch_name}'.")

    model = MODEL_REGISTRY[arch_name](**checkpoint["model_kwargs"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    preprocessor = SpectralPreprocessor.load(prep_path)
    return model, preprocessor, metadata, checkpoint


def load_cnn_bundle(
    output_dir: str,
    model_key: Optional[str] = None,
    map_location: str = "cpu",
) -> Tuple[nn.Module, SpectralPreprocessor, Dict[str, Any], Dict[str, Any]]:
    """Load persisted 1D/2D CNN bundle from cnn_metadata.json."""
    return load_torch_bundle(
        output_dir=output_dir,
        model_key=model_key,
        metadata_filename="cnn_metadata.json",
        map_location=map_location,
    )


def load_dl_bundle(
    output_dir: str,
    model_key: Optional[str] = None,
    map_location: str = "cpu",
) -> Tuple[nn.Module, SpectralPreprocessor, Dict[str, Any], Dict[str, Any]]:
    """Load persisted 3D-CNN / HybridSN / SpectralFormer bundle from dl_metadata.json."""
    return load_torch_bundle(
        output_dir=output_dir,
        model_key=model_key,
        metadata_filename="dl_metadata.json",
        map_location=map_location,
    )
