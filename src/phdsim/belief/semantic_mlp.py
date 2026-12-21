"""Discriminative multimodal MLP classifier for registered terrain features.

Implements the black-box ``SemanticEstimator`` protocol using three compact
1-hidden-layer neural network heads (RGB-only, LiDAR-only, and joint RGB+LiDAR
fusion) trained with mini-batch Adam and L2 regularization in pure Python 3.11+
standard library. Provides a genuinely non-Gaussian, discriminative perception
plug-in to verify that decentralized acquisition, online VoI, and propagation
remain model-agnostic.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, fsum, isfinite, sqrt, tanh
from statistics import fmean
from typing import Iterable

from phdsim.belief.semantic_terrain import ALL_MODES, CellFeatures, Mode, Prediction
from phdsim.core.randomness import keyed_rng


_RGB_DIMS = 3
_LIDAR_DIMS = 1
_THERMAL_DIMS = 1
_JOINT_DIMS = _RGB_DIMS + _LIDAR_DIMS
_MIN_STD = 1e-3


@dataclass(frozen=True)
class _MLPHead:
    """Immutable 1-hidden-layer tanh + softmax neural head with input standardization."""

    input_dim: int
    hidden_dim: int
    n_classes: int
    mean: tuple[float, ...]
    inv_std: tuple[float, ...]
    w1: tuple[tuple[float, ...], ...]  # shape: (hidden_dim, input_dim)
    b1: tuple[float, ...]              # shape: (hidden_dim,)
    w2: tuple[tuple[float, ...], ...]  # shape: (n_classes, hidden_dim)
    b2: tuple[float, ...]              # shape: (n_classes,)

    def predict_probs(self, raw_x: tuple[float, ...]) -> tuple[float, ...]:
        mean = self.mean
        inv_std = self.inv_std
        x = tuple((raw_x[d] - mean[d]) * inv_std[d] for d in range(self.input_dim))
        h = [
            tanh(fsum(w_row[d] * x[d] for d in range(self.input_dim)) + b_val)
            for w_row, b_val in zip(self.w1, self.b1, strict=True)
        ]
        logits = [
            fsum(w_row[j] * h[j] for j in range(self.hidden_dim)) + b_val
            for w_row, b_val in zip(self.w2, self.b2, strict=True)
        ]
        top = max(logits)
        exps = [exp(v - top) for v in logits]
        inv_total = 1.0 / fsum(exps)
        return tuple(v * inv_total for v in exps)


def _fit_mlp_head(
    xs: list[tuple[float, ...]],
    ys: list[int],
    *,
    input_dim: int,
    n_classes: int,
    hidden_dim: int,
    epochs: int,
    batch_size: int,
    lr: float,
    l2: float,
    seed: int,
    tag: str,
) -> _MLPHead:
    n = len(xs)
    means = tuple(fmean(row[d] for row in xs) for d in range(input_dim))
    stds = tuple(
        max(sqrt(fmean((row[d] - means[d]) ** 2 for row in xs)), _MIN_STD)
        for d in range(input_dim)
    )
    inv_stds = tuple(1.0 / s for s in stds)
    norm_xs = [tuple((row[d] - means[d]) * inv_stds[d] for d in range(input_dim)) for row in xs]

    rng = keyed_rng(seed, "multimodal-mlp-init", tag, input_dim, hidden_dim, n_classes)
    scale1 = sqrt(2.0 / (input_dim + hidden_dim))
    scale2 = sqrt(2.0 / (hidden_dim + n_classes))

    w1 = [[rng.gauss(0.0, scale1) for _ in range(input_dim)] for _ in range(hidden_dim)]
    b1 = [0.0] * hidden_dim
    w2 = [[rng.gauss(0.0, scale2) for _ in range(hidden_dim)] for _ in range(n_classes)]
    b2 = [0.0] * n_classes

    # Adam first/second moment buffers
    m_w1 = [[0.0] * input_dim for _ in range(hidden_dim)]
    v_w1 = [[0.0] * input_dim for _ in range(hidden_dim)]
    m_b1 = [0.0] * hidden_dim
    v_b1 = [0.0] * hidden_dim
    m_w2 = [[0.0] * hidden_dim for _ in range(n_classes)]
    v_w2 = [[0.0] * hidden_dim for _ in range(n_classes)]
    m_b2 = [0.0] * n_classes
    v_b2 = [0.0] * n_classes

    beta1 = 0.9
    beta2 = 0.999
    eps = 1e-8
    step = 0
    order = list(range(n))

    for _ in range(epochs):
        rng.shuffle(order)
        for start in range(0, n, batch_size):
            batch = order[start : start + batch_size]
            bs = len(batch)
            inv_bs = 1.0 / bs

            gw1 = [[0.0] * input_dim for _ in range(hidden_dim)]
            gb1 = [0.0] * hidden_dim
            gw2 = [[0.0] * hidden_dim for _ in range(n_classes)]
            gb2 = [0.0] * n_classes

            for idx in batch:
                x = norm_xs[idx]
                y = ys[idx]

                # Forward pass
                h = [0.0] * hidden_dim
                for j in range(hidden_dim):
                    row = w1[j]
                    acc = b1[j]
                    for d in range(input_dim):
                        acc += row[d] * x[d]
                    h[j] = tanh(acc)

                logits = [0.0] * n_classes
                for c in range(n_classes):
                    row = w2[c]
                    acc = b2[c]
                    for j in range(hidden_dim):
                        acc += row[j] * h[j]
                    logits[c] = acc

                top = max(logits)
                exps = [exp(v - top) for v in logits]
                inv_sum = 1.0 / fsum(exps)
                d_out = [e * inv_sum for e in exps]
                d_out[y] -= 1.0

                # Backward pass: output layer
                for c in range(n_classes):
                    dc = d_out[c]
                    gb2[c] += dc
                    gw2_c = gw2[c]
                    for j in range(hidden_dim):
                        gw2_c[j] += dc * h[j]

                # Backward pass: hidden layer
                for j in range(hidden_dim):
                    dh = 0.0
                    for c in range(n_classes):
                        dh += d_out[c] * w2[c][j]
                    dz = dh * (1.0 - h[j] * h[j])
                    gb1[j] += dz
                    gw1_j = gw1[j]
                    for d in range(input_dim):
                        gw1_j[d] += dz * x[d]

            step += 1
            b1_corr = 1.0 - beta1 ** step
            b2_corr = 1.0 - beta2 ** step
            step_lr = lr * sqrt(b2_corr) / b1_corr

            # Adam parameter update
            for j in range(hidden_dim):
                g_b = gb1[j] * inv_bs
                m_b1[j] = beta1 * m_b1[j] + (1.0 - beta1) * g_b
                v_b1[j] = beta2 * v_b1[j] + (1.0 - beta2) * g_b * g_b
                b1[j] -= step_lr * m_b1[j] / (sqrt(v_b1[j]) + eps)
                for d in range(input_dim):
                    g = gw1[j][d] * inv_bs + l2 * w1[j][d]
                    m_w1[j][d] = beta1 * m_w1[j][d] + (1.0 - beta1) * g
                    v_w1[j][d] = beta2 * v_w1[j][d] + (1.0 - beta2) * g * g
                    w1[j][d] -= step_lr * m_w1[j][d] / (sqrt(v_w1[j][d]) + eps)

            for c in range(n_classes):
                g_b = gb2[c] * inv_bs
                m_b2[c] = beta1 * m_b2[c] + (1.0 - beta1) * g_b
                v_b2[c] = beta2 * v_b2[c] + (1.0 - beta2) * g_b * g_b
                b2[c] -= step_lr * m_b2[c] / (sqrt(v_b2[c]) + eps)
                for j in range(hidden_dim):
                    g = gw2[c][j] * inv_bs + l2 * w2[c][j]
                    m_w2[c][j] = beta1 * m_w2[c][j] + (1.0 - beta1) * g
                    v_w2[c][j] = beta2 * v_w2[c][j] + (1.0 - beta2) * g * g
                    w2[c][j] -= step_lr * m_w2[c][j] / (sqrt(v_w2[c][j]) + eps)

    return _MLPHead(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        n_classes=n_classes,
        mean=means,
        inv_std=inv_stds,
        w1=tuple(tuple(row) for row in w1),
        b1=tuple(b1),
        w2=tuple(tuple(row) for row in w2),
        b2=tuple(b2),
    )


@dataclass(frozen=True)
class MultimodalMLPClassifier:
    """Discriminative multimodal MLP plug-in implementing SemanticEstimator."""

    classes: tuple[str, ...]
    rgb_head: _MLPHead
    lidar_head: _MLPHead
    fused_head: _MLPHead
    thermal_head: _MLPHead | None = None
    rgb_thermal_head: _MLPHead | None = None
    all_fused_head: _MLPHead | None = None

    def __post_init__(self):
        if not self.classes or len(set(self.classes)) != len(self.classes):
            raise ValueError("classes must be nonempty and unique")
        n_classes = len(self.classes)
        for name, head, dim in (
            ("rgb_head", self.rgb_head, _RGB_DIMS),
            ("lidar_head", self.lidar_head, _LIDAR_DIMS),
            ("fused_head", self.fused_head, _JOINT_DIMS),
        ):
            if head.input_dim != dim or head.n_classes != n_classes:
                raise ValueError(f"{name} dimensions do not match classes/modality")
        for name, head, dim in (
            ("thermal_head", self.thermal_head, _THERMAL_DIMS),
            ("rgb_thermal_head", self.rgb_thermal_head, _RGB_DIMS + _THERMAL_DIMS),
            ("all_fused_head", self.all_fused_head, _JOINT_DIMS + _THERMAL_DIMS),
        ):
            if head is not None and (head.input_dim != dim or head.n_classes != n_classes):
                raise ValueError(f"{name} dimensions do not match classes/modality")

    @classmethod
    def fit(
        cls,
        classes: tuple[str, ...],
        examples: Iterable[tuple[str, CellFeatures]],
        *,
        hidden_dim: int = 16,
        epochs: int = 25,
        batch_size: int = 64,
        lr: float = 0.03,
        l2: float = 1e-3,
        max_train_samples: int = 3000,
        seed: int = 0,
    ) -> "MultimodalMLPClassifier":
        if not classes or len(set(classes)) != len(classes):
            raise ValueError("classes must be nonempty and unique")
        if type(hidden_dim) is not int or hidden_dim < 2:
            raise ValueError("hidden_dim must be an integer >= 2")
        if type(epochs) is not int or epochs < 1:
            raise ValueError("epochs must be a positive integer")
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if isinstance(lr, bool) or not isfinite(lr) or lr <= 0.0:
            raise ValueError("lr must be finite and positive")
        if isinstance(l2, bool) or not isfinite(l2) or l2 < 0.0:
            raise ValueError("l2 must be finite and nonnegative")
        if type(max_train_samples) is not int or max_train_samples < len(classes):
            raise ValueError("max_train_samples must be an integer >= len(classes)")
        if type(seed) is not int:
            raise ValueError("seed must be an integer")

        ex_list = list(examples)
        has_thermal = any(cell.thermal is not None for _, cell in ex_list)
        class_to_idx = {label: i for i, label in enumerate(classes)}
        by_class: dict[int, list[tuple[float, ...]]] = {i: [] for i in range(len(classes))}
        for label, cell in ex_list:
            if label not in class_to_idx:
                raise ValueError(f"unknown class label {label!r}")
            if cell.rgb is not None and cell.lidar is not None:
                if len(cell.rgb.values) != _RGB_DIMS or len(cell.lidar.values) != _LIDAR_DIMS:
                    raise ValueError("expected 3 RGB channels and 1 LiDAR feature")
                if has_thermal:
                    if cell.thermal is None:
                        continue
                    if len(cell.thermal.values) != _THERMAL_DIMS:
                        raise ValueError("expected 1 thermal feature")
                    by_class[class_to_idx[label]].append((*cell.rgb.values, *cell.lidar.values, *cell.thermal.values))
                else:
                    by_class[class_to_idx[label]].append((*cell.rgb.values, *cell.lidar.values))

        for label, c_idx in class_to_idx.items():
            if not by_class[c_idx]:
                raise ValueError(f"class {label!r} needs paired multimodal training features")

        # Deterministic stratified cap to keep pure-Python training fast while preserving class proportions.
        total_paired = sum(len(pts) for pts in by_class.values())
        rng = keyed_rng(seed, "multimodal-mlp-subsample", len(classes), max_train_samples)
        joint_xs: list[tuple[float, ...]] = []
        ys: list[int] = []
        for c_idx in range(len(classes)):
            pts = list(by_class[c_idx])
            if total_paired > max_train_samples:
                quota = max(1, round(max_train_samples * len(pts) / total_paired))
                if len(pts) > quota:
                    rng.shuffle(pts)
                    pts = pts[:quota]
            joint_xs.extend(pts)
            ys.extend([c_idx] * len(pts))

        rgb_xs = [row[:_RGB_DIMS] for row in joint_xs]
        lidar_xs = [row[_RGB_DIMS : _RGB_DIMS + _LIDAR_DIMS] for row in joint_xs]
        rgb_lidar_xs = [row[:_JOINT_DIMS] for row in joint_xs]
        n_classes = len(classes)

        rgb_head = _fit_mlp_head(
            rgb_xs, ys,
            input_dim=_RGB_DIMS, n_classes=n_classes, hidden_dim=hidden_dim,
            epochs=epochs, batch_size=batch_size, lr=lr, l2=l2, seed=seed, tag="rgb",
        )
        lidar_head = _fit_mlp_head(
            lidar_xs, ys,
            input_dim=_LIDAR_DIMS, n_classes=n_classes, hidden_dim=hidden_dim,
            epochs=epochs, batch_size=batch_size, lr=lr, l2=l2, seed=seed, tag="lidar",
        )
        fused_head = _fit_mlp_head(
            rgb_lidar_xs, ys,
            input_dim=_JOINT_DIMS, n_classes=n_classes, hidden_dim=hidden_dim,
            epochs=epochs, batch_size=batch_size, lr=lr, l2=l2, seed=seed, tag="fused",
        )
        if not has_thermal:
            return cls(classes, rgb_head, lidar_head, fused_head)

        thermal_xs = [row[_JOINT_DIMS:] for row in joint_xs]
        rgb_thermal_xs = [(*row[:_RGB_DIMS], *row[_JOINT_DIMS:]) for row in joint_xs]
        thermal_head = _fit_mlp_head(
            thermal_xs, ys,
            input_dim=_THERMAL_DIMS, n_classes=n_classes, hidden_dim=hidden_dim,
            epochs=epochs, batch_size=batch_size, lr=lr, l2=l2, seed=seed, tag="thermal",
        )
        rgb_thermal_head = _fit_mlp_head(
            rgb_thermal_xs, ys,
            input_dim=_RGB_DIMS + _THERMAL_DIMS, n_classes=n_classes, hidden_dim=hidden_dim,
            epochs=epochs, batch_size=batch_size, lr=lr, l2=l2, seed=seed, tag="rgb_thermal",
        )
        all_fused_head = _fit_mlp_head(
            joint_xs, ys,
            input_dim=_JOINT_DIMS + _THERMAL_DIMS, n_classes=n_classes, hidden_dim=hidden_dim,
            epochs=epochs, batch_size=batch_size, lr=lr, l2=l2, seed=seed, tag="all_fused",
        )
        return cls(classes, rgb_head, lidar_head, fused_head, thermal_head, rgb_thermal_head, all_fused_head)

    def predict(self, cells: Iterable[CellFeatures], mode: Mode) -> tuple[Prediction | None, ...]:
        if mode not in ALL_MODES:
            raise ValueError(f"unknown mode {mode!r}")

        n_classes = len(self.classes)
        predictions: list[Prediction | None] = []
        for cell in cells:
            rgb = cell.rgb if mode in ("rgb", "fused") else None
            lidar = cell.lidar if mode in ("lidar", "fused") else None
            thermal = cell.thermal if (self.thermal_head is not None and mode in ("thermal", "fused")) else None
            if rgb is None and lidar is None and thermal is None:
                predictions.append(None)
                continue

            if rgb is not None and lidar is not None and thermal is not None and self.all_fused_head is not None:
                probs = self.all_fused_head.predict_probs((*rgb.values, *lidar.values, *thermal.values))
                ids = tuple(sorted(set(rgb.observation_ids) | set(lidar.observation_ids) | set(thermal.observation_ids)))
            elif rgb is not None and thermal is not None and self.rgb_thermal_head is not None:
                probs = self.rgb_thermal_head.predict_probs((*rgb.values, *thermal.values))
                ids = tuple(sorted(set(rgb.observation_ids) | set(thermal.observation_ids)))
            elif rgb is not None and lidar is not None:
                probs = self.fused_head.predict_probs((*rgb.values, *lidar.values))
                ids = tuple(sorted(set(rgb.observation_ids) | set(lidar.observation_ids)))
            elif rgb is not None:
                probs = self.rgb_head.predict_probs(rgb.values)
                ids = rgb.observation_ids
            elif lidar is not None:
                probs = self.lidar_head.predict_probs(lidar.values)
                ids = lidar.observation_ids
            else:
                assert thermal is not None and self.thermal_head is not None
                probs = self.thermal_head.predict_probs(thermal.values)
                ids = thermal.observation_ids

            best = max(range(n_classes), key=probs.__getitem__)
            predictions.append(Prediction(self.classes[best], probs, ids))
        return tuple(predictions)
