"""Joint diagonal Gaussian mixture classifier for multimodal terrain features.

Each class is modeled as a mixture of diagonal Gaussians over the joint
(RGB, LiDAR[, Thermal]) feature vector. Missing modalities are handled by exact
marginalization over the unobserved coordinates, so a single fitted model
supports RGB-only, LiDAR-only, Thermal-only, and any fused subset without
assuming conditional independence between modalities within a class.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, fsum, log, sqrt
from statistics import fmean
from typing import Iterable

from phdsim.belief.semantic_terrain import ALL_MODES, CellFeatures, Mode, Prediction
from phdsim.core.randomness import keyed_rng


_RGB_DIMS = 3
_LIDAR_DIMS = 1
_THERMAL_DIMS = 1
_SUPPORTED_DIMS = (_RGB_DIMS + _LIDAR_DIMS, _RGB_DIMS + _LIDAR_DIMS + _THERMAL_DIMS)
_MIN_VARIANCE = (0.04**2, 0.04**2, 0.04**2, 0.02**2, 1.5**2)


@dataclass(frozen=True)
class MixtureComponent:
    """One diagonal Gaussian component over joint (R, G, B, LiDAR[, Thermal]) features."""

    weight: float
    mean: tuple[float, ...]
    variance: tuple[float, ...]

    def __post_init__(self):
        if not (0.0 < self.weight <= 1.0):
            raise ValueError("component weight must be in (0, 1]")
        if len(self.mean) not in _SUPPORTED_DIMS or len(self.variance) != len(self.mean):
            raise ValueError(f"component parameters must have {_SUPPORTED_DIMS} dimensions")
        if any(v <= 0.0 for v in self.variance):
            raise ValueError("component variances must be positive")

    def _compiled(self) -> tuple[float, tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
        lw = log(self.weight)
        inv_2v = tuple(0.5 / v for v in self.variance)
        half_lv = tuple(0.5 * log(v) for v in self.variance)
        return lw, self.mean, inv_2v, half_lv


def _fit_class_mixture(
    points: list[tuple[float, ...]],
    *,
    class_name: str,
    n_components: int,
    n_iters: int,
    seed: int,
) -> tuple[MixtureComponent, ...]:
    dims = len(points[0])
    k = min(n_components, len(points))
    rng = keyed_rng(seed, "joint-gmm-init", class_name, n_components)

    col_means = [fmean(p[d] for p in points) for d in range(dims)]
    col_stds = [
        max(sqrt(fmean((p[d] - col_means[d]) ** 2 for p in points)), sqrt(_MIN_VARIANCE[d]))
        for d in range(dims)
    ]

    def sq_dist(a: tuple[float, ...], b: tuple[float, ...]) -> float:
        return fsum(((a[d] - b[d]) / col_stds[d]) ** 2 for d in range(dims))

    # Deterministic k-means++ seeding in standardized feature space.
    centers = [points[rng.randrange(len(points))]]
    while len(centers) < k:
        dists = [min(sq_dist(p, c) for c in centers) for p in points]
        total_d = fsum(dists)
        if total_d <= 0.0:
            centers.append(points[rng.randrange(len(points))])
            continue
        target = rng.random() * total_d
        acc = 0.0
        chosen = points[-1]
        for p, dist_val in zip(points, dists, strict=True):
            acc += dist_val
            if acc >= target:
                chosen = p
                break
        centers.append(chosen)

    weights = [1.0 / k] * k
    means = [list(c) for c in centers]
    variances = [[max(col_stds[d] ** 2 * 0.5, _MIN_VARIANCE[d]) for d in range(dims)] for _ in range(k)]

    n_points = len(points)
    for _ in range(n_iters):
        compiled = [
            MixtureComponent(max(weights[j], 1e-12), tuple(means[j]), tuple(variances[j]))._compiled()
            for j in range(k)
        ]
        full_consts = [lw - fsum(half_lv) for lw, _, _, half_lv in compiled]
        resp_sum = [0.0] * k
        mean_num = [[0.0] * dims for _ in range(k)]
        m2_num = [[0.0] * dims for _ in range(k)]
        for pt in points:
            log_p = [
                full_consts[j] - fsum((pt[d] - m[d]) ** 2 * inv_2v[d] for d in range(dims))
                for j, (_, m, inv_2v, _) in enumerate(compiled)
            ]
            top = max(log_p)
            raw = [exp(v - top) for v in log_p]
            inv_denom = 1.0 / fsum(raw)
            for j in range(k):
                r = raw[j] * inv_denom
                resp_sum[j] += r
                mn, m2n = mean_num[j], m2_num[j]
                for d in range(dims):
                    xd = pt[d]
                    mn[d] += r * xd
                    m2n[d] += r * xd * xd

        for j in range(k):
            nk = resp_sum[j]
            if nk < 1e-6:
                weights[j] = 0.0
                continue
            weights[j] = nk / n_points
            for d in range(dims):
                mu = mean_num[j][d] / nk
                means[j][d] = mu
                variances[j][d] = max(m2_num[j][d] / nk - mu * mu, _MIN_VARIANCE[d])

    active = [(weights[j], tuple(means[j]), tuple(variances[j])) for j in range(k) if weights[j] > 1e-6]
    total_w = fsum(w for w, _, _ in active)
    return tuple(MixtureComponent(w / total_w, m, v) for w, m, v in active)


@dataclass(frozen=True)
class JointGMMClassifier:
    """Equal class priors with a per-class joint diagonal Gaussian mixture."""

    classes: tuple[str, ...]
    mixtures: tuple[tuple[MixtureComponent, ...], ...]

    @property
    def has_thermal(self) -> bool:
        return bool(self.mixtures and self.mixtures[0] and len(self.mixtures[0][0].mean) == 5)

    @classmethod
    def fit(
        cls,
        classes: tuple[str, ...],
        examples: Iterable[tuple[str, CellFeatures]],
        *,
        n_components: int = 3,
        n_iters: int = 25,
        seed: int = 0,
    ) -> JointGMMClassifier:
        """Offline supervision using paired (RGB, LiDAR[, Thermal]) cell features."""
        if not classes or len(set(classes)) != len(classes):
            raise ValueError("classes must be nonempty and unique")
        if type(n_components) is not int or n_components < 1:
            raise ValueError("n_components must be a positive integer")
        if type(n_iters) is not int or n_iters < 1:
            raise ValueError("n_iters must be a positive integer")
        if type(seed) is not int:
            raise ValueError("seed must be an integer")

        ex_list = list(examples)
        has_thermal = any(cell.thermal is not None for _, cell in ex_list)
        groups: dict[str, list[tuple[float, ...]]] = {label: [] for label in classes}
        for label, cell in ex_list:
            if label not in groups:
                raise ValueError(f"unknown class label {label!r}")
            if cell.rgb is not None and cell.lidar is not None:
                if len(cell.rgb.values) != _RGB_DIMS or len(cell.lidar.values) != _LIDAR_DIMS:
                    raise ValueError("expected 3 RGB channels and 1 LiDAR feature")
                if has_thermal:
                    if cell.thermal is None:
                        continue
                    if len(cell.thermal.values) != _THERMAL_DIMS:
                        raise ValueError("expected 1 thermal feature")
                    groups[label].append((*cell.rgb.values, *cell.lidar.values, *cell.thermal.values))
                else:
                    groups[label].append((*cell.rgb.values, *cell.lidar.values))

        mixtures = []
        for label in classes:
            if not groups[label]:
                raise ValueError(f"class {label!r} needs paired multimodal training features")
            mixtures.append(
                _fit_class_mixture(
                    groups[label],
                    class_name=label,
                    n_components=n_components,
                    n_iters=n_iters,
                    seed=seed,
                )
            )
        return cls(classes, tuple(mixtures))

    def predict(self, cells: Iterable[CellFeatures], mode: Mode) -> tuple[Prediction | None, ...]:
        if mode not in ALL_MODES:
            raise ValueError(f"unknown mode {mode!r}")

        compiled_mixtures = tuple(tuple(comp._compiled() for comp in comps) for comps in self.mixtures)
        supports_thermal = self.has_thermal
        n_classes = len(self.classes)
        predictions: list[Prediction | None] = []
        for cell in cells:
            rgb = cell.rgb if mode in ("rgb", "fused") else None
            lidar = cell.lidar if mode in ("lidar", "fused") else None
            thermal = cell.thermal if (supports_thermal and mode in ("thermal", "fused")) else None
            if rgb is None and lidar is None and thermal is None:
                predictions.append(None)
                continue

            obs_dims: list[tuple[int, float]] = []
            id_sets: list[tuple[str, ...]] = []
            if rgb is not None:
                x0, x1, x2 = rgb.values
                obs_dims.extend(((0, x0), (1, x1), (2, x2)))
                id_sets.append(rgb.observation_ids)
            if lidar is not None:
                obs_dims.append((3, lidar.values[0]))
                id_sets.append(lidar.observation_ids)
            if thermal is not None:
                obs_dims.append((4, thermal.values[0]))
                id_sets.append(thermal.observation_ids)

            if len(id_sets) == 1:
                ids = id_sets[0]
            else:
                merged_ids: set[str] = set()
                for s in id_sets:
                    merged_ids.update(s)
                ids = tuple(sorted(merged_ids))

            scores: list[float] = []
            for comps in compiled_mixtures:
                comp_logs = [
                    lw - fsum(half_lv[d] + (val - m[d]) ** 2 * inv_2v[d] for d, val in obs_dims)
                    for lw, m, inv_2v, half_lv in comps
                ]
                top = max(comp_logs)
                scores.append(top + log(fsum(exp(v - top) for v in comp_logs)))

            best = max(range(n_classes), key=scores.__getitem__)
            top_score = scores[best]
            weights = [exp(s - top_score) for s in scores]
            inv_total = 1.0 / fsum(weights)
            predictions.append(Prediction(self.classes[best], tuple(w * inv_total for w in weights), ids))
        return tuple(predictions)
