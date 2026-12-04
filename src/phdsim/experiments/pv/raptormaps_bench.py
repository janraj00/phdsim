"""Real-data benchmark on Raptor Maps InfraredSolarModules (20,000 IR PV modules, 12 classes).

Evaluates the SCOUT Level-2 decision layer (post-hoc temperature calibration +
asymmetric PV O&M loss matrix + Bayes-optimal selective escalation and two-stage
Overview -> Comprehensive selective re-scan) on top of real black-box detectors,
using strictly disjoint fit / cal / test splits.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from phdsim.belief.semantic_terrain import Prediction
from phdsim.decision.risk import (
    RiskConfig,
    bayes_decision,
    fit_temperature,
    is_critical_miss,
    realized_decision_loss,
    scale_probabilities,
)

from phdsim.experiments.pv.pv_risk import (
    ELECTRICAL_CLASSES,
    PV_CLASSES,
    pv_risk_config,
)


def load_raptormaps_dataset(dataset_dir: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load all 20,000 IR module images (N, 40, 24) float32 in [0, 1] and class indices."""
    meta_path = dataset_dir / "module_metadata.json"
    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    class_to_idx = {c: i for i, c in enumerate(PV_CLASSES)}
    keys = sorted(meta.keys(), key=lambda k: int(k))
    n = len(keys)
    images = np.empty((n, 40, 24), dtype=np.float32)
    labels = np.empty(n, dtype=np.int64)

    for idx, key in enumerate(keys):
        rec = meta[key]
        img_path = dataset_dir / rec["image_filepath"]
        with Image.open(img_path) as im:
            arr = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
        images[idx] = arr
        labels[idx] = class_to_idx[rec["anomaly_class"]]

    return images, labels, keys


def make_overview_images(images: np.ndarray) -> np.ndarray:
    """Simulate high-altitude 2x faster Overview pass (PV-HAWK 2-row vs 1-row):
    Gaussian blur + 2x downsample (20x12) + bilinear upsample back to (40x24) + mild thermal noise.
    """
    rng = np.random.default_rng(12345)
    out = np.empty_like(images)
    for i in range(images.shape[0]):
        im = Image.fromarray((images[i] * 255.0).clip(0, 255).astype(np.uint8), mode="L")
        im_blur = im.filter(ImageFilter.GaussianBlur(radius=0.9))
        im_low = im_blur.resize((12, 20), Image.Resampling.BILINEAR)
        im_up = im_low.resize((24, 40), Image.Resampling.BILINEAR)
        arr = np.asarray(im_up, dtype=np.float32) / 255.0
        noise = rng.normal(0.0, 0.015, size=arr.shape).astype(np.float32)
        out[i] = np.clip(arr + noise, 0.0, 1.0)
    return out


def stratified_split(
    labels: np.ndarray,
    *,
    fit_frac: float = 0.60,
    cal_frac: float = 0.20,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly disjoint stratified fit / cal / test index split."""
    from sklearn.model_selection import StratifiedShuffleSplit

    idx_all = np.arange(len(labels))
    sss1 = StratifiedShuffleSplit(n_splits=1, train_size=fit_frac, random_state=seed)
    fit_idx, rest_idx = next(sss1.split(idx_all, labels))

    rest_labels = labels[rest_idx]
    cal_rel = cal_frac / (1.0 - fit_frac)
    sss2 = StratifiedShuffleSplit(n_splits=1, train_size=cal_rel, random_state=seed + 1)
    cal_sub, test_sub = next(sss2.split(rest_idx, rest_labels))
    cal_idx = rest_idx[cal_sub]
    test_idx = rest_idx[test_sub]

    assert len(set(fit_idx) & set(cal_idx)) == 0
    assert len(set(fit_idx) & set(test_idx)) == 0
    assert len(set(cal_idx) & set(test_idx)) == 0
    return np.sort(fit_idx), np.sort(cal_idx), np.sort(test_idx)


def extract_radiometric_features(images: np.ndarray) -> np.ndarray:
    """Fast hand-crafted radiometric + spatial features for HistGradientBoosting detector."""
    n = images.shape[0]
    feats = []
    # Global quantiles + moments
    flat = images.reshape(n, -1)
    q = np.quantile(flat, [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99], axis=1).T
    mean = flat.mean(axis=1, keepdims=True)
    std = flat.std(axis=1, keepdims=True) + 1e-6
    mx = flat.max(axis=1, keepdims=True)
    mn = flat.min(axis=1, keepdims=True)
    hot2 = (flat > mean + 2.0 * std).mean(axis=1, keepdims=True)
    hot3 = (flat > mean + 3.0 * std).mean(axis=1, keepdims=True)
    cold2 = (flat < mean - 2.0 * std).mean(axis=1, keepdims=True)
    feats.extend([q, mean, std, mx - mean, (mx - mean) / std, mean - mn, hot2, hot3, cold2])

    # 5x3 spatial grid means & maxes (captures bypass diode 1/3 stripes & single cells)
    grid_means = []
    grid_maxs = []
    for r in range(5):
        r0, r1 = r * 8, (r + 1) * 8
        for c in range(3):
            c0, c1 = c * 8, (c + 1) * 8
            patch = images[:, r0:r1, c0:c1].reshape(n, -1)
            grid_means.append(patch.mean(axis=1, keepdims=True) - mean)
            grid_maxs.append(patch.max(axis=1, keepdims=True) - mean)
    feats.extend(grid_means)
    feats.extend(grid_maxs)

    # Row/col profile statistics & gradients
    row_means = images.mean(axis=2)  # (N, 40)
    col_means = images.mean(axis=1)  # (N, 24)
    gx = np.abs(np.diff(images, axis=2)).mean(axis=(1, 2), keepdims=True).reshape(n, 1)
    gy = np.abs(np.diff(images, axis=1)).mean(axis=(1, 2), keepdims=True).reshape(n, 1)
    gx_max = np.abs(np.diff(images, axis=2)).max(axis=(1, 2), keepdims=True).reshape(n, 1)
    gy_max = np.abs(np.diff(images, axis=1)).max(axis=(1, 2), keepdims=True).reshape(n, 1)
    feats.extend([
        row_means.std(axis=1, keepdims=True),
        col_means.std(axis=1, keepdims=True),
        (row_means.max(axis=1, keepdims=True) - row_means.min(axis=1, keepdims=True)),
        (col_means.max(axis=1, keepdims=True) - col_means.min(axis=1, keepdims=True)),
        gx, gy, gx_max, gy_max,
    ])
    return np.hstack(feats).astype(np.float32)


def train_and_predict_hgb(
    images: np.ndarray,
    labels: np.ndarray,
    fit_idx: np.ndarray,
    cal_idx: np.ndarray,
    test_idx: np.ndarray,
    *,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Train HistGradientBoostingClassifier strictly on fit_idx; return probs on cal & test."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    t0 = time.time()
    x_all = extract_radiometric_features(images)
    clf = HistGradientBoostingClassifier(
        max_iter=250,
        learning_rate=0.07,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        l2_regularization=1.0,
        random_state=seed,
    )
    clf.fit(x_all[fit_idx], labels[fit_idx])
    p_cal = clf.predict_proba(x_all[cal_idx]).astype(np.float64)
    p_test = clf.predict_proba(x_all[test_idx]).astype(np.float64)
    acc_test = float((p_test.argmax(axis=1) == labels[test_idx]).mean())
    print(f"[HGB] trained in {time.time() - t0:.1f}s | test acc={acc_test*100:.2f}%")
    return p_cal, p_test


def train_and_predict_cnn(
    images: np.ndarray,
    labels: np.ndarray,
    fit_idx: np.ndarray,
    cal_idx: np.ndarray,
    test_idx: np.ndarray,
    *,
    epochs: int = 22,
    batch_size: int = 256,
    seed: int = 42,
    tag: str = "CNN",
) -> tuple[np.ndarray, np.ndarray]:
    """Train a compact PyTorch CNN strictly on fit_idx; return raw softmax probs on cal & test."""
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(2)

    class PVConvNet(nn.Module):
        def __init__(self, num_classes: int = 12):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(1, 16, kernel_size=3, padding=1),
                nn.BatchNorm2d(16),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),  # 20x12
                nn.Conv2d(16, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),  # 10x6
                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),  # 5x3
                nn.Conv2d(64, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
            )
            self.head = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(0.25),
                nn.Linear(64 * 5 * 3, 128),
                nn.ReLU(inplace=True),
                nn.Dropout(0.15),
                nn.Linear(128, num_classes),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.features(x))

    # Normalize strictly using fit split statistics
    mu = float(images[fit_idx].mean())
    sigma = float(images[fit_idx].std()) + 1e-6

    def to_tensor(idxs: np.ndarray) -> torch.Tensor:
        arr = (images[idxs] - mu) / sigma
        return torch.from_numpy(arr[:, None, :, :])

    x_fit = to_tensor(fit_idx)
    y_fit = torch.from_numpy(labels[fit_idx])
    x_cal = to_tensor(cal_idx)
    x_test = to_tensor(test_idx)

    n_fit = len(fit_idx)
    steps_per_epoch = (n_fit + batch_size - 1) // batch_size

    model = PVConvNet(num_classes=len(PV_CLASSES))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=4e-3, epochs=epochs, steps_per_epoch=steps_per_epoch
    )
    criterion = nn.CrossEntropyLoss()

    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_fit)
        for start in range(0, n_fit, batch_size):
            idx_b = perm[start : start + batch_size]
            xb = x_fit[idx_b]
            yb = y_fit[idx_b]
            if torch.rand(1).item() < 0.5:
                xb = torch.flip(xb, dims=[3])
            if torch.rand(1).item() < 0.5:
                xb = torch.flip(xb, dims=[2])
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            scheduler.step()
        if ep in (1, epochs // 2, epochs):
            model.eval()
            with torch.no_grad():
                acc_c = float((model(x_cal).argmax(dim=1).numpy() == labels[cal_idx]).mean())
            print(f"[{tag}] epoch {ep:2d}/{epochs} ({time.time()-t0:5.1f}s) | cal acc={acc_c*100:.2f}%")

    model.eval()
    with torch.no_grad():
        p_cal = torch.softmax(model(x_cal), dim=1).numpy().astype(np.float64)
        p_test = torch.softmax(model(x_test), dim=1).numpy().astype(np.float64)
    acc_t = float((p_test.argmax(axis=1) == labels[test_idx]).mean())
    print(f"[{tag}] DONE in {time.time()-t0:.1f}s | test acc={acc_t*100:.2f}%")
    return p_cal, p_test


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error (ECE) on top-1 confidence."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (conf > lo) & (conf <= hi) if b > 0 else (conf >= lo) & (conf <= hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(correct[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def compute_nll(probs: np.ndarray, labels: np.ndarray) -> float:
    p_true = np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0)
    return float(-np.log(p_true).mean())


def apply_temperature_array(probs: np.ndarray, temperature: float) -> np.ndarray:
    if temperature == 1.0:
        return probs.copy()
    logits = np.log(np.clip(probs, 1e-12, 1.0)) / temperature
    logits -= logits.max(axis=1, keepdims=True)
    exps = np.exp(logits)
    return exps / exps.sum(axis=1, keepdims=True)


@dataclass(frozen=True)
class PolicyMetrics:
    name: str
    escalation_rate: float
    mean_decision_loss: float
    mean_auto_error_loss: float
    critical_miss_rate: float
    critical_misses_per_1000: float
    critical_recall: float
    false_elec_alarm_rate: float
    auto_accuracy: float
    overall_accuracy_with_oracle_esc: float


def evaluate_selective_decisions(
    name: str,
    actions: np.ndarray,       # bool: True = escalate, False = auto-close
    pred_indices: np.ndarray,  # int: predicted class index when auto-closed
    labels: np.ndarray,
    risk: RiskConfig,
) -> PolicyMetrics:
    n = len(labels)
    loss_mat = np.asarray(risk.loss_matrix, dtype=np.float64)
    losses = np.empty(n, dtype=np.float64)
    crit_misses = 0
    false_elec_alarms = 0
    elec_total = 0
    elec_caught = 0
    auto_correct = 0
    auto_count = 0

    elec_idx_set = {risk.class_index(c) for c in ELECTRICAL_CLASSES}
    non_elec_idx_set = set(range(len(risk.classes))) - elec_idx_set

    for i in range(n):
        y = int(labels[i])
        if y in elec_idx_set:
            elec_total += 1
        if actions[i]:
            losses[i] = risk.escalation_cost
            if y in elec_idx_set:
                elec_caught += 1
        else:
            auto_count += 1
            yhat = int(pred_indices[i])
            l_val = loss_mat[y, yhat]
            losses[i] = l_val
            if yhat == y:
                auto_correct += 1
            if l_val >= risk.critical_loss_threshold:
                crit_misses += 1
            if y in elec_idx_set and yhat in elec_idx_set:
                elec_caught += 1
            if y in non_elec_idx_set and yhat in elec_idx_set:
                false_elec_alarms += 1

    esc_rate = float(actions.mean())
    auto_err_loss = float(losses[~actions].sum() / n) if (~actions).any() else 0.0
    non_elec_total = n - elec_total
    return PolicyMetrics(
        name=name,
        escalation_rate=esc_rate,
        mean_decision_loss=float(losses.mean()),
        mean_auto_error_loss=auto_err_loss,
        critical_miss_rate=crit_misses / n,
        critical_misses_per_1000=1000.0 * crit_misses / n,
        critical_recall=elec_caught / max(elec_total, 1),
        false_elec_alarm_rate=false_elec_alarms / max(non_elec_total, 1),
        auto_accuracy=auto_correct / max(auto_count, 1),
        overall_accuracy_with_oracle_esc=(auto_correct + int(actions.sum())) / n,
    )


def bayes_auto_risk_and_label(probs: np.ndarray, risk: RiskConfig) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized expected loss min_yhat E[L(y, yhat) | p] and argmin yhat."""
    loss_mat = np.asarray(risk.loss_matrix, dtype=np.float64)
    exp_losses = probs @ loss_mat  # (N, K)
    best_idx = exp_losses.argmin(axis=1)
    best_risk = exp_losses[np.arange(len(probs)), best_idx]
    return best_risk, best_idx


def entropy_scores(probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-12, 1.0)
    return -(p * np.log(p)).sum(axis=1)


def sweep_curve(
    scores_higher_means_escalate: np.ndarray,
    pred_indices: np.ndarray,
    labels: np.ndarray,
    risk: RiskConfig,
    escalation_budgets: np.ndarray,
    name: str,
) -> list[dict[str, Any]]:
    """Evaluate policy across exact escalation fractions by ranking on priority score."""
    n = len(labels)
    order = np.argsort(-scores_higher_means_escalate, kind="mergesort")
    out = []
    for frac in escalation_budgets:
        k = int(round(frac * n))
        esc = np.zeros(n, dtype=bool)
        if k > 0:
            esc[order[:k]] = True
        m = evaluate_selective_decisions(name, esc, pred_indices, labels, risk)
        out.append({
            "target_esc": float(frac),
            "escalation_rate": m.escalation_rate,
            "mean_decision_loss": m.mean_decision_loss,
            "mean_auto_error_loss": m.mean_auto_error_loss,
            "critical_misses_per_1000": m.critical_misses_per_1000,
            "critical_recall": m.critical_recall,
            "false_elec_alarm_rate": m.false_elec_alarm_rate,
            "auto_accuracy": m.auto_accuracy,
        })
    return out


def verify_risk_equivalence(probs: np.ndarray, risk: RiskConfig, n_check: int = 200) -> None:
    """Verify vectorized Bayes decision matches phdsim.decision.risk.bayes_decision exactly."""
    best_risk, best_idx = bayes_auto_risk_and_label(probs[:n_check], risk)
    for i in range(n_check):
        top_label = risk.classes[int(probs[i].argmax())]
        pred = Prediction(
            label=top_label,
            probabilities=tuple(float(v) for v in probs[i]),
            observation_ids=(f"ir_{i}",),
        )
        dec = bayes_decision(pred, risk)
        assert abs(dec.best_auto_risk - float(best_risk[i])) < 1e-9
        assert dec.best_auto_label == risk.classes[int(best_idx[i])]
        expected_action = "auto" if float(best_risk[i]) <= risk.effective_threshold else "escalate"
        assert dec.action == expected_action


def run_two_stage_experiment(
    p_over_cal: np.ndarray,
    p_over_test: np.ndarray,
    p_full_cal: np.ndarray,
    p_full_test: np.ndarray,
    y_cal: np.ndarray,
    y_test: np.ndarray,
    risk: RiskConfig,
) -> dict[str, Any]:
    """Two-stage acquisition: Stage-1 Overview (2.1x faster pass) -> selective Stage-2 Comprehensive.

    Fits temperature calibration and a lightweight Stage-2 Risk-VoI predictor strictly on cal,
    then evaluates on test across re-scan budgets (0%..100%).
    """
    from sklearn.ensemble import HistGradientBoostingRegressor

    # 1. Calibrate both stages strictly on cal
    t_over = fit_temperature([(int(y_cal[i]), tuple(float(v) for v in p_over_cal[i])) for i in range(len(y_cal))])
    t_full = fit_temperature([(int(y_cal[i]), tuple(float(v) for v in p_full_cal[i])) for i in range(len(y_cal))])

    q_over_cal = apply_temperature_array(p_over_cal, t_over)
    q_over_test = apply_temperature_array(p_over_test, t_over)
    q_full_cal = apply_temperature_array(p_full_cal, t_full)
    q_full_test = apply_temperature_array(p_full_test, t_full)

    # 2. Compute Stage-1 and Stage-2 realized Bayes decision loss on cal to train Risk-VoI predictor
    loss_mat = np.asarray(risk.loss_matrix, dtype=np.float64)

    def realized_loss_vec(q: np.ndarray, y: np.ndarray) -> np.ndarray:
        r_auto, yhat = bayes_auto_risk_and_label(q, risk)
        esc = r_auto > risk.escalation_cost
        out = np.where(esc, risk.escalation_cost, loss_mat[y, yhat])
        return out

    # Expected risk (no GT needed) and realized risk gain (for supervised cal VoI training)
    r1_cal, yhat1_cal = bayes_auto_risk_and_label(q_over_cal, risk)
    r2_cal, yhat2_cal = bayes_auto_risk_and_label(q_full_cal, risk)
    # Target: expected Stage-1 loss minus Stage-2 loss (realized on cal)
    l1_cal = realized_loss_vec(q_over_cal, y_cal)
    l2_cal = realized_loss_vec(q_full_cal, y_cal)
    voi_target_cal = l1_cal - l2_cal

    def stage1_features(q: np.ndarray) -> np.ndarray:
        r_auto, _ = bayes_auto_risk_and_label(q, risk)
        ent = entropy_scores(q)
        mx = q.max(axis=1)
        p_elec = q[:, [risk.class_index(c) for c in ELECTRICAL_CLASSES]].sum(axis=1)
        eff_r = np.minimum(r_auto, risk.escalation_cost)
        return np.column_stack([q, r_auto, eff_r, ent, 1.0 - mx, p_elec])

    voi_model = HistGradientBoostingRegressor(
        max_iter=120, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=2.0, random_state=42
    )
    voi_model.fit(stage1_features(q_over_cal), voi_target_cal)

    # 3. Evaluate Stage-2 selection policies on held-out test split
    r1_test, yhat1_test = bayes_auto_risk_and_label(q_over_test, risk)
    r2_test, yhat2_test = bayes_auto_risk_and_label(q_full_test, risk)

    # Selection priority scores (strictly from Stage-1 Overview — NO Stage-2 peeking!)
    score_conf_raw = 1.0 - p_over_test.max(axis=1)
    score_entropy = entropy_scores(q_over_test)
    score_exp_risk = r1_test  # Direct expected asymmetric risk (zero training needed!)
    score_voi = voi_model.predict(stage1_features(q_over_test))

    budgets = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.70, 1.0]

    def eval_rescan_policy(
        priority: np.ndarray,
        policy_name: str,
        *,
        use_bayes_decision: bool = True,
    ) -> list[dict[str, Any]]:
        n = len(y_test)
        order = np.argsort(-priority, kind="mergesort")
        rows = []
        for b in budgets:
            k = int(round(b * n))
            rescanned = np.zeros(n, dtype=bool)
            if k > 0:
                rescanned[order[:k]] = True

            # Effective posterior after optional Stage-2 re-scan
            if use_bayes_decision:
                eff_r = np.where(rescanned, r2_test, r1_test)
                eff_yhat = np.where(rescanned, yhat2_test, yhat1_test)
                esc = eff_r > risk.escalation_cost
            else:
                # Standard argmax market baseline (no Bayes risk, no selective escalation)
                eff_p = np.where(rescanned[:, None], p_full_test, p_over_test)
                eff_yhat = eff_p.argmax(axis=1)
                esc = np.zeros(n, dtype=bool)

            m = evaluate_selective_decisions(policy_name, esc, eff_yhat, y_test, risk)
            # Flight time model grounded in PV-HAWK (2-row Overview = 1/2.1 = 0.476 of 1-row Comprehensive)
            rel_flight_time = (1.0 / 2.1) + b * 1.0
            rows.append({
                "rescan_budget": b,
                "rel_flight_time_vs_full_comp": round(rel_flight_time, 4),
                "escalation_rate": m.escalation_rate,
                "mean_decision_loss": m.mean_decision_loss,
                "mean_auto_error_loss": m.mean_auto_error_loss,
                "critical_misses_per_1000": m.critical_misses_per_1000,
                "critical_recall": m.critical_recall,
                "false_elec_alarm_rate": m.false_elec_alarm_rate,
            })
        return rows

    return {
        "t_overview": t_over,
        "t_comprehensive": t_full,
        "acc_overview_test": float((p_over_test.argmax(axis=1) == y_test).mean()),
        "acc_comprehensive_test": float((p_full_test.argmax(axis=1) == y_test).mean()),
        "curves": {
            "market_argmax_conf_rescan": eval_rescan_policy(score_conf_raw, "market_argmax_conf_rescan", use_bayes_decision=False),
            "conf_rescan_plus_bayes": eval_rescan_policy(score_conf_raw, "conf_rescan_plus_bayes", use_bayes_decision=True),
            "entropy_rescan_plus_bayes": eval_rescan_policy(score_entropy, "entropy_rescan_plus_bayes", use_bayes_decision=True),
            "scout_exprisk_rescan": eval_rescan_policy(score_exp_risk, "scout_exprisk_rescan", use_bayes_decision=True),
            "scout_voi_rescan": eval_rescan_policy(score_voi, "scout_voi_rescan", use_bayes_decision=True),
        },
    }


def make_plots(results: dict[str, Any], out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Plot 1: Risk-Coverage & Critical Misses vs Escalation Rate on Real Raptor Maps CNN
    cnn = results["stage1_detectors"]["pv_cnn"]
    curves = cnn["curves"]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=160)
    styles = {
        "conf_threshold": ("Confidence threshold (market baseline)", "#64748B", "--", "o"),
        "entropy_threshold": ("Entropy threshold", "#0EA5E9", ":", "s"),
        "uncalibrated_bayes": ("Uncalibrated Bayes risk", "#F59E0B", "-.", "^"),
        "scout_calibrated_bayes": ("SCOUT Level 2 (Calibrated Bayes risk)", "#1D4E89", "-", "D"),
    }

    for key, (label, col, ls, mk) in styles.items():
        pts = curves[key]
        xs = [p["escalation_rate"] * 100.0 for p in pts]
        ys_crit = [p["critical_misses_per_1000"] for p in pts]
        ys_loss = [p["mean_decision_loss"] for p in pts]
        axes[0].plot(xs, ys_crit, label=label, color=col, linestyle=ls, marker=mk, markersize=4, linewidth=2.0)
        axes[1].plot(xs, ys_loss, label=label, color=col, linestyle=ls, marker=mk, markersize=4, linewidth=2.0)

    axes[0].set_title("Critical electrical misses vs. manual review budget\n(Raptor Maps 20k real IR modules, held-out test n=4,000)")
    axes[0].set_xlabel("Escalated to human / field check (%)")
    axes[0].set_ylabel("Critical electrical misses per 1,000 modules")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.5, frameon=True)

    axes[1].set_title("Total O&M decision cost vs. manual review budget\n(asymmetric PV loss + escalation cost = 1.5)")
    axes[1].set_xlabel("Escalated to human / field check (%)")
    axes[1].set_ylabel("Mean total O&M cost per module")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.5, frameon=True)

    fig.tight_layout()
    fig.savefig(out_dir / "pv_stage1_raptormaps_tradeoff.png")
    plt.close(fig)

    # Plot 2: Two-stage Overview -> Comprehensive re-scan flight time vs O&M loss
    ts = results["two_stage_overview_to_comprehensive"]["curves"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=160)
    ts_styles = {
        "market_argmax_conf_rescan": ("Market Argmax + Confidence re-scan", "#94A3B8", "--", "o"),
        "conf_rescan_plus_bayes": ("Confidence re-scan + SCOUT Bayes decision", "#64748B", ":", "s"),
        "scout_exprisk_rescan": ("SCOUT Expected-Risk re-scan + Bayes", "#0F766E", "-.", "^"),
        "scout_voi_rescan": ("SCOUT Risk-VoI re-scan + Bayes", "#1D4E89", "-", "D"),
    }
    for key, (label, col, ls, mk) in ts_styles.items():
        pts = ts[key]
        xs = [p["rescan_budget"] * 100.0 for p in pts]
        ys_loss = [p["mean_decision_loss"] for p in pts]
        ys_crit = [p["critical_misses_per_1000"] for p in pts]
        axes[0].plot(xs, ys_loss, label=label, color=col, linestyle=ls, marker=mk, markersize=4, linewidth=2.0)
        axes[1].plot(xs, ys_crit, label=label, color=col, linestyle=ls, marker=mk, markersize=4, linewidth=2.0)

    axes[0].set_title("Two-stage flight: Overview (2.1× faster) → selective Comprehensive")
    axes[0].set_xlabel("Modules re-scanned at low altitude (%)")
    axes[0].set_ylabel("Mean total O&M cost per module")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.5, frameon=True)

    axes[1].set_title("Critical electrical misses vs. low-altitude re-scan budget")
    axes[1].set_xlabel("Modules re-scanned at low altitude (%)")
    axes[1].set_ylabel("Critical electrical misses per 1,000 modules")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.5, frameon=True)

    fig.tight_layout()
    fig.savefig(out_dir / "pv_stage2_rescan_tradeoff.png")
    plt.close(fig)


def evaluate_detector(
    name: str,
    p_cal: np.ndarray,
    p_test: np.ndarray,
    y_cal: np.ndarray,
    y_test: np.ndarray,
    risk: RiskConfig,
) -> dict[str, Any]:
    # Fit temperature strictly on cal
    cal_examples = [(int(y_cal[i]), tuple(float(v) for v in p_cal[i])) for i in range(len(y_cal))]
    temp = fit_temperature(cal_examples)
    q_cal = apply_temperature_array(p_cal, temp)
    q_test = apply_temperature_array(p_test, temp)

    verify_risk_equivalence(q_test, risk)

    # Calibration diagnostics on test
    raw_ece = compute_ece(p_test, y_test)
    cal_ece = compute_ece(q_test, y_test)
    raw_nll = compute_nll(p_test, y_test)
    cal_nll = compute_nll(q_test, y_test)
    test_acc = float((p_test.argmax(axis=1) == y_test).mean())

    # Bayes-optimal operating point (at risk.escalation_cost)
    argmax_pred = p_test.argmax(axis=1)
    m_argmax = evaluate_selective_decisions("argmax", np.zeros(len(y_test), dtype=bool), argmax_pred, y_test, risk)

    r_uncal, yhat_uncal = bayes_auto_risk_and_label(p_test, risk)
    m_uncal_bayes = evaluate_selective_decisions("uncalibrated_bayes", r_uncal > risk.escalation_cost, yhat_uncal, y_test, risk)

    r_cal, yhat_cal = bayes_auto_risk_and_label(q_test, risk)
    m_cal_bayes = evaluate_selective_decisions("scout_calibrated_bayes", r_cal > risk.escalation_cost, yhat_cal, y_test, risk)

    # Match market baselines at EXACT same escalation rate as SCOUT Bayes operating point
    k_match = int((r_cal > risk.escalation_cost).sum())
    conf_scores = 1.0 - p_test.max(axis=1)
    ent_scores = entropy_scores(p_test)

    esc_conf_match = np.zeros(len(y_test), dtype=bool)
    esc_conf_match[np.argsort(-conf_scores, kind="mergesort")[:k_match]] = True
    m_conf_matched = evaluate_selective_decisions("conf_threshold_matched_esc", esc_conf_match, argmax_pred, y_test, risk)

    esc_ent_match = np.zeros(len(y_test), dtype=bool)
    esc_ent_match[np.argsort(-ent_scores, kind="mergesort")[:k_match]] = True
    m_ent_matched = evaluate_selective_decisions("entropy_threshold_matched_esc", esc_ent_match, argmax_pred, y_test, risk)

    # Also find escalation rate needed by confidence threshold to MATCH SCOUT's critical miss rate!
    target_crit = m_cal_bayes.critical_misses_per_1000
    conf_order = np.argsort(-conf_scores, kind="mergesort")
    conf_esc_needed_for_same_crit = 1.0
    for k in range(len(y_test) + 1):
        if k % 20 != 0 and k != len(y_test):
            continue
        esc_tmp = np.zeros(len(y_test), dtype=bool)
        if k > 0:
            esc_tmp[conf_order[:k]] = True
        m_tmp = evaluate_selective_decisions("tmp", esc_tmp, argmax_pred, y_test, risk)
        if m_tmp.critical_misses_per_1000 <= target_crit + 1e-9:
            conf_esc_needed_for_same_crit = m_tmp.escalation_rate
            break

    # Full Risk-Coverage curves
    budgets = np.array([0.0, 0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.25, 0.30, 0.40, 0.50])
    curves = {
        "conf_threshold": sweep_curve(conf_scores, argmax_pred, y_test, risk, budgets, "conf_threshold"),
        "entropy_threshold": sweep_curve(ent_scores, argmax_pred, y_test, risk, budgets, "entropy_threshold"),
        "uncalibrated_bayes": sweep_curve(r_uncal, yhat_uncal, y_test, risk, budgets, "uncalibrated_bayes"),
        "scout_calibrated_bayes": sweep_curve(r_cal, yhat_cal, y_test, risk, budgets, "scout_calibrated_bayes"),
    }

    # Bootstrap 95% CI on test gain (SCOUT calibrated vs confidence-matched)
    rng = np.random.default_rng(2026)
    loss_mat = np.asarray(risk.loss_matrix, dtype=np.float64)
    scout_esc = r_cal > risk.escalation_cost
    scout_loss_i = np.where(scout_esc, risk.escalation_cost, loss_mat[y_test, yhat_cal])
    conf_loss_i = np.where(esc_conf_match, risk.escalation_cost, loss_mat[y_test, argmax_pred])
    scout_crit_i = ((~scout_esc) & (loss_mat[y_test, yhat_cal] >= risk.critical_loss_threshold)).astype(np.float64)
    conf_crit_i = ((~esc_conf_match) & (loss_mat[y_test, argmax_pred] >= risk.critical_loss_threshold)).astype(np.float64)

    diffs_loss = []
    diffs_crit = []
    n_t = len(y_test)
    for _ in range(1000):
        b_idx = rng.integers(0, n_t, size=n_t)
        diffs_loss.append(float((conf_loss_i[b_idx] - scout_loss_i[b_idx]).mean()))
        diffs_crit.append(float(1000.0 * (conf_crit_i[b_idx] - scout_crit_i[b_idx]).mean()))
    ci_loss = [float(np.percentile(diffs_loss, 2.5)), float(np.percentile(diffs_loss, 97.5))]
    ci_crit = [float(np.percentile(diffs_crit, 2.5)), float(np.percentile(diffs_crit, 97.5))]

    return {
        "detector": name,
        "test_accuracy": test_acc,
        "temperature_cal": temp,
        "raw_ece": raw_ece,
        "cal_ece": cal_ece,
        "raw_nll": raw_nll,
        "cal_nll": cal_nll,
        "operating_points": {
            "argmax": m_argmax.__dict__,
            "conf_threshold_matched_esc": m_conf_matched.__dict__,
            "entropy_threshold_matched_esc": m_ent_matched.__dict__,
            "uncalibrated_bayes": m_uncal_bayes.__dict__,
            "scout_calibrated_bayes": m_cal_bayes.__dict__,
        },
        "matched_safety_comparison": {
            "scout_escalation_rate": m_cal_bayes.escalation_rate,
            "scout_critical_misses_per_1000": m_cal_bayes.critical_misses_per_1000,
            "conf_escalation_rate_for_same_crit_misses": conf_esc_needed_for_same_crit,
            "escalation_reduction_pct_at_same_safety": (
                100.0 * (1.0 - m_cal_bayes.escalation_rate / max(conf_esc_needed_for_same_crit, 1e-9))
            ),
        },
        "bootstrap_95ci_vs_conf_matched": {
            "decision_loss_reduction_ci95": ci_loss,
            "crit_misses_per_1000_reduction_ci95": ci_crit,
        },
        "curves": curves,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Raptor Maps PV real-data benchmark for SCOUT Level 2.")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("runs/datasets/InfraredSolarModules/InfraredSolarModules"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("runs/pv-raptormaps"))
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--escalation-cost", type=float, default=1.5)
    parser.add_argument("--reuse-cache", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    hgb_cache = args.out_dir / "cache_hgb.npz"
    cnn_cache = args.out_dir / "cache_cnn_full.npz"
    over_cache = args.out_dir / "cache_cnn_overview.npz"

    print(f"Loading Raptor Maps InfraredSolarModules from {args.dataset_dir} ...")
    images, labels, _ = load_raptormaps_dataset(args.dataset_dir)
    fit_idx, cal_idx, test_idx = stratified_split(labels, fit_frac=0.60, cal_frac=0.20, seed=42)
    print(f"Splits: fit={len(fit_idx)}, cal={len(cal_idx)}, test={len(test_idx)} (strictly disjoint)")

    if args.reuse_cache and hgb_cache.exists():
        d = np.load(hgb_cache)
        p_hgb_cal, p_hgb_test = d["p_cal"], d["p_test"]
        print(f"Loaded cached HGB from {hgb_cache}")
    else:
        p_hgb_cal, p_hgb_test = train_and_predict_hgb(images, labels, fit_idx, cal_idx, test_idx)
        np.savez(hgb_cache, p_cal=p_hgb_cal, p_test=p_hgb_test)

    if args.reuse_cache and cnn_cache.exists():
        d = np.load(cnn_cache)
        p_cnn_cal, p_cnn_test = d["p_cal"], d["p_test"]
        print(f"Loaded cached PV-CNN-Full from {cnn_cache}")
    else:
        p_cnn_cal, p_cnn_test = train_and_predict_cnn(
            images, labels, fit_idx, cal_idx, test_idx, epochs=args.epochs, tag="PV-CNN-Full"
        )
        np.savez(cnn_cache, p_cal=p_cnn_cal, p_test=p_cnn_test)

    if args.reuse_cache and over_cache.exists():
        d = np.load(over_cache)
        p_over_cal, p_over_test = d["p_cal"], d["p_test"]
        print(f"Loaded cached PV-CNN-Overview from {over_cache}")
    else:
        print("Generating 2x-downsampled Overview pass (PV-HAWK 2-row simulation) ...")
        overview_images = make_overview_images(images)
        p_over_cal, p_over_test = train_and_predict_cnn(
            overview_images, labels, fit_idx, cal_idx, test_idx, epochs=args.epochs, tag="PV-CNN-Overview"
        )
        np.savez(over_cache, p_cal=p_over_cal, p_test=p_over_test)

    risk = pv_risk_config(escalation_cost=args.escalation_cost)
    y_cal = labels[cal_idx]
    y_test = labels[test_idx]

    res_cnn = evaluate_detector("pv_cnn", p_cnn_cal, p_cnn_test, y_cal, y_test, risk)
    res_hgb = evaluate_detector("pv_hgb", p_hgb_cal, p_hgb_test, y_cal, y_test, risk)
    res_two_stage = run_two_stage_experiment(
        p_over_cal, p_over_test, p_cnn_cal, p_cnn_test, y_cal, y_test, risk
    )

    results = {
        "dataset": "RaptorMaps/InfraredSolarModules (MIT, 20,000 real IR modules, 12 classes)",
        "splits": {"fit": int(len(fit_idx)), "cal": int(len(cal_idx)), "test": int(len(test_idx))},
        "escalation_cost": args.escalation_cost,
        "stage1_detectors": {
            "pv_cnn": res_cnn,
            "pv_hgb": res_hgb,
        },
        "two_stage_overview_to_comprehensive": res_two_stage,
    }

    summary_path = args.out_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    make_plots(results, args.out_dir)

    print("\n================ REAL RAPTOR MAPS BENCHMARK SUMMARY (TEST n=4,000) ================")
    for det_key in ("pv_cnn", "pv_hgb"):
        d = results["stage1_detectors"][det_key]
        print(
            f"\nDetector: {det_key} | Test Acc: {d['test_accuracy']*100:.2f}% | "
            f"T_cal={d['temperature_cal']:.3f} | ECE: {d['raw_ece']:.4f} -> {d['cal_ece']:.4f} | "
            f"NLL: {d['raw_nll']:.4f} -> {d['cal_nll']:.4f}"
        )
        print(f"  {'Policy':30s} {'Esc%':>6s} {'Cost':>7s} {'Crit/1k':>8s} {'ElecRec':>8s} {'FAlarm%':>8s} {'AutoAcc':>8s}")
        for pname, m in d["operating_points"].items():
            print(
                f"  {pname:30s} {m['escalation_rate']*100:6.2f} {m['mean_decision_loss']:7.3f} "
                f"{m['critical_misses_per_1000']:8.2f} {m['critical_recall']*100:7.2f}% "
                f"{m['false_elec_alarm_rate']*100:7.2f}% {m['auto_accuracy']*100:7.2f}%"
            )
        ms = d["matched_safety_comparison"]
        ci = d["bootstrap_95ci_vs_conf_matched"]
        print(
            f"  --> At SAME safety ({ms['scout_critical_misses_per_1000']:.2f} crit/1k): "
            f"Confidence needs {ms['conf_escalation_rate_for_same_crit_misses']*100:.1f}% review vs "
            f"SCOUT {ms['scout_escalation_rate']*100:.1f}% "
            f"({ms['escalation_reduction_pct_at_same_safety']:+.1f}% fewer human/field checks!)"
        )
        print(
            f"  --> 95% Bootstrap CI vs Conf-matched: cost gain {ci['decision_loss_reduction_ci95'][0]:+.3f}..{ci['decision_loss_reduction_ci95'][1]:+.3f}, "
            f"crit/1k gain {ci['crit_misses_per_1000_reduction_ci95'][0]:+.1f}..{ci['crit_misses_per_1000_reduction_ci95'][1]:+.1f}"
        )

    ts = results["two_stage_overview_to_comprehensive"]
    print(
        f"\nTwo-Stage (Overview Acc={ts['acc_overview_test']*100:.2f}% -> Comprehensive Acc={ts['acc_comprehensive_test']*100:.2f}%):"
    )
    for b_idx, b in enumerate([0.0, 0.15, 0.25, 0.30, 1.0]):
        print(f"  Re-scan budget {int(b*100):3d}%:")
        for cname in ("market_argmax_conf_rescan", "conf_rescan_plus_bayes", "scout_exprisk_rescan", "scout_voi_rescan"):
            row = next(r for r in ts["curves"][cname] if abs(r["rescan_budget"] - b) < 1e-6)
            print(
                f"    {cname:28s} | flight={row['rel_flight_time_vs_full_comp']*100:5.1f}% | "
                f"esc={row['escalation_rate']*100:5.1f}% | cost={row['mean_decision_loss']:.3f} | "
                f"crit/1k={row['critical_misses_per_1000']:5.2f}"
            )
    print(f"\nSaved summary & plots to {args.out_dir}")


if __name__ == "__main__":
    main()
