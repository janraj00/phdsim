"""Real-data concrete bridge inspection benchmark on MCDS (2,597 real bridge photos, 9 damage classes).

Reuses the EXACT same SCOUT Level-2 decision layer (``phdsim.decision.risk``) as the Solar PV
benchmark on top of standard pretrained ResNet18 features + neural / linear heads, proving
domain-agnostic decision value on a high-ticket civil infrastructure inspection task.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from phdsim.belief.semantic_terrain import Prediction
from phdsim.decision.risk import RiskConfig, bayes_decision, fit_temperature
from phdsim.experiments.bridges.bridge_risk import (
    BRIDGE_CLASSES,
    STRUCTURAL_CLASSES,
    TIER_CRITICAL,
    bridge_risk_config,
)


def load_mcds_metadata(csv_path: Path, extract_root: Path) -> tuple[list[Path], np.ndarray]:
    class_to_idx = {c: i for i, c in enumerate(BRIDGE_CLASSES)}
    paths: list[Path] = []
    labels: list[int] = []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cls_name = row["CLASSES"]
            if cls_name not in class_to_idx:
                continue
            p = extract_root / row["img_path"]
            if p.exists():
                paths.append(p)
                labels.append(class_to_idx[cls_name])
    return paths, np.asarray(labels, dtype=np.int64)


def extract_resnet18_features(paths: list[Path], cache_path: Path) -> np.ndarray:
    if cache_path.exists():
        feats = np.load(cache_path)["feats"]
        if len(feats) == len(paths):
            print(f"Loaded cached ResNet18 features ({feats.shape}) from {cache_path}")
            return feats

    import torch
    import torchvision.models as models
    import torchvision.transforms as T

    torch.set_num_threads(2)
    weights = models.ResNet18_Weights.DEFAULT
    backbone = models.resnet18(weights=weights)
    backbone.fc = torch.nn.Identity()
    backbone.eval()

    transform = T.Compose([
        T.Resize((160, 160)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    t0 = time.time()
    batch_size = 64
    all_feats: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(paths), batch_size):
            batch_paths = paths[start : start + batch_size]
            imgs = []
            for p in batch_paths:
                with Image.open(p) as im:
                    imgs.append(transform(im.convert("RGB")))
            xb = torch.stack(imgs, dim=0)
            fb = backbone(xb).numpy().astype(np.float32)
            all_feats.append(fb)
            if (start // batch_size) % 10 == 0:
                print(f"[ResNet18] {min(start + batch_size, len(paths))}/{len(paths)} ({time.time()-t0:.1f}s)")

    feats = np.vstack(all_feats)
    np.savez(cache_path, feats=feats)
    print(f"[ResNet18] extracted {feats.shape} in {time.time()-t0:.1f}s")
    return feats


def stratified_split(labels: np.ndarray, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from sklearn.model_selection import StratifiedShuffleSplit

    idx_all = np.arange(len(labels))
    sss1 = StratifiedShuffleSplit(n_splits=1, train_size=0.60, random_state=seed)
    fit_idx, rest_idx = next(sss1.split(idx_all, labels))
    sss2 = StratifiedShuffleSplit(n_splits=1, train_size=0.50, random_state=seed + 1)
    cal_sub, test_sub = next(sss2.split(rest_idx, labels[rest_idx]))
    return np.sort(fit_idx), np.sort(rest_idx[cal_sub]), np.sort(rest_idx[test_sub])


def apply_temp(probs: np.ndarray, temp: float) -> np.ndarray:
    if temp == 1.0:
        return probs.copy()
    logits = np.log(np.clip(probs, 1e-12, 1.0)) / temp
    logits -= logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=1, keepdims=True)


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 12) -> float:
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        mask = (conf > edges[b]) & (conf <= edges[b + 1]) if b > 0 else (conf >= edges[b]) & (conf <= edges[b + 1])
        if mask.any():
            ece += (mask.sum() / len(labels)) * abs(float(correct[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def bayes_risk_and_label(probs: np.ndarray, risk: RiskConfig) -> tuple[np.ndarray, np.ndarray]:
    loss_mat = np.asarray(risk.loss_matrix, dtype=np.float64)
    exp_l = probs @ loss_mat
    best_j = exp_l.argmin(axis=1)
    return exp_l[np.arange(len(probs)), best_j], best_j


def eval_decisions(actions: np.ndarray, preds: np.ndarray, y: np.ndarray, risk: RiskConfig) -> dict[str, float]:
    loss_mat = np.asarray(risk.loss_matrix, dtype=np.float64)
    struct_set = {risk.class_index(c) for c in STRUCTURAL_CLASSES}
    crit_set = {risk.class_index(c) for c in TIER_CRITICAL}
    non_struct_set = set(range(len(risk.classes))) - struct_set

    n = len(y)
    losses = np.where(actions, risk.escalation_cost, loss_mat[y, preds])
    crit_misses = int(((~actions) & (loss_mat[y, preds] >= risk.critical_loss_threshold)).sum())

    struct_total = sum(1 for yi in y if int(yi) in struct_set)
    struct_caught = sum(
        1 for i in range(n) if int(y[i]) in struct_set and (actions[i] or int(preds[i]) in struct_set)
    )
    tier3_total = sum(1 for yi in y if int(yi) in crit_set)
    tier3_missed = sum(
        1 for i in range(n)
        if int(y[i]) in crit_set and (not actions[i]) and loss_mat[int(y[i]), int(preds[i])] >= 15.0
    )
    false_struct = sum(
        1 for i in range(n) if (not actions[i]) and int(y[i]) in non_struct_set and int(preds[i]) in struct_set
    )
    non_struct_total = n - struct_total
    return {
        "escalation_rate": float(actions.mean()),
        "mean_decision_loss": float(losses.mean()),
        "critical_misses_per_1000": 1000.0 * crit_misses / n,
        "tier3_severe_misses_per_1000": 1000.0 * tier3_missed / n,
        "structural_recall": struct_caught / max(struct_total, 1),
        "false_structural_alarm_rate": false_struct / max(non_struct_total, 1),
    }


def evaluate_head(
    name: str,
    p_cal: np.ndarray,
    p_test: np.ndarray,
    y_cal: np.ndarray,
    y_test: np.ndarray,
    risk: RiskConfig,
) -> dict[str, Any]:
    t_cal = fit_temperature([(int(y_cal[i]), tuple(float(v) for v in p_cal[i])) for i in range(len(y_cal))])
    q_test = apply_temp(p_test, t_cal)

    # Verify exact match with stdlib phdsim.decision.risk.bayes_decision
    r_cal, yhat_cal = bayes_risk_and_label(q_test, risk)
    for i in range(min(100, len(y_test))):
        pred = Prediction(
            label=risk.classes[int(q_test[i].argmax())],
            probabilities=tuple(float(v) for v in q_test[i]),
            observation_ids=(f"b_{i}",),
        )
        dec = bayes_decision(pred, risk)
        assert abs(dec.best_auto_risk - float(r_cal[i])) < 1e-9

    argmax_pred = p_test.argmax(axis=1)
    r_uncal, yhat_uncal = bayes_risk_and_label(p_test, risk)

    scout_esc = r_cal > risk.escalation_cost
    k_match = int(scout_esc.sum())

    conf_scores = 1.0 - p_test.max(axis=1)
    ent_scores = -(np.clip(p_test, 1e-12, 1.0) * np.log(np.clip(p_test, 1e-12, 1.0))).sum(axis=1)

    conf_esc = np.zeros(len(y_test), dtype=bool)
    if k_match > 0:
        conf_esc[np.argsort(-conf_scores, kind="mergesort")[:k_match]] = True
    ent_esc = np.zeros(len(y_test), dtype=bool)
    if k_match > 0:
        ent_esc[np.argsort(-ent_scores, kind="mergesort")[:k_match]] = True

    m_argmax = eval_decisions(np.zeros(len(y_test), dtype=bool), argmax_pred, y_test, risk)
    m_conf = eval_decisions(conf_esc, argmax_pred, y_test, risk)
    m_ent = eval_decisions(ent_esc, argmax_pred, y_test, risk)
    m_uncal = eval_decisions(r_uncal > risk.escalation_cost, yhat_uncal, y_test, risk)
    m_scout = eval_decisions(scout_esc, yhat_cal, y_test, risk)

    # Escalation needed by confidence threshold to match SCOUT's critical miss rate
    conf_order = np.argsort(-conf_scores, kind="mergesort")
    conf_esc_same_safety = 1.0
    for k in range(len(y_test) + 1):
        tmp = np.zeros(len(y_test), dtype=bool)
        if k > 0:
            tmp[conf_order[:k]] = True
        mt = eval_decisions(tmp, argmax_pred, y_test, risk)
        if mt["critical_misses_per_1000"] <= m_scout["critical_misses_per_1000"] + 1e-9:
            conf_esc_same_safety = mt["escalation_rate"]
            break

    # Risk-coverage sweep
    budgets = np.array([0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50])
    curves: dict[str, list[dict[str, float]]] = {}
    for cname, scores, preds in [
        ("conf_threshold", conf_scores, argmax_pred),
        ("entropy_threshold", ent_scores, argmax_pred),
        ("uncalibrated_bayes", r_uncal, yhat_uncal),
        ("scout_calibrated_bayes", r_cal, yhat_cal),
    ]:
        order = np.argsort(-scores, kind="mergesort")
        pts = []
        for b in budgets:
            k = int(round(b * len(y_test)))
            e = np.zeros(len(y_test), dtype=bool)
            if k > 0:
                e[order[:k]] = True
            d = eval_decisions(e, preds, y_test, risk)
            d["target_esc"] = float(b)
            pts.append(d)
        curves[cname] = pts

    # Bootstrap 95% CI vs confidence-matched
    rng = np.random.default_rng(2026)
    loss_mat = np.asarray(risk.loss_matrix, dtype=np.float64)
    l_scout = np.where(scout_esc, risk.escalation_cost, loss_mat[y_test, yhat_cal])
    l_conf = np.where(conf_esc, risk.escalation_cost, loss_mat[y_test, argmax_pred])
    c_scout = ((~scout_esc) & (loss_mat[y_test, yhat_cal] >= risk.critical_loss_threshold)).astype(np.float64)
    c_conf = ((~conf_esc) & (loss_mat[y_test, argmax_pred] >= risk.critical_loss_threshold)).astype(np.float64)
    dl, dc = [], []
    for _ in range(1000):
        idx = rng.integers(0, len(y_test), size=len(y_test))
        dl.append(float((l_conf[idx] - l_scout[idx]).mean()))
        dc.append(float(1000.0 * (c_conf[idx] - c_scout[idx]).mean()))

    return {
        "detector": name,
        "test_accuracy": float((argmax_pred == y_test).mean()),
        "temperature_cal": t_cal,
        "raw_ece": compute_ece(p_test, y_test),
        "cal_ece": compute_ece(q_test, y_test),
        "operating_points": {
            "argmax": m_argmax,
            "conf_threshold_matched_esc": m_conf,
            "entropy_threshold_matched_esc": m_ent,
            "uncalibrated_bayes": m_uncal,
            "scout_calibrated_bayes": m_scout,
        },
        "matched_safety_comparison": {
            "scout_escalation_rate": m_scout["escalation_rate"],
            "scout_critical_misses_per_1000": m_scout["critical_misses_per_1000"],
            "conf_escalation_rate_for_same_crit_misses": conf_esc_same_safety,
            "escalation_reduction_pct_at_same_safety": 100.0 * (1.0 - m_scout["escalation_rate"] / max(conf_esc_same_safety, 1e-9)),
        },
        "bootstrap_95ci_vs_conf_matched": {
            "decision_loss_reduction_ci95": [float(np.percentile(dl, 2.5)), float(np.percentile(dl, 97.5))],
            "crit_misses_per_1000_reduction_ci95": [float(np.percentile(dc, 2.5)), float(np.percentile(dc, 97.5))],
        },
        "curves": curves,
    }


def make_plot(res: dict[str, Any], out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    curves = res["detectors"]["resnet18_mlp"]["curves"]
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
        axes[0].plot(xs, [p["critical_misses_per_1000"] for p in pts], label=label, color=col, ls=ls, marker=mk, ms=4, lw=2.0)
        axes[1].plot(xs, [p["mean_decision_loss"] for p in pts], label=label, color=col, ls=ls, marker=mk, ms=4, lw=2.0)

    axes[0].set_title("Concrete Bridge Inspection (MCDS, 9 classes, test n=520)\nCritical structural misses vs. manual/NDT review budget")
    axes[0].set_xlabel("Escalated to close-up / NDT inspector (%)")
    axes[0].set_ylabel("Critical structural misses per 1,000 photos")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.5)

    axes[1].set_title("Total bridge inspection risk cost vs. review budget\n(same pretrained ResNet18 detector, escalation cost = 1.5)")
    axes[1].set_xlabel("Escalated to close-up / NDT inspector (%)")
    axes[1].set_ylabel("Mean total decision cost per photo")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_dir / "bridges_mcds_tradeoff.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Real concrete bridge inspection benchmark (MCDS).")
    parser.add_argument("--csv-path", type=Path, default=Path("runs/datasets/mcds_bikit.csv"))
    parser.add_argument("--extract-root", type=Path, default=Path("runs/datasets/mcds_extract"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/bridges-mcds"))
    parser.add_argument("--escalation-cost", type=float, default=1.5)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    paths, labels = load_mcds_metadata(args.csv_path, args.extract_root)
    fit_idx, cal_idx, test_idx = stratified_split(labels, seed=42)
    print(f"MCDS Bridge Dataset loaded: {len(paths)} images | fit={len(fit_idx)}, cal={len(cal_idx)}, test={len(test_idx)}")

    feats = extract_resnet18_features(paths, args.out_dir / "resnet18_feats.npz")

    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    # Detector 1: ResNet18 + MLP head (typical neural classifier)
    mlp = make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(128,), alpha=1e-2, max_iter=300, early_stopping=False, random_state=42),
    )
    mlp.fit(feats[fit_idx], labels[fit_idx])
    p_mlp_cal = mlp.predict_proba(feats[cal_idx])
    p_mlp_test = mlp.predict_proba(feats[test_idx])

    # Detector 2: ResNet18 + Linear probe (LogisticRegression)
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=500, random_state=42))
    lr.fit(feats[fit_idx], labels[fit_idx])
    p_lr_cal = lr.predict_proba(feats[cal_idx])
    p_lr_test = lr.predict_proba(feats[test_idx])

    risk = bridge_risk_config(escalation_cost=args.escalation_cost)
    y_cal, y_test = labels[cal_idx], labels[test_idx]

    res = {
        "dataset": "MCDS Concrete Bridge Damage Dataset (2,597 real bridge photos, 9 classes)",
        "splits": {"fit": int(len(fit_idx)), "cal": int(len(cal_idx)), "test": int(len(test_idx))},
        "escalation_cost": args.escalation_cost,
        "detectors": {
            "resnet18_mlp": evaluate_head("resnet18_mlp", p_mlp_cal, p_mlp_test, y_cal, y_test, risk),
            "resnet18_linear": evaluate_head("resnet18_linear", p_lr_cal, p_lr_test, y_cal, y_test, risk),
        },
    }

    with (args.out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    make_plot(res, args.out_dir)

    print("\n================ REAL CONCRETE BRIDGE BENCHMARK (MCDS, TEST n=520) ================")
    for key in ("resnet18_mlp", "resnet18_linear"):
        d = res["detectors"][key]
        print(
            f"\nDetector: {key} | Test Acc: {d['test_accuracy']*100:.2f}% | "
            f"T_cal={d['temperature_cal']:.3f} | ECE: {d['raw_ece']:.4f} -> {d['cal_ece']:.4f}"
        )
        print(f"  {'Policy':30s} {'Esc%':>6s} {'Cost':>7s} {'Crit/1k':>8s} {'Tier3/1k':>9s} {'StrRec':>8s} {'FAlarm%':>8s}")
        for pname, m in d["operating_points"].items():
            print(
                f"  {pname:30s} {m['escalation_rate']*100:6.2f} {m['mean_decision_loss']:7.3f} "
                f"{m['critical_misses_per_1000']:8.2f} {m['tier3_severe_misses_per_1000']:9.2f} "
                f"{m['structural_recall']*100:7.2f}% {m['false_structural_alarm_rate']*100:7.2f}%"
            )
        ms = d["matched_safety_comparison"]
        ci = d["bootstrap_95ci_vs_conf_matched"]
        print(
            f"  --> At SAME safety ({ms['scout_critical_misses_per_1000']:.2f} crit/1k): "
            f"Confidence needs {ms['conf_escalation_rate_for_same_crit_misses']*100:.1f}% review vs "
            f"SCOUT {ms['scout_escalation_rate']*100:.1f}% "
            f"({ms['escalation_reduction_pct_at_same_safety']:+.1f}% fewer NDT/inspector checks!)"
        )
        print(
            f"  --> 95% Bootstrap CI vs Conf-matched: cost gain {ci['decision_loss_reduction_ci95'][0]:+.3f}..{ci['decision_loss_reduction_ci95'][1]:+.3f}, "
            f"crit/1k gain {ci['crit_misses_per_1000_reduction_ci95'][0]:+.1f}..{ci['crit_misses_per_1000_reduction_ci95'][1]:+.1f}"
        )


if __name__ == "__main__":
    main()
