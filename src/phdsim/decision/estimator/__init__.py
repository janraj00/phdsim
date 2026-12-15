"""Plug-in candidate value estimators."""

from __future__ import annotations

from typing import Any

from phdsim.decision.acquisition.semantic_rover import MIN_RGB_ENTROPY
from phdsim.decision.acquisition.semantic_voi import CrossModalGainEstimator
from phdsim.decision.estimator.aerial import AerialUncertaintyEstimator
from phdsim.decision.estimator.entropy import EntropyEstimator
from phdsim.decision.estimator.online_voi import ONLINE_VOI_SIGNALS, OnlineVoIEstimator
from phdsim.decision.estimator.propagated import PropagatedValueEstimator
from phdsim.decision.estimator.protocol import CandidateEstimator
from phdsim.decision.estimator.voi import VoITableEstimator
from phdsim.decision.propagation import CrossModalPropagator, NonePropagator


ESTIMATOR_TYPES: tuple[str, ...] = ("entropy", "voi_table", "online_voi", "propagated", "aerial_uncertainty")

_ONLINE_VOI_ALLOWED = {
    "signal",
    "confidence_bins",
    "prior_strength",
    "prior_scale",
    "noise_floor",
    "max_rgb_confidence",
    "use_offline_prior",
    "exploration_bonus",
    "forgetting_factor",
    "share_peer_feedback",
    "prob_bins",
    "offline_prior_strength",
}


def _parse_propagated_base(params: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    base_raw = params.get("base", {"type": "voi_table", "params": {}})
    if not isinstance(base_raw, dict):
        raise ValueError("propagated.base must be a JSON object with 'type' and optional 'params'")
    unknown_keys = set(base_raw) - {"type", "params"}
    if unknown_keys:
        raise ValueError(f"propagated.base has unknown keys: {sorted(unknown_keys)}")
    base_type = base_raw.get("type")
    if not isinstance(base_type, str) or not base_type:
        raise ValueError("propagated.base.type must be a nonempty string")
    if base_type in {"propagated", "aerial_uncertainty"}:
        raise ValueError(f"propagated.base.type cannot be {base_type!r}")
    base_params = base_raw.get("params", {})
    if not isinstance(base_params, dict):
        raise ValueError("propagated.base.params must be a JSON object")
    return base_type, base_params


def validate_estimator_params(estimator_type: str, params: dict[str, Any]) -> None:
    if estimator_type == "entropy":
        unknown = set(params) - {"min_rgb_entropy"}
        if unknown:
            raise ValueError(f"unknown entropy estimator parameters: {sorted(unknown)}")
        EntropyEstimator(min_rgb_entropy=float(params.get("min_rgb_entropy", MIN_RGB_ENTROPY)))
        return
    if estimator_type == "voi_table":
        unknown = set(params) - {"prob_bins", "prior_strength"}
        if unknown:
            raise ValueError(f"unknown voi_table estimator parameters: {sorted(unknown)}")
        bins = params.get("prob_bins", 8)
        prior = params.get("prior_strength", 5.0)
        if type(bins) is not int or bins < 2:
            raise ValueError("voi_table.prob_bins must be an integer >= 2")
        if not isinstance(prior, (int, float)) or isinstance(prior, bool) or prior < 0.0:
            raise ValueError("voi_table.prior_strength must be a nonnegative number")
        return
    if estimator_type == "online_voi":
        unknown = set(params) - _ONLINE_VOI_ALLOWED
        if unknown:
            raise ValueError(f"unknown online_voi estimator parameters: {sorted(unknown)}")
        prob_bins = params.get("prob_bins", 8)
        off_prior = params.get("offline_prior_strength", 5.0)
        if type(prob_bins) is not int or prob_bins < 2:
            raise ValueError("online_voi.prob_bins must be an integer >= 2")
        if not isinstance(off_prior, (int, float)) or isinstance(off_prior, bool) or off_prior < 0.0:
            raise ValueError("online_voi.offline_prior_strength must be a nonnegative number")
        OnlineVoIEstimator(
            signal=params.get("signal", "expected_acc_gain"),
            confidence_bins=params.get("confidence_bins", 4),
            prior_strength=params.get("prior_strength", 8.0),
            prior_scale=params.get("prior_scale", 0.65),
            noise_floor=params.get("noise_floor", 0.05),
            max_rgb_confidence=params.get("max_rgb_confidence", 0.75),
            use_offline_prior=params.get("use_offline_prior", False),
            exploration_bonus=params.get("exploration_bonus", 0.0),
            forgetting_factor=params.get("forgetting_factor", 1.0),
            share_peer_feedback=params.get("share_peer_feedback", False),
        )
        return
    if estimator_type == "propagated":
        unknown = set(params) - {"base", "influence_weight", "reliability_gate"}
        if unknown:
            raise ValueError(f"unknown propagated estimator parameters: {sorted(unknown)}")
        base_type, base_params = _parse_propagated_base(params)
        validate_estimator_params(base_type, base_params)
        weight = params.get("influence_weight", 0.5)
        rel_gate = params.get("reliability_gate", True)
        PropagatedValueEstimator(
            EntropyEstimator(),
            NonePropagator(),
            influence_weight=weight,
            reliability_gate=rel_gate,
        )
        return
    if estimator_type == "aerial_uncertainty":
        unknown = set(params) - {"min_fused_entropy", "min_altitude_m", "skip_rover_covered"}
        if unknown:
            raise ValueError(f"unknown aerial_uncertainty estimator parameters: {sorted(unknown)}")
        AerialUncertaintyEstimator(
            min_fused_entropy=float(params.get("min_fused_entropy", 0.45)),
            min_altitude_m=float(params.get("min_altitude_m", 2.0)),
            skip_rover_covered=params.get("skip_rover_covered", True),
        )
        return
    raise ValueError(f"unknown estimator {estimator_type!r}; available: {list(ESTIMATOR_TYPES)}")


def build_estimator(
    estimator_type: str,
    params: dict[str, Any],
    *,
    gain_estimator: CrossModalGainEstimator | None = None,
    propagator: CrossModalPropagator | None = None,
) -> CandidateEstimator:
    validate_estimator_params(estimator_type, params)
    if estimator_type == "entropy":
        return EntropyEstimator(min_rgb_entropy=float(params.get("min_rgb_entropy", MIN_RGB_ENTROPY)))
    if estimator_type == "voi_table":
        if gain_estimator is None:
            raise ValueError("voi_table estimator requires a calibrated CrossModalGainEstimator")
        return VoITableEstimator(gain_estimator)
    if estimator_type == "online_voi":
        use_offline = bool(params.get("use_offline_prior", False))
        if use_offline and gain_estimator is None:
            raise ValueError("online_voi with use_offline_prior=True requires a calibrated CrossModalGainEstimator")
        return OnlineVoIEstimator(
            offline_prior=gain_estimator if use_offline else None,
            signal=params.get("signal", "expected_acc_gain"),
            confidence_bins=params.get("confidence_bins", 4),
            prior_strength=params.get("prior_strength", 8.0),
            prior_scale=params.get("prior_scale", 0.65),
            noise_floor=params.get("noise_floor", 0.05),
            max_rgb_confidence=params.get("max_rgb_confidence", 0.75),
            use_offline_prior=use_offline,
            exploration_bonus=params.get("exploration_bonus", 0.0),
            forgetting_factor=params.get("forgetting_factor", 1.0),
            share_peer_feedback=params.get("share_peer_feedback", False),
        )
    if estimator_type == "propagated":
        base_type, base_params = _parse_propagated_base(params)
        base_est = build_estimator(base_type, base_params, gain_estimator=gain_estimator)
        active_prop = propagator if propagator is not None else NonePropagator()
        return PropagatedValueEstimator(
            base_est,
            active_prop,
            influence_weight=float(params.get("influence_weight", 0.5)),
            reliability_gate=params.get("reliability_gate", True),
        )
    if estimator_type == "aerial_uncertainty":
        return AerialUncertaintyEstimator(
            min_fused_entropy=float(params.get("min_fused_entropy", 0.45)),
            min_altitude_m=float(params.get("min_altitude_m", 2.0)),
            skip_rover_covered=params.get("skip_rover_covered", True),
        )
    raise ValueError(f"unknown estimator {estimator_type!r}; available: {list(ESTIMATOR_TYPES)}")


__all__ = [
    "AerialUncertaintyEstimator",
    "CandidateEstimator",
    "ESTIMATOR_TYPES",
    "EntropyEstimator",
    "ONLINE_VOI_SIGNALS",
    "OnlineVoIEstimator",
    "PropagatedValueEstimator",
    "VoITableEstimator",
    "build_estimator",
    "validate_estimator_params",
]
