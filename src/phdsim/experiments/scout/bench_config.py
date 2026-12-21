"""JSON configuration loader and schema validation for SCOUT semantic benchmarks."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from math import isfinite
from pathlib import Path
import re
from typing import Any

from phdsim.environments.semantic_terrain import SurfaceProfile, TerrainClass, TerrainConfig


_SLUG_RE = re.compile(r"^[A-Za-z0-9_-]+$")
DEFAULT_PROFILES_DIR = Path(__file__).resolve().parents[4] / "configs" / "scout" / "profiles"


@dataclass(frozen=True)
class TerrainSpec:
    profile: str = "default"
    width: int = 24
    height: int = 18
    cell_size_m: float = 0.5
    patches_per_class: int = 3
    shares_pct: dict[str, float] | None = None
    shade_box: tuple[int, int, int, int] | None = (2, 2, 5, 4)
    test_illumination: float = 1.0

    def __post_init__(self):
        if isinstance(self.test_illumination, bool) or not isfinite(self.test_illumination) or self.test_illumination <= 0.0:
            raise ValueError("terrain.test_illumination must be positive and finite")

    def to_terrain_config(self, profiles_dir: Path = DEFAULT_PROFILES_DIR) -> TerrainConfig:
        if self.profile == "default":
            if self.shares_pct is not None:
                default_cfg = TerrainConfig(width=self.width, height=self.height, cell_size_m=self.cell_size_m)
                names = {c.name for c in default_cfg.classes}
                unknown = set(self.shares_pct) - names
                if unknown:
                    raise ValueError(f"unknown class names in shares_pct: {sorted(unknown)}")
                shares = tuple(self.shares_pct.get(c.name, 0) for c in default_cfg.classes)
                return TerrainConfig(
                    width=self.width,
                    height=self.height,
                    cell_size_m=self.cell_size_m,
                    patches_per_class=self.patches_per_class,
                    shares_pct=shares,
                )
            return TerrainConfig(
                width=self.width,
                height=self.height,
                cell_size_m=self.cell_size_m,
                patches_per_class=self.patches_per_class,
            )

        if not _SLUG_RE.fullmatch(self.profile):
            raise ValueError(f"invalid terrain profile name: {self.profile!r}")
        profile_path = profiles_dir / f"{self.profile}.json"
        if not profile_path.is_file():
            raise ValueError(f"terrain profile not found: {profile_path}")
        raw = json.loads(profile_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or not raw:
            raise ValueError(f"{profile_path}: expected a nonempty JSON object")
        classes = []
        for name, entries in raw.items():
            if not isinstance(entries, list) or not entries:
                raise ValueError(f"{name}: expected a nonempty list of surface profiles")
            surfaces = []
            for entry in entries:
                if (
                    not isinstance(entry, dict)
                    or not {"rgb", "height_m", "roughness_m"}.issubset(entry)
                    or not set(entry).issubset({"rgb", "height_m", "roughness_m", "temperature_c"})
                ):
                    raise ValueError(f"{name}: each surface needs rgb, height_m and roughness_m (optional temperature_c)")
                surfaces.append(
                    SurfaceProfile(
                        tuple(entry["rgb"]),
                        entry["height_m"],
                        entry["roughness_m"],
                        float(entry.get("temperature_c", 28.0)),
                    )
                )
            classes.append(TerrainClass(name, tuple(surfaces)))
        class_tuple = tuple(classes)
        shares_tuple = None
        if self.shares_pct is not None:
            unknown = set(self.shares_pct) - {c.name for c in class_tuple}
            if unknown:
                raise ValueError(f"shares_pct names unknown classes for {self.profile!r}: {sorted(unknown)}")
            shares_tuple = tuple(self.shares_pct.get(c.name, 0) for c in class_tuple)
        return TerrainConfig(
            width=self.width,
            height=self.height,
            cell_size_m=self.cell_size_m,
            patches_per_class=self.patches_per_class,
            classes=class_tuple,
            shares_pct=shares_tuple,
        )

    def occluded_cells(self) -> frozenset[tuple[int, int]]:
        if self.shade_box is None:
            return frozenset()
        x0, y0, x1, y1 = self.shade_box
        return frozenset(
            (x, y)
            for x in range(max(0, x0), min(self.width, x1))
            for y in range(max(0, y0), min(self.height, y1))
        )


@dataclass(frozen=True)
class SeedsSpec:
    fit: tuple[int, ...] = tuple(range(11, 31))
    cal: tuple[int, ...] = ()
    test: tuple[int, ...] = (2021, 2022, 2023)

    def __post_init__(self):
        if not self.fit or not self.test:
            raise ValueError("seeds.fit and seeds.test must be nonempty")
        for split_name, values in (("fit", self.fit), ("cal", self.cal), ("test", self.test)):
            if any(type(v) is not int for v in values):
                raise ValueError(f"seeds.{split_name} must contain integers")
            if len(set(values)) != len(values):
                raise ValueError(f"seeds.{split_name} must contain unique values")
        combined = (*self.fit, *self.cal, *self.test)
        if len(set(combined)) != len(combined):
            raise ValueError("fit, cal and test seed splits must be pairwise disjoint")


@dataclass(frozen=True)
class ClassifierSpec:
    type: str = "gmm"
    params: dict[str, Any] = field(default_factory=lambda: {"n_components": 3})


@dataclass(frozen=True)
class ComponentSpec:
    type: str
    params: dict[str, Any] = field(default_factory=dict)


_GROUND_MODALITIES = ("lidar", "thermal")


@dataclass(frozen=True)
class FleetSpec:
    drone_fov_deg: float = 60.0
    initial_altitude_m: float = 3.0
    drone_energy_budget: float = 65.0
    rover_speed_m_per_tick: float = 0.7
    rover_energy_budget: float = 65.0
    rover_footprint: tuple[int, int] = (5, 5)
    num_drones: int = 2
    num_rovers: int = 2
    rover_modalities: tuple[str, ...] = ()

    def __post_init__(self):
        if not (0.0 < self.drone_fov_deg < 180.0):
            raise ValueError("fleet.drone_fov_deg must be in (0, 180)")
        if not isfinite(self.initial_altitude_m) or self.initial_altitude_m <= 0.0:
            raise ValueError("fleet.initial_altitude_m must be positive")
        if not isfinite(self.drone_energy_budget) or self.drone_energy_budget <= 0.0:
            raise ValueError("fleet.drone_energy_budget must be positive")
        if not isfinite(self.rover_speed_m_per_tick) or self.rover_speed_m_per_tick <= 0.0:
            raise ValueError("fleet.rover_speed_m_per_tick must be positive")
        if not isfinite(self.rover_energy_budget) or self.rover_energy_budget <= 0.0:
            raise ValueError("fleet.rover_energy_budget must be positive")
        if len(self.rover_footprint) != 2 or any(type(n) is not int or n < 1 for n in self.rover_footprint):
            raise ValueError("fleet.rover_footprint must be two positive integers")
        if type(self.num_drones) is not int or self.num_drones < 1:
            raise ValueError("fleet.num_drones must be an integer >= 1")
        if type(self.num_rovers) is not int or self.num_rovers < 0:
            raise ValueError("fleet.num_rovers must be an integer >= 0")
        if self.rover_modalities:
            if len(self.rover_modalities) != self.num_rovers:
                raise ValueError("fleet.rover_modalities length must match fleet.num_rovers")
            bad = [m for m in self.rover_modalities if m not in _GROUND_MODALITIES]
            if bad:
                raise ValueError(f"fleet.rover_modalities must use {_GROUND_MODALITIES}; got {bad}")

    def resolved_rover_modalities(self) -> tuple[str, ...]:
        if self.rover_modalities:
            return self.rover_modalities
        return ("lidar",) * self.num_rovers


@dataclass(frozen=True)
class VariantSpec:
    name: str
    label: str
    policy: str
    policy_params: dict[str, Any] = field(default_factory=dict)
    classifier: ClassifierSpec | None = None
    fleet: FleetSpec | None = None
    sampler: ComponentSpec | None = None
    estimator: ComponentSpec | None = None
    planner: ComponentSpec | None = None
    comm: ComponentSpec | None = None
    uav_sampler: ComponentSpec | None = None
    uav_estimator: ComponentSpec | None = None
    uav_planner: ComponentSpec | None = None
    propagation: ComponentSpec | None = None

    def __post_init__(self):
        if not _SLUG_RE.fullmatch(self.name):
            raise ValueError(f"variant name {self.name!r} must use letters, digits, underscores or hyphens")
        if not self.label.strip():
            raise ValueError(f"variant {self.name!r} needs a non-empty label")


@dataclass(frozen=True)
class BenchConfig:
    name: str
    description: str
    terrain: TerrainSpec
    seeds: SeedsSpec
    classifier: ClassifierSpec
    fleet: FleetSpec
    variants: tuple[VariantSpec, ...]
    save_replays_for_seeds: tuple[int, ...]
    sampler: ComponentSpec | None = None
    estimator: ComponentSpec | None = None
    planner: ComponentSpec | None = None
    comm: ComponentSpec | None = None
    uav_sampler: ComponentSpec | None = None
    uav_estimator: ComponentSpec | None = None
    uav_planner: ComponentSpec | None = None
    propagation: ComponentSpec | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _expand_seeds(value: Any, field_name: str) -> tuple[int, ...]:
    if isinstance(value, list):
        return tuple(value)
    if isinstance(value, dict) and set(value) == {"start", "count"}:
        start, count = value["start"], value["count"]
        if type(start) is not int or type(count) is not int or count < 0:
            raise ValueError(f"{field_name}: start must be int and count must be nonnegative int")
        return tuple(range(start, start + count))
    raise ValueError(f"{field_name}: expected a list of ints or {{'start': int, 'count': int}}")


def _parse_classifier(raw: dict | None, default: ClassifierSpec | None = None) -> ClassifierSpec:
    if raw is None:
        return default or ClassifierSpec()
    if not isinstance(raw, dict) or not isinstance(raw.get("type"), str):
        raise ValueError("classifier must be an object with a string 'type'")
    params = raw.get("params", {})
    if not isinstance(params, dict):
        raise ValueError("classifier.params must be an object")
    return ClassifierSpec(type=raw["type"], params=dict(params))


def _parse_component(raw: Any, field_name: str) -> ComponentSpec | None:
    if raw is None:
        return None
    if not isinstance(raw, dict) or not isinstance(raw.get("type"), str) or not raw["type"].strip():
        raise ValueError(f"{field_name} must be an object with a non-empty string 'type'")
    params = raw.get("params", {})
    if not isinstance(params, dict):
        raise ValueError(f"{field_name}.params must be an object")
    unknown = set(raw) - {"type", "params"}
    if unknown:
        raise ValueError(f"{field_name} has unexpected keys: {sorted(unknown)}")
    return ComponentSpec(type=raw["type"], params=dict(params))


_FLEET_KEYS = {
    "drone_fov_deg",
    "initial_altitude_m",
    "drone_energy_budget",
    "rover_speed_m_per_tick",
    "rover_energy_budget",
    "rover_footprint",
    "num_drones",
    "num_rovers",
    "rover_modalities",
}


def _parse_fleet(raw: Any, base: FleetSpec | None, field_name: str) -> FleetSpec:
    if not isinstance(raw, dict):
        raise ValueError(f"{field_name} must be a JSON object")
    unknown = set(raw) - _FLEET_KEYS
    if unknown:
        raise ValueError(f"{field_name} has unexpected keys: {sorted(unknown)}")
    defaults = base or FleetSpec()
    fp_raw = raw.get("rover_footprint", defaults.rover_footprint)
    if not isinstance(fp_raw, (list, tuple)) or len(fp_raw) != 2:
        raise ValueError(f"{field_name}.rover_footprint must be a 2-element list of positive integers")
    num_rovers = raw.get("num_rovers", defaults.num_rovers)
    if "rover_modalities" in raw:
        rm_raw = raw["rover_modalities"]
        if not isinstance(rm_raw, (list, tuple)) or any(not isinstance(m, str) for m in rm_raw):
            raise ValueError(f"{field_name}.rover_modalities must be a list of modality strings")
        rover_modalities = tuple(rm_raw)
    elif defaults.rover_modalities and len(defaults.rover_modalities) == num_rovers:
        rover_modalities = defaults.rover_modalities
    else:
        rover_modalities = ()
    return FleetSpec(
        drone_fov_deg=raw.get("drone_fov_deg", defaults.drone_fov_deg),
        initial_altitude_m=raw.get("initial_altitude_m", defaults.initial_altitude_m),
        drone_energy_budget=raw.get("drone_energy_budget", defaults.drone_energy_budget),
        rover_speed_m_per_tick=raw.get("rover_speed_m_per_tick", defaults.rover_speed_m_per_tick),
        rover_energy_budget=raw.get("rover_energy_budget", defaults.rover_energy_budget),
        rover_footprint=(fp_raw[0], fp_raw[1]),
        num_drones=raw.get("num_drones", defaults.num_drones),
        num_rovers=num_rovers,
        rover_modalities=rover_modalities,
    )


def parse_bench_config(raw: dict) -> BenchConfig:
    if not isinstance(raw, dict):
        raise ValueError("benchmark config must be a JSON object")
    name = str(raw.get("name", "scout-bench")).strip()
    if not name or not _SLUG_RE.fullmatch(name):
        raise ValueError("config 'name' must use letters, digits, underscores or hyphens")
    description = str(raw.get("description", ""))

    t_raw = raw.get("terrain", {})
    if not isinstance(t_raw, dict):
        raise ValueError("terrain must be a JSON object")
    shade_raw = t_raw.get("shade_box", [2, 2, 5, 4])
    shade_box = None if shade_raw is None else tuple(shade_raw)
    if shade_box is not None and (len(shade_box) != 4 or any(type(v) is not int for v in shade_box)):
        raise ValueError("terrain.shade_box must be null or 4 integers [x0, y0, x1, y1]")
    terrain = TerrainSpec(
        profile=t_raw.get("profile", "default"),
        width=t_raw.get("width", 24),
        height=t_raw.get("height", 18),
        cell_size_m=t_raw.get("cell_size_m", 0.5),
        patches_per_class=t_raw.get("patches_per_class", 3),
        shares_pct=t_raw.get("shares_pct"),
        shade_box=shade_box,
        test_illumination=t_raw.get("test_illumination", 1.0),
    )

    s_raw = raw.get("seeds", {})
    if not isinstance(s_raw, dict):
        raise ValueError("seeds must be a JSON object")
    seeds = SeedsSpec(
        fit=_expand_seeds(s_raw.get("fit", {"start": 11, "count": 20}), "seeds.fit"),
        cal=_expand_seeds(s_raw.get("cal", []), "seeds.cal"),
        test=_expand_seeds(s_raw.get("test", [2021, 2022, 2023]), "seeds.test"),
    )

    classifier = _parse_classifier(raw.get("classifier"))
    default_sampler = _parse_component(raw.get("sampler"), "sampler")
    default_estimator = _parse_component(raw.get("estimator"), "estimator")
    default_planner = _parse_component(raw.get("planner"), "planner")
    default_comm = _parse_component(raw.get("comm"), "comm")
    default_uav_sampler = _parse_component(raw.get("uav_sampler"), "uav_sampler")
    default_uav_estimator = _parse_component(raw.get("uav_estimator"), "uav_estimator")
    default_uav_planner = _parse_component(raw.get("uav_planner"), "uav_planner")
    default_propagation = _parse_component(raw.get("propagation"), "propagation")

    f_raw = raw.get("fleet", {})
    fleet = _parse_fleet(f_raw, None, "fleet")

    v_raw = raw.get("variants")
    if not isinstance(v_raw, list) or not v_raw:
        raise ValueError("variants must be a nonempty list of variant definitions")
    variants: list[VariantSpec] = []
    seen_names: set[str] = set()
    for item in v_raw:
        if not isinstance(item, dict):
            raise ValueError("each variant must be a JSON object")
        v_name = item.get("name", "")
        if v_name in seen_names:
            raise ValueError(f"duplicate variant name: {v_name!r}")
        seen_names.add(v_name)
        v_clf = _parse_classifier(item.get("classifier"), None) if "classifier" in item else None
        v_fleet = _parse_fleet(item["fleet"], fleet, f"variant {v_name!r}.fleet") if "fleet" in item else None
        params = item.get("policy_params", {})
        if not isinstance(params, dict):
            raise ValueError(f"variant {v_name!r}: policy_params must be a JSON object")
        variants.append(
            VariantSpec(
                name=v_name,
                label=item.get("label", v_name),
                policy=item.get("policy", ""),
                policy_params=dict(params),
                classifier=v_clf,
                fleet=v_fleet,
                sampler=_parse_component(item.get("sampler"), f"variant {v_name!r}.sampler"),
                estimator=_parse_component(item.get("estimator"), f"variant {v_name!r}.estimator"),
                planner=_parse_component(item.get("planner"), f"variant {v_name!r}.planner"),
                comm=_parse_component(item.get("comm"), f"variant {v_name!r}.comm"),
                uav_sampler=_parse_component(item.get("uav_sampler"), f"variant {v_name!r}.uav_sampler"),
                uav_estimator=_parse_component(item.get("uav_estimator"), f"variant {v_name!r}.uav_estimator"),
                uav_planner=_parse_component(item.get("uav_planner"), f"variant {v_name!r}.uav_planner"),
                propagation=_parse_component(item.get("propagation"), f"variant {v_name!r}.propagation"),
            )
        )

    save_raw = raw.get("save_replays_for_seeds", [seeds.test[0]])
    if isinstance(save_raw, int) and not isinstance(save_raw, bool):
        save_replays = tuple(seeds.test[:max(0, save_raw)])
    elif isinstance(save_raw, list):
        if any(type(s) is not int or s not in seeds.test for s in save_raw):
            raise ValueError("save_replays_for_seeds must contain test seeds")
        save_replays = tuple(dict.fromkeys(save_raw))
    else:
        raise ValueError("save_replays_for_seeds must be an integer count or a list of test seeds")

    return BenchConfig(
        name=name,
        description=description,
        terrain=terrain,
        seeds=seeds,
        classifier=classifier,
        fleet=fleet,
        variants=tuple(variants),
        save_replays_for_seeds=save_replays,
        sampler=default_sampler,
        estimator=default_estimator,
        planner=default_planner,
        comm=default_comm,
        uav_sampler=default_uav_sampler,
        uav_estimator=default_uav_estimator,
        uav_planner=default_uav_planner,
        propagation=default_propagation,
    )


def load_bench_config(path: Path) -> BenchConfig:
    data = json.loads(path.read_text(encoding="utf-8"))
    return parse_bench_config(data)


def list_terrain_profiles(profiles_dir: Path = DEFAULT_PROFILES_DIR) -> list[str]:
    profiles = ["default"]
    if profiles_dir.is_dir():
        for path in sorted(profiles_dir.glob("*.json")):
            profiles.append(path.stem)
    return profiles
