import json
import unittest

from phdsim.fleet import (
    DroneFleet,
    DroneSpec,
    InspectionTarget,
    SensorPayload,
    dispatch_followup_fleet,
    export_fleet_plan_kml,
    make_homogeneous_fleet,
    make_standard_drone_fleet,
    partition_overview_sweep,
)


class TestMultiDroneFleet(unittest.TestCase):
    def test_fleet_presets_and_json_roundtrip(self) -> None:
        fleet = make_standard_drone_fleet(n_scouts=2, n_inspectors=1, inspector_sensor="thermal_ir")
        self.assertEqual(len(fleet.drones), 3)
        self.assertEqual(len(fleet.capable_drones("rgb_wide", role="overview")), 3)
        self.assertEqual(len(fleet.capable_drones("thermal_ir", role="closeup")), 1)

        raw = json.dumps(fleet.to_dict())
        restored = DroneFleet.from_dict(json.loads(raw))
        self.assertEqual(restored.name, fleet.name)
        self.assertEqual(len(restored.drones), 3)
        self.assertEqual(restored.drones[2].capabilities, fleet.drones[2].capabilities)

    def test_overview_partition_splits_waypoints_across_drones(self) -> None:
        fleet = make_homogeneous_fleet(n_drones=3, capability="rgb_zoom")
        waypoints = [
            InspectionTarget(target_id=r * 6 + c, x_m=c * 15.0 + 5.0, y_m=r * 15.0 + 5.0, role="overview")
            for r in range(4)
            for c in range(6)
        ]
        plan = partition_overview_sweep(fleet, waypoints)
        self.assertEqual(plan.total_assigned, 24)
        self.assertEqual(len(plan.unassigned), 0)
        # All 3 drones should participate
        active_used = [dp for dp in plan.drone_plans if dp.stops]
        self.assertEqual(len(active_used), 3)
        visited_ids = [s.target.target_id for dp in plan.drone_plans for s in dp.stops]
        self.assertEqual(len(visited_ids), len(set(visited_ids)))

    def test_followup_dispatch_respects_sensors_makespan_and_battery_limits(self) -> None:
        # 2 scouts (RGB wide only) + 1 thermal detail drone with tight battery
        scout = DroneSpec(
            drone_id="uav-scout-1",
            model_name="Mavic 3E",
            payloads=(SensorPayload("rgb_wide", "Wide RGB", role="overview", capture_time_s=2.0, altitude_m=25.0),),
            cruise_speed_m_s=10.0,
            max_flight_time_s=600.0,
        )
        thermal_short = DroneSpec(
            drone_id="uav-ir-1",
            model_name="M30T",
            payloads=(SensorPayload("thermal_ir", "Thermal IR", role="closeup", capture_time_s=10.0, altitude_m=12.0),),
            cruise_speed_m_s=5.0,
            max_flight_time_s=120.0,
            reserve_fraction=0.20,  # usable = 96s
        )
        fleet = DroneFleet("Tight Test Fleet", (scout, thermal_short))

        targets = [
            InspectionTarget(1, 20.0, 0.0, priority=10.0, required_capability="thermal_ir", zone_label="Hotspot-A"),
            InspectionTarget(2, 40.0, 0.0, priority=8.0, required_capability="thermal_ir", zone_label="Hotspot-B"),
            InspectionTarget(3, 500.0, 500.0, priority=2.0, required_capability="thermal_ir", zone_label="Far-Point"),
            InspectionTarget(4, 15.0, 15.0, priority=9.0, required_capability="lidar", zone_label="Needs-LiDAR"),
        ]
        plan = dispatch_followup_fleet(fleet, targets)

        # LiDAR point cannot be served (missing sensor); far thermal point exceeds 96s battery
        unassigned_by_id = {u.target.target_id: u.reason_code for u in plan.unassigned}
        self.assertEqual(unassigned_by_id[4], "missing_sensor_capability")
        self.assertEqual(unassigned_by_id[3], "battery_limit_exceeded")

        # High-priority near thermal points ARE assigned to uav-ir-1 within battery reserve
        ir_plan = next(dp for dp in plan.drone_plans if dp.drone_id == "uav-ir-1")
        self.assertEqual({s.target.target_id for s in ir_plan.stops}, {1, 2})
        self.assertLessEqual(ir_plan.total_flight_time_s, ir_plan.usable_flight_time_s + 1e-6)
        self.assertEqual(ir_plan.stops[0].assignment_reason, "only_capable_drone")

    def test_more_drones_reduce_followup_makespan_and_export_kml(self) -> None:
        targets = [
            InspectionTarget(i, x_m=(i % 4) * 40.0 + 20.0, y_m=(i // 4) * 40.0 + 20.0, priority=float(12 - i), required_capability="thermal_ir")
            for i in range(12)
        ]
        plan_1 = dispatch_followup_fleet(make_homogeneous_fleet(1, capability="thermal_ir"), targets)
        plan_3 = dispatch_followup_fleet(make_homogeneous_fleet(3, capability="thermal_ir"), targets)

        self.assertEqual(plan_1.total_assigned, 12)
        self.assertEqual(plan_3.total_assigned, 12)
        self.assertLess(plan_3.makespan_s, plan_1.makespan_s * 0.65)

        kml = export_fleet_plan_kml(plan_3)
        self.assertEqual(kml.count("<Folder>"), 3)
        self.assertIn("<LineString>", kml)


if __name__ == "__main__":
    unittest.main()
