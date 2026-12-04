"""Zero-dependency local HTTP server for the SCOUT interactive Mission Control demo.

Usage (from repository root):
    PYTHONPATH=src python3 apps/scout-demo/serve.py --port 8770

Exposes live endpoints backed directly by ``phdsim.demo``:
- GET  /                    -> interactive UI (apps/scout-demo/index.html)
- GET  /api/scenarios       -> prebuilt + live-generated scenario pack
- POST /api/parse-prompt    -> compile natural-language prompt to MissionSetup
- POST /api/generate        -> generate fresh scenario for domain + seed
- POST /api/evaluate        -> run SCOUT decision engine + baselines + 2-opt route
- POST /api/export-kml      -> export DJI Pilot 2 compatible KML mission file
"""

from __future__ import annotations

import argparse
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from phdsim.demo.data_generator import (
    generate_bridge_scenario,
    generate_pv_scenario,
    generate_terrain_scenario,
)
from phdsim.demo.engine import evaluate_mission_scenario, export_route_kml
from phdsim.demo.prompt_setup import MissionSetup, compile_prompt_to_setup

APP_DIR = Path(__file__).resolve().parent
PACK_PATH = Path("runs/scout-demo/scenarios_pack.json")


def _load_pack() -> dict[str, Any]:
    if PACK_PATH.exists():
        return json.loads(PACK_PATH.read_text(encoding="utf-8"))
    return {
        "version": "scout-demo-v1",
        "scenarios": [
            generate_bridge_scenario(101),
            generate_bridge_scenario(102),
            generate_pv_scenario(201),
            generate_pv_scenario(202),
            generate_terrain_scenario(2001),
            generate_terrain_scenario(2002),
        ],
    }


def _setup_from_payload(payload: dict[str, Any]) -> MissionSetup:
    prompt = str(payload.get("prompt", ""))
    default_domain = payload.get("domain", "bridges")
    base = compile_prompt_to_setup(prompt, default_domain=default_domain)
    return MissionSetup(
        prompt=base.prompt,
        domain=payload.get("domain", base.domain),
        title=base.title,
        classes=base.classes,
        critical_classes=base.critical_classes,
        moderate_classes=base.moderate_classes,
        benign_classes=base.benign_classes,
        agents=base.agents,
        escalation_cost=float(payload.get("escalation_cost", base.escalation_cost)),
        critical_miss_cost=float(payload.get("critical_miss_cost", base.critical_miss_cost)),
        false_alarm_cost=float(payload.get("false_alarm_cost", base.false_alarm_cost)),
        rescan_budget_pct=int(payload.get("rescan_budget_pct", base.rescan_budget_pct)),
        calibration_enabled=bool(payload.get("calibration_enabled", base.calibration_enabled)),
        temperature=float(payload.get("temperature", base.temperature)),
        notes=base.notes,
    )


class DemoHandler(BaseHTTPRequestHandler):
    def _send_json(self, data: Any, status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            html_path = APP_DIR / "index.html"
            if not html_path.exists():
                self.send_error(HTTPStatus.NOT_FOUND, "Run apps/scout-demo/build_demo.py first")
                return
            body = html_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if self.path == "/api/scenarios":
            self._send_json(_load_pack())
            return

        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        try:
            body = self._read_json()
            if self.path == "/api/parse-prompt":
                setup = compile_prompt_to_setup(
                    str(body.get("prompt", "")),
                    default_domain=body.get("domain", "bridges"),
                )
                self._send_json(setup.to_dict())
                return

            if self.path == "/api/generate":
                domain = body.get("domain", "terrain")
                seed = int(body.get("seed", 3001))
                fault_rate = float(body.get("fault_rate", 0.30))
                if domain == "bridges":
                    sc = generate_bridge_scenario(seed=seed, fault_rate=fault_rate)
                elif domain == "pv":
                    sc = generate_pv_scenario(seed=seed, fault_rate=fault_rate)
                else:
                    sc = generate_terrain_scenario(seed=seed)
                self._send_json(sc)
                return

            if self.path == "/api/evaluate":
                scenario = body["scenario"]
                setup = _setup_from_payload(body.get("setup", {}))
                res = evaluate_mission_scenario(scenario, setup, use_stage2=bool(body.get("use_stage2", True)))
                self._send_json(res)
                return

            if self.path == "/api/export-kml":
                scenario = body["scenario"]
                setup = _setup_from_payload(body.get("setup", {}))
                res = evaluate_mission_scenario(scenario, setup, use_stage2=bool(body.get("use_stage2", True)))
                kml = export_route_kml(res).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/vnd.google-earth.kml+xml; charset=utf-8")
                self.send_header("Content-Disposition", f'attachment; filename="scout_{setup.domain}_followup.kml"')
                self.send_header("Content-Length", str(len(kml)))
                self.end_headers()
                self.wfile.write(kml)
                return

            self.send_error(HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SCOUT interactive Mission Control demo server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8770)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), DemoHandler)
    print(f"SCOUT Demo Server running at http://{args.host}:{args.port}/")
    server.serve_forever()


if __name__ == "__main__":
    main()
