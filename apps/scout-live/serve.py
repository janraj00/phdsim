"""Unified local server for SCOUT Live 3D — combines Terrain Forge WebGL2 UI with the real Python SCOUT engine.

Usage (from repository root):
    PYTHONPATH=src python3 apps/scout-live/serve.py --port 8770

Routes:
- GET  /                    -> apps/scout-live/index.html (English unified 3D + Explainability UI)
- GET  /terrain/<file>      -> apps/scout-terrain/<file> (reuses Terrain Forge WebGL2 engine untouched)
- POST /api/evaluate-world  -> runs real SCOUT risk + calibration + explainability + multi-drone fleet
- POST /api/export-kml      -> exports multi-drone follow-up KML flight plan
"""

from __future__ import annotations

import argparse
import json
import mimetypes
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from phdsim.decision.terrain_bridge import evaluate_terrain_world


LIVE_DIR = Path(__file__).resolve().parent
TERRAIN_DIR = LIVE_DIR.parent / "scout-terrain"

mimetypes.add_type("text/javascript", ".mjs")


def _fleet_plan_dict_to_kml(fleet_plan: dict[str, Any], origin_lat: float = 50.0647, origin_lon: float = 19.9450) -> str:
    import math

    lat_per_m = 1.0 / 111_320.0
    lon_per_m = 1.0 / (111_320.0 * math.cos(math.radians(origin_lat)))

    def coord(x_m: float, y_m: float, alt_m: float) -> str:
        return f"{origin_lon + x_m * lon_per_m:.7f},{origin_lat + y_m * lat_per_m:.7f},{alt_m:.1f}"

    folders: list[str] = []
    for dp in fleet_plan.get("drone_plans", []):
        stops = dp.get("stops", [])
        if not stops:
            continue
        dx, dy = dp.get("depot_xy", [0.0, 0.0])
        coords = [coord(dx, dy, stops[0].get("altitude_m", 15.0))]
        marks: list[str] = []
        for s in stops:
            c_str = coord(float(s["x_m"]), float(s["y_m"]), float(s.get("altitude_m", 15.0)))
            coords.append(c_str)
            marks.append(
                f"      <Placemark><name>{dp['drone_id']} WP{s['sequence']} ({s.get('zone_label', s['target_id'])})</name>"
                f"<description>{s.get('assignment_note', '')}</description>"
                f"<Point><altitudeMode>relativeToGround</altitudeMode><coordinates>{c_str}</coordinates></Point></Placemark>"
            )
        coords.append(coord(dx, dy, stops[-1].get("altitude_m", 15.0)))
        folders.append(
            f"    <Folder>\n"
            f"      <name>{dp['drone_id']} ({dp['model_name']}) · {len(stops)} stops · {dp['total_distance_m']:.0f}m</name>\n"
            f"      <Placemark><name>{dp['drone_id']} route</name>"
            f"<LineString><altitudeMode>relativeToGround</altitudeMode>"
            f"<coordinates>{' '.join(coords)}</coordinates></LineString></Placemark>\n"
            + "\n".join(marks)
            + "\n    </Folder>"
        )

    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<kml xmlns="http://www.opengis.net/kml/2.2">\n'
        "  <Document>\n"
        f"    <name>SCOUT Multi-Drone Follow-up — {fleet_plan.get('fleet_name', 'Fleet')}</name>\n"
        + "\n".join(folders)
        + "\n  </Document>\n"
        "</kml>\n"
    )


class LiveHandler(BaseHTTPRequestHandler):
    def _send_bytes(self, body: bytes, content_type: str, status: int = HTTPStatus.OK, extra: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if extra:
            for k, v in extra.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, data: Any, status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self._send_bytes(raw, "application/json; charset=utf-8", status=status)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def _serve_file(self, base: Path, rel: str) -> None:
        target = (base / rel).resolve()
        if not str(target).startswith(str(base.resolve())) or not target.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        ctype, _ = mimetypes.guess_type(str(target))
        if target.suffix == ".mjs":
            ctype = "text/javascript; charset=utf-8"
        elif ctype and ctype.startswith("text/"):
            ctype = f"{ctype}; charset=utf-8"
        self._send_bytes(target.read_bytes(), ctype or "application/octet-stream")

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            self._serve_file(LIVE_DIR, "index.html")
            return
        if path.startswith("/terrain/"):
            self._serve_file(TERRAIN_DIR, path[len("/terrain/"):])
            return
        self._serve_file(LIVE_DIR, path.lstrip("/"))

    def do_POST(self) -> None:
        try:
            body = self._read_json()
            if self.path == "/api/evaluate-world":
                world = body["world"]
                result = evaluate_terrain_world(
                    world,
                    max_hotspots=body.get("max_hotspots"),
                    calibration_enabled=bool(body.get("calibration_enabled", True)),
                    miss_cost=body.get("miss_cost"),
                    escalation_cost=body.get("escalation_cost"),
                )
                self._send_json(result)
                return

            if self.path == "/api/export-kml":
                fleet_plan = body["fleet_plan"]
                kml = _fleet_plan_dict_to_kml(fleet_plan).encode("utf-8")
                self._send_bytes(
                    kml,
                    "application/vnd.google-earth.kml+xml; charset=utf-8",
                    extra={"Content-Disposition": 'attachment; filename="scout_multidrone_followup.kml"'},
                )
                return

            self.send_error(HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SCOUT Live 3D + Explainability server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8770)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), LiveHandler)
    print(f"SCOUT Live 3D running at http://{args.host}:{args.port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
