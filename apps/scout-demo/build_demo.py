"""Bundle apps/scout-demo/index.html + real-data scenarios into a single standalone offline HTML file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from phdsim.demo.data_generator import build_demo_pack

APP_DIR = Path(__file__).resolve().parent


def build_standalone(pack_path: Path, output_path: Path) -> Path:
    if not pack_path.exists():
        build_demo_pack(pack_path)
    template = (APP_DIR / "index.html").read_text(encoding="utf-8")
    pack_json = pack_path.read_text(encoding="utf-8")
    # Safe inline script embedding
    pack_json_safe = pack_json.replace("</script>", "<\\/script>")
    injected = f"<script>window.SCOUT_EMBEDDED_PACK = {pack_json_safe};</script>"
    marker = "<!--__EMBEDDED_DATA__-->"
    if marker not in template:
        raise ValueError(f"missing {marker} in {APP_DIR / 'index.html'}")
    out_html = template.replace(marker, injected, 1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(out_html, encoding="utf-8")
    print(f"Built standalone SCOUT demo: {output_path} ({output_path.stat().st_size / 1024:.1f} KB)")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build standalone offline SCOUT demo HTML.")
    parser.add_argument("--pack", type=Path, default=Path("runs/scout-demo/scenarios_pack.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/scout-demo/scout_demo_standalone.html"))
    args = parser.parse_args()
    build_standalone(args.pack, args.output)


if __name__ == "__main__":
    main()
