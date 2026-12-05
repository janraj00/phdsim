"""Bundle SCOUT Terrain Forge into one self-contained offline HTML file."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

APP = Path(__file__).resolve().parent
MODULES = ["terrain", "render", "forge"]  # dependency order

EXPORT_DECL = re.compile(r"^export\s+(?:async\s+)?(function|class|const|let)\s+([A-Za-z_$][\w$]*)", re.M)
IMPORT_STMT = re.compile(r"^import\s*\{([^}]*)\}\s*from\s*['\"]\./([\w-]+)\.mjs['\"];?\s*$", re.M)


def wrap_module(name: str, source: str) -> str:
    exported = [m.group(2) for m in EXPORT_DECL.finditer(source)]

    def rewrite_import(match: re.Match) -> str:
        names = []
        for part in match.group(1).split(","):
            part = part.strip()
            if not part:
                continue
            if " as " in part:
                orig, alias = (p.strip() for p in part.split(" as "))
                names.append(f"{orig}: {alias}")
            else:
                names.append(part)
        return f"const {{{', '.join(names)}}} = __mod_{match.group(2)};"

    body = IMPORT_STMT.sub(rewrite_import, source)
    body = re.sub(r"^export\s+", "", body, flags=re.M)
    return f"const __mod_{name} = (() => {{\n{body}\nreturn {{{', '.join(exported)}}};\n}})();\n"


def build(output: Path) -> Path:
    html = (APP / "index.html").read_text(encoding="utf-8")
    css = (APP / "forge.css").read_text(encoding="utf-8")
    js = "\n".join(wrap_module(m, (APP / f"{m}.mjs").read_text(encoding="utf-8")) for m in MODULES)
    html = html.replace('<link rel="stylesheet" href="./forge.css">', f"<style>\n{css}\n</style>")
    js = js.replace("</script", "<\\/script")
    html = html.replace(
        '<script type="module" src="./forge.mjs"></script>',
        '<script type="module">\n' + js + '\n</script>',
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/scout-terrain/terrain_forge.html"))
    args = parser.parse_args()
    out = build(args.output)
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KiB)")


if __name__ == "__main__":
    main()
