"""Construit la version site web, sans serveur : python tools/build_site.py [dossier]"""
import json
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src" / "distgraph"
sys.path.insert(0, str(ROOT / "src"))

from distgraph.api import project  # noqa: E402


def build(out):
    out.mkdir(parents=True, exist_ok=True)
    shutil.copytree(SRC / "static", out, dirs_exist_ok=True)
    page = (out / "index.html").read_text("utf-8")
    assert '<html lang="fr">' in page
    (out / "index.html").write_text(page.replace('<html lang="fr">', '<html lang="fr" data-mode="web">'), "utf-8")
    (out / "project.json").write_text(json.dumps(project("distgraph"), ensure_ascii=False), "utf-8")
    with zipfile.ZipFile(out / "distgraph.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(SRC.glob("*.py")):
            if f.name not in ("server.py", "__main__.py"):
                z.write(f, f"distgraph/{f.name}")


if __name__ == "__main__":
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "_site")
    build(target)
    print(f"Site construit dans {target}")
