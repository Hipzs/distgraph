"""Construit la version site web, sans serveur : python tools/build_site.py [dossier]"""
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src" / "distgraph"
sys.path.insert(0, str(ROOT / "src"))

from distgraph.api import project  # noqa: E402


def build(root):
    # Un dossier par version : après une mise à jour, le navigateur ne peut pas mélanger
    # d'anciens fichiers gardés en cache avec les nouveaux.
    digest = hashlib.sha256()
    for f in sorted(p for p in [*SRC.rglob("*"), Path(__file__)] if p.is_file() and "__pycache__" not in p.parts):
        digest.update(f.name.encode() + f.read_bytes())
    version = "v-" + digest.hexdigest()[:12]
    out = root / version
    shutil.copytree(SRC / "static", out, dirs_exist_ok=True)
    page = (out / "index.html").read_text("utf-8")
    (out / "index.html").unlink()
    for old, new in (('<html lang="fr">', '<html lang="fr" data-mode="web">'),
                     ('<meta charset="utf-8">', f'<meta charset="utf-8">\n<base href="{version}/">')):
        assert page.count(old) == 1
        page = page.replace(old, new)
    (root / "index.html").write_text(page, "utf-8")
    (out / "project.json").write_text(json.dumps(project("distgraph"), ensure_ascii=False), "utf-8")
    with zipfile.ZipFile(out / "distgraph.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in [*sorted(SRC.glob("*.py")), SRC / "regles.json"]:
            if f.name not in ("server.py", "__main__.py"):
                z.write(f, f"distgraph/{f.name}")


if __name__ == "__main__":
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "_site")
    build(target)
    print(f"Site construit dans {target}")
