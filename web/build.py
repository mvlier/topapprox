"""Assemble the demo site: the page, its scripts, and the package as a zip.

    python web/build.py [output directory, default _site]

The page loads ``topapprox.zip`` into Pyodide. Only the package's Python files
go in: without the compiled extension (and numba), topapprox falls back to its
pure-Python backend, which gives the same trees.
"""

from __future__ import annotations

import hashlib
import sys
import zipfile
from pathlib import Path

WEB = Path(__file__).resolve().parent
ROOT = WEB.parent

# Each file names the files it loads; their URLs get a hash of their contents,
# so a browser never runs a new page with an old worker or package.
REFERENCES = {
    "worker.js": ['"topapprox.zip"', '"demo.py"'],
    "app.js": ['"worker.js"'],
    "index.html": ['"style.css"', '"app.js"'],
}


def _stamp(text: str, names: list[str], digests: dict[str, str]) -> str:
    for quoted in names:
        name = quoted.strip('"')
        assert text.count(quoted) == 1, f"{quoted} must appear once"
        text = text.replace(quoted, f'"{name}?v={digests[name]}"')
    return text


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:10]


def build(out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    archive = out / "topapprox.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted((ROOT / "topapprox").glob("*.py")):
            info = zipfile.ZipInfo(f"topapprox/{path.name}", date_time=(2020, 1, 1, 0, 0, 0))
            zf.writestr(info, path.read_bytes(), zipfile.ZIP_DEFLATED)
    digests = {"topapprox.zip": _digest(archive.read_bytes())}
    for name in ("demo.py", "style.css"):
        data = (WEB / name).read_bytes()
        (out / name).write_bytes(data)
        digests[name] = _digest(data)
    for name in ("worker.js", "app.js", "index.html"):  # each after the files it loads
        text = _stamp((WEB / name).read_text(encoding="utf-8"), REFERENCES[name], digests)
        (out / name).write_text(text, encoding="utf-8")
        digests[name] = _digest(text.encode("utf-8"))
    (out / ".nojekyll").write_text("")
    return archive


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "_site"
    archive = build(target)
    print(f"Built {target} ({archive.stat().st_size // 1024} KiB of Python)")
