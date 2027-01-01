"""Extract the inline script of the dashboard and run node --check on it."""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DASHBOARD = ROOT / "viewer" / "aerotwin_dashboard.html"


def main() -> int:
    html = DASHBOARD.read_text(encoding="utf-8")
    blocks = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, re.S)
    if not blocks:
        print("no inline script block found")
        return 1
    with tempfile.NamedTemporaryFile(
        "w", suffix=".js", delete=False, encoding="utf-8"
    ) as handle:
        handle.write("\n".join(blocks))
        script_path = Path(handle.name)
    try:
        result = subprocess.run(
            ["node", "--check", str(script_path)],
            capture_output=True,
            text=True,
        )
    finally:
        script_path.unlink(missing_ok=True)
    if result.returncode != 0:
        print(result.stdout + result.stderr)
        return result.returncode
    print(f"dashboard inline script syntax OK ({len(blocks)} block, {DASHBOARD.stat().st_size / 1048576:.2f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
