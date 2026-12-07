"""Vercel serverless entry point for HetQ Compiler Studio.

Vercel's Python runtime serves the module-level `handler` class
(a `BaseHTTPRequestHandler` subclass). `vercel.json` rewrites every
path here, so the UI (`/`) and all `/api/*` routes go through the same
handler the local `hetq studio` server uses.
"""

import sys
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hetq.studio.server import HetQStudioEngine, make_studio_handler  # noqa: E402

_StudioHandler = make_studio_handler(HetQStudioEngine(repo_root=ROOT))


class handler(_StudioHandler):  # noqa: N801 - Vercel looks for a top-level `handler` class
    """Restores the original request path, which the rewrite passes as `__path`."""

    def _restore_original_path(self) -> None:
        parts = urlsplit(self.path)
        query = parse_qsl(parts.query, keep_blank_values=True)
        original = [v for k, v in query if k == "__path"]
        if not original:
            return
        rest = [(k, v) for k, v in query if k != "__path"]
        self.path = "/" + original[0].lstrip("/") + (f"?{urlencode(rest)}" if rest else "")

    def do_GET(self) -> None:  # noqa: N802
        self._restore_original_path()
        super().do_GET()

    def do_POST(self) -> None:  # noqa: N802
        self._restore_original_path()
        super().do_POST()
