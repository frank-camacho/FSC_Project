from __future__ import annotations

import json
import mimetypes
import webbrowser
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from fsc.utils.serialization import to_serializable

from .state import DashboardState


def serve_dashboard(
    project_root: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    dictionary_path: str | Path = "outputs/result_dictionary.json",
    open_browser: bool = False,
) -> None:
    project_root = Path(project_root)
    state = DashboardState(project_root, dictionary_path=dictionary_path)
    static_dir = Path(__file__).resolve().parent / "static"
    handler = partial(DashboardRequestHandler, state=state, static_dir=static_dir)
    server = ThreadingHTTPServer((host, port), handler)
    url = f"http://{host}:{port}/"
    print(f"Dashboard listening on {url}")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


class DashboardRequestHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, state: DashboardState, static_dir: Path, **kwargs) -> None:
        self.state = state
        self.static_dir = static_dir
        super().__init__(*args, **kwargs)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/" or self.path == "/index.html":
            self._serve_static("index.html")
            return
        if self.path.startswith("/static/"):
            self._serve_static(self.path.removeprefix("/static/"))
            return
        if self.path == "/api/state":
            self._send_json(self.state.snapshot())
            return
        if self.path == "/api/health":
            self._send_json({"ok": True})
            return
        self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def do_POST(self) -> None:  # noqa: N802
        if self.path == "/api/calculate":
            payload = self._read_json_body()
            expression = str(payload.get("expression", "")).strip()
            if not expression:
                self._send_json({"ok": False, "message": "Expression is required."}, status=HTTPStatus.BAD_REQUEST)
                return
            self._send_json(self.state.start_calculation(expression))
            return
        if self.path == "/api/mic/start":
            self._send_json(self.state.start_microphone())
            return
        if self.path == "/api/mic/stop":
            self._send_json(self.state.stop_microphone())
            return
        if self.path == "/api/audio/diagnostics":
            payload = self._read_json_body()
            self._send_json(self.state.start_audio_diagnostics(tone_test=False, frequency=payload.get("frequency")))
            return
        if self.path == "/api/audio/tone-test":
            payload = self._read_json_body()
            frequency = payload.get("frequency")
            self._send_json(self.state.start_audio_diagnostics(tone_test=True, frequency=frequency))
            return
        if self.path == "/api/translator/diagnostics":
            self._send_json(self.state.start_translator_diagnostics())
            return
        if self.path == "/api/assistant/query":
            payload = self._read_json_body()
            self._send_json(self.state.assistant_query(str(payload.get("text", ""))))
            return
        if self.path == "/api/phantasm/run-phi":
            payload = self._read_json_body()
            steps = _coerce_positive_int(payload.get("steps"), default=200)
            self._send_json(self.state.start_phantasm_phi(str(payload.get("program", "")), steps=steps))
            return
        if self.path == "/api/phantasm/run-pasm":
            payload = self._read_json_body()
            steps = _coerce_positive_int(payload.get("steps"), default=200)
            self._send_json(self.state.start_phantasm_pasm(str(payload.get("program", "")), steps=steps))
            return
        if self.path == "/api/reset":
            self.state.reset_calculation()
            self._send_json({"ok": True})
            return
        self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def _serve_static(self, relative_path: str) -> None:
        safe_path = (self.static_dir / relative_path).resolve()
        if not str(safe_path).startswith(str(self.static_dir.resolve())) or not safe_path.exists():
            self.send_error(HTTPStatus.NOT_FOUND, "Static file not found")
            return
        content = safe_path.read_bytes()
        content_type, _ = mimetypes.guess_type(str(safe_path))
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type or "application/octet-stream")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def _read_json_body(self) -> dict[str, Any]:
        content_length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(content_length) if content_length else b"{}"
        try:
            return json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            return {}

    def _send_json(self, payload: dict[str, Any], *, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(to_serializable(payload)).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args) -> None:  # noqa: A003
        return


def _coerce_positive_int(value: Any, *, default: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return max(1, parsed)
