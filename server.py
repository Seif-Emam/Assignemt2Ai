"""Presentation Layer: lightweight HTTP server exposing REST API & web dashboard."""

from __future__ import annotations

import json
import mimetypes
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from domain import CategorizeSampleUseCase, ModelSession, TrainKMeansUseCase


class IrisKMeansServer:
    """Binds HTTP endpoints to K-Means application use cases and serves web/ assets."""

    def __init__(
        self,
        web_root: Path,
        train_uc: TrainKMeansUseCase,
        categorize_uc: CategorizeSampleUseCase,
        session: ModelSession,
        host: str = "127.0.0.1",
        port: int = 8000,
    ) -> None:
        self._web_root = web_root.resolve()
        self._train = train_uc
        self._categorize = categorize_uc
        self._session = session
        self._host = host
        self._port = port
        self._lock = threading.RLock()

    def serve_forever(self) -> None:
        try:
            server = ThreadingHTTPServer((self._host, self._port), self._build_handler())
        except OSError as exc:
            raise RuntimeError(
                f"Could not start dashboard on {self._host}:{self._port}: {exc}. "
                f"Try another port with `python main.py --port 8001`."
            ) from exc

        bound_host, bound_port = server.server_address[:2]
        print(
            f"Iris K-Means Model Dashboard running at http://{bound_host}:{bound_port}",
            flush=True,
        )
        print("Press Ctrl+C to stop.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nServer stopped cleanly.")
        finally:
            server.server_close()

    def _build_handler(self) -> type[BaseHTTPRequestHandler]:
        parent = self

        class RequestHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                print(f"[HTTP] {self.address_string()} - {format % args}")

            def do_GET(self) -> None:
                path = urlparse(self.path).path

                if path == "/api/health":
                    self._send_json({"status": "ok", "model_ready": parent._session.result is not None})
                    return

                if path == "/api/model":
                    with parent._lock:
                        result = parent._session.result
                    if result is None:
                        self._send_json({"error": "Model not trained."}, HTTPStatus.SERVICE_UNAVAILABLE)
                        return
                    self._send_json(result.to_dict())
                    return

                self._serve_static(path)

            def do_POST(self) -> None:
                path = urlparse(self.path).path
                try:
                    payload = self._read_json_body()
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                    return

                if path == "/api/predict":
                    try:
                        with parent._lock:
                            pred = parent._categorize.execute(payload)
                        self._send_json(pred.to_dict())
                    except (ValueError, RuntimeError) as exc:
                        self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                    return

                if path == "/api/train":
                    try:
                        k = int(payload.get("k", 3))
                        scaler = str(payload.get("scaler", "standard"))
                        with parent._lock:
                            result = parent._train.execute(k=k, scaler_key=scaler)
                        self._send_json(result.to_dict())
                    except ValueError as exc:
                        self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                    return

                self._send_json({"error": f"Unknown endpoint: {path}"}, HTTPStatus.NOT_FOUND)

            def _read_json_body(self) -> dict[str, Any]:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0:
                    return {}
                try:
                    data = json.loads(self.rfile.read(length).decode("utf-8"))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON payload: {exc}") from exc
                if not isinstance(data, dict):
                    raise ValueError("JSON payload must be an object.")
                return data

            def _serve_static(self, url_path: str) -> None:
                rel = "index.html" if url_path in {"", "/"} else url_path.lstrip("/")
                target = (parent._web_root / rel).resolve()
                try:
                    target.relative_to(parent._web_root)
                except ValueError:
                    self.send_error(HTTPStatus.FORBIDDEN, "Access denied")
                    return

                if not target.exists() or not target.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND, f"Not found: {rel}")
                    return

                mime_type, _ = mimetypes.guess_type(str(target))
                content_type = mime_type or "application/octet-stream"
                if content_type.startswith("text/") or content_type in {"application/javascript", "application/json"}:
                    content_type += "; charset=utf-8"

                body = target.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                self.wfile.write(body)

            def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

        return RequestHandler
