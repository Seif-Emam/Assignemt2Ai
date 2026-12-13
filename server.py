"""Presentation Layer: HTTP REST API & Static Dashboard Server for Student Analytics."""

from __future__ import annotations

import json
import mimetypes
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from domain import (
    AnalyticsSession,
    CategorizeStudentUseCase,
    QueryStudentsUseCase,
    RunStudentAnalysisUseCase,
)


class StudentAnalyticsServer:
    """Multi-threaded HTTP server exposing real-data analytics, K-Means & student explorer APIs."""

    def __init__(
        self,
        web_root: Path,
        run_analysis: RunStudentAnalysisUseCase,
        categorize_student: CategorizeStudentUseCase,
        query_students: QueryStudentsUseCase,
        session: AnalyticsSession,
        host: str = "127.0.0.1",
        port: int = 8000,
    ) -> None:
        self._web_root = web_root.resolve()
        self._run_analysis = run_analysis
        self._categorize = categorize_student
        self._query_students = query_students
        self._session = session
        self._host = host
        self._port = port
        self._lock = threading.RLock()

    def serve_forever(self) -> None:
        server = ThreadingHTTPServer((self._host, self._port), self._build_handler())
        print(f"Student Performance Analytics & K-Means Dashboard running at http://{self._host}:{self._port}")
        print("Press Ctrl+C to stop.")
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
                parsed = urlparse(self.path)
                path = parsed.path

                if path == "/api/health":
                    self._send_json({"status": "ok", "model_ready": parent._session.result is not None})
                    return

                if path == "/api/analysis":
                    with parent._lock:
                        result = parent._session.result
                    if result is None:
                        self._send_json({"error": "Model not initialized."}, HTTPStatus.SERVICE_UNAVAILABLE)
                        return
                    self._send_json(result.to_dict())
                    return

                if path == "/api/students":
                    qs = parse_qs(parsed.query)
                    try:
                        page = int(qs.get("page", ["1"])[0])
                        page_size = int(qs.get("page_size", ["15"])[0])
                        cluster = qs.get("cluster", ["all"])[0]
                        grade = qs.get("grade", ["all"])[0]
                        search = qs.get("search", [""])[0]
                        with parent._lock:
                            page_data = parent._query_students.execute(
                                page=page,
                                page_size=page_size,
                                cluster_filter=cluster,
                                grade_filter=grade,
                                search_id=search,
                            )
                        self._send_json(page_data.to_dict())
                    except (ValueError, RuntimeError) as exc:
                        self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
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
                        feature_set = str(payload.get("feature_set", "performance"))
                        with parent._lock:
                            result = parent._run_analysis.execute(
                                k=k,
                                scaler_key=scaler,
                                feature_set=feature_set,
                            )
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
