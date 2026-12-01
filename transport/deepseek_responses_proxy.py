"""Lossless image transport for Codex -> DeepSeek Responses (stdlib only).

Start one proxy per episode. Only image transport changes: original bytes are
uploaded once per SHA-256 and replayed via file_id. Text, ordering, tool calls,
reasoning and every image occurrence remain intact. No history compaction.
"""
from __future__ import annotations

import base64
import binascii
from collections import OrderedDict
import copy
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import secrets
import socket
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

MIB = 1024 * 1024
PROTOCOL = "deepseek-responses-fileids-v1"


@dataclass(frozen=True)
class Limits:
    # 48 MiB is the documented API ceiling; reserve 2 MiB of headroom.
    request_bytes: int = 46 * MIB
    warning_bytes: int = 40 * MIB
    incoming_bytes: int = 320 * MIB
    image_bytes: int = 64 * MIB
    inline_image_bytes: int = 32 * MIB
    total_image_bytes: int = 200 * MIB
    inline_total_bytes: int = 64 * MIB
    image_count: int = 600
    file_ttl_seconds: int = 86400


class TransportError(ValueError):
    def __init__(self, code, message, status=400):
        super().__init__(message)
        self.code, self.status = code, status


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def image_parts(payload):
    """Visit content parts only; never interpret JSON inside tool arguments/text."""
    items = payload.get("input", [])
    if not isinstance(items, list):
        return
    for item in items:
        if not isinstance(item, dict):
            continue
        kind = item.get("type", "message")
        if kind == "message":
            parts = item.get("content")
        elif kind in ("function_call_output", "custom_tool_call_output"):
            parts = item.get("output")
        else:
            continue
        if isinstance(parts, list):
            for part in parts:
                if isinstance(part, dict) and part.get("type") == "input_image":
                    yield part


class NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # Never forward credentials to a redirected host.


class DeepSeekResponsesProxy:
    def __init__(self, api_key, *, log_path=None, limits=None,
                 upstream="https://api.deepseek.com", allow_test_upstream=False,
                 clock=time.time, listen_host="127.0.0.1"):
        if not api_key:
            raise ValueError("DEEPSEEK_API_KEY is required")
        parsed = urlsplit(upstream)
        if upstream != "https://api.deepseek.com" and not (
            allow_test_upstream and parsed.scheme == "http"
            and parsed.hostname in ("127.0.0.1", "::1") and not parsed.path
        ):
            raise ValueError("Upstream must be the official DeepSeek API")
        self._key = api_key
        self.upstream = upstream
        self.limits = limits or Limits()
        if not 3600 <= self.limits.file_ttl_seconds <= 2592000:
            raise ValueError("File TTL must be between one hour and 30 days")
        self.clock = clock
        if listen_host not in ("127.0.0.1", "::1"):
            raise ValueError("Proxy must bind a loopback address")
        self.listen_host = listen_host
        self.log_path = Path(log_path) if log_path else None
        self._opener = build_opener(NoRedirects())
        self._lock = threading.RLock()
        self._log_lock = threading.Lock()
        self._cache = {}  # In-memory, scoped to this key and episode; no key on disk.
        self._blocked = OrderedDict()
        self._server = self._thread = None
        self.base_url = None

    def log(self, event, **fields):
        if self.log_path:
            record = {"utc": datetime.now(timezone.utc).isoformat(),
                      "protocol": PROTOCOL, "event": event, **fields}
            with self._log_lock:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.log_path.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _open(self, path, body, content_type="application/json"):
        request = Request(self.upstream + path, data=body, method="POST", headers={
            "Authorization": "Bearer " + self._key,
            "Content-Type": content_type, "Accept-Encoding": "identity",
        })
        try:
            return self._opener.open(request, timeout=600)
        except HTTPError as response:
            return response

    def _upload(self, data, mime, digest):
        cached = self._cache.get(digest)
        if cached and cached["expires_at"] > self.clock() + 60:
            return cached["id"], True
        extension = {"image/png": "png", "image/jpeg": "jpg", "image/gif": "gif",
                     "image/webp": "webp"}[mime]
        boundary = "manipisa-" + secrets.token_hex(24)
        chunks = []
        fields = {"purpose": "user_data", "expires_after[anchor]": "created_at",
                  "expires_after[seconds]": str(self.limits.file_ttl_seconds)}
        for name, value in fields.items():
            chunks.append((f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"'
                           f'\r\n\r\n{value}\r\n').encode())
        chunks.extend([(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
                        f'filename="{digest}.{extension}"\r\nContent-Type: {mime}\r\n\r\n').encode(),
                       data, f"\r\n--{boundary}--\r\n".encode()])
        with self._open("/files", b"".join(chunks),
                        "multipart/form-data; boundary=" + boundary) as response:
            status = response.status
            raw = response.read(65536)
        if not 200 <= status < 300:
            self.log("upload_failed", upstream_status=status, image_sha256=digest,
                     image_bytes=len(data))
            # Do not expose an upstream body that could echo image data or secrets.
            raise TransportError("deepseek_file_upload_failed",
                                 f"DeepSeek Files API returned HTTP {status}; history unchanged.",
                                 503 if status == 429 or status >= 500 else 400)
        try:
            result = json.loads(raw)
            file_id = result["id"]
            if not isinstance(file_id, str) or not re.fullmatch(r"file-api-[\w-]+", file_id):
                raise ValueError("Invalid file ID")
            if int(result["bytes"]) != len(data):
                raise ValueError("Uploaded image size mismatch")
            expires = min(float(result.get("expires_at", self.clock() + self.limits.file_ttl_seconds)),
                          self.clock() + self.limits.file_ttl_seconds)
            if expires <= self.clock() + 60:
                raise ValueError("File is already expiring")
        except (ValueError, KeyError, TypeError) as error:
            raise TransportError("deepseek_invalid_file_response",
                                 "DeepSeek returned invalid upload metadata.", 502) from error
        self._cache[digest] = {"id": file_id, "expires_at": expires}
        self.log("image_uploaded", image_sha256=digest, image_bytes=len(data),
                 expires_at=expires)
        return file_id, False

    def prepare(self, raw):
        """Validate before uploads, then replace only losslessly convertible images."""
        with self._lock:
            return self._prepare(raw)

    def _prepare(self, raw):
        if len(raw) > self.limits.incoming_bytes:
            raise TransportError("local_envelope_too_large", "Local request envelope exceeds limit.")
        try:
            payload = json.loads(raw)
            if not isinstance(payload, dict):
                raise ValueError("Expected object")
            payload = copy.deepcopy(payload)
        except (ValueError, UnicodeDecodeError) as error:
            raise TransportError("invalid_json", "Request must be a JSON object.") from error
        parts = list(image_parts(payload))
        if len(parts) > self.limits.image_count:
            raise TransportError("deepseek_image_count_limit",
                                 f"{len(parts)} images exceed {self.limits.image_count}; history unchanged.")
        pending, total, inline_total, unknown = [], 0, 0, 0
        low_count = 0
        for part in parts:
            if ("image_url" in part) == ("file_id" in part):
                raise TransportError("invalid_image_reference", "Use exactly one of image_url and file_id.")
            url = part.get("image_url")
            if not isinstance(url, str) or not url.startswith("data:"):
                unknown += 1
                continue  # Existing file IDs / URLs keep their semantics; API validates their bytes.
            match = re.fullmatch(r"data:(image/(?:png|jpeg|gif|webp));base64,([A-Za-z0-9+/=\r\n]+)", url)
            if not match:
                raise TransportError("invalid_image_data_url", "Unsupported or malformed image data URL.")
            mime, encoded = match.groups()
            try:
                data = base64.b64decode(encoded.replace("\r", "").replace("\n", ""), validate=True)
            except (ValueError, binascii.Error) as error:
                raise TransportError("invalid_image_base64", "Invalid image base64.") from error
            low = part.get("detail") == "low"
            maximum = self.limits.inline_image_bytes if low else self.limits.image_bytes
            if not data or len(data) > maximum:
                raise TransportError("deepseek_image_bytes_limit", "Image bytes exceed the applicable limit.")
            total += len(data)  # Count occurrences, not just unique files.
            if low:
                # DeepSeek ignores detail on file_id. Keep low inline to avoid changing model input.
                inline_total += len(data)
                low_count += 1
            else:
                pending.append((part, data, mime, hashlib.sha256(data).hexdigest()))
        if total > self.limits.total_image_bytes or inline_total > self.limits.inline_total_bytes:
            raise TransportError("deepseek_total_image_bytes_limit",
                                 "Total decoded image bytes exceed API limit; history unchanged.")
        # Dry run with maximum-length placeholders: fail before uploading if text/low images alone overflow.
        projected = copy.deepcopy(payload)
        for part in image_parts(projected):
            if isinstance(part.get("image_url"), str) and part["image_url"].startswith("data:") and part.get("detail") != "low":
                del part["image_url"]
                part["file_id"] = "file-api-" + "x" * 128
        if len(json_bytes(projected)) > self.limits.request_bytes:
            raise TransportError("deepseek_request_bytes_limit",
                                 "Text and retained low-detail images exceed request ceiling; history unchanged.")
        uploads = hits = 0
        for part, data, mime, digest in pending:
            file_id, hit = self._upload(data, mime, digest)
            del part["image_url"]
            part["file_id"] = file_id
            hits += int(hit)
            uploads += int(not hit)
        wire = json_bytes(payload)
        if len(wire) > self.limits.request_bytes:
            raise TransportError("deepseek_request_bytes_limit", "Converted request exceeds local ceiling.")
        metadata = {"incoming_bytes": len(raw), "request_bytes": len(wire),
                    "images": len(parts), "converted_image_occurrences": len(pending),
                    "file_id_images": sum("file_id" in p for p in parts),
                    "low_detail_inline_images": low_count, "known_image_bytes": total,
                    "unknown_image_size_count": unknown, "uploads": uploads, "cache_hits": hits,
                    "near_body_limit": len(wire) >= self.limits.warning_bytes,
                    "near_image_count_limit": len(parts) >= self.limits.image_count * .9,
                    "near_image_bytes_limit": total >= self.limits.total_image_bytes * .9,
                    "history_images_removed": 0, "history_text_changed": False,
                    "request_sha256": hashlib.sha256(wire).hexdigest()}
        self.log("request_prepared", **metadata)
        return wire, metadata

    def _remember_413(self, fingerprint):
        with self._lock:
            self._blocked[fingerprint] = True
            if len(self._blocked) > 128:
                self._blocked.popitem(last=False)

    def start(self):
        if self._server:
            return self.base_url
        owner = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"  # Close-delimited streaming; never buffer an entire SSE response.

            def log_message(self, *_):
                pass

            def error(self, error):
                wire = json_bytes({"error": {"type": "invalid_request_error",
                                             "code": error.code, "message": str(error)}})
                self.send_response(error.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(wire)))
                self.end_headers()
                self.wfile.write(wire)

            def do_POST(self):
                sent_headers = False
                try:
                    auth = self.headers.get("Authorization", "")
                    if not hmac.compare_digest(auth, "Bearer " + owner._key):
                        raise TransportError("unauthorized", "Invalid local proxy credential.", 401)
                    if self.path not in ("/responses", "/v1/responses"):
                        raise TransportError("unsupported_endpoint", "Only Responses requests are supported.", 404)
                    if self.headers.get("Transfer-Encoding") or self.headers.get("Content-Encoding", "identity") != "identity":
                        raise TransportError("unsupported_encoding", "Send an uncompressed Content-Length body.", 415)
                    try:
                        size = int(self.headers.get("Content-Length", "-1"))
                    except ValueError:
                        size = -1
                    if not 0 <= size <= owner.limits.incoming_bytes:
                        raise TransportError("local_envelope_too_large", "Invalid or excessive request size.")
                    self.connection.settimeout(60)
                    raw = self.rfile.read(size)
                    if len(raw) != size:
                        raise TransportError("incomplete_request", "Incomplete request body.")
                    wire, metadata = owner.prepare(raw)
                    fingerprint = metadata["request_sha256"]
                    with owner._lock:
                        blocked = fingerprint in owner._blocked
                    if blocked:
                        owner.log("unchanged_413_retry_blocked", request_sha256=fingerprint)
                        raise TransportError("deepseek_payload_too_large",
                                             "HTTP 413 was already returned for this converted request; unchanged retry blocked.")
                    with owner._open("/responses", wire) as response:
                        if response.status == 413:
                            owner._remember_413(fingerprint)
                            owner.log("upstream_413", upstream_status=413, **metadata)
                            # Already converted all eligible images and compacted JSON. Further reduction
                            # would change observations/history. A terminal 400 avoids futile Codex retries.
                            raise TransportError("deepseek_payload_too_large",
                                                 "DeepSeek returned HTTP 413 after file_id conversion. No lossless reduction remains; history unchanged, retry blocked.")
                        self.send_response(response.status)
                        self.send_header("Content-Type", response.headers.get("Content-Type", "application/json"))
                        self.send_header("Connection", "close")
                        self.end_headers()
                        sent_headers = True
                        streamed = 0
                        while True:
                            chunk = response.read1(16384)
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            self.wfile.flush()
                            streamed += len(chunk)
                        owner.log("response_forwarded", upstream_status=response.status,
                                  response_bytes=streamed, request_sha256=fingerprint)
                except TransportError as error:
                    owner.log("request_rejected", code=error.code, downstream_status=error.status)
                    if not sent_headers:
                        self.error(error)
                except (URLError, OSError, TimeoutError) as error:
                    owner.log("transport_error", error_type=type(error).__name__, after_headers=sent_headers)
                    if not sent_headers:
                        self.error(TransportError("deepseek_transport_error", "DeepSeek transport failed.", 502))
                except Exception as error:
                    owner.log("internal_error", error_type=type(error).__name__, after_headers=sent_headers)
                    if not sent_headers:
                        self.error(TransportError("adapter_error", "Image transport adapter failed.", 500))
                finally:
                    self.close_connection = True

        class LocalServer(ThreadingHTTPServer):
            address_family = socket.AF_INET6 if owner.listen_host == "::1" else socket.AF_INET
        self._server = LocalServer((self.listen_host, 0), Handler)
        self._server.daemon_threads = True
        host = "[::1]" if self.listen_host == "::1" else self.listen_host
        self.base_url = f"http://{host}:{self._server.server_port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        self.log("proxy_started", upstream=self.upstream, file_ttl_seconds=self.limits.file_ttl_seconds)
        return self.base_url

    def stop(self):
        if self._server:
            self._server.shutdown()
            self._server.server_close()
            self._thread.join(timeout=5)
            self._server = self._thread = None
            self.base_url = None
            self.log("proxy_stopped", unique_files=len(self._cache))

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *_):
        self.stop()
