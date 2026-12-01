"""Native Anthropic Messages transport for public-observation robot policies.

No Claude Code, Codex CLI, gateway translation, fallback model or hidden tools.
API credentials are headers only. Request image payloads are losslessly
externalized with a canonical wire SHA256; original response SSE is retained.
"""
from __future__ import annotations

import base64
from copy import deepcopy
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import importlib
import json
import mimetypes
import os
from pathlib import Path
import threading
import time
import uuid

MODEL = "claude-fable-5-2"
ENDPOINT = "https://api.anthropic.com"
BETA = "compact-2026-09-04"
RATES = dict(input=8, cache_read=.20, cache_write_5m=10, cache_write_1h=16, output=40)


def now():
    return datetime.now(timezone.utc).isoformat()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".writing")
    temp.write_bytes(json.dumps(value, ensure_ascii=False, indent=2).encode("utf-8") + b"\n")
    temp.replace(path)


def append(path, value):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False) + "\n")


class ProtocolError(RuntimeError):
    pass


class Stream:
    """Rebuild native blocks without editing or omitting signed thinking."""
    def __init__(self):
        self.message = None
        self.blocks = {}
        self.partial = {}
        self.stopped_blocks = set()
        self.stopped = False
        self.error = None

    def event(self, e):
        kind = e.get("type")
        if kind == "message_start":
            if self.message is not None:
                raise ProtocolError("Duplicate message_start")
            self.message = deepcopy(e["message"])
            self.message["content"] = []
        elif kind == "content_block_start":
            i = e["index"]
            if i in self.blocks:
                raise ProtocolError("Duplicate content block")
            self.blocks[i] = deepcopy(e["content_block"])
        elif kind == "content_block_delta":
            i = e["index"]
            block, delta = self.blocks[i], e["delta"]
            k = delta["type"]
            field = {"text_delta": "text", "thinking_delta": "thinking",
                     "signature_delta": "signature", "compaction_delta": "content"}.get(k)
            if k == "input_json_delta":
                self.partial[i] = self.partial.get(i, "") + delta["partial_json"]
            elif field:
                block[field] = block.get(field, "") + delta[field]
            elif k == "citations_delta":
                block.setdefault("citations", []).append(delta["citation"])
            else:
                raise ProtocolError("Unsupported native delta: " + str(k))
        elif kind == "content_block_stop":
            i = e["index"]
            if i in self.partial:
                self.blocks[i]["input"] = json.loads(self.partial[i])
            self.stopped_blocks.add(i)
        elif kind == "message_delta":
            if self.message is None:
                raise ProtocolError("Delta before message_start")
            self.message.update(deepcopy(e.get("delta", {})))
            self.message.setdefault("usage", {}).update(deepcopy(e.get("usage", {})))
        elif kind == "message_stop":
            self.stopped = True
        elif kind == "error":
            self.error = deepcopy(e.get("error", {}))
        elif kind != "ping":
            raise ProtocolError("Unsupported native event: " + str(kind))

    def finish(self):
        if self.error:
            raise ProtocolError("Provider stream error: " + str(self.error.get("type")))
        if not self.stopped or self.message is None or set(self.blocks) != self.stopped_blocks:
            raise ProtocolError("Incomplete native response; no tool executed")
        if self.message.get("model") != MODEL:
            raise ProtocolError("Observable model identity drift")
        self.message["content"] = [self.blocks[i] for i in sorted(self.blocks)]
        return self.message


def usage_fields(raw, *, compaction=False):
    """Anthropic input excludes read/write cache; normalize exactly once."""
    entries = raw.get("iterations") if compaction else [raw]
    if not isinstance(entries, list) or not entries:
        return None
    totals = dict(uncached_input_tokens=0, cached_input_tokens=0,
                  cache_creation_input_tokens=0, cache_creation_5m_tokens=0,
                  cache_creation_1h_tokens=0, output_tokens=0)
    for u in entries:
        inp, output = u.get("input_tokens"), u.get("output_tokens")
        read = u.get("cache_read_input_tokens", 0)
        write = u.get("cache_creation_input_tokens", 0)
        if not all(type(v) is int and v >= 0 for v in (inp, output, read, write)):
            return None
        detail = u.get("cache_creation") or {}
        hour = detail.get("ephemeral_1h_input_tokens", 0)
        short = detail.get("ephemeral_5m_input_tokens", write - hour)
        if min(hour, short) < 0 or hour + short != write:
            raise ProtocolError("Cache creation accounting mismatch")
        for key, value in (
            ("uncached_input_tokens", inp), ("cached_input_tokens", read),
            ("cache_creation_input_tokens", write), ("cache_creation_5m_tokens", short),
            ("cache_creation_1h_tokens", hour), ("output_tokens", output)):
            totals[key] += value
    totals["input_tokens"] = sum(totals[k] for k in
                                ("uncached_input_tokens", "cached_input_tokens", "cache_creation_input_tokens"))
    totals["total_tokens"] = totals["input_tokens"] + totals["output_tokens"]
    totals["reasoning_output_tokens"] = None
    fee = sum(Decimal(str(totals[key])) * Decimal(str(RATES[rate])) for key, rate in (
        ("uncached_input_tokens", "input"), ("cached_input_tokens", "cache_read"),
        ("cache_creation_5m_tokens", "cache_write_5m"),
        ("cache_creation_1h_tokens", "cache_write_1h"), ("output_tokens", "output")))
    totals["estimated_api_cost_usd"] = float(fee / Decimal(1000000))
    return totals


class Evidence:
    """Deduplicate images; reconstruct the exact JSON request from references."""
    def __init__(self, root):
        self.root = Path(root)
        (self.root / "requests").mkdir(parents=True, exist_ok=True)
        (self.root / "image-blobs").mkdir(exist_ok=True)

    def externalize(self, value):
        if isinstance(value, list):
            return [self.externalize(v) for v in value]
        if isinstance(value, dict):
            if value.get("type") == "image" and isinstance(value.get("source"), dict):
                source = value["source"]
                if source.get("type") == "base64":
                    data = base64.b64decode(source["data"], validate=True)
                    digest = sha(data)
                    dest = self.root / "image-blobs" / (digest + ".bin")
                    if not dest.exists():
                        dest.write_bytes(data)
                    result = deepcopy(value)
                    result["source"] = {k: v for k, v in source.items() if k != "data"}
                    result["source"]["image_ref"] = str(dest.relative_to(self.root))
                    result["source"]["sha256"] = digest
                    return result
            return {k: self.externalize(v) for k, v in value.items()}
        return value

    def restore(self, value):
        if isinstance(value, list):
            return [self.restore(v) for v in value]
        if isinstance(value, dict):
            if value.get("type") == "image" and "image_ref" in value.get("source", {}):
                result = deepcopy(value)
                src = result["source"]
                data = (self.root / src.pop("image_ref")).read_bytes()
                if sha(data) != src.pop("sha256"):
                    raise ProtocolError("Image reference hash mismatch")
                src["data"] = base64.b64encode(data).decode("ascii")
                return result
            return {k: self.restore(v) for k, v in value.items()}
        return value

    def request(self, request_id, body):
        compact = self.externalize(body)
        # This equality is a byte check, not a pixel/image approximation.
        wire = canonical(body)
        if canonical(self.restore(compact)) != wire:
            raise ProtocolError("Request reconstruction is not lossless")
        save(self.root / "requests" / (request_id + ".request.json"), compact)
        return wire


def image_block(path):
    path = Path(path)
    return dict(type="image", source=dict(type="base64",
                media_type=mimetypes.guess_type(path.name)[0] or "image/png",
                data=base64.b64encode(path.read_bytes()).decode("ascii")))


class MessagesClient:
    def __init__(self, key, out_dir, *, endpoint=ENDPOINT, transport=None):
        if endpoint.rstrip("/") != ENDPOINT or not key:
            raise ValueError("Official Anthropic endpoint and environment credential required")
        self.key, self.out = key, Path(out_dir)
        self.evidence = Evidence(out_dir)
        self.transport = transport
        self.records = []

    def call(self, body, remaining, *, compaction=False):
        request_id = uuid.uuid4().hex
        wire = self.evidence.request(request_id, body)
        started = time.monotonic()
        record = dict(request_id=request_id, started_utc=now(),
                      requested_model=MODEL, reasoning_effort="high",
                      request_kind="compaction" if compaction else "generation",
                      request_sha256=sha(wire), request_format="lossless-image-ref-v1",
                      http_status=None, response_id=None, usage_complete=False,
                      raw_usage=None, usage=None, error_type=None)
        stream = Stream()
        response_path = self.out / "requests" / (request_id + ".response.sse")
        message = None
        try:
            if self.transport:
                status, headers, chunks = self.transport(wire, remaining)
                record["http_status"] = status
                record["provider_request_id"] = headers.get("request-id")
                with response_path.open("wb") as f:
                    buffer = b""
                    for chunk in chunks:
                        f.write(chunk)
                        buffer += chunk
                        while b"\n" in buffer:
                            line, buffer = buffer.split(b"\n", 1)
                            if line.startswith(b"data:"):
                                stream.event(json.loads(line[5:].strip()))
                    if buffer.startswith(b"data:"):
                        stream.event(json.loads(buffer[5:].strip()))
            else:
                import httpx
                headers = {"x-api-key": self.key, "anthropic-version": "2023-06-01",
                           "anthropic-beta": BETA, "content-type": "application/json"}
                timeout = httpx.Timeout(connect=min(30., remaining), read=min(60., remaining),
                                        write=min(60., remaining), pool=min(30., remaining))
                with httpx.Client(headers=headers, timeout=timeout, trust_env=True) as client:
                    with client.stream("POST", ENDPOINT + "/v1/messages", content=wire) as response:
                        record["http_status"] = response.status_code
                        record["provider_request_id"] = response.headers.get("request-id")
                        with response_path.open("wb") as f:
                            buffer = b""
                            for raw in response.iter_bytes():
                                if time.monotonic() - started > remaining:
                                    raise TimeoutError("Episode wall clock exhausted during API stream")
                                if self.key.encode() in raw:
                                    raise ProtocolError("Credential reflected by server; response not persisted")
                                f.write(raw)
                                buffer += raw
                                while b"\n" in buffer:
                                    line, buffer = buffer.split(b"\n", 1)
                                    if response.status_code == 200 and line.startswith(b"data:"):
                                        stream.event(json.loads(line[5:].strip()))
                            if response.status_code == 200 and buffer.startswith(b"data:"):
                                stream.event(json.loads(buffer[5:].strip()))
                        if response.status_code != 200:
                            raise ProtocolError("Anthropic HTTP " + str(response.status_code))
            if record["http_status"] != 200:
                raise ProtocolError("Anthropic HTTP " + str(record["http_status"]))
            message = stream.finish()
            record.update(response_id=message.get("id"), returned_model=message.get("model"),
                          stop_reason=message.get("stop_reason"), raw_usage=message.get("usage"))
            usage = usage_fields(message.get("usage") or {}, compaction=compaction)
            record.update(usage=usage, usage_complete=usage is not None)
            if usage is None:
                raise ProtocolError("Provider usage missing in completed response")
        except BaseException as exc:
            record["error_type"] = type(exc).__name__
            record["error"] = str(exc).replace(self.key, "[redacted]")[:1000]
            raise
        finally:
            record.update(ended_utc=now(), latency_s=time.monotonic()-started)
            if response_path.exists():
                record["response_sha256"] = sha(response_path.read_bytes())
            self.records.append(record)
            append(self.out / "llm_requests.raw.jsonl", record)
        save(self.out / "requests" / (request_id + ".response.json"), message)
        return message


def count_images(value):
    if isinstance(value, dict):
        return int(value.get("type") == "image") + sum(count_images(v) for v in value.values())
    if isinstance(value, list):
        return sum(count_images(v) for v in value)
    return 0


def run_claude_messages_agent(prompt, images, arm_toolkit, *, model, base_url=ENDPOINT,
                             api_key=None, max_turns=None, budget_s=5400., out_dir,
                             arm="cells", on_timeout=None, should_stop=None,
                             max_tokens=128000, transport=None, compact_bytes=24*1024**2,
                             compact_images=450, compact_tokens=700000, **options):
    if model != MODEL or arm != "cells":
        raise ValueError("Pinned Fable 5.2 / cells required")
    if options:
        raise ValueError("Unrecognized provider options: " + str(sorted(options)))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    client = MessagesClient(api_key or os.environ.get("ANTHROPIC_API_KEY"), out,
                            endpoint=base_url, transport=transport)
    tools = deepcopy(arm_toolkit.get_tools_spec())
    if {x["name"] for x in tools} != {"python", "finish"}:
        raise ValueError("Only python and finish tools are authorized")
    system = [{"type": "text", "text": prompt}]
    messages = [dict(role="user", content=[dict(type="text", text="Begin the robot task using these current observations.")]
                     + [image_block(p) for p in images])]
    constant = dict(model=MODEL, max_tokens=max_tokens, stream=True, system=system, tools=tools,
                    output_config={"effort": "high"}, cache_control={"type": "ephemeral"},
                    tool_choice={"type": "auto", "disable_parallel_tool_use": True})
    started = time.monotonic()
    deadline = started + budget_s
    errors, warnings = [], []
    counts, seen_calls = {}, set()
    compactions = nudges = 0
    status, returncode = "completed", 0
    last_usage = None
    last_images = [image_block(p) for p in images]
    ended = threading.Event()
    def expire():
        ended.set()
        if on_timeout:
            on_timeout()
    timer = threading.Timer(budget_s, expire)
    timer.daemon = True
    timer.start()
    try:
        while not ended.is_set() and not (should_stop and should_stop()):
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Episode wall clock exhausted")
            body = dict(constant, messages=deepcopy(messages))
            if (count_images(messages) >= compact_images or len(canonical(body)) >= compact_bytes
                    or (last_usage and last_usage["total_tokens"] >= compact_tokens)):
                compact_body = dict(body, compaction={"type": "summarize"})
                reply = client.call(compact_body, remaining, compaction=True)
                blocks = reply.get("content") or []
                if reply.get("stop_reason") != "compaction" or len(blocks) != 1 or blocks[0].get("type") != "compaction" or not blocks[0].get("signature"):
                    raise ProtocolError("Native compaction did not return an intact signed summary")
                messages = [dict(role="assistant", content=deepcopy(blocks)),
                            dict(role="user", content=[dict(type="text", text="Continue the same robot task. The Python namespace and robot state persist. These are the latest unchanged observations.")] + deepcopy(last_images))]
                compactions += 1
                append(out/"claude_events.jsonl", dict(type="compaction", request_id=client.records[-1]["request_id"]))
                body = dict(constant, messages=deepcopy(messages))
                remaining = deadline-time.monotonic()
            reply = client.call(body, remaining)
            last_usage = client.records[-1]["usage"]
            content = deepcopy(reply["content"])
            messages.append(dict(role="assistant", content=content))
            save(out/"messages.json", client.evidence.externalize(messages))
            calls = [b for b in content if b.get("type") == "tool_use"]
            if reply.get("stop_reason") not in ("tool_use", "end_turn", "pause_turn"):
                raise ProtocolError("Non-executable provider stop reason: " + str(reply.get("stop_reason")))
            if len(calls) > 1:
                raise ProtocolError("More than one tool call; rejected before execution")
            if not calls:
                nudges += 1
                if nudges > 2:
                    warnings.append("Ended without finish after two neutral reminders")
                    break
                messages.append(dict(role="user", content=[dict(type="text", text="Continue using python, or call finish when the task is complete or you cannot progress.")]))
                continue
            nudges = 0
            call = calls[0]
            name, call_id = call.get("name"), call.get("id")
            if name not in ("python", "finish") or not call_id or call_id in seen_calls or not isinstance(call.get("input"), dict):
                raise ProtocolError("Invalid, duplicate or unauthorized tool call")
            if ended.is_set() or (should_stop and should_stop()):
                break
            seen_calls.add(call_id)
            append(out/"claude_events.jsonl", dict(type="tool_call", tool=name, call_id=call_id, arguments=call["input"]))
            result = arm_toolkit.execute_tool(name, call["input"])
            counts[name] = counts.get(name, 0) + 1
            blocks = deepcopy(getattr(result, "content_blocks", None))
            if blocks is None:
                blocks = [dict(type="text", text=str(result))]
            if any(b.get("type") not in ("text", "image") for b in blocks):
                raise ProtocolError("Unsupported toolkit result block")
            current_images = [b for b in blocks if b.get("type") == "image"]
            if current_images:
                last_images = deepcopy(current_images)
            payload = getattr(result, "result", None)
            tool_result = dict(type="tool_result", tool_use_id=call_id, content=blocks,
                               is_error=isinstance(payload, dict) and bool(payload.get("error")))
            messages.append(dict(role="user", content=[tool_result]))
            append(out/"claude_events.jsonl", dict(type="tool_result", tool=name, call_id=call_id,
                                                  result=client.evidence.externalize(tool_result)))
            save(out/"messages.json", client.evidence.externalize(messages))
            if arm_toolkit.finish is not None:
                break
            if getattr(arm_toolkit, "turn_budget_exhausted", False):
                warnings.append("Declared toolkit call budget exhausted")
                break
    except BaseException as exc:
        errors.append(type(exc).__name__ + ": " + str(exc).replace(client.key, "[redacted]")[:1000])
        status, returncode = ("timeout", None) if ended.is_set() or isinstance(exc, TimeoutError) else ("error", 2)
    finally:
        timer.cancel()
    if ended.is_set():
        status, returncode = "timeout", None
    complete = bool(client.records) and all(r["usage_complete"] for r in client.records)
    aggregate = {k: sum(r["usage"][k] for r in client.records) if complete else None
                 for k in ("input_tokens", "cached_input_tokens", "cache_creation_input_tokens",
                           "output_tokens", "total_tokens", "estimated_api_cost_usd")}
    generation = dict(runtime="anthropic-messages-api", model=MODEL, effort="high",
                      status=status, returncode=returncode, requests=len(client.records),
                      tool_calls=counts, errors=errors, warnings=warnings, compactions=compactions,
                      usage_complete=complete, reasoning_output_tokens=None,
                      shell_commands=[], file_changes=0, **aggregate)
    save(out/"claude-generation.json", generation)
    return generation

