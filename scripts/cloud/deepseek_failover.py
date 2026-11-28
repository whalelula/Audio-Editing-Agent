"""Buffer one complete DeepSeek reply before exposing model output to the Agent."""
import argparse
import asyncio
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import time
from uuid import uuid4

from aiohttp import ClientError, ClientSession, ClientTimeout, web


LOG = logging.getLogger("deepseek.failover")
HOP_HEADERS = {"host", "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
               "te", "trailer", "transfer-encoding", "upgrade", "content-length", "content-encoding"}
ROUTES = {"/v1/messages": "/anthropic/v1/messages",
          "/anthropic/v1/messages": "/anthropic/v1/messages",
          "/v1/chat/completions": "/v1/chat/completions", "/chat/completions": "/chat/completions",
          "/v1/models": "/v1/models", "/models": "/models"}
COMMENT = b": keep-alive\n\n"


def headers(values):
    skip = HOP_HEADERS | {x.strip().lower() for x in values.get("Connection", "").split(",")}
    return {k: v for k, v in values.items() if k.lower() not in skip}


@dataclass
class Reply:
    status: int
    headers: dict
    body: bytes


def failure(status, kind, detail):
    value = {"type": "error", "error": {"type": kind, "message": detail}}
    return Reply(status, {"Content-Type": "application/json"}, json.dumps(value).encode())


class Incomplete(Exception):
    """No complete model reply arrived on this transport."""


async def buffered_sse(incoming, anthropic):
    # Both relays use LF or CRLF; only an empty line dispatches a frame. Never
    # release a partial tool call or accept a terminal marker inside a data field.
    raw = bytearray()
    lines = []
    started = False
    stop_reason = None
    blocks = {}
    tool_inputs = {}
    openai_finished = False
    async for line in incoming.content:
        raw.extend(line)
        if line not in (b"\n", b"\r\n"):
            lines.append(line.rstrip(b"\r\n"))
            continue
        data = []
        event = None
        for field in lines:
            key, _, value = field.partition(b":")
            value = value.removeprefix(b" ")
            if key == b"data":
                data.append(value)
            elif key == b"event":
                event = value
        lines.clear()
        if not data:
            continue
        payload = b"\n".join(data)
        if not anthropic and payload == b"[DONE]":
            if not openai_finished:
                raise Incomplete("OpenAI stream ended without a finish reason")
            return bytes(raw)
        item = json.loads(payload)
        if not isinstance(item, dict):
            raise Incomplete("invalid SSE data")
        kind = item.get("type")
        if item.get("error") or kind == "error":
            # A provider can fail after emitting content. Forward only the
            # actual error frame so previously streamed tools cannot execute.
            name = b"event: error\n" if anthropic else b""
            return name + b"data: " + json.dumps(item).encode() + b"\n\n"
        if not anthropic:
            openai_finished |= any(c.get("finish_reason") for c in item.get("choices", [])
                                   if isinstance(c, dict))
            continue
        if not isinstance(kind, str) or (event is not None and event != kind.encode()):
            raise Incomplete("SSE event type mismatch")
        if kind == "message_start":
            if started:
                raise Incomplete("duplicate message_start")
            started = True
        elif kind == "content_block_start":
            index = item.get("index")
            if not started or type(index) is not int or index in blocks:
                raise Incomplete("invalid block start")
            block = item.get("content_block")
            if not isinstance(block, dict):
                raise Incomplete("missing content block")
            blocks[index] = block.get("type")
            if block.get("type") == "tool_use":
                tool_inputs[index] = []
        elif kind == "content_block_delta":
            index = item.get("index")
            delta = item.get("delta")
            if type(index) is not int or index not in blocks or not isinstance(delta, dict):
                raise Incomplete("delta without open block")
            if delta.get("type") == "input_json_delta":
                fragment = delta.get("partial_json")
                if blocks[index] != "tool_use" or not isinstance(fragment, str):
                    raise Incomplete("invalid tool input delta")
                tool_inputs[index].append(fragment)
        elif kind == "content_block_stop":
            if type(item.get("index")) is not int or item["index"] not in blocks:
                raise Incomplete("stop without open block")
            del blocks[item["index"]]
        elif kind == "message_delta":
            delta = item.get("delta")
            if isinstance(delta, dict) and delta.get("stop_reason"):
                stop_reason = delta["stop_reason"]
        elif kind == "message_stop":
            if not started or not stop_reason or blocks:
                raise Incomplete("unsettled message_stop")
            if stop_reason != "max_tokens":
                for fragments in tool_inputs.values():
                    if fragments:
                        try:
                            valid = isinstance(json.loads("".join(fragments)), dict)
                        except ValueError:
                            valid = False
                        if not valid:
                            error = failure(502, "api_error", "DeepSeek produced invalid tool arguments")
                            return b"event: error\ndata: " + error.body + b"\n\n"
            return bytes(raw)
    raise Incomplete("stream ended before terminal event")


class Proxy:
    def __init__(self, plan):
        policy = plan.get("deepseek_failover", {})
        self.nodes = [(n["node_index"], f["local_port"]) for n in plan["nodes"]
                      for f in n["forwards"] if f["engine"] == "deepseek"]
        if (not self.nodes or len({i for i, _ in self.nodes}) != len(self.nodes)
                or len({p for _, p in self.nodes}) != len(self.nodes)):
            raise ValueError("expected one distinct forward per DeepSeek node")
        self.limit = int(policy.get("max_concurrent_requests", 8))
        if not 1 <= self.limit <= 8:
            raise ValueError("DeepSeek concurrency must be between 1 and 8")
        self.slots = asyncio.Semaphore(self.limit)
        self.total = float(policy.get("timeout_seconds", 600))
        self.heartbeat = float(policy.get("heartbeat_seconds", 8))
        self.connect = float(policy.get("connect_timeout_seconds", 5))
        self.idle = float(policy.get("idle_timeout_seconds", 300))
        if min(self.total, self.heartbeat, self.connect, self.idle) <= 0:
            raise ValueError("timeouts must be positive")
        self.deployment = plan.get("deployment_id")
        self.instance = uuid4().hex
        self.turn = 0
        self.active = 0
        self.failed_until = {}

    async def lifecycle(self, app):
        timeout = ClientTimeout(total=None, sock_connect=self.connect, sock_read=self.idle)
        async with ClientSession(timeout=timeout, read_bufsize=2**20) as self.client:
            yield

    async def health(self, request):
        async def probe(node):
            index, port = node
            ready = False
            details = {}
            try:
                async with self.client.get(f"http://127.0.0.1:{port}/health",
                                           timeout=ClientTimeout(total=self.connect)) as response:
                    if response.status == 200:
                        data = await response.json()
                        ready = data.get("ready") is True and (
                            not self.deployment or data.get("deployment_id") == self.deployment)
                        details = {k: data[k] for k in ("model", "deployment_id", "code_snapshot_id", "instance_id")
                                   if k in data}
            except (ClientError, TimeoutError, ValueError):
                pass  # This member is reported unready below.
            if not ready:
                self.failed_until[index] = time.monotonic() + self.connect
            return dict(node_index=index, local_port=port, ready=ready, **details)

        nodes = await asyncio.gather(*(probe(n) for n in self.nodes))
        healthy = [n for n in nodes if n["ready"]]
        metadata = {k: healthy[0][k] for k in ("model", "deployment_id", "code_snapshot_id")
                    if healthy and k in healthy[0]}
        return web.json_response(dict(ready=bool(healthy), nodes=nodes, instance_id=self.instance,
                                      active=self.active, max_concurrent_requests=self.limit, **metadata),
                                 status=200 if healthy else 503)

    async def attempt(self, request, path, body, stream, port):
        url = f"http://127.0.0.1:{port}{path}"
        forwarded = headers(request.headers)
        forwarded["Accept-Encoding"] = "identity"
        async with self.client.request(request.method, url, data=body, headers=forwarded,
                                       allow_redirects=False) as incoming:
            response_headers = headers(incoming.headers)
            if incoming.status >= 400:
                if incoming.status in (502, 503, 504) and "X-Relay-Request-Id" not in incoming.headers:
                    raise Incomplete(f"relay HTTP {incoming.status}")
                try:
                    raw = await incoming.read()
                except (ClientError, TimeoutError):
                    return failure(incoming.status, http_error_kind(incoming.status),
                                   f"Upstream returned HTTP {incoming.status} with an incomplete error body")
                return Reply(incoming.status, response_headers, raw)
            if stream and incoming.content_type == "text/event-stream":
                raw = await buffered_sse(incoming, path.endswith("/messages"))
            else:
                raw = await incoming.read()
                item = json.loads(raw)
                if stream:
                    if isinstance(item, dict) and "error" in item:
                        return Reply(502, response_headers, raw)
                    raise Incomplete("expected an SSE stream")
            return Reply(incoming.status, response_headers, raw)

    async def forward(self, request, path, body, stream, request_id):
        async with self.slots:
            self.active += 1
            order = self.nodes[self.turn:] + self.nodes[:self.turn]
            self.turn = (self.turn + 1) % len(self.nodes)
            now = time.monotonic()
            order.sort(key=lambda n: self.failed_until.get(n[0], 0) > now)
            try:
                for index, port in order:
                    LOG.info("request=%s node=%s port=%s event=start active=%s",
                             request_id, index, port, self.active)
                    try:
                        reply = await self.attempt(request, path, body, stream, port)
                    except (ClientError, TimeoutError, Incomplete, ValueError) as error:
                        LOG.warning("request=%s node=%s event=discard reason=%s",
                                    request_id, index, type(error).__name__)
                        self.failed_until[index] = time.monotonic() + self.connect
                        continue
                    self.failed_until.pop(index, None)
                    LOG.info("request=%s node=%s event=reply status=%s relay_id=%s", request_id, index,
                             reply.status, reply.headers.get("X-Relay-Request-Id", "-"))
                    reply.headers["X-Failover-Node"] = str(index)
                    return reply
                return failure(502, "api_error", "No DeepSeek relay returned a complete response")
            finally:
                self.active -= 1

    async def handle(self, request):
        request_id = uuid4().hex
        path = ROUTES[request.path]
        out = None
        stream = False
        try:
            async with asyncio.timeout(self.total):
                body = await request.read()
                if request.method == "POST":
                    try:
                        payload = json.loads(body)
                    except ValueError:
                        raise web.HTTPBadRequest(text="Invalid JSON")
                    if not isinstance(payload, dict):
                        raise web.HTTPBadRequest(text="Expected a JSON object")
                    stream = payload.get("stream") is True
                async with asyncio.TaskGroup() as group:
                    task = group.create_task(self.forward(request, path, body, stream, request_id))
                    if stream:
                        while not (await asyncio.wait({task}, timeout=self.heartbeat))[0]:
                            if out is None:
                                out = web.StreamResponse(headers={"Content-Type": "text/event-stream",
                                                                  "X-Failover-Request-Id": request_id})
                                await out.prepare(request)
                            await out.write(COMMENT)
                    reply = await task
        except TimeoutError:
            LOG.warning("request=%s event=deadline", request_id)
            reply = failure(504, "api_error", "DeepSeek request deadline exceeded")
        if out is None:
            reply.headers["X-Failover-Request-Id"] = request_id
            return web.Response(status=reply.status, headers=reply.headers, body=reply.body)
        if reply.status >= 400:
            # Heartbeats already committed HTTP 200. Preserve the provider's
            # error type/message in the protocol's error event.
            try:
                item = json.loads(reply.body)
            except ValueError:
                item = {}
            detail = item.get("error") if isinstance(item, dict) else None
            if not isinstance(detail, dict):
                detail = {"message": detail if isinstance(detail, str) else f"Upstream HTTP {reply.status}"}
            detail.setdefault("type", http_error_kind(reply.status))
            item = {"error": detail}
            if path.endswith("/messages"):
                item["type"] = "error"
                await out.write(b"event: error\n")
            await out.write(b"data: " + json.dumps(item).encode() + b"\n\n")
        else:
            await out.write(reply.body)
        await out.write_eof()
        return out


def http_error_kind(status):
    return {400: "invalid_request_error", 401: "authentication_error", 403: "permission_error",
            413: "request_too_large", 422: "invalid_request_error", 429: "rate_limit_error"}.get(status, "api_error")


def application(plan):
    proxy = Proxy(plan)
    app = web.Application(client_max_size=16 * 1024 * 1024)
    app.cleanup_ctx.append(proxy.lifecycle)
    app.router.add_get("/health", proxy.health)
    for path in ROUTES:
        app.router.add_route("GET" if path.endswith("/models") else "POST", path, proxy.handle)
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    plan = json.loads(args.config.read_text())
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    web.run_app(application(plan), host="127.0.0.1", port=plan["public_ports"]["deepseek"],
                access_log=None, handler_cancellation=True)

