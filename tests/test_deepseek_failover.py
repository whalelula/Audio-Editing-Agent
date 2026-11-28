import asyncio
import json
from unittest import IsolatedAsyncioTestCase

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from scripts.cloud.deepseek_failover import COMMENT, application


def frame(kind, **values):
    return f"event: {kind}\ndata: {json.dumps(dict(type=kind, **values))}\n\n".encode()


START = frame("message_start", message={"role": "assistant", "usage": {"input_tokens": 5}})
TOOL = frame("content_block_start", index=0,
             content_block={"type": "tool_use", "id": "call_1", "name": "record_status", "input": {}})
ARGS = frame("content_block_delta", index=0,
             delta={"type": "input_json_delta", "partial_json": '{"status":"ready"}'})
END = (frame("content_block_stop", index=0)
       + frame("message_delta", delta={"stop_reason": "tool_use"}, usage={"output_tokens": 4})
       + frame("message_stop"))
COMPLETE = START + TOOL + ARGS + END
HEADERS = {"Content-Type": "text/event-stream"}


class DeepSeekFailoverTests(IsolatedAsyncioTestCase):
    async def pool(self, handlers, **policy):
        nodes = []
        for index, handler in enumerate(handlers):
            app = web.Application()
            app.router.add_route("*", "/{rest:.*}", handler)
            server = TestServer(app)
            await server.start_server()
            self.addAsyncCleanup(server.close)
            nodes.append({"node_index": index, "forwards": [
                {"engine": "deepseek", "local_port": server.port}]})
        client = TestClient(TestServer(application({"nodes": nodes, "deepseek_failover": policy})))
        await client.start_server()
        self.addAsyncCleanup(client.close)
        return client

    async def test_partial_tool_with_disconnect_replays_same_request_once(self):
        bodies = []
        async def first(request):
            bodies.append((await request.read(), request.headers["X-Api-Key"]))
            reply = web.StreamResponse(headers=HEADERS)
            await reply.prepare(request)
            await reply.write(START + TOOL + b'event: content_block_delta\ndata: {"partial_json":')
            request.transport.abort()
            return reply

        async def second(request):
            bodies.append((await request.read(), request.headers["X-Api-Key"]))
            return web.Response(body=COMPLETE.replace(b"\n", b"\r\n"), headers=HEADERS)

        client = await self.pool([first, second])
        response = await client.post("/anthropic/v1/messages", json={"stream": True},
                                     headers={"X-Api-Key": "local-fixture"})
        self.assertEqual(response.status, 200)
        self.assertEqual(await response.read(), COMPLETE.replace(b"\n", b"\r\n"))
        self.assertEqual(response.headers["X-Failover-Node"], "1")
        self.assertEqual(len(bodies), 2)
        self.assertEqual(bodies[0], bodies[1])

    async def test_truncated_terminal_is_not_dispatched_and_all_relays_tried_once(self):
        calls = []
        async def truncated(request):
            calls.append(request.host)
            return web.Response(body=COMPLETE.rstrip(b"\n"), headers=HEADERS)

        client = await self.pool([truncated] * 3)
        response = await client.post("/v1/messages", json={"stream": True})
        self.assertEqual(response.status, 502)
        self.assertEqual((await response.json())["error"]["type"], "api_error")
        self.assertEqual(len(calls), 3)
        self.assertEqual(len(set(calls)), 3)

    async def test_api_errors_do_not_retry(self):
        for status in (400, 401, 403, 422, 429, 503):
            calls = []
            async def erroneous(request):
                calls.append(request.host)
                return web.json_response({"error": {"type": "upstream_error", "message": "original"}},
                                         status=status, headers={"X-Relay-Request-Id": "fixture"})

            client = await self.pool([erroneous, erroneous])
            response = await client.post("/v1/messages", json={"stream": True})
            self.assertEqual(response.status, status)
            self.assertEqual((await response.json())["error"]["message"], "original")
            self.assertEqual(len(calls), 1)

    async def test_sse_api_error_discards_prior_blocks_and_preserves_failure(self):
        calls = []
        async def rejected(request):
            calls.append(request.host)
            return web.Response(body=START + TOOL + ARGS + frame(
                "error", error={"type": "invalid_request_error", "message": "rejected"}), headers=HEADERS)

        client = await self.pool([rejected, rejected])
        response = await client.post("/v1/messages", json={"stream": True})
        raw = await response.read()
        self.assertNotIn(b"tool_use", raw)
        self.assertIn(b"invalid_request_error", raw)
        self.assertEqual(len(calls), 1)

    async def test_half_tool_json_with_terminal_is_never_sent(self):
        async def invalid(request):
            partial = frame("content_block_delta", index=0,
                            delta={"type": "input_json_delta", "partial_json": '{"unfinished":'})
            return web.Response(body=START + TOOL + partial + END, headers=HEADERS)

        client = await self.pool([invalid])
        response = await client.post("/v1/messages", json={"stream": True})
        raw = await response.read()
        self.assertIn(b"event: error", raw)
        self.assertNotIn(b"unfinished", raw)

    async def test_delayed_http_error_after_heartbeat(self):
        calls = []
        async def reject(request):
            calls.append(request.host)
            await asyncio.sleep(.14)
            return web.json_response({"error": {"type": "authentication_error", "message": "original"}},
                                     status=401)

        client = await self.pool([reject, reject], heartbeat_seconds=.02)
        response = await client.post("/v1/messages", json={"stream": True})
        self.assertEqual(response.status, 200)
        raw = await response.read()
        self.assertTrue(raw.startswith(COMMENT))
        self.assertIn(b"event: error", raw)
        self.assertIn(b"original", raw)
        self.assertNotIn(b"message_stop", raw)
        self.assertEqual(len(calls), 1)

    async def test_concurrency_and_health(self):
        active = peak = 0
        started = asyncio.Event()
        release = asyncio.Event()
        async def responder(request):
            nonlocal active, peak
            if request.path == "/health":
                return web.json_response({"ready": True, "model": "fixture"})
            active += 1
            peak = max(active, peak)
            if active == 8:
                started.set()
            await release.wait()
            active -= 1
            return web.json_response({"data": []})

        client = await self.pool([responder, responder])
        ops = [asyncio.create_task(client.get("/v1/models")) for _ in range(12)]
        await asyncio.wait_for(started.wait(), 2)
        health = await (await client.get("/health")).json()
        self.assertEqual(health["active"], 8)
        self.assertEqual(sum(row["ready"] for row in health["nodes"]), 2)
        release.set()
        self.assertTrue(all(response.status == 200 for response in await asyncio.gather(*ops)))
        self.assertEqual(peak, 8)

    async def test_cancellation_releases_slot_and_disconnects_upstream(self):
        started = asyncio.Event()
        cancelled = asyncio.Event()
        never = asyncio.Event()
        async def hold(request):
            if request.path == "/health":
                return web.json_response({"ready": True})
            started.set()
            try:
                await never.wait()
            finally:
                cancelled.set()

        client = await self.pool([hold], heartbeat_seconds=.02)
        response = await client.post("/v1/messages", json={"stream": True})
        self.assertTrue(started.is_set())
        self.assertEqual(await response.content.readexactly(len(COMMENT)), COMMENT)
        response.close()
        await asyncio.wait_for(cancelled.wait(), 2)
        self.assertEqual((await (await client.get("/health")).json())["active"], 0)

    async def test_total_deadline_includes_queue_and_failovers(self):
        starts = []
        release = asyncio.Event()
        async def partial(request):
            starts.append(request.host)
            await asyncio.sleep(.15)
            return web.Response(body=START, headers=HEADERS)

        async def blocked(request):
            starts.append(request.host)
            await release.wait()
            return web.Response(body=COMPLETE, headers=HEADERS)

        client = await self.pool([partial, blocked], max_concurrent_requests=1,
                                 timeout_seconds=.31, heartbeat_seconds=.035)
        first = await client.post("/v1/messages", json={"stream": True})
        second = await client.post("/v1/messages", json={"stream": True})
        first_raw, second_raw = await asyncio.gather(first.read(), second.read())
        for raw in (first_raw, second_raw):
            self.assertIn(b"deadline exceeded", raw)
            self.assertNotIn(b"tool_use", raw)
        release.set()
        self.assertLessEqual(len(starts), 3)

    async def test_models_chat_nonstream_and_openai_sse(self):
        good = b'data: {"choices":[{"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
        async def api(request):
            if request.method == "GET":
                return web.json_response({"data": [{"id": "fixture"}]})
            if (await request.json()).get("stream"):
                return web.Response(body=good, headers=HEADERS)
            return web.json_response({"content": [{"type": "text", "text": "yes"}]})

        client = await self.pool([api])
        for path in ("/v1/models", "/models"):
            self.assertEqual((await (await client.get(path)).json())["data"][0]["id"], "fixture")
        for path in ("/anthropic/v1/messages", "/v1/chat/completions"):
            self.assertEqual((await (await client.post(path, json={})).json())["content"][0]["text"], "yes")
        response = await client.post("/chat/completions", json={"stream": True})
        self.assertEqual(await response.read(), good)

