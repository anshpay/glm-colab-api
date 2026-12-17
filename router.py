"""Local GLM chat-completions adapter for trusted loopback replicas."""

import asyncio, json, time, uuid
from pathlib import Path
from aiohttp import web, ClientSession, ClientTimeout, ClientError


def make(ports, listen=8092):
    if (
        not ports
        or len(set(ports)) != len(ports)
        or any(type(p) != int or not 0 < p < 65536 or p == listen for p in ports)
    ):
        raise ValueError("Provide distinct loopback backend ports")
    active = dict.fromkeys(ports, 0)
    used = dict.fromkeys(ports, 0)
    down = dict.fromkeys(ports, 0)

    @web.middleware
    async def guard(request, handler):
        if request.host not in [
            f"localhost:{listen}",
            f"127.0.0.1:{listen}",
        ] or request.headers.get("Origin"):
            raise web.HTTPForbidden()
        return await handler(request)

    app = web.Application(middlewares=[guard], client_max_size=4 * 1024**2)

    async def models(req):
        return web.json_response(
            dict(
                object="list",
                data=[dict(id="glm", object="model", created=0, owned_by="local")],
            )
        )

    async def health(req):
        async def probe(p):
            try:
                async with ClientSession(timeout=ClientTimeout(total=8)) as session:
                    async with session.get(
                        f"http://127.0.0.1:{p}/health", allow_redirects=False
                    ) as r:
                        return (
                            r.status == 200 and (await r.json()).get("status") == "ok"
                        )
            except (ClientError, TimeoutError, ValueError, AttributeError):
                return False

        ready = await asyncio.gather(*(probe(p) for p in ports))
        return web.json_response(
            dict(ready=sum(ready), total=len(ports)), status=200 if any(ready) else 503
        )

    async def chat(req):
        try:
            data = await req.json()
            if not (
                isinstance(data, dict)
                and data.get("model") == "glm"
                and isinstance(data["messages"], list)
                and data["messages"]
            ):
                raise ValueError()
            stream = data.pop("stream", False)
            opts = data.pop("stream_options", None) or {}
            if req.path == "/v1/chat/completions":
                data["max_tokens"] = min(
                    1024,
                    int(
                        data.pop(
                            "max_completion_tokens", data.get("max_tokens") or 1024
                        )
                    ),
                )
            if not isinstance(opts, dict):
                raise ValueError()
        except (ValueError, KeyError, AssertionError, TypeError):
            raise web.HTTPBadRequest(text="Expected model glm and nonempty messages")
        if req.path == "/v1/chat/completions":
            data.setdefault("chat_template_kwargs", {"enable_thinking": False})
        if req.path == "/v1/chat/completions":
            data["cache_prompt"] = True
        for p in sorted(
            ports, key=lambda p: (down[p] > time.monotonic(), active[p], used[p])
        ):
            active[p] += 1
            used[p] = time.monotonic()
            try:
                async with ClientSession(
                    timeout=ClientTimeout(total=650, sock_connect=3)
                ) as session:
                    if stream:
                        data["stream"] = True
                        if opts and req.path == "/v1/chat/completions":
                            data["stream_options"] = opts
                    async with session.post(
                        f"http://127.0.0.1:{p}{req.path}",
                        headers={"anthropic-version": "2023-06-01"},
                        json=data,
                        allow_redirects=False,
                    ) as r:
                        if r.status in (502, 503, 504):
                            down[p] = time.monotonic() + 15
                            continue
                        if (
                            stream
                            and r.status == 200
                            and r.content_type == "text/event-stream"
                        ):
                            out = web.StreamResponse(
                                headers={
                                    "Content-Type": "text/event-stream",
                                    "Cache-Control": "no-cache",
                                }
                            )
                            await out.prepare(req)
                            try:
                                async for chunk in r.content.iter_any():
                                    await out.write(chunk)
                                await out.write_eof()
                            except (ClientError, TimeoutError, ConnectionError):
                                out.force_close()
                            return out
                        body = await r.json(content_type=None)
                        if (
                            r.status != 200
                            or not stream
                            or req.path != "/v1/chat/completions"
                        ):
                            return web.json_response(body, status=r.status)
                        down[p] = 0
                        return events(body, opts)
            except (ClientError, TimeoutError, ValueError, KeyError, TypeError):
                down[p] = time.monotonic() + 15
            finally:
                active[p] -= 1
        return web.json_response(
            {
                "error": {
                    "message": "No ready GLM server. Check the local bridge or model runtime."
                }
            },
            status=503,
        )

    app.add_routes(
        [
            web.get("/health", health),
            web.get("/v1/models", models),
            web.post("/v1/chat/completions", chat),
            web.post("/v1/messages", chat),
            web.post("/v1/messages/count_tokens", chat),
        ]
    )
    return app


def events(body, opts):
    meta = dict(
        id=body.get("id", "chatcmpl-" + uuid.uuid4().hex),
        object="chat.completion.chunk",
        created=body.get("created", int(time.time())),
        model="glm",
    )
    lines = []

    def emit(choices, **extra):
        lines.append(
            "data: " + json.dumps(dict(meta, choices=choices, **extra)) + "\n\n"
        )

    for i, c in enumerate(body["choices"]):
        msg = dict(c["message"])
        for j, t in enumerate(msg.get("tool_calls") or []):
            t.setdefault("index", j)
        emit([dict(index=i, delta=msg, finish_reason=None)])
        emit([dict(index=i, delta={}, finish_reason=c.get("finish_reason") or "stop")])
    if opts.get("include_usage") and "usage" in body:
        emit([], usage=body["usage"])
    return web.Response(
        text="".join(lines) + "data: [DONE]\n\n", content_type="text/event-stream"
    )


if __name__ == "__main__":
    ports = json.loads(Path(__file__).with_name("ports.json").read_text())
    web.run_app(make(ports), host="127.0.0.1", port=8092, access_log=None)
