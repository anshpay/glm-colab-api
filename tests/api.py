import asyncio
from aiohttp import ClientSession, web
from router import make


async def main():
    async def backend(r):
        if r.path == "/health":
            return web.json_response(dict(status="ok"))
        body = await r.json()
        if r.path.endswith("count_tokens"):
            return web.json_response(dict(input_tokens=10))
        if body.get("stream"):
            prefix = "event: message_start\n" if r.path.endswith("messages") else ""
            return web.Response(
                text=prefix + 'data: {"ok":true}\n\n', content_type="text/event-stream"
            )
        return web.json_response(dict(ok=True))

    fake = web.Application()
    fake.router.add_route("*", "/{rest:.*}", backend)
    runners = []
    for app, port in [(fake, 39221), (make([39221], 39222), 39222)]:
        runner = web.AppRunner(app)
        await runner.setup()
        runners.append(runner)
        await web.TCPSite(runner, "127.0.0.1", port).start()
    async with ClientSession("http://127.0.0.1:39222") as session:
        assert (await (await session.get("/health")).json())["ready"] == 1
        for path in [
            "/v1/messages",
            "/v1/messages/count_tokens",
            "/v1/chat/completions",
        ]:
            for stream in [False, True]:
                r = await session.post(
                    path,
                    json=dict(
                        model="glm",
                        messages=[dict(role="user", content="test")],
                        stream=stream,
                    ),
                )
                data = await r.text()
                assert (
                    r.status == 200
                    and (
                        "input_tokens"
                        if "count_tokens" in path
                        else "event: message_start"
                        if stream and path.endswith("messages")
                        else "ok"
                    )
                    in data
                )
        assert (
            await session.post("/v1/messages", json={"model": "invalid"})
        ).status == 400
    for rr in runners:
        await rr.cleanup()
    print("Mock API tests passed")


asyncio.run(main())
