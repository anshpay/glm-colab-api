import asyncio, time
from aiohttp import ClientSession, web
from router import make


async def test():
    async def reply(req):
        data = await req.json()
        assert data.get("stream") and data.get("cache_prompt")
        out = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await out.prepare(req)
        await out.write(b'data: {"first":true}\n\n')
        await asyncio.sleep(0.5)
        await out.write(b"data: [DONE]\n\n")
        return out

    runners = []
    for p in (39191, 39193):
        if p == 39193:
            a = make([39191], 39193)
        else:
            a = web.Application()
            a.router.add_post("/v1/chat/completions", reply)
        r = web.AppRunner(a)
        await r.setup()
        await web.TCPSite(r, "127.0.0.1", p).start()
        runners.append(r)
    async with ClientSession() as s:
        async with s.post(
            "http://127.0.0.1:39193/v1/chat/completions",
            json=dict(
                model="glm", messages=[dict(role="user", content="test")], stream=True
            ),
        ) as res:
            assert b"first" in await res.content.readline()
            begin = time.monotonic()
            assert b"[DONE]" in await res.read() and time.monotonic() - begin > 0.3
    for r in runners:
        await r.cleanup()
    print("Live passthrough OK")


asyncio.run(test())
