import asyncio
from aiohttp import ClientSession, web
from router import make


async def test():
    async def reply(req):
        data = await req.json()
        assert data.get("stream") and data.get("cache_prompt")
        return web.json_response(
            {"choices": [{"message": {"role": "assistant", "content": req.host}}]}
        )

    runners = []
    for p in (39191, 39192, 39193):
        if p == 39193:
            a = make([39191, 39192], 39193)
        else:
            a = web.Application()
            a.router.add_post("/v1/chat/completions", reply)
        r = web.AppRunner(a)
        await r.setup()
        await web.TCPSite(r, "127.0.0.1", p).start()
        runners.append(r)
    async with ClientSession() as s:
        for i in range(3):
            if i == 2:
                await runners[0].cleanup()
            async with s.post(
                "http://127.0.0.1:39193/v1/chat/completions",
                json=dict(
                    model="glm",
                    messages=[dict(role="user", content="test")],
                    stream=True,
                ),
            ) as res:
                out = await res.text()
                assert str(39191 if i == 0 else 39192) in out and "[DONE]" in out, out
    for r in runners:
        await r.cleanup()
    print("Two replicas, buffered SSE and offline failover passed")


asyncio.run(test())
