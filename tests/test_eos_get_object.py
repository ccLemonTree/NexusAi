import asyncio

from aiohttp import web
from aiohttp.test_utils import TestServer

from api.infer.Utils import eos


def test_eos_download_uses_only_get_object(monkeypatch):
    requests = []

    async def handle(request):
        requests.append((request.method, request.path_qs))
        if request.method == "GET" and request.path == "/images/frame.ppm":
            return web.Response(body=b"P6\n1 1\n255\n\xff\x00\x00")
        code = "UserSuspended" if request.path == "/images/denied.ppm" else "AccessDenied"
        return web.Response(status=403, text=f"<Error><Code>{code}</Code></Error>")

    async def run():
        app = web.Application()
        app.router.add_route("*", "/{path:.*}", handle)
        async with TestServer(app) as server:
            monkeypatch.setenv("EOS_ENDPOINT", str(server.make_url("/")).rstrip("/"))
            monkeypatch.setenv("EOS_BUCKET", "images")
            monkeypatch.setenv("EOS_ACCESS_KEY", "test")
            monkeypatch.setenv("EOS_SECRET_KEY", "test")
            monkeypatch.setenv("NO_PROXY", "127.0.0.1")
            monkeypatch.setattr(eos, "_eos_client", None)
            monkeypatch.setattr(eos, "_eos_session", None)
            errors = []
            try:
                first = await eos.load_eos_image("frame.ppm")
                denied = await eos.load_eos_image("denied.ppm", error_details=errors)
                following = await eos.load_eos_image("frame.ppm")
                assert requests == [
                    ("GET", "/images/frame.ppm"),
                    ("GET", "/images/denied.ppm"),
                    ("GET", "/images/frame.ppm"),
                ]
                assert first.tolist() == following.tolist() == [[[0, 0, 255]]]
                assert denied is None and "UserSuspended" in errors[0]
            finally:
                if eos._eos_client is not None:
                    await eos._eos_client.close()

    asyncio.run(run())
