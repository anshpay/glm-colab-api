"""One existing Colab runtime. No provisioning, account switching or keepalive."""

import sys, logging, json, time, threading, http.server
from colab_cli.common import state
from colab_cli.runtime import ColabRuntime

logging.disable(logging.CRITICAL)
endpoint = sys.argv[1]
runtime = None
expires = 0
lock = threading.Lock()


def query(body, handler, path):
    global runtime, expires
    with lock:
        if runtime is None or time.time() > expires:
            kernel = runtime.kernel_id if runtime else None
            if runtime:
                runtime.stop(shutdown_kernel=False)
            runtime = None
            info = next(
                a.runtime_proxy_info
                for a in state.client.list_assignments()
                if a.endpoint == endpoint
            )
            runtime = ColabRuntime(info.url, info.token, kernel_id=kernel)
            expires = info.expires_at().timestamp() - 90
        # Only JSON is passed to the fixed inference request, never executable user code.
        payload = repr(json.dumps(body, ensure_ascii=True, allow_nan=False))
        code = f"""import requests as _glm_requests, json as _glm_json
def _glm_request(body):
    if body is None:
        r=_glm_requests.get('http://127.0.0.1:8091/health',timeout=4)
    elif body.get('stream'):
        with _glm_requests.post('http://127.0.0.1:8091{path}',json=body,headers={{'anthropic-version':'2023-06-01'}},timeout=590,stream=True) as r:
            if r.ok:
                for line in r.iter_lines(chunk_size=1):
                    if line.startswith((b'data:',b'event:')):
                        print(_glm_json.dumps(line.decode()),flush=True)
                return
            print(_glm_json.dumps([r.status_code,r.json()]))
            return
    else:
        r=_glm_requests.post('http://127.0.0.1:8091{path}',json=body,headers={{'anthropic-version':'2023-06-01'}},timeout=590)
    print(_glm_json.dumps([r.status_code,r.json()]))
_glm_request(_glm_json.loads({payload}))"""
        try:
            pending = ""

            def emit(o):
                nonlocal pending
                if o.get("name") != "stdout":
                    return
                pending += o.get("text", "")
                while "\n" in pending:
                    line, pending = pending.split("\n", 1)
                    if not line.startswith(('"data:', '"event:')):
                        continue
                    event = json.loads(line)
                    if not handler.streaming:
                        handler.send_response(200)
                        handler.send_header("Content-Type", "text/event-stream")
                        handler.send_header("Cache-Control", "no-cache")
                        handler.end_headers()
                        handler.streaming = True
                    handler.wfile.write(
                        (
                            event + ("\n" if event.startswith("event:") else "\n\n")
                        ).encode()
                    )
                    handler.wfile.flush()

            result = runtime.execute_code(
                code,
                timeout=600 if body else 12,
                output_hook=emit if body and body.get("stream") else None,
            )
            if handler.streaming:
                return 200, None
            return json.loads(
                "".join(o.get("text", "") for o in result if o.get("name") == "stdout")
            )
        except Exception:
            expires = 0
            raise


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def serve(self):
        if self.headers.get("Host") != "127.0.0.1:8093" or self.headers.get("Origin"):
            return self.send_error(403)
        self.streaming = False
        try:
            body = None
            if self.command == "POST" and self.path in (
                "/v1/chat/completions",
                "/v1/messages",
                "/v1/messages/count_tokens",
            ):
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 4194304:
                    return self.send_error(413)
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict) or body.get("model") != "glm":
                    return self.send_error(400)
            elif self.command != "GET" or self.path != "/health":
                return self.send_error(404)
            status, data = query(body, self, self.path)
        except Exception as err:
            print(type(err).__name__, flush=True)
            status, data = (
                503,
                {"error": {"message": "Interactive Colab session unavailable"}},
            )
        if self.streaming:
            return
        buf = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(buf)))
        self.end_headers()
        self.wfile.write(buf)

    do_GET = do_POST = serve


http.server.ThreadingHTTPServer(("127.0.0.1", 8093), Handler).serve_forever()
