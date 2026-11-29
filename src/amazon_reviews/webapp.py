"""Public API: a Gradio Blocks app (API names `polarity` and `generate`) mounted on FastAPI,
plus plain REST routes `POST /polarity`, `POST /generate` and `GET /health`.

Both paths call the same `ReviewService`, return the same JSON shapes and add a `request_id`
that is also written to the logs. Errors come back as JSON with an `error` code (and, on the
REST routes, the matching HTTP status) and never include stack traces.
"""
import logging
import time

from .serving import (MAX_BODY_BYTES, MAX_CHARS, Busy, GenerationGate, InputError,
                      ModelUnavailable, RateLimited, RateLimiter, ReviewService, client_key,
                      hash_client, log_event, new_request_id)

logger = logging.getLogger("amazon_review_api")

ERRORS = ((InputError, 422, "invalid_input"), (RateLimited, 429, "rate_limited"),
          (Busy, 503, "busy"), (ModelUnavailable, 503, "model_unavailable"))

EXAMPLES = [
    "great blender. it crushes ice in seconds, easy to clean and very quiet. highly recommend.",
    "waste of money. the zipper broke after two days and the seller never answered my emails.",
]


class BodyLimitMiddleware:
    """Reject request bodies above the limit (413) for the REST routes; larger cap elsewhere."""

    def __init__(self, app, rest_limit: int = MAX_BODY_BYTES, other_limit: int = 64 * 1024,
                 rest_paths: tuple[str, ...] = ("/polarity", "/generate")):
        self.app, self.rest_limit, self.other_limit = app, rest_limit, other_limit
        self.rest_paths = rest_paths

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("method") not in {"POST", "PUT", "PATCH"}:
            return await self.app(scope, receive, send)
        limit = self.rest_limit if scope.get("path") in self.rest_paths else self.other_limit
        headers = dict(scope.get("headers") or [])
        length = headers.get(b"content-length")
        if length is not None and length.isdigit() and int(length) > limit:
            return await self._reject(send)
        seen = 0

        async def limited_receive():
            nonlocal seen
            message = await receive()
            if message["type"] == "http.request":
                seen += len(message.get("body", b""))
                if seen > limit:
                    raise _TooLarge()
            return message

        try:
            await self.app(scope, limited_receive, send)
        except _TooLarge:
            await self._reject(send)

    @staticmethod
    async def _reject(send):
        body = b'{"error":"body_too_large"}'
        await send({"type": "http.response.start", "status": 413,
                    "headers": [(b"content-type", b"application/json"),
                                (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})


class _TooLarge(Exception):
    pass


def create_app(service: ReviewService, info: dict | None = None, polarity_per_min: int = 30,
               generate_per_min: int = 10, trusted_hops: int = 1, queue_size: int = 16,
               title: str = "Amazon Review Polarity API"):
    """Build the FastAPI app with the Gradio UI/API mounted at '/'."""
    import gradio as gr
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse
    from starlette.concurrency import run_in_threadpool

    limits = {"polarity": RateLimiter(polarity_per_min), "generate": RateLimiter(generate_per_min)}
    gate = GenerationGate(max_concurrent=1, max_waiting=4, timeout_s=20.0)
    info = info or {}

    def run(route: str, text, forwarded: str | None, peer: str | None, model: str | None = None,
            use_gate: bool = False) -> tuple[int, dict]:
        rid, start = new_request_id(), time.perf_counter()
        key = client_key(forwarded, peer, trusted_hops)
        status, body = 200, {}
        try:
            limits[route].check(key)
            if route == "polarity":
                body = service.polarity(text)
            elif use_gate:
                with gate:
                    body = service.generate(text, model or "t5")
            else:
                body = service.generate(text, model or "t5")
        except Exception as exc:  # mapped to generic JSON errors
            for cls, code, name in ERRORS:
                if isinstance(exc, cls):
                    status, body = code, {"error": name, "detail": str(exc)}
                    break
            else:
                logger.exception("request %s failed", rid)
                status, body = 500, {"error": "internal_error"}
        body["request_id"] = rid
        log_event(request_id=rid, route=route, status=status, model=body.get("model"),
                  latency_ms=round((time.perf_counter() - start) * 1000, 1),
                  input_chars=len(text) if isinstance(text, str) else None,
                  client=hash_client(key))
        return status, body

    # ---------------------------------------------------------------- Gradio (UI + API names)
    def polarity_fn(text: str, request: gr.Request) -> dict:
        status, body = run("polarity", text, request.headers.get("x-forwarded-for"),
                           request.client.host if request.client else None)
        return body if status == 200 else {**body, "status": status}

    def generate_fn(text: str, model: str, request: gr.Request) -> dict:
        status, body = run("generate", text, request.headers.get("x-forwarded-for"),
                           request.client.host if request.client else None, model)
        return body if status == 200 else {**body, "status": status}

    with gr.Blocks(title=title) as demo:
        gr.Markdown(f"## {title}\nPolarity: 0 = negative, 1 = positive. "
                    f"Input: 1 to {MAX_CHARS} characters. REST: `POST /polarity`, "
                    "`POST /generate`, `GET /health`.")
        text = gr.Textbox(label="Review", lines=5, max_length=MAX_CHARS)
        model = gr.Radio(["t5", "char"], value="t5", label="Generator")
        with gr.Row():
            pol_btn = gr.Button("Polarity")
            gen_btn = gr.Button("Generate inverted review", variant="primary")
        out = gr.JSON(label="Response")
        gr.Examples(EXAMPLES, inputs=[text])
        pol_btn.click(polarity_fn, inputs=[text], outputs=out, api_name="polarity",
                      concurrency_limit=4)
        gen_btn.click(generate_fn, inputs=[text, model], outputs=out, api_name="generate",
                      concurrency_limit=1)
    demo.queue(max_size=queue_size)

    # ---------------------------------------------------------------- plain REST routes
    app = FastAPI(title=title, docs_url="/docs", redoc_url=None)

    async def rest(route: str, request: Request):
        try:
            payload = await request.json()
        except Exception:
            payload = None
        if not isinstance(payload, dict):
            rid = new_request_id()
            return JSONResponse({"error": "invalid_input", "detail": "body must be a JSON object",
                                 "request_id": rid}, status_code=422,
                                headers={"X-Request-ID": rid})
        status, body = await run_in_threadpool(
            run, route, payload.get("text"), request.headers.get("x-forwarded-for"),
            request.client.host if request.client else None, payload.get("model"), True)
        return JSONResponse(body, status_code=status, headers={"X-Request-ID": body["request_id"]})

    @app.post("/polarity")
    async def polarity_route(request: Request):
        return await rest("polarity", request)

    @app.post("/generate")
    async def generate_route(request: Request):
        return await rest("generate", request)

    @app.get("/health")
    async def health():
        rid = new_request_id()
        return JSONResponse({"status": "ok", "models": service.models(), **info,
                             "request_id": rid}, headers={"X-Request-ID": rid})

    app.add_middleware(BodyLimitMiddleware)
    return gr.mount_gradio_app(app, demo, path="/", ssr_mode=False, footer_links=["api"])
