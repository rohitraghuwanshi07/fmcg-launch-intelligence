from __future__ import annotations
import json, logging, sys, time, uuid
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from .core.settings import SETTINGS
from .routers import auth, meta, projects, real

log = logging.getLogger("access"); logging.basicConfig(stream=sys.stdout, level=logging.INFO, format="%(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    from .prestart import migrate
    from .services import jobs
    from .services.engine import ENGINE
    migrate(); jobs.fail_orphans()
    if ENGINE.ready():
        ENGINE.ctx()                              # warm the model cache
    yield


app = FastAPI(title="FMCG Launch Intelligence", version="1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=list(SETTINGS.cors_origins), allow_methods=["*"], allow_headers=["*"], allow_credentials=False)


@app.middleware("http")
async def access_log(request: Request, call_next):
    rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]; t0 = time.perf_counter()
    try:
        resp = await call_next(request)
    except Exception:
        meta.STATS["errors"] += 1; log.exception(json.dumps(dict(rid=rid, path=request.url.path, event="unhandled")))
        resp = JSONResponse({"detail": "Internal server error."}, status_code=500)
    ms = (time.perf_counter() - t0) * 1000
    resp.headers["X-Request-ID"] = rid; resp.headers["X-Process-Time-ms"] = f"{ms:.1f}"
    meta.STATS["requests"] += 1
    if request.url.path.startswith("/api"):
        log.info(json.dumps(dict(rid=rid, method=request.method, path=request.url.path, status=resp.status_code, ms=round(ms, 1))))
    return resp


@app.exception_handler(RequestValidationError)
async def _422(_, exc: RequestValidationError):
    msg = "; ".join(f"{'.'.join(str(p) for p in e['loc'][1:])}: {e['msg']}" for e in exc.errors())
    return JSONResponse({"detail": msg}, status_code=422)


for r in (auth.router, meta.router, projects.router, real.router):
    app.include_router(r)


@app.get("/api/metrics")
def metrics():
    return meta.STATS


@app.api_route("/api/{rest:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"], include_in_schema=False)
def _api_404(rest: str):
    raise HTTPException(404, "Not found.")


_dist = SETTINGS.frontend_dist
if (_dist / "index.html").exists():
    app.mount("/assets", StaticFiles(directory=_dist / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        f = (_dist / path).resolve()
        return FileResponse(f if path and f.is_file() and _dist.resolve() in f.parents else _dist / "index.html")
