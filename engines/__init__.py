"""Engine registry + backend auto-detection.

Each engine module exposes:
    tick(stdscr, args, state)  — sample + draw one frame; mutates state
State dict (owned by the entrypoint): prev, history, rate_hist, start_time, model_name.
"""

from . import dgpp, hyperflare, mlx_serve, omlx, splash, tensorfold, velogb10, vllm

ENGINES = {
    "vllm": vllm,
    "tensorfold": tensorfold,
    "mlx-serve": mlx_serve,
    "omlx": omlx,
    "splash": splash,
    "hyperflare": hyperflare,
    "dgpp": dgpp,
    "velogb10": velogb10,
}


def detect_backend(host, port):
    """Return an ENGINES key or None."""
    from .common import fetch_json, fetch_metrics

    h = fetch_json(host, port, "/health") or {}
    # TensorFold declares itself. The Zig build reports its hardware backend
    # there (e.g. "cuda") instead of the engine name, so only accept values
    # that are actually engine keys and keep probing otherwise.
    if isinstance(h, dict) and h.get("backend") in ENGINES:
        return h["backend"]
    # oMLX /health: {"status": "healthy", "engine_pool": {...}, ...}
    if isinstance(h, dict) and "engine_pool" in h:
        return "omlx"
    m, _ = fetch_metrics(host, port)
    # mlx-serve also emits vllm:* compat counters, so check its native prefix FIRST
    if any(k.startswith("mlx_serve:") for k in m):
        return "mlx-serve"
    if any(k.startswith("vllm:") for k in m):
        return "vllm"
    if any(k.startswith("tensorfold") for k in m):
        return "tensorfold"
    # Splash native engine: splash_* gauges/counters in /metrics
    if any(k.startswith("splash_") for k in m):
        return "splash"
    # HyperFlare: flare_* counters/gauges in /metrics; its /health is only
    # {"status": "ok"}, so the metric prefix is the only reliable marker
    if any(k.startswith("flare_") for k in m):
        return "hyperflare"
    # veloGB10: velogb10_* families in /metrics; its /health is
    # {"status", "telemetry"} with no engine name, so the prefix is the marker
    if any(k.startswith("velogb10_") for k in m):
        return "velogb10"
    # DGPP peer rank listener (ports.metrics): Prometheus dgpp_rank_* on /metrics
    if any(k.startswith("dgpp_") for k in m):
        return "dgpp"
    # DGPP rank 0 answers /metrics with JSON (the text form lives at
    # /metrics/prometheus) and /health with just {"status", "model"}, so the
    # JSON sections are the marker
    j = fetch_json(host, port, "/metrics")
    if isinstance(j, dict) and isinstance(j.get("scheduler"), dict) and isinstance(j.get("service"), dict):
        return "dgpp"
    # oMLX fallback probe (no /metrics): /api/status has models_discovered
    s = fetch_json(host, port, "/api/status")
    if isinstance(s, dict) and "models_discovered" in s:
        return "omlx"
    return None
