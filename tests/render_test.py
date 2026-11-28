"""Headless render test: one clean frame per engine backend (live where reachable).

Usage: python3 tests/render_test.py [mlx-robust|omlx|mlx-serve|vllm|vllm-synthetic|tensorfold|
         tensorfold-synthetic|tensorfold-robust|splash|splash-synthetic|
         splash-fresh|splash-robust|hyperflare|hyperflare-synthetic|
         hyperflare-robust|dgpp|dgpp-fixture|dgpp-robust|velogb10|
         velogb10-fixture|velogb10-robust] [host [port]]
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import curses  # noqa: E402

# Headless: curses.color_pair raises before start_color(); those raises are
# swallowed by the draw helpers' `except curses.error`, so stub the accessors.
curses.color_pair = lambda n: n
curses.A_BOLD = 0

import engines.dgpp as dgpp  # noqa: E402
import engines.mlx_serve as mlx_serve  # noqa: E402
import engines.hyperflare as hyperflare  # noqa: E402
import engines.omlx as omlx  # noqa: E402
import engines.splash as splash  # noqa: E402
import engines.velogb10 as velogb10  # noqa: E402
import engines.vllm as vllm  # noqa: E402

class FakeScr:
    def __init__(self, w=100):
        self.w = w
        self.buf = []

    def erase(self):
        self.buf = []

    def getmaxyx(self):
        return (60, self.w)

    def addstr(self, y, x, s, attr=0):
        while len(self.buf) <= y:
            self.buf.append("")
        row = self.buf[y]
        self.buf[y] = row + " " * (x - len(row)) + s if x > len(row) else row[:x] + s

    def refresh(self):
        pass

    def getch(self):
        return -1


def render(label, fn):
    scr = FakeScr()
    fn(scr)
    print(f"===== {label} =====")
    print("\n".join(scr.buf))
    return scr


FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


def dgpp_server(prom="dgpp-prometheus.txt", js="dgpp-metrics.json", health="dgpp-health.json"):
    """A fake common.http_get answering DGPP routes from tests/fixtures (None:
    the route fails the way urllib does when nothing answers)."""
    routes = {"/metrics/prometheus": prom, "/metrics": js, "/health": health}

    def get(url, timeout=5):
        path = "/" + url.split("/", 3)[3]
        name = routes.get(path)
        if name is None:
            raise OSError("connection reset by peer: " + path)
        if not name.endswith((".txt", ".json")):
            return name                         # inline body
        with open(os.path.join(FIXTURES, name)) as f:
            return f.read()
    return get


def velogb10_server(metrics="velogb10-metrics-busy.txt", health="velogb10-health-449s.json",
                    models="velogb10-models.json", health_code=200):
    """A fake common.http_get answering veloGB10 routes from tests/fixtures.
    A name not ending in .txt/.json is an inline body; None fails the way
    urllib does when nothing answers; health_code 503 raises HTTPError with
    the body, as a dead engine answers /health."""
    import io
    import urllib.error
    routes = {"/metrics": metrics, "/health": health, "/v1/models": models}

    def get(url, timeout=5):
        path = "/" + url.split("/", 3)[3]
        name = routes.get(path)
        if name is None:
            raise OSError("connection refused: " + path)
        if name.endswith((".txt", ".json")):
            with open(os.path.join(FIXTURES, name)) as f:
                body = f.read()
        else:
            body = name
        if path == "/health" and health_code != 200:
            raise urllib.error.HTTPError(url, health_code, "Service Unavailable", {},
                                         io.BytesIO(body.encode()))
        return body
    return get


def row(scr, prefix):
    """The frame row whose text (after the box edge) starts with `prefix`."""
    return next(l for l in scr.buf if l.lstrip("│ ").startswith(prefix))


def speed(text, label):
    token = text.split(label)[1].split("tok/s")[0].strip()
    scale = {"K": 1e3, "M": 1e6, "B": 1e9}.get(token[-1], 1)
    return float(token.rstrip("KMB")) * scale


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "omlx"
    if which == "omlx":
        cur = omlx.sample("localhost", 8000)
        render("oMLX :8000", lambda scr: omlx.draw(scr, cur, [cur], "localhost", 8000, 2))
    elif which == "mlx-serve":
        host, port = "localhost", 8000
        if len(sys.argv) > 3:
            host, port = sys.argv[2], int(sys.argv[3])
        cur = mlx_serve.sample(host, port)
        render("mlx-serve live :%d" % port, lambda scr: mlx_serve.draw(
            scr, cur, None, [cur], time.time() - 60, host, port, 2, rate_hist=None))
    elif which == "mlx-robust":
        # Asserts instead of printing. common.http_get is patched rather than
        # fetch_metrics_labeled, so the real /metrics bucket parse runs: a stub
        # fetcher would hide a broken keep_buckets path.
        import json as _json
        import engines.common as _common

        def hist(base, rows, total, summ):
            out = ['# TYPE %s histogram' % base]
            out += ['%s_bucket{le="%s"} %s' % (base, le, c) for le, c in rows]
            out += ['%s_sum %s' % (base, summ), '%s_count %s' % (base, total)]
            return out

        START = [1700000000.0]
        PROPS = {
            "memory": {"peak_bytes": 8 * 2 ** 30, "weights_bytes": 4 * 2 ** 30,
                       "kv_cache_bytes": 2 ** 30, "available_bytes": 3 * 2 ** 30,
                       "max_safe_context": 96501},
            "batching": {"max_group": 32},
            "settings": {"version": "26.11.1", "kv_quant": "off", "prefill_chunk": 8192,
                         "max_concurrent": 3, "mtp": {"depth": 6, "adaptive": True},
                         "pld": {"draft_len": 5, "key_len": 3},
                         "prefix_cache": {"mem_bytes": 2 ** 31, "disk_bytes": 0}},
        }
        MODELS = {"data": [{"id": "abc123", "alias": "Pretty-Name", "loaded": True,
                            "context_length": 1000, "bytes_resident": 2 ** 30,
                            "meta": {"architecture": "arch", "quantization": "4-bit"}}]}

        MUT = {}

        def metrics_text():
            out = []
            # e2e keeps 4 of 6 inside its last finite bucket: p50 interpolates,
            # p90/p99 fall past it and must be shown as lower bounds
            out += hist("vllm:e2e_request_latency_seconds",
                        [("1", 0), ("5", 2), ("10", 4), ("+Inf", 6)], 6, 30)
            # ttft is fully observable: no bound may appear on this row
            out += hist("vllm:time_to_first_token_seconds",
                        [("1", 1), ("2.5", 3), ("5", 7), ("+Inf", 7)], 7, 14)
            out += hist("vllm:request_prefill_time_seconds",
                        [("2", 1), ("4", 4), ("8", 8), ("+Inf", 8)], 8, 32)
            out += hist("vllm:request_decode_time_seconds",
                        [("3", 2), ("6", 6), ("12", 9), ("+Inf", 9)], 9, 54)
            # 0.9 * 10 == 9 == the last finite count: '>' must stay strict
            out += hist("vllm:request_prompt_tokens", [("100", 9), ("+Inf", 10)], 10, 500)
            out += hist("vllm:request_generation_tokens", [("10", 11), ("+Inf", 11)], 11, 110)
            out += [
                "vllm:prompt_tokens_total 1234",
                "vllm:generation_tokens_total 567",
                "vllm:request_success_total 6",
                "vllm:request_cancelled_total 0",
                "vllm:num_requests_running 0",
                "vllm:num_requests_waiting 0",
                "vllm:prefix_cache_hits_total 0",
                "vllm:prefix_cache_queries_total 0",
                "mlx_serve:prefill_tokens_total %s" % MUT.get("prefill", 100),
                "mlx_serve:generation_tokens_live %s" % MUT.get("gen_live", 90),
                "mlx_serve:request_failed_total 2",
                "mlx_serve:request_rejected_total 1",
                "mlx_serve:process_start_time_seconds %.1f" % MUT.get("start", START[0]),
                "mlx_serve:ane_layers 12",
                "mlx_serve:ane_int8_bytes 1073741824",
                'mlx_serve:decode_serial_total{reason="grammar"} 3',
                'mlx_serve:decode_serial_total{reason="stop"} 5',
            ]
            text = "\n".join(out) + "\n"
            if MUT.get("drop_start"):
                text = "\n".join(
                    l for l in text.splitlines()
                    if not l.startswith("mlx_serve:process_start_time_seconds")) + "\n"
            return text

        body = {"metrics": metrics_text(), "props": _json.dumps(PROPS)}
        urls = []

        def fake_http(url, timeout=5):
            urls.append(url)
            if url.endswith("/metrics"):
                m = body["metrics"]
                return m() if callable(m) else m
            if url.endswith("/props"):
                return body["props"]
            if url.endswith("/v1/models"):
                return _json.dumps(MODELS)
            raise AssertionError("unexpected request: " + url)

        _common.http_get = fake_http

        class Args:
            host, port, interval = "h", 1, 2

        cur = mlx_serve.sample("h", 1)
        assert 10.0 in cur["buckets"]["vllm:e2e_request_latency_seconds"], cur["buckets"]
        assert cur["decode_serial"] == {"grammar": 3.0, "stop": 5.0}, cur["decode_serial"]
        assert "mlx_serve:request_failed_total" in cur["present"]
        assert sum(u.endswith("/metrics") for u in urls) == 1, urls

        def frame(c):
            scr = FakeScr(120)
            mlx_serve.draw(scr, c, None, [c], time.time() - 60, "h", 1, 2, rate_hist=None)
            return scr.buf

        rows = frame(cur)
        joined = "\n".join(rows)
        assert "Pretty-Name" in joined and "id abc123" in joined, joined[:400]
        e2e = next(l for l in rows if "E2E latency:" in l)
        assert "p50 ~" in e2e and "p90 >10.00s" in e2e and "(n=6)" in e2e, e2e
        ttft = next(l for l in rows if l.startswith("│ TTFT:"))
        assert ">" not in ttft and "(n=7)" in ttft, ttft
        prompt = next(l for l in rows if "Prompt tokens:" in l)
        assert "p90 ~100" in prompt and "p99 >100" in prompt and "(n=10)" in prompt, prompt
        gen = next(l for l in rows if "Output tokens:" in l)
        assert "(n=11)" in gen and "avg 10" in gen, gen
        tot = next(l for l in rows if "Failed / rejected:" in l)
        assert "2 failed" in tot and "1 rejected" in tot, tot
        assert "12 layers" in next(l for l in rows if "ANE layers" in l)
        assert "MTP depth 6" in joined and "PLD draft 5" in joined, joined
        assert "max safe ctx 96.5K" in next(l for l in rows if "Available:" in l)
        # zero queries must read as an em dash, not a fabricated 0.0%
        q_row = next(l for l in rows if "Query hit rate:" in l)
        assert "—" in q_row and "0.0%" not in q_row and "(0/0)" in q_row, q_row
        # an absent restored counter reads n/a and an em dash, not a fake 0.0%
        tok_row = next(l for l in rows if "Token hit rate:" in l)
        assert "—" in tok_row and "n/a" in tok_row, tok_row
        assert next(l for l in rows if "cache-restored:" in l).rstrip().endswith("n/a")
        assert "(loaded)" in next(l for l in rows if "Pretty-Name" in l)
        # the positive fields on the card are pinned too, not only the label
        assert "4-bit" in joined and "resident 1.1GB" in joined, joined
        assert "ctx 1.0K" in joined, joined

        # A counter the engine does not publish must read n/a, never a fake 0.
        body["metrics"] = "\n".join(
            l for l in metrics_text().splitlines()
            if not l.startswith(("mlx_serve:request_failed_total",
                                 "mlx_serve:request_rejected_total",
                                 "mlx_serve:ane_",
                                 "mlx_serve:process_start_time_seconds")))
        rows = frame(mlx_serve.sample("h", 1))
        tot = next(l for l in rows if "Failed / rejected:" in l)
        assert "n/a" in tot and "0 failed" not in tot, tot
        assert "n/a" in next(l for l in rows if "Engine started:" in l)
        assert "n/a" in next(l for l in rows if "ANE layers" in l)

        # /props that is not an object, or holds junk, must not crash the TUI.
        body["props"] = _json.dumps([1, 2, 3])
        rows = frame(mlx_serve.sample("h", 1))
        assert not any("Memory & settings" in l for l in rows), "panel must hide"
        body["props"] = _json.dumps({"settings": {"mtp": True, "prefix_cache": ["x"]}})
        rows = frame(mlx_serve.sample("h", 1))
        assert any("Engine:" in l for l in rows), rows

        # ---- N4: prefill and decode rows read their own histograms ----
        body["props"] = _json.dumps(PROPS)      # junk props must not supply this row
        rows = frame(mlx_serve.sample("h", 1))
        pre = next(l for l in rows if l.startswith("│ Prefill:"))
        dec = next(l for l in rows if l.startswith("│ Decode:"))
        assert "(n=8)" in pre and "(n=9)" in dec, (pre, dec)
        # MINOR-1: pin the bucket values, not only the counts, so a swapped
        # histogram key cannot pass on the shared (n=..) text
        assert "p50 ~4.00s" in pre, pre
        assert "p99 ~11.82s" in dec, dec
        assert "adaptive True" in next(l for l in rows if "Speculation:" in l)

        # ---- N4: junk /props types read n/a, they neither crash nor invent ----
        body["props"] = _json.dumps({
            "memory": {"peak_bytes": True, "weights_bytes": "8",
                       "kv_cache_bytes": float("nan"), "available_bytes": 1024,
                       "max_safe_context": 10 ** 400},
            "settings": {"version": 5, "mtp": {"depth": True, "adaptive": "yes"}},
        })
        rows = frame(mlx_serve.sample("h", 1))
        mem = next(l for l in rows if l.startswith("│ Memory:"))
        assert mem.count("n/a") == 3, mem
        assert "1.0K" in next(l for l in rows if "Available:" in l)
        # 10**400 is finite to Python but overflows a float: it must read n/a
        assert "max safe ctx n/a" in next(l for l in rows if "Available:" in l)
        assert "adaptive n/a" in next(l for l in rows if "Speculation:" in l)
        body["props"] = _json.dumps(PROPS)

        # ---- N4: duplicate label sets drop the histogram, they never mix ----
        body["metrics"] = metrics_text().replace(
            'vllm:e2e_request_latency_seconds_bucket{le="1"} 0',
            'vllm:e2e_request_latency_seconds_bucket{model="a",le="1"} 0\n'
            'vllm:e2e_request_latency_seconds_bucket{model="b",le="1"} 0')
        rows = frame(mlx_serve.sample("h", 1))
        assert "p50 —" in next(l for l in rows if "E2E latency:" in l), "dup le must drop"
        assert "p50 —" not in next(l for l in rows if l.startswith("│ TTFT:"))

        # ---- ANE published as zero is off, and absent stays n/a ----
        zero = metrics_text().replace("mlx_serve:ane_layers 12", "mlx_serve:ane_layers 0")
        zero = zero.replace("mlx_serve:ane_int8_bytes 1073741824", "mlx_serve:ane_int8_bytes 0")
        body["metrics"] = lambda z=zero: z
        rows = frame(mlx_serve.sample("h", 1))
        assert next(l for l in rows if "ANE layers" in l).rstrip().endswith("off")
        # one metric published, the other absent: the missing half is n/a, not 0B
        one = metrics_text().replace("mlx_serve:ane_int8_bytes 1073741824\n", "")
        body["metrics"] = lambda o=one: o
        ane1 = next(l for l in frame(mlx_serve.sample("h", 1)) if "ANE layers" in l)
        assert "12 layers" in ane1 and "n/a" in ane1, ane1
        body["metrics"] = metrics_text

        # a published restored counter produces a real rate and a real total
        with_restored = metrics_text() + "mlx_serve:prefix_cache_tokens_total 500\n"
        body["metrics"] = lambda w=with_restored: w
        rows_b = frame(mlx_serve.sample("h", 1))
        tok_b = next(l for l in rows_b if "Token hit rate:" in l)
        assert "40.5%" in tok_b and "500" in tok_b, tok_b
        assert "500" in next(l for l in rows_b if "cache-restored:" in l)
        # a published zero is a real value, not a gap: presence, not truthiness
        with_zero = metrics_text() + "mlx_serve:prefix_cache_tokens_total 0\n"
        body["metrics"] = lambda w=with_zero: w
        rows_z = frame(mlx_serve.sample("h", 1))
        tok_z = next(l for l in rows_z if "Token hit rate:" in l)
        assert "0.0%" in tok_z and "n/a" not in tok_z, tok_z
        assert next(l for l in rows_z if "cache-restored:" in l).rstrip().endswith("/ 0")

        # a zero denominator must render an em dash, not divide by zero
        zero_den = metrics_text().replace("vllm:prompt_tokens_total 1234",
                                          "vllm:prompt_tokens_total 0")
        zero_den += "mlx_serve:prefix_cache_tokens_total 5\n"
        body["metrics"] = lambda z=zero_den: z
        rows_d = frame(mlx_serve.sample("h", 1))
        tok_d = next(l for l in rows_d if "Token hit rate:" in l)
        assert "—" in tok_d and "%" not in tok_d, tok_d
        # the counts stay numeric even when the rate is unknowable
        assert "(5/0 restored)" in tok_d, tok_d
        assert next(l for l in rows_d if "cache-restored:" in l).rstrip().endswith("/ 5")
        body["metrics"] = metrics_text

        # ---- N1/N2: restart clears both windows and drops the stale prev ----
        from collections import deque
        state = {"history": deque(maxlen=8), "prev": None,
                 "start_time": time.time() - 30, "rate_hist": deque()}
        # seeded: with ticks milliseconds apart, min_gap would otherwise hide
        # whether tick() really appends, and a missing clear() would go unnoticed
        state["rate_hist"].append((time.time() - 60, 1.0, 1.0))
        mlx_serve.tick(FakeScr(120), Args, state)
        assert state["prev"]["restarted"] is False, state["prev"]
        assert len(state["rate_hist"]) == 2, state["rate_hist"]
        START[0] += 0.5                       # jitter is not a restart
        mlx_serve.tick(FakeScr(120), Args, state)
        assert state["prev"]["restarted"] is False, state["prev"]
        assert len(state["history"]) == 2, state["history"]

        START[0] += 100                       # a real restart, counters fall
        MUT["prefill"] = 5
        MUT["gen_live"] = 5
        scr = FakeScr(120)
        mlx_serve.tick(scr, Args, state)
        assert state["prev"]["restarted"] is True, state["prev"]
        assert len(state["history"]) == 1, "history must not straddle a restart"
        assert len(state["rate_hist"]) == 1, "old rate samples must be gone"
        assert state["rate_hist"][0][0] == state["prev"]["t"], state["rate_hist"]
        pp = next(l for l in scr.buf if "Prefill PP (wall)" in l)
        tg = next(l for l in scr.buf if "Decode TG (wall)" in l)
        # the pre-restart prev must not be used, or these would go negative
        assert "—" in pp and "-" not in pp, pp
        assert "—" in tg and "-" not in tg, tg
        assert "(engine restarted)" in next(l for l in scr.buf if "Failed / rejected" in l)

        # ---- N4: a missing start time is not a restart ----
        MUT["drop_start"] = True
        mlx_serve.tick(FakeScr(120), Args, state)
        assert state["prev"]["restarted"] is False, state["prev"]
        MUT.pop("drop_start")

        # ---- N4: an unusable timestamp must not crash the dashboard ----
        MUT["start"] = 1e18
        scr = FakeScr(120)
        mlx_serve.tick(scr, Args, state)
        assert "unusable timestamp" in next(l for l in scr.buf if "Engine started:" in l)
        MUT.pop("start")

        # ---- MINOR-3: an undetected restart must not print negative rates ----
        # The start metric is absent, so the restart cannot be detected; the
        # safe rate must still refuse the backward delta, and so must the window
        # average, because counters never decrease.
        MUT["drop_start"] = True
        MUT["prefill"] = 100
        MUT["gen_live"] = 90
        st2 = {"history": deque(maxlen=8), "prev": None,
               "start_time": time.time() - 30, "rate_hist": deque()}
        mlx_serve.tick(FakeScr(120), Args, st2)
        MUT["prefill"] = 5
        MUT["gen_live"] = 5
        scr2 = FakeScr(120)
        mlx_serve.tick(scr2, Args, st2)
        assert st2["prev"]["restarted"] is False, st2["prev"]
        # pin a positive dt: a zero dt would make the average None before the
        # clamp and the test would pass without exercising it
        assert st2["history"][1]["t"] > st2["history"][0]["t"], st2["history"]
        pp2 = next(l for l in scr2.buf if "Prefill PP (wall)" in l)
        tg2 = next(l for l in scr2.buf if "Decode TG (wall)" in l)
        assert "—" in pp2 and "-" not in pp2, pp2
        assert "—" in tg2 and "-" not in tg2, tg2
        MUT.pop("drop_start")
        MUT.pop("prefill")
        MUT.pop("gen_live")

        # ---- MINOR-2: junk /v1/models must not crash the card or the frame ----
        MODELS["data"] = [{"id": 5, "alias": True,
                           "meta": {"architecture": True, "quantization": True},
                           "bytes_resident": "9", "context_length": 128, "loaded": True}]
        bad = mlx_serve.sample("h", 1)["model"]
        assert bad["id"] is None and bad["alias"] is None, bad
        assert bad["arch"] is None and bad["quant"] is None, bad
        assert bad["resident"] == 0 and bad["ctx"] == 128, bad
        frame(mlx_serve.sample("h", 1))          # must not raise
        MODELS["data"] = [{"id": "x", "meta": "not a dict", "loaded": True}]
        assert mlx_serve.sample("h", 1)["model"]["arch"] is None
        MODELS["data"] = [{"id": "big", "loaded": True, "meta": {},
                           "bytes_resident": 10 ** 400, "context_length": 10 ** 400}]
        big = mlx_serve.sample("h", 1)["model"]
        assert big["resident"] == 0 and big["ctx"] == 0, big
        MODELS["data"] = 5               # not a list at all
        assert mlx_serve.sample("h", 1)["model"] is None
        no_card = "\n".join(frame(mlx_serve.sample("h", 1)))
        assert "unknown" in no_card and "(loaded)" not in no_card, no_card[:400]
        assert "NOT LOADED" not in no_card, no_card[:400]
        MODELS["data"] = [{"id": "abc123", "loaded": False, "meta": {}}]
        assert "NOT LOADED" in "\n".join(frame(mlx_serve.sample("h", 1)))
        MODELS["data"] = [{"id": "abc123", "loaded": True, "meta": {}}]

        # alias == id must not print the same string twice
        MODELS["data"][0]["alias"] = MODELS["data"][0]["id"]
        rows = frame(mlx_serve.sample("h", 1))
        assert sum(1 for l in rows if "abc123" in l) == 1, rows
        print("mlx robust: OK")
    elif which in ("tensorfold", "tensorfold-synthetic"):
        import engines.tensorfold as tf
        from collections import deque

        def mkt(t, **over):
            s = {"t": t, "_error": None, "busy": True, "ok": True,
                 "requests_total": 64.0, "requests_running": 1.0, "requests_waiting": 0.0, "prompt_tokens_total": 2284160.0,
                 "completion_tokens_total": 33841.0, "generation_tokens_total": 33841.0, "cached_tokens_total": 990144.0,
                 "rounds_total": 8819.0, "drafted_total": 39069.0, "accepted_total": 16800.0,
                 "iteration_s": 0.02,
                 "prefill_seconds_total": 47.1, "decode_seconds_total": 538.3,
                 "pool_tokens": 2138112.0, "pool_free_tokens": 1472512.0,
                 "kept_prompts": 32.0, "kept_bytes": 2997771520.0, "context_length": 1048576.0,
                 # draw() reads the cache-hit-adjusted prefill count that sample() derives
                 "prefill_tokens_total": 2284160.0 - 990144.0,
                 "streams": {"decoding": 1, "prefilling": 0, "filling": 0, "paused": 0, "max": 4},
                 # sample() always sets these; the two-column panel and the
                 # 'Engine-reported' row read them defensively
                 "live": {}, "max_batch_size": 4.0,
                 "multi_prefill": {"chunks": 0, "pieces": 0, "rows": 0},
                 "spill_present": True, "spill_gib": 32.0,
                 "spill_entries": 58.0, "spill_stored_bytes": 51982106624.0,
                 "spill_written": 8.0, "spill_written_bytes": 2608687616.0,
                 "spill_loaded": 2.0, "spill_loaded_bytes": 446391808.0, "spill_loaded_tokens": 41344.0,
                 "spill_restore_ms_p50": 62.7, "spill_restore_ms_p95": 62.7,
                 "spill_write_failed": 0.0, "spill_crc_failed": 0.0,
                 "spill_load_failed": 0.0, "spill_load_unfit": 0.0,
                 "spill_disk_free_bytes": 1697770065920.0,
                 "tensorfold:requests_running": 1.0, "tensorfold:requests_waiting": 0.0,
                 "tensorfold:kv_cache_usage_ratio": 0.0,
                 # must lie inside what the buckets allow ([1565, 3530]); the old
                 # 5998 made avg(10.20s) exceed p90(8.60s), which cannot happen
                 "tensorfold:request_latency_seconds_sum": 2400.0,
                 "tensorfold:request_latency_seconds_count": 588.0,
                 "tensorfold:time_to_first_token_seconds_sum": 1087.0,
                 "tensorfold:time_to_first_token_seconds_count": 588.0,
                 # cumulative histogram buckets (post-sample() shape) so the
                 # percentile rows interpolate instead of showing em dashes
                 "lat_buckets": {1.0: 100.0, 2.5: 300.0, 5.0: 450.0, 10.0: 560.0,
                                 30.0: 580.0, 60.0: 588.0, float("inf"): 588.0},
                 "ttft_buckets": {0.5: 50.0, 1.0: 200.0, 2.5: 470.0, 5.0: 560.0,
                                  10.0: 585.0, float("inf"): 588.0},
                 "reuse": {"kept_bytes": 2997771520.0, "kept_bytes_cap": 0.0,
                           "prefix_waits": 3.0, "prefix_wait_tokens": 40960.0,
                           "chats_continued": 2.0, "chats_continued_prefill_tokens": 8192.0,
                           "mix": {"own": 17.0, "shared": 15.0, "chats": 11.0,
                                   "rows": 1162688.0}}}
            s.update(over)
            return s

        if which == "tensorfold":
            # live: two samples 3s apart against the engine, then render with deltas
            host, port = "localhost", 8100
            if len(sys.argv) > 3:
                host, port = sys.argv[2], int(sys.argv[3])
            cur = tf.sample(host, port)
            time.sleep(3)
            cur2 = tf.sample(host, port)
            # resolve the model name the same way tick() does, so the live frame
            # does not show 'unknown' for engines that only expose it via /v1/models
            model_name = None
            ctx_len = None
            from engines.common import fetch_json as _fj
            mm = _fj(host, port, "/v1/models")
            if mm and mm.get("data"):
                model_name = mm["data"][0].get("id")
                ctx_len = mm["data"][0].get("context_length")
            render("tensorfold live :%d" % port, lambda scr: tf.draw(
                scr, cur2, cur, [cur, cur2], time.time() - 60, host, port, 2, model_name,
                rate_hist=None, ctx_len=ctx_len, spill_hist=None, spill_cap=128.0))
        else:
            # offline: fabricated sample pair exercising the two-column spill panel
            a = mkt(1000.0)
            b = mkt(1010.0, spill_loaded_tokens=41344.0 + 8500.0,
                    spill_loaded_bytes=446391808.0 + 9.0e7,
                    spill_written_bytes=2608687616.0 + 3.0e7, spill_written=9.0)
            hist = deque((time.time() - 24 + i * 2, None if i % 3 == 0 else 3000.0 + i * 100.0)
                         for i in range(12))
            render("tensorfold synthetic", lambda scr: tf.draw(
                scr, b, a, [a, b], time.time() - 60, "localhost", 8100, 2, "glm-5.3-flash",
                rate_hist=None, spill_hist=hist, spill_cap=128.0))
    elif which == "tensorfold-robust":
        # Asserts instead of printing a frame: the histogram parse path, the
        # percentile maths and the honest-gap rendering must be covered, else a
        # broken percentile would still "render fine".
        import json as _json
        from collections import deque
        import engines.common as _common
        import engines.tensorfold as tf
        from engines.common import percentile_from_buckets

        METRICS = "\n".join(
            ["# HELP tensorfold:request_latency_seconds Seconds from arrival to the reply leaving.",
             "# TYPE tensorfold:request_latency_seconds histogram"]
            + [f'tensorfold:request_latency_seconds_bucket{{le="{le}"}} {c}'
               for le, c in (("1", 100), ("2.5", 300), ("5", 450), ("10", 560),
                             ("30", 580), ("60", 588), ("+Inf", 588))]
            + ["tensorfold:request_latency_seconds_sum 2400",
               "tensorfold:request_latency_seconds_count 588",
               "# TYPE tensorfold:time_to_first_token_seconds histogram",
               'tensorfold:time_to_first_token_seconds_bucket{le="0.5"} 50',
               'tensorfold:time_to_first_token_seconds_bucket{le="1"} 200',
               'tensorfold:time_to_first_token_seconds_bucket{le="2.5"} 470',
               'tensorfold:time_to_first_token_seconds_bucket{le="5"} 560',
               'tensorfold:time_to_first_token_seconds_bucket{le="10"} 585',
               'tensorfold:time_to_first_token_seconds_bucket{le="+Inf"} 588',
               "tensorfold:time_to_first_token_seconds_sum 1087",
               "tensorfold:time_to_first_token_seconds_count 588",
               "tensorfold:requests_running 0", "tensorfold:requests_waiting 0",
               "tensorfold:prompt_tokens_total 1000",
               "tensorfold:generation_tokens_total 500"])
        HEALTH = {"ok": True, "backend": "tensorfold", "busy": False,
                  "kept_bytes": 3033006080, "kept_bytes_cap": 0,
                  "kept_mix": {"own": 17, "shared": 15, "chats": 11, "rows": 1162688},
                  "prefix_waits": 2, "prefix_wait_tokens": 40960,
                  "chats_continued": 1, "chats_continued_prefill_tokens": 8192,
                  # depth/iteration need the engine's own counters: they are not in
                  # the canned /metrics above, and absent -> 0 would render n/a
                  "rounds_total": 8819, "drafted_total": 39069, "accepted_total": 16800,
                  "iteration_s": 0.02}
        # fetch_metrics_labeled() and fetch_json() both read through http_get()
        _common.http_get = lambda url, timeout=5: (
            METRICS if url.endswith("/metrics") else _json.dumps(HEALTH))

        cur = tf.sample("localhost", 8100)
        buckets = cur["lat_buckets"]
        # 1) the real parse path kept every bucket, including the +Inf bound
        assert sorted(buckets) == [1.0, 2.5, 5.0, 10.0, 30.0, 60.0, float("inf")], buckets
        assert buckets[float("inf")] == 588.0, buckets
        assert tf._buckets({}, "x") == {}, "absent histogram must yield {}"
        # several label sets on one histogram: refuse to mix, render gaps instead
        dup = {"x_bucket": [({'le': '1', 'm': 'a'}, 1.0),
                            ({'le': '1', 'm': 'b'}, 2.0)]}
        assert tf._buckets(dup, "x") == {}, "duplicate le bound must not mix series"

        # 2) the maths, checked against the algorithm, not against a string
        count = cur["tensorfold:request_latency_seconds_count"]
        for q, want in ((0.5, 2.455), (0.9, 8.6), (0.99, 37.95)):
            got = percentile_from_buckets(buckets, count, q)
            assert abs(got - want) < 1e-6, (q, got, want)

        # 3) estimates are marked; an unobservable tail claims no exactness
        strs = _common.quantile_strs(buckets, count)
        # p50 lands on the exact decimal tie 2.455 -> "2.46" (half-even inside the
        # interpolation). Deterministic for IEEE doubles, but it would move if the
        # arithmetic in percentile_from_buckets were reordered.
        assert strs == ["~2.46s", "~8.60s", "~37.95s"], strs
        # 10 of 20 observed inside the finite buckets: p50's target lands exactly on
        # the last finite count and interpolates ("~"), p90/p99 exceed it (">")
        assert _common.quantile_strs({1.0: 5.0, 60.0: 10.0}, 20.0) == ["~60.00s", ">60.00s", ">60.00s"]

        # 4) honest gaps: nothing finished, or the server exposes no buckets
        assert _common.quantile_strs(buckets, 0.0) == ["—", "—", "—"]
        assert _common.quantile_strs({}, 588.0) == ["—", "—", "—"]

        def frame(c, rate_hist=None, width=100):
            scr = FakeScr(width)
            tf.draw(scr, c, None, [c], time.time() - 60, "localhost", 8100, 2, "m",
                    rate_hist=rate_hist)
            return scr.buf

        lat_row = next(l for l in frame(cur) if "Latency:" in l)
        assert "p99 ~37.95s" in lat_row and "(n=588)" in lat_row, lat_row
        # TTFT must be wired to its own buckets, not to the latency ones
        assert sorted(cur["ttft_buckets"]) == [0.5, 1.0, 2.5, 5.0, 10.0, float("inf")]
        ttft_row = next(l for l in frame(cur) if "TTFT:" in l)
        assert "p99 ~9.42s" in ttft_row, ttft_row

        # 5) cache-reuse parse from real /health keys; absent keys stay None
        r = cur["reuse"]
        assert r["kept_bytes"] == 3033006080.0 and r["kept_bytes_cap"] == 0.0, r
        assert r["mix"] == {"own": 17.0, "shared": 15.0, "chats": 11.0,
                           "rows": 1162688.0}, r
        assert r["prefix_waits"] == 2.0 and r["chats_continued_prefill_tokens"] == 8192.0, r
        mem_row = next(l for l in frame(cur) if "Kept bytes:" in l)
        # a reported cap of 0 is shown with its raw key so it differs from absent
        assert "3.0G" in mem_row and "kept_bytes_cap 0" in mem_row, mem_row
        mix_row = next(l for l in frame(cur) if "Kept mix:" in l)
        assert "own 17" in mix_row and "shared 15" in mix_row, mix_row
        assert "chats 11" in mix_row and "rows 1.2M" in mix_row, mix_row
        pw_row = next(l for l in frame(cur) if "Prefix waits:" in l)
        assert "2 waits" in pw_row and "41.0K tok not re-prefilled" in pw_row, pw_row
        cc_row = next(l for l in frame(cur) if "Chats continued" in l)
        assert "1 streams" in cc_row and "8.2K tok prefilled" in cc_row, cc_row
        assert "not re-prefilled" not in cc_row, cc_row

        # 6) honest gaps through the real sample() path, not a hand-built dict
        HEALTH = {"prefix_waits": 3, "kept_mix": {"own": 5}}
        part = tf.sample("localhost", 8100)
        assert part["reuse"]["prefix_wait_tokens"] is None, part["reuse"]
        assert part["reuse"]["kept_bytes"] is None, part["reuse"]
        prow = next(l for l in frame(part) if "Prefix waits:" in l)
        assert "3 waits" in prow and "n/a" in prow and "0 tok" not in prow, prow
        pmix = next(l for l in frame(part) if "Kept mix:" in l)
        assert "own 5" in pmix and "shared n/a" in pmix, pmix

        # a reported 0 is data, not absence; nothing reported hides the panel
        HEALTH = {"kept_bytes": 0}
        zero = tf.sample("localhost", 8100)
        assert any("Cache reuse" in l for l in frame(zero)), "a reported 0 must show"
        HEALTH = {"ok": True}
        absent = tf.sample("localhost", 8100)
        assert not any("Cache reuse" in l for l in frame(absent)), "panel must hide"
        HEALTH = {"kept_bytes": 1024, "kept_bytes_cap": 137438953472}
        capped = tf.sample("localhost", 8100)
        cap_row = next(l for l in frame(capped) if "Kept bytes:" in l)
        assert "kept_bytes_cap 137.4G" in cap_row, cap_row

        idle = dict(cur, **{"tensorfold:request_latency_seconds_count": 0.0,
                            "tensorfold:time_to_first_token_seconds_count": 0.0,
                            "lat_buckets": {}, "ttft_buckets": {}})
        idle_row = next(l for l in frame(idle) if "Latency:" in l)
        assert "avg —" in idle_row and "p50 —" in idle_row and "(n=0)" in idle_row, idle_row
        # 7) sparkline window: one point per tick, and it must not grow on a
        #    redraw (the entrypoint re-samples on every key/mouse-wheel event)
        from engines.common import append_rate_sample, sparkline, sparkline_fit
        # synthetic timestamps: pruning follows the sample clock, so these survive
        base = time.time()
        h = deque()
        assert append_rate_sample(h, base, 1.0, 2.0, min_gap=1.8) is True, h
        assert append_rate_sample(h, base + 0.5, 5.0, 6.0, min_gap=1.8) is False, h
        assert len(h) == 1 and h[0] == (base, 1.0, 2.0), h
        assert append_rate_sample(h, base + 2.0, 3.0, 4.0, min_gap=1.8) is True, h
        assert [round(r[0] - base, 3) for r in h] == [0.0, 2.0], h

        # a mouse-wheel burst spans far less than one sampling gap
        burst = deque()
        for i in range(100):          # 0.99s total < min_gap 1.8s
            append_rate_sample(burst, base + i * 0.01, 9.0, 9.0, min_gap=1.8)
        assert len(burst) == 1, len(burst)

        # fitting drops the OLDEST points, so the newest survive
        assert sparkline_fit(list(range(50)), 5) == sparkline_fit([45, 46, 47, 48, 49], 5)
        assert sparkline_fit([1.0, 2.0], 0) == ""
        assert len(sparkline_fit(list(range(500)), 10)) == 10

        # repeated redraws of one sample must not lengthen the chart
        hh = deque([(cur["t"] - 10.0, None, 0.0)])
        rows = frame(cur, rate_hist=hh, width=80)
        assert len(hh) == 2, hh            # first draw: a genuinely new sample
        for _ in range(3):
            rows = frame(cur, rate_hist=hh, width=80)
        assert len(hh) == 2, "redraw grew the window: %d points" % len(hh)
        assert max(len(l) for l in rows) <= 80, max(len(l) for l in rows)

        # a long history stays inside a narrow terminal
        long_hist = deque((cur["t"] - (600 - i) * 1.0, 1000.0, 50.0) for i in range(600))
        narrow = frame(cur, rate_hist=long_hist, width=60)
        assert max(len(l) for l in narrow) <= 60, max(len(l) for l in narrow)
        assert any("PP 120s" in l for l in narrow), "sparkline row must render"

        # newest samples must survive fitting (string truncation kept the oldest)
        busiest = [0.0] * 99 + [100.0]
        tail = sparkline_fit(busiest, 10)
        assert tail[-1] == "█" and "█" not in tail[:-1], tail
        assert "█" not in sparkline(busiest[:10]), "oldest-first window would hide it"

        # 8) drafted/kept tokens per round, from the engine's own counters
        mtp_row = next(l for l in frame(cur) if "Drafted/kept per round:" in l)
        assert "4.43 drafted" in mtp_row and "1.90 kept" in mtp_row, mtp_row
        assert "(8819 rounds)" in mtp_row, mtp_row
        assert "per decode round" not in mtp_row, mtp_row
        flat = dict(cur, **{"rounds_total": 0.0})
        assert "no decode rounds reported" in next(
            l for l in frame(flat) if "Drafted/kept per round:" in l)

        # 9) iteration_s under its raw key; absent or negative -> row omitted
        it_row = next(l for l in frame(cur) if "iteration_s:" in l)
        assert it_row.rstrip() == "│ iteration_s: 20ms", it_row
        zero = dict(cur, **{"iteration_s": 0.0})
        assert "0ms" in next(l for l in frame(zero) if "iteration_s:" in l)
        no_it = dict(cur)
        no_it.pop("iteration_s", None)
        assert not any("iteration_s:" in l for l in frame(no_it))
        neg = dict(cur, **{"iteration_s": -0.5})
        assert not any("iteration_s:" in l for l in frame(neg)), "negative must not render"

        # 10) fitting has to show in the rendered row, not merely stay in bounds:
        #     only the newest sample carries traffic, so a oldest-first window
        #     would end with a dot instead of a full bar
        spike = deque((cur["t"] - (300 - i) * 1.0, 0.0 if i < 299 else 1000.0, 0.0)
                      for i in range(300))
        srow = next(l for l in frame(cur, rate_hist=spike, width=60) if "PP 120s" in l)
        assert len(spike) == 300, len(spike)   # the redraw's own sample was dropped
        assert len(srow) == 60 and srow.endswith("█]"), srow

        # 11) pruning follows the sample clock, and a backwards clock resets
        fixed = deque()
        assert append_rate_sample(fixed, 1010.0, 1.0, 1.0, min_gap=0.0) is True, fixed
        assert len(fixed) == 1, fixed          # a fixed timestamp survives the prune
        assert append_rate_sample(fixed, 900.0, 2.0, 2.0, min_gap=0.0) is True, fixed
        assert len(fixed) == 1 and fixed[0][0] == 900.0, fixed

        print("tensorfold robust: OK")
    elif which == "splash":
        # live: two samples apart against the engine, then render with deltas
        host = sys.argv[2] if len(sys.argv) > 2 else "localhost"
        port = int(sys.argv[3]) if len(sys.argv) > 3 else 8001
        cur = splash.sample(host, port)
        if not cur.get("_error") and not cur.get("ready"):
            pass
        time.sleep(3)
        cur2 = splash.sample(host, port)
        render("splash live :%d" % port, lambda scr: splash.draw(
            scr, cur2, cur, [cur, cur2], time.time() - 60, host, port, 2, cur2.get("model_name"), rate_hist=None))
    elif which == "splash-synthetic":
        # offline: fabricated sample pair exercising every panel with data
        def mk(t, pre_rows, pre_ms, dec_rows, dec_ms, dec_b1, dec_b2, dec_batches,
               dec, pre, queued, kv_alloc, kv_cap, hits, cold, mem_charged, mem_limit,
               drafted, accepted, ttft95, busy):
            s = {
                "t": t, "_error": None, "ready": True, "pressure": "normal",
                "thermal": "fair", "max_ctx": 262144,
                "model_name": "mlx-community/Qwen3.8-27B-8bit",
                "engine_uptime": 3725.0,
                "sched_queued": queued, "sched_wait_res": 0, "sched_wait_prefix": 0,
                "sched_prefilling": pre, "sched_decoding": dec, "sched_wait_mask": 0,
                "sched_terminal": 0, "prefill_batches": 937, "decode_batches": dec_batches,
                "max_batch_width": 4, "decode_b1": dec_b1, "decode_b2": dec_b2,
                "decode_b3": 0, "decode_b4": 0,
                "adm_waiting": 0, "adm_mem": 0, "adm_conc": 0, "adm_oldest_ms": 0.0,
                "fe_active": dec + pre, "fe_waiting": 0, "fe_cap": 4,
                "loop_tick_ms": 120.5,
                "kv_pages_allocated": kv_alloc, "kv_pages_active": dec * 130 if dec else 130,
                "kv_pages_cache": 6557, "kv_pages_free": 97, "kv_capacity_pages": kv_cap,
                "kv_alloc_bytes": kv_alloc * 1064960, "kv_reclaim_bytes": 0,
                "kv_block_tokens": 32, "kv_extent_alloc": 52, "kv_extent_rel": 0,
                "kv_extent_compact": 0, "kv_extent_alloc_ms": 31.3, "kv_format": "int8",
                "cache_hits": hits, "cache_cold": cold, "cache_hit_rate": hits / max(1, hits + cold),
                "cache_reused": 595904, "cache_kv_hit_tokens": 1206080,
                "state_entries": 314, "state_in_use": dec, "state_bytes": 50252218368,
                "state_lanes": 1 if dec else 0, "state_evictions": 0,
                "disk_capacity": 0, "disk_kv_blocks": 0,
                "mem_limit": mem_limit, "mem_charged": mem_charged,
                "mem_headroom": mem_limit - mem_charged, "mem_current": mem_charged,
                "mem_peak": mem_charged + 2**30, "host_available": 32 * 2**30,
                "denied_res": 0, "weights_released": False, "idle_release_s": 600,
                "weight_restores": 1, "weight_failures": 0,
                "device_name": "Apple M5 Max", "gpu_cores": 40, "physical_mem": 128 * 2**30,
                "macos": "27.0.1",
                "drafted": drafted, "accepted": accepted,
                "draft_rate": accepted / drafted if drafted else 0.0,
                "draft_ctx_avoided": 53664, "draft_ctx_resets": 39,
                "ttft_p50_ms": 946.5, "ttft_p95_ms": ttft95, "ttft_n": 318,
                "itl_p50_ms": 16.1, "itl_p95_ms": 76.3, "itl_n": 4096,
                "http_avg_s": 6.88, "http_n": 318, "prep_avg_ms": 3.6, "queue_avg_ms": 37.9,
                "prefill_rows": pre_rows, "prefill_wall_s": pre_ms / 1000.0,
                "decode_rows": dec_rows, "decode_wall_s": dec_ms / 1000.0,
                "decode_cycle_s": dec_ms / 1000.0,
                "pp_lifetime_tps": 549.9, "tg_lifetime_tps": 47.3,
                "req_submitted": 319, "req_completed": 318, "req_cancelled": 0, "req_failed": 0,
                "capacity_failures": 0, "metal_failures": 0,
                "last_ppb_valid": True, "last_ppb_width": 1, "last_ppb_tok": 2048,
                "last_ppb_tps": 2311.4,
                "last_tgb_valid": bool(dec), "last_tgb_width": 1, "last_tgb_out": 3,
                "last_tgb_draft": 7, "last_tgb_acc": 1, "last_tgb_tps": 39.2,
                "metal_healthy": True, "transport_ready": True, "transport_pending": 0,
                "transport_pending_limit": 32, "transport_restarts": 0,
                "ane_state": "split", "ane_share": 0.206,
                "warmup_prefill": True, "warmup_b": True, "warmup_restore": True,
                "busy": busy,
            }
            return s
        a = mk(1000.0, 222000, 420000.0, 70000, 1500000.0, 15000, 42, 15042,
               1, 1, 0, 6656, 75008, 310, 3, 90 * 2**30, 113 * 2**30,
               100000, 55000, 6400.0, True)
        b = mk(1002.0, 224000, 430000.0, 70300, 1505000.0, 15040, 42, 15082,
               1, 0, 0, 6656, 75008, 312, 3, 90.5 * 2**30, 113 * 2**30,
               101000, 55500, 6500.0, True)
        render("splash synthetic", lambda scr: splash.draw(
            scr, b, a, [a, b], time.time() - 60, "localhost", 8001, 2, b["model_name"], rate_hist=None))
    elif which == "splash-fresh":
        # regression: /status with almost nothing in it (as on a just-started engine);
        # sample() must tolerate missing sections and empty histograms (avg -> None)
        splash.fetch_json = lambda host, port, path: {
            "schema_version": 6, "ready": False,
            "latency": {"http_request": {"count": 0, "sum": 0.0}}}
        cur = splash.sample("localhost", 8001)
        render("splash fresh", lambda scr: splash.draw(
            scr, cur, None, [cur], time.time() - 60, "localhost", 8001, 2, cur.get("model_name"), rate_hist=None))
    elif which == "splash-robust":
        # regressions: (1) NaN/Infinity accepted by json.loads must not crash sample();
        # (2) a counter reset (engine restart) must not yield negative rates
        import json as _json
        from collections import deque
        from types import SimpleNamespace
        splash.fetch_json = lambda h, p, path: _json.loads(
            '{"ready": true, "scheduler": {"queued": NaN, "decoding": Infinity},'
            ' "kv": {"pages_allocated": -Infinity}}')
        cur = splash.sample("localhost", 8001)
        assert cur["sched_queued"] == 0 and cur["sched_decoding"] == 0, cur
        print("nan/inf: OK")

        def st(pt, pms, dt, dms):
            return {"ready": True, "metrics": {"prefill_input_tokens": pt, "prefill_wall_ms": pms,
                                               "decode_output_tokens": dt, "decode_wall_ms": dms}}
        state = {"start_time": time.time(), "prev": None, "history": deque(maxlen=15),
                 "rate_hist": deque(), "model_name": None}
        args = SimpleNamespace(host="localhost", port=8001, interval=2)
        for i, s in enumerate([st(1000, 2000.0, 500, 10000.0), st(1100, 2200.0, 600, 12000.0),
                               st(10, 20.0, 5, 100.0)]):   # last one = restarted engine
            splash.fetch_json = lambda h, p, path, s=s: s
            scr = FakeScr()
            splash.tick(scr, args, state)
            time.sleep(0.2)
            line = next(l for l in scr.buf if "TG live" in l)
            assert "-" not in line, line      # em dash is fine, an ASCII minus is not
        assert len(state["history"]) == 1, len(state["history"])   # window dropped at restart
        print("restart: OK")
    elif which == "hyperflare":
        # live: two samples 3s apart against the engine, then render with deltas
        host = sys.argv[2] if len(sys.argv) > 2 else "localhost"
        port = int(sys.argv[3]) if len(sys.argv) > 3 else 8045
        cur = hyperflare.sample(host, port)
        time.sleep(3)
        cur2 = hyperflare.sample(host, port)
        models = hyperflare.fetch_json(host, port, "/v1/models") or {}
        first = (models.get("data") or [{}])[0]
        render("hyperflare live :%d" % port, lambda scr: hyperflare.draw(
            scr, cur2, cur, [cur, cur2], time.time() - 60, host, port, 2, first.get("id"),
            rate_hist=None, ctx_len=first.get("max_model_len"),
            model_root=first.get("root"), model_meta=first.get("flare")))
    elif which == "hyperflare-synthetic":
        # offline: fabricated sample pair exercising every panel with data
        def mk(t, uptime, gen, prefill, free_pages, free_tokens, checkpoints,
               lookups, hits, host_lookups, host_hits, spec_rounds, offered, accepted,
               execs, miss_count):
            return {
                "t": t, "_error": None, "uptime_seconds": uptime,
                "generated_tokens_total": gen, "prefill_tokens_total": prefill,
                "generated_tokens_last_minute": 1417.0,
                "active_requests": 3.0, "free_request_slots": 5.0, "pending_requests": 2.0,
                "retiring_request_slots": 1.0, "upslots": 9.0,
                "http_inflight_requests": 4.0, "http_request_capacity": 40.0,
                "total_kv_pages": 8921.0, "free_kv_pages": free_pages,
                "cached_kv_pages": 41.0, "kv_page_tokens": 256.0,
                "total_kv_tokens": 2283776.0, "free_kv_tokens": free_tokens,
                "cached_kv_tokens": 41 * 256.0,
                "snapshot_capacity": 177.0, "free_snapshots": 89.0, "snapshot_backing_pages": 62.0,
                "snapshot_publications_total": 88.0, "snapshot_evictions_total": 3.0,
                "cached_checkpoints": checkpoints,
                "cache_lookups_total": lookups, "cache_hits_total": hits,
                "cache_reused_tokens_total": 36486923.0, "cache_misses_total": lookups - hits,
                "host_cache_lookups_total": host_lookups, "host_cache_hits_total": host_hits,
                "host_cache_reused_tokens_total": 1298327.0,
                "host_cache_stored_total": 41.0, "host_cache_store_skipped_total": 9.0,
                "host_cache_store_failed_total": 1.0, "host_cache_fetched_total": 12.0,
                "host_cache_fetch_failed_total": 0.0, "host_cache_row_refills_total": 4.0,
                "host_cache_bytes_out_total": 51.8 * 2 ** 30, "host_cache_bytes_in_total": 0.4 * 2 ** 30,
                "host_cache_outbound_bytes_per_second": 73400320.0,
                "host_cache_inbound_bytes_per_second": 4194304.0,
                "tier_records": {"dram": 63.0, "nvme": 63.0},
                "tier_bytes": {"dram": 51.8 * 2 ** 30, "nvme": 51.8 * 2 ** 30},
                "host_cache_parked_records": 2.0, "host_cache_slots_in_use": 63.0,
                "host_cache_slots_total": 64.0, "host_cache_intake_slots": 8.0,
                "host_cache_outbound_in_flight": 1.0, "host_cache_inbound_in_flight": 0.0,
                "host_cache_inbound_waiting": 1.0,
                "tier_events": {
                    "held": {"dram": 4.0, "nvme": 2.0}, "dropped": {"dram": 0.0, "nvme": 1.0},
                    "expired": {"dram": 0.0, "nvme": 0.0}, "thinned": {"dram": 7.0, "nvme": 0.0}},
                "missing_tokens_buckets": {64.0: 1.0, 256.0: 3.0, 1024.0: 5.0, 4096.0: 7.0,
                                            16384.0: 8.0, 65536.0: 8.0, 262144.0: 8.0,
                                            float("inf"): 10.0},
                "missing_tokens_count": miss_count,
                "prefill_ns_buckets": {1e5: 0.0, 1e6: 2.0, 1e7: 5.0, 1e8: 7.0, 1e9: 8.0,
                                       1e10: 8.0, 1e11: 8.0, float("inf"): 9.0},
                "prefill_ns_count": 9.0,
                "transfer_ns_buckets": {1e5: 1.0, 1e6: 4.0, 1e7: 7.0, 1e8: 8.0, 1e9: 9.0,
                                        1e10: 9.0, 1e11: 9.0, float("inf"): 9.0},
                "transfer_ns_count": 9.0,
                "captures_by_role": {"anchor": 12.0, "endpoint": 70.0, "message": 6.0},
                "skips_by_reason": {"storage": 2.0, "unknown_cost": 5.0, "work_budget": 0.0},
                "checkpoint_extra_work_nanoseconds_total": 41e6,
                "checkpoint_anchor_reservations": 12.0,
                "host_cache_abandoned_stores_total": 0.0,
                "accepted_draft_tokens_total": 70755.0, "draft_request_rounds_total": 144736.0,
                "verification_draft_tokens_total": 279137.0, "verification_request_rounds_total": 144900.0,
                "spec_rounds": spec_rounds, "spec_offered": offered, "spec_accepted": accepted,
                "spec_emitted": accepted + spec_rounds, "spec_gpu_ns": spec_rounds * 40504704.0,
                "source_offered": {"mtp": offered, "copy": 1200.0},
                "source_accepted": {"mtp": accepted, "copy": 300.0},
                "depth_offered": {1: offered * 0.5, 2: offered * 0.3, 3: offered * 0.2},
                "depth_accepted": {1: accepted * 0.6, 2: accepted * 0.3, 3: accepted * 0.1},
                "history_drafts_enabled": 1.0, "mixed_grammar_decode_steps_total": 0.0,
                "reasoning_budget_cuts_total": 2.0,
                "exec_by_reason": {"ordinary": execs, "acceptance_learning": 41.0,
                                   "discovery": 3.0, "timing_refresh": 8.0},
                "exec_ns_by_reason": {"ordinary": execs * 2.4e7, "acceptance_learning": 41 * 5.1e7,
                                      "discovery": 3 * 9e5, "timing_refresh": 8 * 1.2e6},
                "replay_gpu_nanoseconds_total": execs * 2.6e7,
                "replay_readiness_wait_nanoseconds_total": 1.2e8,
                "graph_by_kind": {"init": 2.0, "restore": 0.0, "resume": 3.0, "prefill": 4.0,
                                  "decode": 0.0, "vision": 0.0, "snapshot": 88.0,
                                  "speculative": spec_rounds, "mixed": 0.0},
                "sampling_by_kind": {"prefill": 4.0, "decode": 0.0, "resume": 0.0,
                                     "speculative": spec_rounds, "mixed": 0.0},
                "http_by_api": {"chat": 1.0, "completions": 0.0, "count_tokens": 2.0,
                                "messages": 3.0, "responses": 0.0},
                "requests_admitted_total": 318.0, "requests_completed_total": 317.0,
                "requests_failed_total": 0.0, "requests_cancelled_total": 1.0,
                "preemptions_total": 0.0,
                "frontend_active_workers": 2.0, "frontend_worker_capacity": 8.0,
                "first_response_samples": 318.0, "first_response_capacity": 4096.0,
                "first_response_window_seconds": 60.0, "first_response_truncated": 0.0,
                "constrained_max_inflight": 0.0,
                "decode_weight_bytes": 0.0, "busy": True,
                "first_response": {"median_seconds": 1.85, "samples": 318.0,
                                   "window_seconds": 60.0, "capacity": 4096.0, "truncated": 0},
                "learned_drafter": True, "draft_steps": 12944.0,
            }
        a = mk(1000.0, 60.0, 100000.0, 50000.0, 8804.0, 2254592.0, 87.0, 300.0, 240.0,
               40.0, 12.0, 2100.0, 8400.0, 6300.0, 302.0, 10.0)
        b = mk(1002.0, 62.0, 100233.0, 50085.0, 8800.0, 2253568.0, 88.0, 302.0, 241.0,
               41.0, 12.0, 2128.0, 8500.0, 6350.0, 306.0, 10.0)
        # the window ratios need movement between the two samples
        b["accepted_draft_tokens_total"] += 420.0
        b["draft_request_rounds_total"] += 300.0
        b["verification_draft_tokens_total"] += 620.0
        b["verification_request_rounds_total"] += 310.0
        meta = {"max_concurrency": 8, "prefill_chunk_size": 4096, "vocab_size": 154880,
                "max_top_logprobs": 20, "input_modalities": ["text", "image"],
                "output_modalities": ["text"], "image_feature_window_tokens": 8192}
        render("hyperflare synthetic", lambda scr: hyperflare.draw(
            scr, b, a, [a, b], time.time() - 60, "localhost", 8045, 2, "glm-5.3-flash",
            rate_hist=None, ctx_len=1048576, model_root="GLM-5.3-Flash-FP4-Local", model_meta=meta))
    elif which == "hyperflare-robust":
        # regressions: (1) NaN/Infinity gauges must not reach a rate or a bar and
        # must not become a fabricated 0; (2) a counter reset (engine restart)
        # must drop the rate window instead of reporting a negative rate
        from collections import deque
        from types import SimpleNamespace
        hyperflare.fetch_metrics_labeled = lambda h, p, keep_buckets=False: (
            {"_error": None},
            {"flare_uptime_seconds": [({}, 10.0)],
             "flare_generated_tokens_total": [({}, 5.0)],
             "flare_active_requests": [({}, float("nan"))],
             "flare_pending_requests": [({}, float("inf"))],
             "flare_total_kv_pages": [({}, -float("inf"))]},
            None)
        # a build without the JSON mirror answers with text: dict lookup yields
        # None, so the first-response row must state the gap, not show 0ms
        hyperflare.fetch_json = lambda h, p, path: None
        cur = hyperflare.sample("localhost", 8045)
        assert cur["first_response"] is None and cur["learned_drafter"] is None, cur
        assert "active_requests" not in cur and "pending_requests" not in cur, cur
        assert "total_kv_pages" not in cur, cur
        assert cur["busy"] is None, cur["busy"]
        scr = FakeScr()
        hyperflare.draw(scr, cur, None, [cur], time.time() - 60, "localhost", 8045, 2,
                        "glm-5.3-flash", rate_hist=deque())
        line = next(l for l in scr.buf if "First response" in l)
        assert "n/a (JSON mirror of /metrics unavailable)" in line, line
        status = next(l for l in scr.buf if "Status:" in l)
        assert "n/a" in status, status      # unknown traffic is not "IDLE"
        requests = next(l for l in scr.buf if "Requests:" in l)
        assert "admitted n/a" in requests, requests
        pages = next(l for l in scr.buf if l.strip().startswith("│ Pages:"))
        assert "n/a / n/a used" in pages, pages
        print("nan/inf: OK")

        # real text parsing (common.http_get patched, not the parser): labelled
        # sums, histogram buckets, and aggregate arithmetic must line up
        import engines.common as _common
        TEXT = "\n".join([
            "flare_uptime_seconds 60",
            "flare_total_kv_pages 100",
            "flare_free_kv_pages 40",
            "flare_cached_kv_pages 10",
            "flare_total_kv_tokens 25600",
            "flare_free_kv_tokens 10240",
            "flare_cached_kv_tokens 2560",
            "flare_kv_page_tokens 256",
            "flare_cache_lookups_total 8",
            "flare_cache_hits_total 6",
            "flare_cache_misses_total 2",
            "flare_graph_launches_total{kind=\"decode\"} 3",
            "flare_graph_launches_total{kind=\"prefill\"} 2",
            "flare_speculative_drafts_total{depth=\"1\",source=\"mtp\",outcome=\"offered\"} 10",
            "flare_speculative_drafts_total{depth=\"1\",source=\"mtp\",outcome=\"accepted\"} 8",
            "flare_speculative_drafts_total{depth=\"2\",source=\"mtp\",outcome=\"offered\"} 0",
            "flare_speculative_drafts_total{depth=\"2\",source=\"mtp\",outcome=\"accepted\"} 0",
            "flare_host_cache_missing_tokens_bucket{le=\"64\"} 1",
            "flare_host_cache_missing_tokens_bucket{le=\"256\"} 3",
            "flare_host_cache_missing_tokens_bucket{le=\"+Inf\"} 4",
            "flare_host_cache_missing_tokens_count 4",
        ]) + "\n"
        hyperflare.fetch_metrics_labeled = _common.fetch_metrics_labeled
        _common.http_get = lambda url, timeout=5: TEXT
        parsed = hyperflare.sample("localhost", 8045)
        assert parsed["total_kv_pages"] == 100.0 and parsed["free_kv_pages"] == 40.0, parsed
        assert parsed["cache_hits_total"] == 6.0, parsed
        assert parsed["graph_by_kind"] == {"decode": 3.0, "prefill": 2.0}, parsed["graph_by_kind"]
        assert parsed["depth_offered"] == {1: 10.0, 2: 0.0}, parsed["depth_offered"]
        assert parsed["depth_accepted"] == {1: 8.0, 2: 0.0}, parsed["depth_accepted"]
        assert parsed["missing_tokens_count"] == 4.0, parsed
        assert parsed["missing_tokens_buckets"] == {64.0: 1.0, 256.0: 3.0, float("inf"): 4.0}, \
            parsed["missing_tokens_buckets"]
        later = dict(parsed)
        later["t"] = parsed["t"] + 2.0
        scr = FakeScr()
        hyperflare.draw(scr, later, parsed, [parsed, later], time.time() - 60, "localhost", 8045, 2,
                        "glm-5.3-flash", rate_hist=deque())
        pages = next(l for l in scr.buf if l.strip().startswith("│ Pages:"))
        assert "50 / 100 used" in pages, pages          # 100 - 40 - 10
        tokens = next(l for l in scr.buf if l.strip().startswith("│ Tokens:"))
        assert "12.8K / 25.6K" in tokens, tokens        # 25600 - 10240 - 2560
        gpu = next(l for l in scr.buf if l.strip().startswith("│ GPU:"))
        assert "hits 75.0%" in gpu, gpu                 # 6 / 8
        depth_row = next(l for l in scr.buf if "By depth" in l)
        assert "d1 80.0%" in depth_row and "d2 —" in depth_row, depth_row
        print("parse: OK")

        # consecutive samples where the counters vanish: the window average must
        # report a gap, not raise KeyError inside avg_wall_rate(), and must not
        # invent a rate from a missing endpoint
        state = {"start_time": time.time(), "prev": None, "history": deque(maxlen=15),
                 "rate_hist": deque(), "model_name": "glm-5.3-flash"}
        args = SimpleNamespace(host="localhost", port=8045, interval=2)
        series_seq = [
            {"flare_uptime_seconds": 100.0, "flare_generated_tokens_total": 1000.0,
             "flare_prefill_tokens_total": 500.0},
            {"flare_uptime_seconds": 104.0},        # counters gone (older build / NaN)
        ]
        for series in series_seq:
            hyperflare.fetch_metrics_labeled = lambda h, p, keep_buckets=False, s=series: (
                {"_error": None}, {k: [({}, v)] for k, v in s.items()}, None)
            scr = FakeScr()
            hyperflare.tick(scr, args, state)
            time.sleep(0.2)
        assert len(state["history"]) == 2, len(state["history"])
        prefill_row = next(l for l in scr.buf if "Prefill PP (wall)" in l)
        assert "— tok/s" in prefill_row and "avg —" in prefill_row, prefill_row
        print("vanished counters: OK")

        # busy state has three branches, and each must be pinned separately:
        # any published positive gauge is BUSY even when the others are absent,
        # a published zero next to absent gauges is unknown (not IDLE), and IDLE
        # needs every traffic gauge published and zero. Only the all-absent case
        # was covered before, so a revert to "any published value" slipped past.
        busy_cases = [
            ({"flare_active_requests": 2.0}, True, "BUSY"),
            ({"flare_active_requests": 0.0}, None, "n/a (traffic gauges incomplete)"),
            ({"flare_active_requests": 0.0, "flare_pending_requests": 0.0,
              "flare_http_inflight_requests": 0.0}, False, "IDLE"),
        ]
        for series, expected, label in busy_cases:
            hyperflare.fetch_metrics_labeled = lambda h, p, keep_buckets=False, s=series: (
                {"_error": None}, {k: [({}, v)] for k, v in s.items()}, None)
            sampled = hyperflare.sample("localhost", 8045)
            assert sampled["busy"] is expected, (series, sampled["busy"])
            scr = FakeScr()
            hyperflare.draw(scr, sampled, None, [sampled], time.time() - 60, "localhost", 8045, 2,
                            "glm-5.3-flash", rate_hist=deque())
            status = next(l for l in scr.buf if "Status:" in l)
            assert f"({label})" in status, status
        print("busy branches: OK")

        # absent -> absent -> present -> present: a counter that reappears must
        # not manufacture a spike (the previous endpoint is still unknown), and
        # once both endpoints carry it the rate must be positive, so a frame
        # that always prints an em dash cannot pass
        state = {"start_time": time.time(), "prev": None, "history": deque(maxlen=15),
                 "rate_hist": deque(), "model_name": "glm-5.3-flash"}
        args = SimpleNamespace(host="localhost", port=8045, interval=2)
        seq = [
            {"flare_uptime_seconds": 100.0},
            {"flare_uptime_seconds": 104.0},
            {"flare_uptime_seconds": 108.0, "flare_generated_tokens_total": 500.0,
             "flare_prefill_tokens_total": 200.0},
            {"flare_uptime_seconds": 112.0, "flare_generated_tokens_total": 900.0,
             "flare_prefill_tokens_total": 350.0},
        ]
        rows = []
        for series in seq:
            hyperflare.fetch_metrics_labeled = lambda h, p, keep_buckets=False, s=series: (
                {"_error": None}, {k: [({}, v)] for k, v in s.items()}, None)
            scr = FakeScr()
            hyperflare.tick(scr, args, state)
            rows.append(next(l for l in scr.buf if "Decode TG (wall)" in l))
            time.sleep(0.2)
        assert "— tok/s" in rows[0] and "— tok/s" in rows[1], rows[:2]
        assert "— tok/s" in rows[2], rows[2]     # reappeared, previous endpoint unknown

        def parse_speed(row):
            token = row.split("Decode TG (wall):")[1].split("tok/s")[0].strip()
            scale = {"K": 1e3, "M": 1e6, "B": 1e9}.get(token[-1], 1)
            return float(token.rstrip("KMB")) * scale

        rate = parse_speed(rows[3])
        assert rate > 0, rows[3]                # 400 tokens over the sample gap
        print("reappeared counter: OK")

        # model metadata arrives as JSON carried by Python's parser, so NaN and
        # Infinity are reachable: int() raises on NaN, and neither may render as
        # a number. Every field must degrade to n/a individually.
        bad_meta = {"max_concurrency": float("nan"), "prefill_chunk_size": float("inf"),
                    "vocab_size": 154880.0, "max_top_logprobs": None}
        scr = FakeScr()
        hyperflare.draw(scr, {"t": 1000.0, "_error": None, "busy": False}, None,
                        [{"t": 1000.0}], time.time() - 60, "localhost", 8045, 2, "m",
                        rate_hist=deque(), model_meta=bad_meta)
        config = next(l for l in scr.buf if "Config:" in l)
        assert "max concurrency n/a" in config, config
        assert "prefill chunk n/a" in config, config
        assert "vocab 154.9K" in config, config
        assert "nan" not in config.lower() and "inf" not in config.lower(), config
        print("metadata: OK")

        # a partial first-response object renders per-field gaps, never
        # "samples 0/0 over 0s complete"
        scr = FakeScr()
        hyperflare.draw(scr, {"t": 1000.0, "_error": None, "busy": False,
                              "first_response": {}}, None, [{"t": 1000.0}],
                        time.time() - 60, "localhost", 8045, 2, "m", rate_hist=deque())
        fr_row = next(l for l in scr.buf if "First response" in l)
        assert "samples n/a/n/a over n/as" in fr_row, fr_row
        assert "n/a (not reported)" in fr_row, fr_row
        # an all-gap window keeps its maximum unknown
        all_gap = deque([(1000.0, None, None), (1002.0, None, None)])
        scr = FakeScr()
        hyperflare.draw(scr, {"t": 1002.0, "_error": None, "busy": False}, None,
                        [{"t": 1000.0}, {"t": 1002.0}], time.time() - 60, "localhost", 8045, 2,
                        "m", rate_hist=all_gap)
        assert any("PP 120s [—]" in l for l in scr.buf), scr.buf
        # a label family only reports the kinds it carries
        assert hyperflare._fmt_rate_map({"anchor": 2.0},
                                        order=("anchor", "endpoint", "message")) == "anchor 2", \
            hyperflare._fmt_rate_map({"anchor": 2.0}, order=("anchor", "endpoint", "message"))
        print("partial payloads: OK")

        state = {"start_time": time.time(), "prev": None, "history": deque(maxlen=15),
                 "rate_hist": deque(), "model_name": "glm-5.3-flash"}
        args = SimpleNamespace(host="localhost", port=8045, interval=2)
        for idx, (up, gen) in enumerate([(100.0, 1000.0), (104.0, 1200.0), (2.0, 5.0)]):  # last = restarted
            hyperflare.fetch_metrics_labeled = lambda h, p, keep_buckets=False, u=up, g=gen: (
                {"_error": None},
                {"flare_uptime_seconds": [({}, u)],
                 "flare_generated_tokens_total": [({}, g)],
                 "flare_prefill_tokens_total": [({}, g / 2)]},
                None)
            scr = FakeScr()
            hyperflare.tick(scr, args, state)
            time.sleep(0.2)
            line = next(l for l in scr.buf if "Decode TG (wall)" in l)
            assert "-" not in line, line      # em dash is fine, an ASCII minus is not
            if idx == 1:
                # a growing counter must produce a number, so a frame that always
                # prints an em dash cannot pass this loop
                token = line.split("Decode TG (wall):")[1].split("tok/s")[0].strip()
                scale = {"K": 1e3, "M": 1e6, "B": 1e9}.get(token[-1], 1)
                assert float(token.rstrip("KMB")) * scale > 0, line
        assert len(state["history"]) == 1, len(state["history"])   # window dropped at restart
        print("restart: OK")
    elif which == "dgpp":
        # live: two samples 3s apart against the engine, then render with deltas
        host = sys.argv[2] if len(sys.argv) > 2 else "localhost"
        port = int(sys.argv[3]) if len(sys.argv) > 3 else 8045
        cur = dgpp.sample(host, port)
        time.sleep(3)
        cur2 = dgpp.sample(host, port)
        render("dgpp live :%d" % port, lambda scr: dgpp.draw(
            scr, cur2, cur, [cur, cur2], time.time() - 60, host, port, 2, cur2.get("model"),
            rate_hist=None))
    elif which == "dgpp-fixture":
        # offline: the captured responses of a live DGPP 0.2.1 world (2 ranks,
        # qwen3.8-flash-next) through the real text and JSON parsers: only
        # common.http_get is replaced, so every parse path runs
        import copy
        from collections import deque
        import engines.common as _common
        _common.http_get = dgpp_server()
        cur = dgpp.sample("localhost", 8045)
        assert cur["_error"] is None, cur["_error"]
        assert cur["model"] == "qwen3.8-flash-next", cur["model"]
        assert cur["build"]["version"] == "0.2.1+g4c9e39f642b3", cur["build"]
        assert cur["build"]["world_size"] == "2" and cur["build"]["admission"] == "full", cur["build"]
        assert cur["generation_tokens_total"] == 10560.0, cur["generation_tokens_total"]
        assert cur["prompt_tokens_computed_total"] == 40340.0, cur["prompt_tokens_computed_total"]
        assert cur["kv_pool_blocks_in_use"] == 2095.0 and cur["kv_pool_blocks_total"] == 4096.0, cur
        assert cur["prefix_cache_blocks_pinned"] == 2926.0, cur["prefix_cache_blocks_pinned"]
        assert cur["engine_failed"] == 0.0 and cur["failed"] is False, cur["failed"]
        assert cur["busy"] is True, cur["busy"]                 # 3 running
        assert cur["finished"]["eos"] == 80.0 and cur["finished"]["length"] == 0.0, cur["finished"]
        assert cur["replays_by_slots"][3] == 1828.0 and len(cur["replays_by_slots"]) == 16, \
            cur["replays_by_slots"]
        assert cur["pos_attempts"] == {0: 5526.0} and cur["pos_accepts"] == {0: 4987.0}, cur
        assert cur["spec_decode_num_drafts_total"] == 5526.0, cur["spec_decode_num_drafts_total"]
        # the three unprefixed compat samples are skipped (same counts, no labels)
        assert dgpp._scalars({"spec_decode_num_drafts_total": [({}, 9.0)]}) == {}
        rank0 = cur["ranks"][0]
        assert rank0["collectives_total"] == 200667.0 and rank0["info"]["world_size"] == "2", rank0
        # TTFT: hit + miss share one bucket layout, so the union sums per bound
        all_b, all_n, all_s = cur["hist"]["ttft"]
        hit_b, hit_n, _ = cur["hist"]["ttft_hit"]
        miss_b, miss_n, _ = cur["hist"]["ttft_miss"]
        assert (hit_n, miss_n, all_n) == (39.0, 44.0, 83.0), (hit_n, miss_n, all_n)
        assert all(all_b[b] == hit_b[b] + miss_b[b] for b in all_b), all_b
        assert all_b[float("inf")] == all_n, all_b
        assert cur["hist"]["queue"][1] == 83.0 and cur["hist"]["step"][1] == 1936.0, cur["hist"]["queue"]
        # JSON extras
        assert cur["json"] is True and cur["prefill_reqs"] == [], cur["prefill_reqs"]
        assert cur["nvme"]["enabled"] is False, cur["nvme"]
        assert cur["pc"]["min_tokens"] == 1024 and cur["pc"]["head_cuts"] is True, cur["pc"]
        assert cur["admission"]["prefill_budget_automatic"] is True, cur["admission"]
        print("parse: OK")

        # a second sample 2 s later with known deltas, so every window figure is
        # a checkable number: 100 tok in 1.5 s of decode over 25 passes
        later = copy.deepcopy(cur)
        later["t"] = cur["t"] + 2.0
        for key, d in (("generation_tokens_total", 100.0), ("decode_step_seconds_total", 1.5),
                       ("decode_steps_total", 25.0), ("decode_rows_total", 50.0),
                       ("prompt_tokens_computed_total", 2000.0), ("prompt_tokens_total", 8000.0),
                       ("prompt_tokens_cached_total", 6000.0), ("prefill_seconds_total", 0.5),
                       ("mixed_seconds_total", 0.2), ("mixed_steps_total", 5.0),
                       ("spec_decode_num_draft_tokens_total", 50.0),
                       ("spec_decode_num_accepted_tokens_total", 40.0),
                       ("decode_batch_rows_total", 100.0), ("decode_batch_padded_rows_total", 10.0)):
            later[key] += d
        later["pos_attempts"] = {0: 5526.0 + 50.0}
        later["pos_accepts"] = {0: 4987.0 + 40.0}
        later["ranks"][0]["decode_step_seconds_total"] += 1.5
        later["ranks"][0]["decode_steps_total"] += 25.0
        later["prefill_reqs"] = [{"id": "chatcmpl-x", "slot": 1.0, "prompt_tokens": 282582.0,
                                  "processed_tokens": 165888.0, "cached_tokens": 0.0,
                                  "computed_tokens": 165888.0, "remaining_tokens": 116694.0,
                                  "elapsed_ms": 360000.0}]
        scr = render("dgpp fixture (captured world + a 2 s window)", lambda s: dgpp.draw(
            s, later, cur, [cur, later], time.time() - 60, "localhost", 8045, 2, later["model"],
            rate_hist=None))
        # draw_row clips at the frame width, so a clipped row ends exactly at the
        # right edge; in-box rows draw no right border and never reach it whole
        clipped = [l for l in scr.buf if l.startswith("│") and len(l) >= scr.w]
        assert not clipped, clipped
        tg = row(scr, "Decode TG (wall):")
        assert speed(tg, "Decode TG (wall):") == 50.0, tg              # 100 tok / 2 s
        assert "pace 15.0 ms/tok · 60.0 ms/step" in tg, tg              # 1500 ms / 100, / 25
        pp = row(scr, "Prefill PP (wall):")
        assert speed(pp, "Prefill PP (wall):") == 1000.0, pp            # 2000 tok / 2 s
        assert "engine 4.0K tok/s · 0.25 ms/tok" in pp, pp               # 2000 / 0.5 s
        share = row(scr, "Engine time (window):")
        assert "decode 75% · prefill 25% of wall" in share and "mixed 10%" in share, share
        mtp = row(scr, "MTP acceptance:")
        assert "window 80.0%" in mtp and "lifetime 90.2%" in mtp, mtp   # 40/50, 4987/5526
        assert "p1 90.2% [80.0%]" in row(scr, "By position:"), row(scr, "By position:")
        assert "window 2.00" in row(scr, "Yield ≈:"), row(scr, "Yield ≈:")   # 100 / 50 rows
        batch = row(scr, "Batch (window):")
        assert "2.00 req/pass" in batch and "padded rows 10.0%" in batch, batch
        assert "mixed 20.0% of passes" in batch, batch                  # 5 / 25
        assert "window 75.0%" in row(scr, "Prompt tokens cached:"), row(scr, "Prompt tokens cached:")
        blocks = row(scr, "Blocks:")
        assert "2,095 / 4,096 in use" in blocks, blocks   # pinned (2,926) is never subtracted
        assert "51.1%" in row(scr, "KV blocks in use:"), row(scr, "KV blocks in use:")
        assert "2,926 blocks" in row(scr, "Entries pin:"), row(scr, "Entries pin:")
        assert "58.7%" in row(scr, "slot 1 165.9K/282.6K"), row(scr, "slot 1")
        assert "(n=83)" in row(scr, "TTFT (door→1st tok):"), row(scr, "TTFT (door")
        assert "hit avg 464ms" in row(scr, "by prefix cache:"), row(scr, "by prefix cache:")
        # requests_total is counted before the shed check: never "admitted"
        assert "83 reached admission (shed included)" in row(scr, "Requests:"), row(scr, "Requests:")
        assert "eos 80  others 0" in row(scr, "Finished choices:"), row(scr, "Finished choices:")
        assert "wait 0.14ms" in row(scr, "Preparation:"), row(scr, "Preparation:")
        assert "computed 92.7% of available, 22.4% of budget" in row(scr, "Prefill chunks:"), \
            row(scr, "Prefill chunks:")                                  # 40340/43500, /179788
        assert "step 60.0 ms (lifetime 73.4)" in row(scr, "rank 0:"), row(scr, "rank 0:")  # 143.99 s / 1,961
        assert "age 56ms" in row(scr, "rank 0:"), row(scr, "rank 0:")
        peer = next(l for l in scr.buf if "1 peer rank(s)" in l)
        assert "if configured" in peer, peer       # listeners are off by default
        assert any("floor 1,024 tok · head cuts on · partial hits on" in l for l in scr.buf), scr.buf
        assert row(scr, "NVMe tier:").split(":", 1)[1].strip() == "off", row(scr, "NVMe tier:")
        print("window: OK")

        # worst-case widths: a long-running engine's counters (6+ digits),
        # depth-8 MTP, every finish reason, all 16 graph buckets, an enabled
        # NVMe tier and four prefills. Rows must wrap, never clip.
        wide = copy.deepcopy(later)
        gauges = ("kv_pool_blocks_total", "dgpp_rank_kv_pool_blocks_total")
        for key, value in list(wide.items()):
            if isinstance(value, float) and key.endswith(("_total", "_count", "_sum")) and key not in gauges:
                wide[key] = value * 1234.567 + 123456.0
        wide["spec_decode_depth"] = 8.0
        wide["pos_attempts"] = {p: 9.87654e6 - p * 1e5 for p in range(8)}
        wide["pos_accepts"] = {p: 7.65432e6 - p * 6e5 for p in range(8)}
        wide["finished"] = {"eos": 123456.0, "stop": 12345.0, "length": 23456.0, "cancelled": 3456.0,
                            "pool_exhausted": 4567.0, "none": 5678.0}
        wide["replays_by_slots"] = {s: 123456.0 + s for s in range(1, 17)}
        wide["nvme"] = {"enabled": True, "pages_total": 9876543, "pages_used": 8765432,
                        "bytes_total": 9.8e12, "bytes_used": 8.7e12, "entries": 123456, "spills": 234567,
                        "spilled": 234000, "spill_failed": 12345, "spill_skipped": 23456,
                        "restores": 345678, "restored": 345000, "restore_failed": 12345,
                        "tokens_restored": 9.87e9, "evictions": 123456, "pending": 1234,
                        "worker_pending": 1234, "bytes_written": 9.8e12, "bytes_read": 8.7e12,
                        "failures": 12345, "spill_ms_avg": 123.4, "restore_ms_avg": 234.5}
        wide["prefill_reqs"] = [{"id": f"r{i}", "slot": float(i + 10), "prompt_tokens": 987654.0,
                                 "processed_tokens": 876543.0, "cached_tokens": 765432.0,
                                 "computed_tokens": 111111.0, "remaining_tokens": 111111.0,
                                 "elapsed_ms": 360000.0} for i in range(4)]
        wide["ranks"] = {r: dict(wide["ranks"][0], collectives_total=9.87e9, prefill_seconds_total=123456.7)
                         for r in range(2)}
        wide["build"] = dict(wide["build"], world_size="4")
        scr = FakeScr()
        dgpp.draw(scr, wide, None, [wide], time.time() - 60, "localhost", 8045, 2, wide["model"],
                  rate_hist=deque([(wide["t"] - 2, 1.0, 2.0), (wide["t"], 3.0, 4.0)]))
        clipped = [l for l in scr.buf if l.startswith("│") and len(l) >= scr.w]
        assert not clipped, clipped
        assert any("p8 " in l for l in scr.buf), scr.buf              # all positions shown
        assert any("16:123.5K" in l for l in scr.buf), scr.buf        # all buckets shown
        assert any("none 5.7K" in l for l in scr.buf), scr.buf        # every finish reason shown
        print("wide frame: OK")

        # the earlier capture (glm-5.3-flash on the same port) parses as well
        _common.http_get = dgpp_server("dgpp-prometheus-1.txt", "dgpp-metrics-1.json")
        old = dgpp.sample("localhost", 8045)
        assert old["model"] == "glm-5.3-flash" and old["kv_pool_blocks_total"] == 3584.0, old["model"]
        assert old["requests_total"] == 106.0, old["requests_total"]
        print("second capture: OK")
    elif which == "dgpp-robust":
        from collections import deque
        from types import SimpleNamespace
        import engines.common as _common
        import engines as _engines

        def prom(**values):
            """A fetch_metrics_labeled stub: every value labelled like DGPP's."""
            series = {"dgpp_" + k: [({"model_name": "m"}, v)] for k, v in values.items()}
            return lambda h, p, keep_buckets=False, path="/metrics", s=series: ({"_error": None}, s, "m")

        real_prom, real_json, real_health = dgpp.fetch_metrics_labeled, dgpp.fetch_json, dgpp._health

        # (1) NaN/Infinity gauges are not measurements: no rate, no bar, no 0
        dgpp.fetch_metrics_labeled = prom(num_requests_running=float("nan"),
                                          num_requests_waiting=float("inf"),
                                          kv_pool_blocks_total=-float("inf"),
                                          generation_tokens_total=5.0)
        dgpp.fetch_json = lambda h, p, path: None
        cur = dgpp.sample("localhost", 8045)
        assert "num_requests_running" not in cur and "kv_pool_blocks_total" not in cur, cur
        assert cur["busy"] is None and cur["json"] is False, cur
        scr = FakeScr()
        dgpp.draw(scr, cur, None, [cur], time.time() - 60, "localhost", 8045, 2, "m", rate_hist=deque())
        status = row(scr, "Status:")
        assert "n/a (occupancy gauges incomplete)" in status, status
        # no engine_failed evidence anywhere: the status must not claim OK
        assert "engine_failed not reported" in status and "OK" not in status, status
        assert "n/a (engine reports no usable pool gauges)" in row(scr, "KV blocks:"), row(scr, "KV blocks:")
        assert "running n/a/n/a" in row(scr, "Slots:"), row(scr, "Slots:")
        # (2) no JSON form: the JSON-only rows state the gap
        assert "n/a (JSON /metrics unavailable)" in row(scr, "Prefill:"), row(scr, "Prefill:")
        assert "n/a (JSON /metrics unavailable)" in row(scr, "NVMe tier:"), row(scr, "NVMe tier:")
        # format_num(inf) renders "infB" and nan "nan": neither may appear
        import re
        leaked = [l for l in scr.buf if re.search(r"\b(nan|inf)", l.lower())]
        assert not leaked, leaked
        print("nan/inf + no JSON: OK")

        # (2b) a 0-block pool: the engine's kv_cache_usage_perc is a placeholder
        # 0.0 there, so the bar must not show 0.0%
        dgpp.fetch_metrics_labeled = prom(kv_pool_blocks_total=0.0, kv_pool_blocks_in_use=0.0,
                                          kv_cache_usage_perc=0.0, engine_failed=0.0)
        empty_pool = dgpp.sample("localhost", 8045)
        scr = FakeScr()
        dgpp.draw(scr, empty_pool, None, [empty_pool], time.time() - 60, "localhost", 8045, 2, "m",
                  rate_hist=deque())
        assert "n/a (pool reports 0 blocks)" in row(scr, "KV blocks:"), row(scr, "KV blocks:")
        assert not any("KV blocks in use" in l for l in scr.buf), scr.buf
        print("empty pool: OK")

        # (3) busy has three branches; each one pinned
        for values, expected, label in (
                ({"num_requests_running": 2.0}, True, "BUSY"),
                ({"num_requests_running": 0.0}, None, "n/a (occupancy gauges incomplete)"),
                ({"num_requests_running": 0.0, "num_requests_waiting": 0.0,
                  "num_requests_prefilling": 0.0}, False, "IDLE")):
            dgpp.fetch_metrics_labeled = prom(engine_failed=0.0, **values)
            sampled = dgpp.sample("localhost", 8045)
            assert sampled["busy"] is expected, (values, sampled["busy"])
            scr = FakeScr()
            dgpp.draw(scr, sampled, None, [sampled], time.time() - 60, "localhost", 8045, 2, "m",
                      rate_hist=deque())
            assert f"Status: OK ({label})" in row(scr, "Status:"), row(scr, "Status:")
        print("busy branches: OK")

        # (4) a failed engine: the status names the /health failure reason
        dgpp.fetch_metrics_labeled = prom(engine_failed=1.0, num_requests_running=0.0)
        dgpp._health = lambda h, p: {"status": "failed", "model": "m", "error": "rank 1 lost"}
        failed = dgpp.sample("localhost", 8045)
        assert failed["failed"] is True and failed["failure"] == "rank 1 lost", failed
        scr = FakeScr()
        dgpp.draw(scr, failed, None, [failed], time.time() - 60, "localhost", 8045, 2, "m", rate_hist=deque())
        assert "FAILED  rank 1 lost" in row(scr, "Status:"), row(scr, "Status:")
        dgpp._health = lambda h, p: None                 # reason unavailable: say what is known
        scr = FakeScr()
        dgpp.draw(scr, dgpp.sample("localhost", 8045), None, [failed], time.time() - 60,
                  "localhost", 8045, 2, "m", rate_hist=deque())
        assert "FAILED  dgpp_engine_failed = 1" in row(scr, "Status:"), row(scr, "Status:")
        # the JSON fallback: no dgpp_engine_failed gauge, service.engine_failed true
        dgpp.fetch_metrics_labeled = prom(num_requests_running=0.0)
        dgpp.fetch_json = lambda h, p, path: {"scheduler": {}, "service": {"engine_failed": True}}
        dgpp._health = lambda h, p: {"status": "failed", "error": "journal divergence at tick 9"}
        via_json = dgpp.sample("localhost", 8045)
        assert via_json["failed"] is True and via_json["failure"] == "journal divergence at tick 9", via_json
        dgpp.fetch_json = lambda h, p, path: {"scheduler": {}, "service": {"engine_failed": False}}
        assert dgpp.sample("localhost", 8045)["failed"] is False
        dgpp.fetch_json = lambda h, p, path: None
        dgpp._health = real_health
        print("engine failure: OK")

        # (5) real _health(): a 503 body still yields the reason (urllib raises)
        import io
        import urllib.error
        import urllib.request
        real_urlopen = urllib.request.urlopen

        def urlopen_503(url, timeout=5):
            raise urllib.error.HTTPError(url, 503, "Service Unavailable", {},
                                         io.BytesIO(b'{"status":"failed","model":"m","error":"bus watchdog"}'))
        urllib.request.urlopen = urlopen_503
        assert dgpp._health("localhost", 8045)["error"] == "bus watchdog"
        urllib.request.urlopen = real_urlopen
        # _health goes through common.http_get, so the fixture server answers it
        _common.http_get = dgpp_server()
        assert dgpp._health("localhost", 8045) == {"status": "ok", "model": "qwen3.8-flash-next"}
        print("503 health body: OK")

        # (6) a server without the text route, while JSON answers: the DOWN
        # line names the missing route instead of a bare 404
        def http_404(url, timeout=5):
            if url.endswith("/metrics/prometheus"):
                raise urllib.error.HTTPError(url, 404, "Not Found", {}, io.BytesIO(b""))
            return dgpp_server()(url, timeout)
        dgpp.fetch_metrics_labeled, dgpp.fetch_json = real_prom, real_json
        _common.http_get = http_404
        down = dgpp.sample("localhost", 8045)
        assert "needs the Prometheus route" in down["_error"], down["_error"]
        _common.http_get = dgpp_server(prom=None, js=None, health=None)
        assert "connection reset" in dgpp.sample("localhost", 8045)["_error"]
        print("missing routes: OK")

        # (7) a restart onto another model (the two captures, glm then qwen, on
        # one port): the window is dropped and the header follows the model;
        # the next sample of the new lifetime yields a positive rate
        state = {"start_time": time.time(), "prev": None, "history": deque(maxlen=15),
                 "rate_hist": deque(), "model_name": None}
        args = SimpleNamespace(host="localhost", port=8045, interval=2)
        _common.http_get = dgpp_server("dgpp-prometheus-1.txt", "dgpp-metrics-1.json")
        scr = FakeScr()
        dgpp.tick(scr, args, state)
        assert state["model_name"] == "glm-5.3-flash" and len(state["history"]) == 1, state["model_name"]
        time.sleep(0.2)
        _common.http_get = dgpp_server()
        scr = FakeScr()
        dgpp.tick(scr, args, state)
        assert state["model_name"] == "qwen3.8-flash-next", state["model_name"]
        assert len(state["history"]) == 1, len(state["history"])          # window dropped
        tg = row(scr, "Decode TG (wall):")
        assert "-" not in tg.split(":", 1)[1], tg                         # no negative rate
        assert "Model: qwen3.8-flash-next" in scr.buf[2], scr.buf[2]
        with open(os.path.join(FIXTURES, "dgpp-prometheus.txt")) as f:
            grown = f.read().replace("dgpp_generation_tokens_total{model_name=\"qwen3.8-flash-next\"} 10560",
                                     "dgpp_generation_tokens_total{model_name=\"qwen3.8-flash-next\"} 10660")
        assert "10660" in grown
        time.sleep(0.2)
        _common.http_get = dgpp_server(prom=grown)
        scr = FakeScr()
        dgpp.tick(scr, args, state)
        assert len(state["history"]) == 2, len(state["history"])
        assert speed(row(scr, "Decode TG (wall):"), "Decode TG (wall):") > 0, row(scr, "Decode TG")
        print("restart onto another model: OK")

        # (8) the same model, counters reset: also a restart
        state = {"start_time": time.time(), "prev": None, "history": deque(maxlen=15),
                 "rate_hist": deque(), "model_name": None}
        for gen in (1000.0, 1200.0, 5.0):
            dgpp.fetch_metrics_labeled = prom(generation_tokens_total=gen, requests_total=gen / 10)
            dgpp.fetch_json = lambda h, p, path: None
            scr = FakeScr()
            dgpp.tick(scr, args, state)
            assert "-" not in row(scr, "Decode TG (wall):").split(":", 1)[1], row(scr, "Decode TG")
            time.sleep(0.2)
        assert len(state["history"]) == 1, len(state["history"])
        print("counter reset: OK")

        # (8b) a new build on the same model with counters that happen to be
        # higher: only git_sha tells the lifetimes apart
        prev_s = {"t": 1.0, "model": "m", "build": {"git_sha": "aaa"}, "generation_tokens_total": 10.0}
        same = {"t": 3.0, "model": "m", "build": {"git_sha": "aaa"}, "generation_tokens_total": 20.0}
        other = {"t": 3.0, "model": "m", "build": {"git_sha": "bbb"}, "generation_tokens_total": 20.0}
        assert not dgpp._restarted(prev_s, same) and dgpp._restarted(prev_s, other)
        print("git_sha restart: OK")

        # (8c) no model_name label (e.g. a stripped exposition): the header
        # falls back to /health once, not on every tick
        probes = []
        dgpp.fetch_metrics_labeled = lambda h, p, keep_buckets=False, path="/metrics": (
            {"_error": None}, {"dgpp_generation_tokens_total": [({}, 1.0)]}, None)
        dgpp._health = lambda h, p: probes.append(1) or {"status": "ok", "model": "from-health"}
        state = {"start_time": time.time(), "prev": None, "history": deque(maxlen=15),
                 "rate_hist": deque(), "model_name": None}
        for _ in range(3):
            scr = FakeScr()
            dgpp.tick(scr, args, state)
        assert state["model_name"] == "from-health" and len(probes) == 1, (state["model_name"], probes)
        assert "Model: from-health" in scr.buf[2], scr.buf[2]
        dgpp._health = real_health
        print("health model fallback: OK")

        # (8d) a peer listener: only dgpp_rank_* families (labelled rank="1")
        # and no JSON form; the frame draws with gaps and its rank row
        dgpp.fetch_metrics_labeled = lambda h, p, keep_buckets=False, path="/metrics": (
            {"_error": None},
            {"dgpp_rank_decode_steps_total": [({"rank": "1"}, 100.0)],
             "dgpp_rank_decode_step_seconds_total": [({"rank": "1"}, 7.0)],
             "dgpp_rank_ticks_total": [({"rank": "1"}, 120.0)],
             "dgpp_rank_snapshot_age_seconds": [({"rank": "1"}, 0.5)]}, None)
        dgpp.fetch_json = lambda h, p, path: None
        peer = dgpp.sample("localhost", 29972)
        assert peer["failed"] is None and peer["ranks"][1]["ticks_total"] == 120.0, peer
        scr = FakeScr()
        dgpp.draw(scr, peer, None, [peer], time.time() - 60, "localhost", 29972, 2, None, rate_hist=deque())
        assert "engine_failed not reported" in row(scr, "Status:"), row(scr, "Status:")
        assert "lifetime 70.0" in row(scr, "rank 1:"), row(scr, "rank 1:")      # 7 s / 100 steps
        print("peer listener: OK")

        # (9) counters that vanish, then reappear: gaps, no KeyError, no spike
        state = {"start_time": time.time(), "prev": None, "history": deque(maxlen=15),
                 "rate_hist": deque(), "model_name": "m"}
        rows = []
        for values in ({"generation_tokens_total": 100.0}, {}, {"generation_tokens_total": 300.0},
                       {"generation_tokens_total": 500.0}):
            dgpp.fetch_metrics_labeled = prom(**values)
            scr = FakeScr()
            dgpp.tick(scr, args, state)
            rows.append(row(scr, "Decode TG (wall):"))
            time.sleep(0.2)
        assert "— tok/s" in rows[1] and "— tok/s" in rows[2], rows       # unknown endpoint
        assert speed(rows[3], "Decode TG (wall):") > 0, rows[3]
        print("vanished counters: OK")

        # (9b) a stale scheduler snapshot (a long synchronous prefill holds the
        # counters 8 s old): the next fresh sample carries 10 s of work, so the
        # rate divides by the counters' own interval, not the 2 s poll gap
        stale = {"t": 1000.0, "_error": None, "scheduler_snapshot_age_seconds": 8.0,
                 "generation_tokens_total": 0.0, "decode_step_seconds_total": 0.0}
        fresh = {"t": 1002.0, "_error": None, "scheduler_snapshot_age_seconds": 0.0,
                 "generation_tokens_total": 1000.0, "decode_step_seconds_total": 10.0}
        scr = FakeScr()
        dgpp.draw(scr, fresh, stale, [stale, fresh], time.time() - 60, "localhost", 8045, 2, "m",
                  rate_hist=deque())
        assert speed(row(scr, "Decode TG (wall):"), "Decode TG (wall):") == 100.0, row(scr, "Decode TG")
        assert "decode 100%" in row(scr, "Engine time (window):"), row(scr, "Engine time")
        # the reverse: the newer snapshot went stale 30 ms into a 2 s gap, so 3
        # tokens span 0.03 s of counters; that must be a gap, not 100 tok/s
        fresh = {"t": 1000.0, "_error": None, "scheduler_snapshot_age_seconds": 0.01,
                 "generation_tokens_total": 100.0}
        stalled = {"t": 1002.0, "_error": None, "scheduler_snapshot_age_seconds": 1.98,
                   "generation_tokens_total": 103.0}
        scr = FakeScr()
        dgpp.draw(scr, stalled, fresh, [fresh, stalled], time.time() - 60, "localhost", 8045, 2, "m",
                  rate_hist=deque())
        assert "— tok/s" in row(scr, "Decode TG (wall):"), row(scr, "Decode TG")
        # one snapshot seen twice during a stall, with +/- 5 ms of poll jitter:
        # both read as a gap instead of flickering between 0.0 and a gap
        for age in (2.005, 1.995):
            again = {"t": 1002.0, "_error": None, "scheduler_snapshot_age_seconds": age,
                     "generation_tokens_total": 100.0}
            base = {"t": 1000.0, "_error": None, "scheduler_snapshot_age_seconds": 0.0,
                    "generation_tokens_total": 100.0}
            scr = FakeScr()
            dgpp.draw(scr, again, base, [base, again], time.time() - 60, "localhost", 8045, 2, "m",
                      rate_hist=deque())
            assert "— tok/s" in row(scr, "Decode TG (wall):"), (age, row(scr, "Decode TG"))
        print("stale snapshot: OK")

        # a per-position counter that went backwards inside the window (an
        # undetected restart) yields a gap, never a negative percentage
        # (attempts already past their old value, accepts still below theirs:
        # a positive denominator, so only the guard stops -395.0%)
        back_a = {"t": 1000.0, "_error": None, "pos_attempts": {0: 500.0}, "pos_accepts": {0: 400.0}}
        back_b = {"t": 1002.0, "_error": None, "pos_attempts": {0: 600.0}, "pos_accepts": {0: 5.0}}
        scr = FakeScr()
        dgpp.draw(scr, back_b, back_a, [back_a, back_b], time.time() - 60, "localhost", 8045, 2, "m",
                  rate_hist=deque())
        assert "p1 0.8% [—]" in row(scr, "By position:"), row(scr, "By position:")   # 5 / 600
        # sub-millisecond averages keep two decimals instead of reading as 0ms
        assert dgpp._hist_txt(({}, 10.0, 0.004)).startswith("avg 0.40ms"), dgpp._hist_txt(({}, 10.0, 0.004))
        print("window guards: OK")

        # (10) histogram guards: a layout mismatch between label sets, a
        # duplicate bound and a non-numeric bound make the histogram unusable
        series = {"dgpp_time_to_first_token_seconds_bucket": [
            ({"prefix_cache": "hit", "le": "1"}, 1.0), ({"prefix_cache": "hit", "le": "+Inf"}, 2.0),
            ({"prefix_cache": "miss", "le": "2"}, 1.0), ({"prefix_cache": "miss", "le": "+Inf"}, 3.0)],
            "dgpp_time_to_first_token_seconds_count": [({"prefix_cache": "hit"}, 2.0),
                                                        ({"prefix_cache": "miss"}, 3.0)]}
        assert dgpp._hist(series, "time_to_first_token_seconds", {}, True) == ({}, None, None)
        assert dgpp._hist(series, "time_to_first_token_seconds", {"prefix_cache": "hit"}, False)[1] == 2.0
        dup = {"dgpp_x_bucket": [({"le": "1"}, 1.0), ({"le": "1"}, 2.0)]}
        assert dgpp._hist(dup, "x", {}, False) == ({}, None, None)
        bad = {"dgpp_x_bucket": [({"le": "NaN"}, 1.0), ({"le": "+Inf"}, 2.0)], "dgpp_x_count": [({}, 2.0)]}
        assert dgpp._hist(bad, "x", {}, False) == ({float("inf"): 2.0}, 2.0, None)
        assert dgpp._hist_txt(({}, None, None)) == "n/a (not reported)"
        assert dgpp._hist_txt(({}, 0.0, 0.0)).startswith("avg —  p50 —"), dgpp._hist_txt(({}, 0.0, 0.0))
        print("histogram guards: OK")

        # (11) live prefill progress and an enabled NVMe tier render with values
        dgpp.fetch_metrics_labeled = prom(num_requests_running=1.0, num_requests_waiting=0.0,
                                          num_requests_prefilling=1.0)
        snap = {"scheduler": {}, "service": {"admission": {}},
                "prefill": {"requests": [{"id": "a", "slot": 0, "prompt_tokens": 1000,
                                          "processed_tokens": 250, "cached_tokens": 100,
                                          "computed_tokens": 150, "remaining_tokens": 750,
                                          "elapsed_ms": 1500},
                                         {"id": "b", "slot": 1, "prompt_tokens": float("nan"),
                                          "processed_tokens": 10, "elapsed_ms": 10}]},
                "nvme_cache": {"enabled": True, "pages_total": 200, "pages_used": 50,
                               "bytes_total": 2e11, "bytes_used": 5e10, "entries": 4, "spills": 6,
                               "spilled": 5, "spill_failed": 0, "spill_skipped": 1, "restores": 3,
                               "restored": 2, "restore_failed": 1, "tokens_restored": 9000,
                               "evictions": 0, "pending": 0, "worker_pending": 1,
                               "bytes_written": 3e9, "bytes_read": 1e9, "failures": 1,
                               "spill_ms_avg": 41.5, "restore_ms_avg": 12.4}}
        dgpp.fetch_json = lambda h, p, path: snap
        live = dgpp.sample("localhost", 8045)
        scr = FakeScr()
        dgpp.draw(scr, live, None, [live], time.time() - 60, "localhost", 8045, 2, "m", rate_hist=deque())
        bar = row(scr, "slot 0 250/1.0K")
        assert "25.0%" in bar and "100 cached, 750 left, 1.50s" in bar, bar
        assert "n/a (prompt size not reported)" in row(scr, "slot 1 10/n/a"), row(scr, "slot 1")
        pages = row(scr, "NVMe pages used:")
        assert "25.0%" in pages and "50.0GB / 200.0GB · 4 entries" in pages, pages
        spills = row(scr, "NVMe spills:")
        assert "5/6 committed (failed 0, skipped 1)" in spills, spills
        restores = row(scr, "NVMe restores:")
        assert "2/3 committed (failed 1) · 9.0K tok restored" in restores, restores
        assert "ops pending 0 / worker 1" in restores, restores
        assert "avg spill 41.5 / restore 12.4 ms" in row(scr, "NVMe I/O (rank 0):"), row(scr, "NVMe I/O")
        clipped = [l for l in scr.buf if l.startswith("│") and len(l) >= scr.w]
        assert not clipped, clipped
        # an enabled tier with no ops yet: the engine's avg() emits 0.0 for a
        # zero op count, which must read as a gap, not as a 0.0 ms measurement
        snap["nvme_cache"].update(spill_ms_avg=0.0, restore_ms_avg=0.0)
        scr = FakeScr()
        dgpp.draw(scr, dgpp.sample("localhost", 8045), None, [live], time.time() - 60, "localhost", 8045, 2,
                  "m", rate_hist=deque())
        assert "avg spill n/a / restore n/a ms" in row(scr, "NVMe I/O (rank 0):"), row(scr, "NVMe I/O")
        print("prefill progress + NVMe: OK")

        # (12) auto-detection, through common.http_get so detect_backend's own
        # fetches run: rank 0 (JSON /metrics), a peer listener (dgpp_rank_*
        # text on /metrics), and engines checked earlier keep their result
        dgpp.fetch_metrics_labeled, dgpp.fetch_json = real_prom, real_json
        _common.http_get = dgpp_server()
        assert _engines.detect_backend("localhost", 8045) == "dgpp"
        _common.http_get = dgpp_server(prom=None, health='{"status":"ok","rank":1}',
                                       js='dgpp_rank_decode_steps_total{rank="1"} 5\n')
        assert _engines.detect_backend("localhost", 8045) == "dgpp"
        _common.http_get = dgpp_server(prom=None, health='{"status":"ok"}', js="flare_uptime_seconds 1\n")
        assert _engines.detect_backend("localhost", 8045) == "hyperflare"
        _common.http_get = dgpp_server(prom=None, health='{"status":"ok"}', js='{"status":"ok"}')
        assert _engines.detect_backend("localhost", 8045) is None    # JSON without DGPP sections
        print("detection: OK")
    elif which == "velogb10":
        # live: two samples 2s apart against the engine, then render with deltas
        host = sys.argv[2] if len(sys.argv) > 2 else "localhost"
        port = int(sys.argv[3]) if len(sys.argv) > 3 else 9000
        cur = velogb10.sample(host, port)
        time.sleep(2)
        cur2 = velogb10.sample(host, port)
        model, ctx = velogb10._model_card(host, port)
        render("velogb10 live :%d" % port, lambda scr: velogb10.draw(
            scr, cur2, cur, [cur, cur2], time.time() - 60, host, port, 2, model,
            rate_hist=None, ctx_len=ctx))
    elif which == "velogb10-fixture":
        # offline: captured responses of a live veloGB10 0.8.1 (TP=2, 3 lanes,
        # qwen3.8-flash-next, EXL3) through the real text and JSON parsers;
        # only common.http_get is replaced. busy / busy-2s / busy-38s are
        # /metrics 2.0 s and 38.1 s apart under an agent load (3 lanes busy);
        # idle is the server after its first 2 requests; the /health body was
        # taken later (uptime 449 s), when the load had ended.
        import copy
        from collections import deque
        import engines.common as _common
        _common.http_get = velogb10_server("velogb10-metrics-busy.txt")
        a = velogb10.sample("localhost", 9000)
        assert a["_error"] is None, a["_error"]
        assert a["build"]["version"] == "0.8.1" and a["build"]["commit"].startswith("05530eb"), a["build"]
        assert a["uptime_seconds"] == 180.3 and a["max_batch"] == 3.0, a["uptime_seconds"]
        assert a["requests_running"] == 3.0 and a["requests_waiting"] == 0.0 and a["busy"] is True, a
        assert a["generation_tokens_total"] == 15124.0 and a["prompt_tokens_total"] == 116573.0, a
        assert a["kv_positions_capacity"] == 393216.0 and a["kv_positions_used"] == 4090.0, a
        assert {k: v["used"] for k, v in a["lanes"].items()} == {0: 743.0, 1: 2404.0, 2: 943.0}, a["lanes"]
        assert all(v["capacity"] == 131072.0 for v in a["lanes"].values()), a["lanes"]
        assert a["kv_bytes"] == {"trunk_kv": 2566933632.0, "indexer_keys": 1509958656.0,
                                 "draft_head": 553652160.0}, a["kv_bytes"]
        assert a["lane_rounds"] == {"packed": 1370.0, "serial": 1429.0, "shared_plain": 121.0}, a
        assert a["lane_pack_active"] == (1.0, ""), a["lane_pack_active"]
        assert sum(a["finish"].values()) == 71.0 and set(a["finish"]) == set(velogb10.FINISH_ORDER), a
        ttft_b, ttft_n, ttft_s = a["hist"]["ttft"]
        assert ttft_n == 71.0 and ttft_b[float("inf")] == 71.0 and len(ttft_b) == 13, a["hist"]["ttft"]
        assert a["hist"]["decode_tps"][1:] == (71.0, 2742.699207), a["hist"]["decode_tps"]
        assert a["health"] == "ok" and a["tel"]["tp_width"] == 2 and a["tel"]["step_samples"] == 256, a["tel"]
        # the unprefixed exl3_df2_* families are not velogb10_ scalars (the
        # velogb10_exl3_* ones are, as exl3_* once the prefix is stripped)
        assert not any(k.startswith("exl3_df2_") for k in a), [k for k in a if k.startswith("exl3_df2_")]
        assert a["exl3_sel_tc_state"] is not None, a.get("exl3_sel_tc_state")
        assert velogb10._model_card("localhost", 9000) == ("qwen3.8-flash-next", 131072.0)
        print("parse: OK")

        # live pair, 2.0 s apart: KV growth = (802-743)+(2491-2404)+(1074-943) = 277
        _common.http_get = velogb10_server("velogb10-metrics-busy-2s.txt")
        b = velogb10.sample("localhost", 9000)
        b["t"] = a["t"] + 2.0
        assert velogb10._kv_growth(a, b) == (277.0, 3, 0), velogb10._kv_growth(a, b)
        charts = deque([(a["t"], None, None, None)])         # one earlier point: the charts draw
        scr = render("velogb10 fixture (busy, a 2 s window)", lambda s: velogb10.draw(
            s, b, a, [a, b], time.time() - 60, "localhost", 9000, 2, "qwen3.8-flash-next",
            rate_hist=charts, ctx_len=131072.0))
        # one request finished in the 2 s: the per-request charts plot its
        # decode rate (38.234207) and its prompt/TTFT rate (1849.593041)
        assert all(abs(u - v) < 1e-6 for u, v in zip(charts[-1][1:], (138.5, 38.234207, 1849.593041))), charts
        kv_c, tg_c, pp_c = row(scr, "KV growth 120s"), row(scr, "TG/req 120s"), row(scr, "Prompt/TTFT 120s")
        assert "[138.5]:" in kv_c and "[·█]" in kv_c, kv_c
        assert "[38.2]:" in tg_c and "[·█]" in tg_c, tg_c
        assert "[1.8K]:" in pp_c and "[·█]" in pp_c, pp_c
        assert kv_c.index("[·") == tg_c.index("[·") == pp_c.index("[·"), (kv_c, tg_c, pp_c)  # aligned
        clipped = [l for l in scr.buf if l.startswith("│") and len(l) >= scr.w]
        assert not clipped, clipped
        kv = row(scr, "KV growth (live):")
        assert "138.5 pos/s   avg 138.5" in kv, kv                       # 277 / 2 s
        fin = row(scr, "Finished (window):")
        assert "gen 108.5 tok/s" in fin and "prompt 405.5 tok/s (0% cached)" in fin, fin  # 217, 811 / 2 s
        per = row(scr, "Per request (window):")
        assert "decode avg 38.2 tok/s (n=1)" in per, per                # 38.234207 / 1
        assert "prompt/TTFT avg 1.8K tok/s (n=1)" in per, per
        assert any("(cached prompt and queue included)" in l for l in scr.buf), scr.buf
        # the intended limit: this busy frame fits 60 rows at 100 columns (it uses
        # 58 now; a row that starts to wrap uses one of the 2 spare rows)
        assert len(scr.buf) <= 60, len(scr.buf)
        assert "7.5 rounds/s" in row(scr, "Scheduler:"), row(scr, "Scheduler:")   # 15 / 2 s
        assert "running 3/3 · waiting 0 · lanes holding KV 3/3" in row(scr, "Requests:"), row(scr, "Requests:")
        assert "window 63.4%" in row(scr, "Draft acceptance:"), row(scr, "Draft acceptance:")  # 163 / 257
        assert "window 4.62 tok/round" in row(scr, "Yield:"), row(scr, "Yield:")   # 208 / 45
        status = next(l for l in scr.buf if "Status:" in l)
        assert "OK (BUSY)" in status, status
        info = next(l for l in scr.buf if "engine up" in l)
        assert "00:03:02" in info and "v0.8.1 (05530eb)" in info and "TP 2" in info, info
        assert "window 131.1K tok" in info and "capped" not in info, info
        print("live pair: OK")

        # a 38.1 s window: 9 requests finished; every figure is hand-checked
        _common.http_get = velogb10_server("velogb10-metrics-busy-38s.txt")
        c = velogb10.sample("localhost", 9000)
        c["t"] = a["t"] + 38.1
        scr = render("velogb10 fixture (busy, a 38.1 s window)", lambda s: velogb10.draw(
            s, c, a, [a, c], time.time() - 60, "localhost", 9000, 2, "qwen3.8-flash-next",
            rate_hist=None, ctx_len=131072.0))
        fin = row(scr, "Finished (window):")
        assert "gen 63.0 tok/s" in fin and "prompt 297.6 tok/s (59% cached)" in fin, fin  # 2402, 11338 / 38.1
        per = row(scr, "Per request (window):")
        assert "decode avg 40.2 tok/s (n=9)" in per, per
        assert "prompt/TTFT avg 4.0K tok/s (n=9" in " ".join(scr.buf), scr.buf
        assert "no /health live window" in row(scr, "MTP off / re-probe:"), row(scr, "MTP off")
        assert "(11.8K/position, this head's share)" in " ".join(scr.buf), scr.buf   # TP 2
        assert "now 76.0°C · peak 77.3°C · limits soft 85 / hard 90°C · guard on" in row(scr, "Thermal:"), \
            row(scr, "Thermal:")
        acc = row(scr, "Draft acceptance:")
        assert "window 60.7%" in acc and "lifetime 64.3% (12.5K/19.4K)" in acc, acc   # 1750/2884, 12499/19445
        assert "window 3.93 tok/round · lifetime 3.74" in row(scr, "Yield:"), row(scr, "Yield:")
        cached = row(scr, "Prompt cached:")
        assert "window 58.9% · lifetime 69.6%" in cached, cached         # 6676/11338, 89082/127911
        assert "80 total · stop 25 · tool_calls 55 · others 0" in row(scr, "Finished:"), row(scr, "Finished:")
        assert "(n=80)" in row(scr, "TTFT (queue+prefill):"), row(scr, "TTFT")
        assert "packed 1.7K · serial 1.8K · shared_plain 145 · packing active" in row(scr, "Rounds by arm:")
        assert "refused 19" in " ".join(scr.buf), scr.buf                 # prefix pool refusals
        print("38 s window: OK")

        # the idle capture (2 requests served) parses; histograms keep +Inf == count
        _common.http_get = velogb10_server("velogb10-metrics-idle.txt", "velogb10-health-idle.json")
        idle = velogb10.sample("localhost", 9000)
        assert idle["busy"] is False and sum(idle["finish"].values()) == 2.0, idle["finish"]
        assert idle["tel"]["step_ms_p50"] == 64.0 and idle["spec_rounds_total"] == 38.0, idle["tel"]
        assert {k: v["cached"] for k, v in idle["lanes"].items()} == {0: 60.0, 1: 115.0, 2: 0.0}
        scr = FakeScr()
        velogb10.draw(scr, idle, None, [idle], time.time() - 60, "localhost", 9000, 2, "m")
        assert "OK (IDLE)" in next(l for l in scr.buf if "Status:" in l)
        assert "L0 0/131.1K pk 130 kept 60" in row(scr, "Per lane:"), row(scr, "Per lane:")
        assert "kept by idle lanes for the prefix cache 175" in " ".join(scr.buf), scr.buf
        kv = row(scr, "KV growth (live):")
        assert "— pos/s   avg —" in kv, kv                # one sample: no interval yet
        print("idle capture: OK")

        # worst-case widths: a long-running server's counters, 16 lanes, every
        # finish reason non-zero. Rows must wrap, never clip.
        wide = copy.deepcopy(c)
        for key, value in list(wide.items()):
            if isinstance(value, float) and key.endswith(("_total", "_bytes")):
                wide[key] = value * 1234.567 + 123456.0
        wide["lanes"] = {i: {"capacity": 1048576.0, "used": 987654.0 - i, "peak": 1048576.0, "cached": 876543.0}
                         for i in range(16)}
        wide["finish"] = {k: 123456.0 + i for i, k in enumerate(velogb10.FINISH_ORDER)}
        wide["turn_misses"] = {k: 98765.0 for k in velogb10.TURN_MISS_ORDER}
        wide["lane_pack_active"] = (0.0, "a posture it cannot serve: --kv-cache fp16")
        wide["lane_pack_disabled"] = 1.0
        wide["kv_vmm_mode"] = 2.0
        scr = FakeScr()
        velogb10.draw(scr, wide, c, [c, wide], time.time() - 60, "localhost", 9000, 2, "m" * 40,
                      rate_hist=deque([(wide["t"] - 4, 1.0), (wide["t"] - 2, 1.0, 2.0, 3.0)]),
                      ctx_len=1048576.0)   # a short tuple (older point) must not raise
        clipped = [l for l in scr.buf if l.startswith("│") and len(l) >= scr.w]
        assert not clipped, clipped
        assert any("L15 " in l for l in scr.buf), scr.buf                 # every lane shown
        assert any("cancelled 123.5K" in l for l in scr.buf), scr.buf      # every finish reason
        assert any("--kv-pool lazy" in l for l in scr.buf), scr.buf
        assert any("packed arm disabled" in l for l in scr.buf), scr.buf
        # 80 columns, a dirty build and a capped --max-batch: the unboxed info
        # row wraps too (a cut row would end exactly at the edge)
        narrow = dict(c, build=dict(c["build"], dirty="1"), max_batch_requested=24.0)
        scr = FakeScr(80)
        velogb10.draw(scr, narrow, a, [a, narrow], time.time() - 60, "localhost", 9000, 2, "m",
                      rate_hist=deque([(a["t"], 1.0, 2.0, 3.0)]), ctx_len=131072.0)
        cut = [l for l in scr.buf if len(l) >= scr.w and not l.startswith(("╔", "║", "╚", "┌", "└", "─"))
               and "q=quit" not in l]
        assert not cut, cut
        assert any("--max-batch 24 capped" in l for l in scr.buf), scr.buf
        assert any("(05530eb) dirty" in l for l in scr.buf), scr.buf
        # the lane and prompt notes stay whole at 80 columns (lane 1 dropped
        # 2404 -> 2271 over the 38 s, so one lane is skipped); word wrapping
        # itself is covered by the _draw_parts test in velogb10-robust
        assert any("(cached prompt and queue included)" in l for l in scr.buf), scr.buf
        assert any("1 lane(s) skipped: request started, ended or switched" in l for l in scr.buf), scr.buf
        print("wide frame: OK")
    elif which == "velogb10-robust":
        from collections import deque
        from types import SimpleNamespace
        import engines.common as _common
        import engines as _engines

        def frame(cur, prev=None, history=None):
            scr = FakeScr()
            velogb10.draw(scr, cur, prev, history if history is not None else [cur], time.time() - 60,
                          "localhost", 9000, 2, "m", rate_hist=deque())
            clipped = [l for l in scr.buf if l.startswith("│") and len(l) >= scr.w]
            assert not clipped, clipped
            return scr

        def status(scr):
            return next(l for l in scr.buf if "Status:" in l)

        # (1) nothing answers /metrics: DOWN with the reason, no panels
        _common.http_get = velogb10_server(metrics=None)
        down = velogb10.sample("localhost", 9000)
        assert down["_error"] and "connection refused" in down["_error"], down
        scr = frame(down)
        assert "Status: DOWN" in status(scr) and not any("Throughput" in l for l in scr.buf), scr.buf
        # (2) another engine on the port: no velogb10_ series is an error, not an empty dashboard
        _common.http_get = velogb10_server(metrics="vllm:num_requests_running 1\n")
        other = velogb10.sample("localhost", 9000)
        assert other["_error"] == "no velogb10_* series on /metrics", other
        print("down / not veloGB10: OK")

        # (3) dead engine: /health answers 503 {"status": "dead"}, engine_alive 0
        _common.http_get = velogb10_server(health='{"status":"dead","telemetry":{"tp_width":2}}',
                                           health_code=503)
        dead = velogb10.sample("localhost", 9000)
        assert dead["health"] == "dead" and dead["tel"] == {"tp_width": 2}, (dead["health"], dead["tel"])
        assert "DEAD" in status(frame(dead)), status(frame(dead))
        _common.http_get = velogb10_server(health="velogb10-health-449s.json")
        alive0 = velogb10.sample("localhost", 9000)
        alive0["engine_alive"] = 0.0
        assert "DEAD" in status(frame(alive0)), status(frame(alive0))
        # (4) /health unreachable: status from the gauges, telemetry fields are gaps
        _common.http_get = velogb10_server(health=None)
        nohealth = velogb10.sample("localhost", 9000)
        assert nohealth["health"] is None and nohealth["tel"] == {}, nohealth["tel"]
        scr = frame(nohealth)
        assert "OK (BUSY)" in status(scr), status(scr)
        assert "TP n/a" in " ".join(scr.buf), scr.buf
        assert "p50 — ms · p90 — ms" in " ".join(scr.buf), scr.buf
        assert "live window n/a" in row(scr, "MTP off / re-probe:"), row(scr, "MTP off")
        # /health bodies that carry nothing usable, including a non-JSON 503
        for body, code, want in (('', 200, (None, {})), ('null', 200, (None, {})), ('[]', 200, (None, {})),
                                 ('{"status":"ok","telemetry":null}', 200, ("ok", {})),
                                 ('{"status":7,"telemetry":[]}', 200, (None, {})),
                                 ('<html>503</html>', 503, (None, {}))):
            _common.http_get = velogb10_server(health=body if body else "", health_code=code)
            got = velogb10._health("localhost", 9000)
            assert got == want, (body, got)
        print("dead / health gone: OK")

        # (5) stall rule (docs/OPERATIONS.md): red for busy == 1 AND age > 120 s;
        # a red CHECK for requests running with age > 120 s only once they have
        # stayed in flight for 120 s too; an idle server's high age is normal
        base = velogb10.sample("localhost", 9000)
        s = dict(base, scheduler_busy=1.0, scheduler_last_step_age_seconds=150.0)
        assert "POSSIBLE STALL" in status(frame(s)) and "150s" in status(frame(s)), status(frame(s))
        # a request that just arrived after a long idle: running > 0, busy 0,
        # age still counting the idle time. OPERATIONS.md calls it expected.
        s = dict(base, scheduler_busy=0.0, scheduler_last_step_age_seconds=150.0, requests_running=1.0,
                 running_for=0.0)
        assert "OK (BUSY)" in status(frame(s)), status(frame(s))
        s["running_for"] = None                       # draw() without tick(): no persistence known
        assert "OK (BUSY)" in status(frame(s)), status(frame(s))
        # requests held in flight for the threshold with nothing completed: amber CHECK
        s["running_for"] = 130.0
        assert "CHECK (in flight 130s; nothing completed for 150s)" in status(frame(s)), status(frame(s))
        # _running_for accumulates over consecutive polls with running > 0
        p = {"t": 0.0, "requests_running": 1.0, "running_for": 10.0}
        assert velogb10._running_for(p, {"t": 2.0, "requests_running": 2.0}) == 12.0
        assert velogb10._running_for(dict(p, requests_running=0.0), {"t": 2.0, "requests_running": 1.0}) == 0.0
        assert velogb10._running_for(None, {"t": 2.0, "requests_running": 1.0}) == 0.0
        assert velogb10._running_for(p, {"t": 2.0, "requests_running": 0.0}) == 0.0
        assert velogb10._running_for(p, {"t": 2.0}) is None
        assert velogb10._running_for(p, {"t": 200.0, "requests_running": 1.0}, max_gap=6.0) == 0.0  # outage
        # through tick(): the second poll of a busy server carries the time
        # since the first; a gap beyond 3 intervals restarts the count
        _common.http_get = velogb10_server()
        targs = SimpleNamespace(host="localhost", port=9000, interval=2)
        tstate = {"start_time": time.time(), "prev": None, "history": deque(maxlen=15),
                  "rate_hist": deque(), "model_name": None}
        velogb10.tick(FakeScr(), targs, tstate)
        assert tstate["prev"]["running_for"] == 0.0, tstate["prev"]
        tstate["prev"]["t"] -= 2.0                    # the first poll, 2 s ago
        velogb10.tick(FakeScr(), targs, tstate)
        assert 1.9 < tstate["prev"]["running_for"] < 3.0, tstate["prev"]["running_for"]
        tstate["prev"]["t"] -= 100.0                  # an outage: 100 s since the last good poll
        velogb10.tick(FakeScr(), targs, tstate)
        assert tstate["prev"]["running_for"] == 0.0, tstate["prev"]["running_for"]
        # the cap is max(3 intervals, interval + 10 s): at --interval 2 it is
        # 12 s, so an 11 s gap (slow fetches, no outage) still accumulates
        tstate["prev"]["t"] -= 11.0
        velogb10.tick(FakeScr(), targs, tstate)
        assert 10.9 < tstate["prev"]["running_for"] < 12.0, tstate["prev"]["running_for"]
        # the CHECK reaches the screen through tick(): running_for must be set
        # before draw() (interval 60 s, so the outage cap is 180 s)
        _common.http_get = velogb10_server(metrics=(
            'velogb10_build_info{version="0.8.1",commit="c",dirty="0",kernel_build="k"} 1\n'
            "velogb10_engine_alive 1\nvelogb10_uptime_seconds 900\nvelogb10_requests_running 1\n"
            "velogb10_requests_waiting 0\nvelogb10_scheduler_busy 0\n"
            "velogb10_scheduler_last_step_age_seconds 150\n"))
        targs = SimpleNamespace(host="localhost", port=9000, interval=60)
        tstate = {"start_time": time.time(), "prev": None, "history": deque(maxlen=15),
                  "rate_hist": deque(), "model_name": "m"}
        scr = FakeScr()
        velogb10.tick(scr, targs, tstate)
        assert "OK (BUSY)" in status(scr), status(scr)          # just arrived: expected state
        tstate["prev"]["t"] -= 125.0
        scr = FakeScr()
        velogb10.tick(scr, targs, tstate)
        assert "CHECK (in flight 125s; nothing completed for 150s)" in status(scr), status(scr)
        s = dict(base, scheduler_busy=0.0, scheduler_last_step_age_seconds=5000.0, requests_running=0.0,
                 requests_waiting=0.0, busy=False)
        assert "OK (IDLE)" in status(frame(s)), status(frame(s))
        s = dict(base, scheduler_busy=1.0, scheduler_last_step_age_seconds=119.0)
        assert "OK (BUSY)" in status(frame(s)), status(frame(s))
        print("stall rule: OK")

        # (6) KV growth rules: a lane that dropped (switched request) is left
        # out, a lane that was free is left out, no per-lane series is a gap,
        # and no lane holding a request is a measured 0
        def lanes(*used):
            return {"t": 0.0, "lanes": {i: {"used": float(u)} for i, u in enumerate(used)}}
        # lane 0 counted (+60); lane 1 dropped (switched), lane 2 started: changed
        assert velogb10._kv_growth(lanes(100, 500, 0), lanes(160, 20, 300)) == (60.0, 1, 2)
        assert velogb10._kv_growth(lanes(0, 0), lanes(0, 0)) == (0.0, 0, 0)
        assert velogb10._kv_growth({"lanes": {}}, lanes(1)) == (None, 0, 0)
        assert velogb10._kv_growth(lanes(5), {"lanes": {0: {}}}) == (None, 0, 0)    # used unpublished: unknown
        assert velogb10._kv_growth(lanes(300), lanes(0)) == (0.0, 0, 1)              # request ended
        # the rate: idle is a measured 0; a request that only started (or only
        # ended) leaves the interval's work unknown, so a gap, not 0
        assert velogb10._kv_rate(lanes(0), dict(lanes(0), t=2.0)) == 0.0
        assert velogb10._kv_rate(lanes(0), dict(lanes(200), t=2.0)) is None
        assert velogb10._kv_rate(lanes(300), dict(lanes(0), t=2.0)) is None
        assert velogb10._kv_rate(lanes(100, 0), dict(lanes(160, 200), t=2.0)) == 30.0
        busy1 = dict(base, lanes={0: {"used": 100.0}, 1: {"used": 0.0}})
        busy2 = dict(base, t=base["t"] + 2.0, lanes={0: {"used": 160.0}, 1: {"used": 200.0}})
        scr = frame(busy2, busy1, [busy1, busy2])
        assert "30.0 pos/s" in row(scr, "KV growth (live):"), row(scr, "KV growth (live):")
        assert any("1 lane(s) skipped: request started, ended or switched" in l for l in scr.buf), scr.buf
        h = [dict(lanes(10, 10), t=0.0), dict(lanes(30, 10), t=2.0), dict(lanes(70, 15), t=4.0)]
        assert velogb10._kv_window(h) == (65.0, 4.0), velogb10._kv_window(h)
        h[1] = {"t": 2.0, "lanes": {}}
        assert velogb10._kv_window(h) == (None, None)
        # a pair without per-lane data is skipped like any unknown interval,
        # not a reason to blank the whole average
        h = [dict(lanes(10), t=0.0), {"t": 2.0, "lanes": {}}, dict(lanes(30), t=4.0), dict(lanes(50), t=6.0)]
        assert velogb10._kv_window(h) == (20.0, 2.0), velogb10._kv_window(h)
        # an interval whose growth is unknown (lane 0 ended, lane 1 started) is
        # left out of both sums, not read as 0 growth over its seconds
        h = [dict(lanes(10, 0), t=0.0), dict(lanes(30, 0), t=2.0), dict(lanes(0, 50), t=4.0)]
        assert velogb10._kv_window(h) == (20.0, 2.0), velogb10._kv_window(h)
        assert velogb10._kv_window(h[1:]) == (None, None), velogb10._kv_window(h[1:])
        first = dict(base, lanes={0: {"used": 0.0}})
        start = dict(base, t=base["t"] + 2.0, lanes={0: {"used": 200.0}})
        scr = frame(start, first, [first, start])        # an idle server's first request
        assert "— pos/s   avg —" in row(scr, "KV growth (live):"), row(scr, "KV growth (live):")
        # an interval in which no request finished: the per-request charts
        # get a gap, never a 0 (the histogram counts did not move)
        still = dict(base, t=base["t"] + 2.0)
        charts = deque([(base["t"] - 2.0, 10.0, 40.0, 900.0)])
        scr = FakeScr()
        velogb10.draw(scr, still, base, [base, still], time.time() - 60, "localhost", 9000, 2, "m",
                      rate_hist=charts)
        assert charts[-1][2:4] == (None, None), charts
        assert "[40.0]:" in row(scr, "TG/req 120s") and "[█·]" in row(scr, "TG/req 120s"), row(scr, "TG/req")
        assert "[█·]" in row(scr, "Prompt/TTFT 120s"), row(scr, "Prompt/TTFT 120s")
        # more chart gaps: no previous point, a missing family, a counter backwards
        point = velogb10._hist_point(base)
        assert velogb10._per_request(point, None, 0) is None
        assert velogb10._per_request(point, (None, None, None, None), 0) is None
        assert velogb10._per_request(point, (point[0] + 5, point[1] - 1, point[2], point[3]), 0) is None
        assert velogb10._per_request(point, (point[0] - 80.0, point[1] - 2, None, None), 0) == 40.0
        # an all-gap window labels [—] and draws ··; an all-zero window is a
        # measurement: [0.0] and ▁▁, not the gaps sparkline() would draw
        idle1 = dict(base, lanes={0: {"used": 0.0}})
        idle2 = dict(base, t=base["t"] + 2.0, lanes={0: {"used": 0.0}})
        charts = deque([(base["t"] - 2.0, 0.0, None, None)])
        scr = FakeScr()
        velogb10.draw(scr, idle2, idle1, [idle1, idle2], time.time() - 60, "localhost", 9000, 2, "m",
                      rate_hist=charts)
        assert "[0.0]:" in row(scr, "KV growth 120s") and "[▁▁]" in row(scr, "KV growth 120s"), row(scr, "KV")
        assert "[—]:" in row(scr, "TG/req 120s") and "[··]" in row(scr, "TG/req 120s"), row(scr, "TG/req")
        # _draw_parts: an item wider than the row breaks between words (every
        # word survives whole); only a single word wider than the row is cut
        words = ["alpha%02d" % i for i in range(20)]
        scr = FakeScr(60)
        y_end = velogb10._draw_parts(scr, 0, 0, 60, "Label:", [" ".join(words), "x" * 50])
        text_rows = [l[24:] for l in scr.buf]          # "│ " + 21-column label + " "
        assert all(len(l) < 60 for l in scr.buf), scr.buf
        assert all(any(w in r.split(" ") for r in text_rows) for w in words), text_rows
        assert [r for r in text_rows if set(r) == {"x"}] == ["x" * 35, "x" * 15], text_rows  # room 35
        assert y_end == len(scr.buf), (y_end, scr.buf)
        # more branches: a long word after a short one (flush first), a word
        # exactly as wide as the row (kept whole), a word over twice the row,
        # and double spaces as _hist_txt writes them
        scr = FakeScr(60)
        velogb10._draw_parts(scr, 0, 0, 60, "Label:", ["ab " + "x" * 50, "cd " + "y" * 35, "z" * 80])
        text_rows = [l[24:] for l in scr.buf]
        # (distinct fields share a row when they fit: x*15 · cd)
        assert text_rows == ["ab", "x" * 35, "x" * 15 + " · cd", "y" * 35, "z" * 35, "z" * 35, "z" * 10], text_rows
        spaced = "  ".join("p%02d=~1.0s" % i for i in range(8))
        scr = FakeScr(60)
        velogb10._draw_parts(scr, 0, 0, 60, "Label:", [spaced])
        text_rows = [l[24:] for l in scr.buf]
        assert len(text_rows) > 1 and all(len(l) < 60 for l in scr.buf), scr.buf
        assert all(any("p%02d=~1.0s" % i in r.split(" ") for r in text_rows) for i in range(8)), text_rows
        # more points than fit: the bars show the newest points, and [peak] is
        # their maximum, not that of older points scrolled out of the row
        many = deque((base["t"] - 101 + i, 1000.0 if i < 30 else 10.0, None, None) for i in range(100))
        scr = FakeScr()
        velogb10.draw(scr, still, base, [base, still], time.time() - 60, "localhost", 9000, 2, "m",
                      rate_hist=many)
        kv_row = row(scr, "KV growth 120s")
        assert "[10.0]:" in kv_row and "1.0K" not in kv_row and len(kv_row) < scr.w, kv_row
        tg_row = row(scr, "TG/req 120s")
        assert kv_row.rindex("[") == tg_row.rindex("["), (kv_row, tg_row)   # aligned
        # a key press re-polls early: that sample is dropped from the chart, but
        # a request finishing in it lands in the next point (base = last point)
        h0 = dict(base["hist"])
        a0 = dict(base, hist=h0)
        h1 = dict(h0, decode_tps=(h0["decode_tps"][0], h0["decode_tps"][1] + 1, h0["decode_tps"][2] + 44.0))
        a1 = dict(base, t=base["t"] + 0.5, hist=h1)
        a2 = dict(base, t=base["t"] + 2.2, hist=h1)
        charts = deque([(base["t"], None, None, None) + velogb10._hist_point(a0)])
        velogb10.draw(FakeScr(), a1, a0, [a0, a1], time.time() - 60, "localhost", 9000, 2, "m", rate_hist=charts)
        assert len(charts) == 1, charts                 # 0.5 s: under min_gap, not appended
        velogb10.draw(FakeScr(), a2, a1, [a0, a1, a2], time.time() - 60, "localhost", 9000, 2, "m",
                      rate_hist=charts)
        assert len(charts) == 2 and abs(charts[-1][2] - 44.0) < 1e-9, charts
        nolanes = dict(base, lanes={}, kv_positions_capacity=None, kv_positions_used=None)
        scr = frame(nolanes, base, [base, nolanes])
        assert "n/a (this server publishes no KV position gauges)" in row(scr, "KV in use:"), row(scr, "KV in use:")
        assert "— pos/s" in row(scr, "KV growth (live):"), row(scr, "KV growth (live):")
        assert "lanes holding KV n/a/n/a" in row(scr, "Requests:"), row(scr, "Requests:")
        print("KV growth: OK")

        # (7) restarts: uptime backwards, another build, a counter backwards;
        # tick drops the window and re-reads the model card
        older = dict(base, uptime_seconds=500.0)
        assert velogb10._restarted(older, base)
        assert velogb10._restarted(dict(base, build={"commit": "aaaa"}), dict(base, build={"commit": "bbbb"}))
        assert velogb10._restarted(dict(base, uptime_seconds=None, generation_tokens_total=9e9), base)
        assert not velogb10._restarted(base, dict(base, uptime_seconds=base["uptime_seconds"] + 2))
        _common.http_get = velogb10_server()
        args = SimpleNamespace(host="localhost", port=9000, interval=2)
        state = {"start_time": time.time(), "prev": older, "history": deque([older, older], maxlen=15),
                 "rate_hist": deque([(time.time(), 2.0)]), "model_name": "old-model"}
        velogb10.tick(FakeScr(), args, state)
        assert len(state["history"]) == 1, state["history"]
        # the stale point (fresh timestamp, so no 120 s prune) is gone, and the
        # first point after the restart has no base: every series is a gap
        assert len(state["rate_hist"]) == 1 and state["rate_hist"][0][1:4] == (None, None, None), state["rate_hist"]
        assert state["model_name"] == "qwen3.8-flash-next" and state["context_length"] == 131072.0, state
        # a DOWN poll keeps the last good sample as prev and adds nothing to history
        _common.http_get = velogb10_server(metrics=None)
        velogb10.tick(FakeScr(), args, state)
        assert state["prev"] is not None and not state["prev"].get("_error") and len(state["history"]) == 1
        print("restart + tick: OK")

        # (8) bad and missing values: NaN, absent families, an all-gap scrape
        _common.http_get = velogb10_server(metrics=(
            'velogb10_build_info{version="0.8.1",commit="unknown",dirty="unknown",kernel_build="x"} 1\n'
            "velogb10_uptime_seconds NaN\nvelogb10_requests_waiting 0\n"
            'velogb10_time_to_first_token_seconds_bucket{le="1"} 1\n'
            'velogb10_time_to_first_token_seconds_bucket{le="1"} 2\n'
            "velogb10_time_to_first_token_seconds_count 2\nvelogb10_time_to_first_token_seconds_sum 1\n"),
            health='{"status":"ok","telemetry":{"step_ms_p50":"NaN","mode":5}}')
        sparse = velogb10.sample("localhost", 9000)
        assert sparse["_error"] is None and "uptime_seconds" not in sparse, sparse
        assert sparse["busy"] is None and sparse["hist"]["ttft"] == ({}, 2.0, 1.0), sparse["hist"]["ttft"]
        assert sparse["hist"]["e2e"] is None, sparse["hist"]
        scr = frame(sparse, sparse, [sparse, dict(sparse, t=sparse["t"] + 2)])
        text = " ".join(scr.buf)
        assert "OK (traffic gauges incomplete)" in status(scr), status(scr)
        assert "engine up n/a" in text and "build v0.8.1   TP" in text, text    # commit "unknown" hidden
        assert "avg 500ms  p50 —  p90 —  p99 —  (n=2)" in row(scr, "TTFT (queue+prefill):"), row(scr, "TTFT")
        assert "n/a (not reported)" in row(scr, "End to end:"), row(scr, "End to end:")
        assert "live window n/a" in row(scr, "MTP off / re-probe:"), row(scr, "MTP off")   # mode not a string
        assert "n/a (not reported)" in row(scr, "Finished:") and "lifetime n/a" in row(scr, "Draft acceptance:")
        assert "guard n/a (no temperature readings)" in row(scr, "Thermal:"), row(scr, "Thermal:")
        # thermal placeholders: guard off publishes 0.0 readings and the default
        # 85/90 limits; guard on before the first reading publishes now 0.0
        cold = dict(base, thermal_guard=0.0, thermal={"now": 0.0, "peak": 0.0, "soft": 85.0, "hard": 90.0})
        th = row(frame(cold), "Thermal:")
        assert "guard off or not started (no temperature readings)" in th and "85" not in th, th
        warming = dict(cold, thermal_guard=1.0)
        th = row(frame(warming), "Thermal:")
        assert "now n/a°C" in th and "peak n/a°C" in th and "soft 85 / hard 90" in th, th
        print("thermal placeholders: OK")
        print("bad / missing values: OK")

        # (9) auto-detection through common.http_get: veloGB10's /health has no
        # engine name, so the velogb10_ prefix decides; earlier engines keep theirs
        _common.http_get = velogb10_server()
        assert _engines.detect_backend("localhost", 9000) == "velogb10"
        # a dead engine: /health answers 503, /metrics still answers
        _common.http_get = velogb10_server(health='{"status":"dead","telemetry":{}}', health_code=503)
        assert _engines.detect_backend("localhost", 9000) == "velogb10"
        _common.http_get = velogb10_server(metrics="flare_uptime_seconds 1\n", health='{"status":"ok"}')
        assert _engines.detect_backend("localhost", 9000) == "hyperflare"
        _common.http_get = dgpp_server()
        assert _engines.detect_backend("localhost", 8045) == "dgpp"
        print("detection: OK")
    elif which == "vllm":
        # live: two samples 3s apart against the engine, then render with deltas
        host, port = "localhost", 8100
        if len(sys.argv) > 3:
            host, port = sys.argv[2], int(sys.argv[3])
        cur = vllm.sample(host, port)
        time.sleep(3)
        cur2 = vllm.sample(host, port)
        render("vllm live :%d" % port, lambda scr: vllm.draw(
            scr, cur2, cur, [cur, cur2], time.time() - 60, host, port, 2, cur2.get("_model"), rate_hist=None))
    elif which == "vllm-synthetic":
        # offline: fabricated sample pair exercising every panel with data
        def mk(t, gen, prompt, cached, drafts, dtok, acc, dec_s, dec_c, pre_s, pre_c,
               ttft_s, ttft_c, itl_s, itl_c, preempt, hits, queries, running):
            s = {"t": t, "_error": None, "_model": "glm-5.3-flash",
                 "vllm:generation_tokens_total": gen, "vllm:prompt_tokens_total": prompt,
                 "vllm:prompt_tokens_cached_total": cached,
                 "vllm:spec_decode_num_drafts_total": drafts,
                 "vllm:spec_decode_num_draft_tokens_total": dtok,
                 "vllm:spec_decode_num_accepted_tokens_total": acc,
                 "vllm:request_decode_time_seconds_sum": dec_s,
                 "vllm:request_decode_time_seconds_count": dec_c,
                 "vllm:request_prefill_time_seconds_sum": pre_s,
                 "vllm:request_prefill_time_seconds_count": pre_c,
                 "vllm:time_to_first_token_seconds_sum": ttft_s,
                 "vllm:time_to_first_token_seconds_count": ttft_c,
                 "vllm:inter_token_latency_seconds_sum": itl_s,
                 "vllm:inter_token_latency_seconds_count": itl_c,
                 "vllm:inter_token_latency_seconds_buckets": {"0.05": itl_c * 0.2, "0.1": itl_c * 0.7, "+Inf": float(itl_c)},
                 "vllm:time_to_first_token_seconds_buckets": {"0.3": ttft_c * 0.5, "0.5": ttft_c * 0.9, "+Inf": float(ttft_c)},
                 "vllm:num_preemptions_total": preempt,
                 "vllm:prefix_cache_hits_total": hits, "vllm:prefix_cache_queries_total": queries,
                 "pos_accepted": {0: acc * 0.4, 1: acc * 0.33, 2: acc * 0.27},
                 "pos_drafted": {0: dtok / 3, 1: dtok / 3, 2: dtok / 3},
                 "finish": {"stop": 100.0}, "tool": {"tool_call": 6750.0, "no_tool_call": 5478.0},
                 "waiting_reason": {"capacity": 0.0, "deferred": 0.0},
                 "compute_class": {"prefill": 0.0, "decode": 0.0},
                 "prompt_source": {"local_compute": 524599.0, "local_cache_hit": 36486923.0, "external_kv_transfer": 0.0},
                 "http_total": 12345.0,
                 "running": running, "waiting": 0.0, "kv_usage": 0.335,
                 "fair_share": 0.0, "fair_pressure": 0.0, "fair_backlog": 0.0,
                 "proc_rss": 631656448.0, "proc_cpu": 131.9,
                 "cache_info": {"block_size": "4096", "cache_dtype": "fp8", "enable_prefix_caching": "True",
                                "prefix_match_unit": "128", "gpu_memory_utilization": "0.87",
                                "kv_cache_size_tokens": "1606127", "kv_cache_max_concurrency": "1.53"}}
            for h in ("vllm:request_time_per_output_token_seconds", "vllm:e2e_request_latency_seconds",
                      "vllm:request_queue_time_seconds", "vllm:request_prefill_kv_computed_tokens",
                      "vllm:iteration_tokens_total"):
                s[h + "_sum"] = 0.0
                s[h + "_count"] = 0.0
                s[h + "_buckets"] = {}
            return s
        a = mk(1000.0, 100000, 50000, 40000, 1000, 3000, 2000, 50.0, 1000, 10.0, 20,
               5.0, 20, 3.0, 2000, 0, 40000, 41000, 1)
        b = mk(1010.0, 100450, 50100, 40080, 1010, 3030, 2020, 51.4, 1010, 10.2, 21,
               5.1, 21, 3.4, 2020, 0, 40080, 41010, 1)
        render("vllm synthetic", lambda scr: vllm.draw(
            scr, b, a, [a, b], time.time() - 60, "localhost", 8100, 2, "glm-5.3-flash", rate_hist=None))
