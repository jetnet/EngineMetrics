"""veloGB10 backend: velogb10_* Prometheus families plus the /health telemetry.

veloGB10 (sf-stav/veloGB10) serves the Prometheus text exposition on /metrics
and a JSON status on /health: {"status": "ok"|"dead", "telemetry": {...}},
answered with 503 once the engine is dead. /v1/models names the served model
and its window (max_model_len); /metrics carries no model label.

Which values move while a request runs matters for every rate below:

  counted when a request ENDS   velogb10_requests_total, prompt/generation
                                token totals, the four request histograms
                                (src/metrics/req.rs: Req::drop), and on the
                                EXL3 server the velogb10_spec_* totals
                                (tel::add_spec from Lane::log_stats)
  published every step          the KV position gauges (per lane, once per
                                scheduler step / prefill chunk / admit),
                                scheduler steps, busy flag and last-step age,
                                requests running/waiting, uptime

So a token rate built on the token totals reads 0 during a long request and
spikes when it finishes. The dashboard therefore shows two throughputs, each
named for what it measures: the live growth of the KV positions held by
running requests (prefill and decode together, every step), and the token
rates of finished requests over the window, with the engine's own per-request
decode and prompt/TTFT rates from its histograms.

Counters restart with the process; velogb10_uptime_seconds going backwards
(or a different build answering) drops the rate window instead of producing
negative rates. Metric meanings follow the HELP text the engine publishes and
docs/OPERATIONS.md; anything the engine does not publish renders as an
explicit gap, never as a fabricated zero.
"""

import curses
import json
import time
import urllib.error
from datetime import datetime

from . import common
from .common import (
    COLOR_BORDER, COLOR_DIM, COLOR_GOOD, COLOR_GREEN, COLOR_RED,
    COLOR_TITLE, COLOR_VALUE, COLOR_WARN, append_rate_sample, draw_bar_row,
    draw_box_end, draw_box_start, draw_row, fetch_json, fetch_metrics_labeled,
    format_bytes, format_latency, format_num, format_speed, format_uptime,
    quantile_strs, sparkline,
)

PREFIX = "velogb10_"

# Request histograms (src/metrics/req.rs), all observed once per finished request.
HISTOGRAMS = {
    "ttft": "time_to_first_token_seconds",
    "e2e": "request_duration_seconds",
    "prefill_tps": "prefill_tokens_per_second",
    "decode_tps": "decode_tokens_per_second",
}

# Cumulative counters: one going backwards means another process lifetime.
MONOTONIC = ("scheduler_steps_total", "prompt_tokens_total", "generation_tokens_total",
             "spec_rounds_total")

FINISH_ORDER = ("stop", "length", "tool_calls", "error", "cancelled")
LANE_ARMS = ("packed", "serial", "shared_plain")
TURN_MISS_ORDER = ("none", "diverged", "not_deeper", "other_conversation")
KV_KINDS = ("trunk_kv", "indexer_keys", "draft_head")
KV_POOL_MODES = {0: "per-lane (standard)", 1: "--kv-pool full", 2: "--kv-pool lazy"}

# docs/OPERATIONS.md: alert on scheduler_busy == 1 AND last_step_age > 120 s
# only (the HELP text adds requests_running > 0 for a stall during the first
# request's prefill); a high age while idle-waiting is expected.
STALL_AGE_S = 120.0


# ---------------- parsing ----------------

def _finite(v):
    """A finite float, or None. NaN/Infinity pass JSON and text parsing but are
    not measurements, and booleans are flags, not counts."""
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError, OverflowError):
        return None
    if f != f or abs(f) == float("inf"):
        return None
    return f


def _rows(series, name, **match):
    """(labels, value) rows of one family whose labels match, finite values only."""
    out = []
    for labels, value in series.get(name, []):
        if any(labels.get(k) != v for k, v in match.items()):
            continue
        f = _finite(value)
        if f is not None:
            out.append((labels, f))
    return out


def _scalars(series):
    """{short_name: value} for every velogb10_ family published as exactly one
    label-free series, prefix stripped. Several label-free series under one
    name would be ambiguous, so such a family is left out (a gap)."""
    out = {}
    for name in series:
        if not name.startswith(PREFIX) or name.endswith("_bucket"):
            continue
        rows = [v for labels, v in _rows(series, name) if not labels]
        if len(rows) == 1:
            out[name[len(PREFIX):]] = rows[0]
    return out


def _by(series, name, label):
    """{label_value: summed value} for one labelled family; {} when absent."""
    out = {}
    for labels, v in _rows(series, PREFIX + name):
        key = labels.get(label)
        if key is not None:
            out[key] = out.get(key, 0.0) + v
    return out


def _hist(series, base):
    """(buckets, count, sum) for one request histogram, or None when the engine
    does not publish it. Buckets are cumulative {upper_bound: count}; a bound
    seen twice (two label sets) makes the buckets unusable rather than mixed."""
    name = PREFIX + base
    count = [v for labels, v in _rows(series, name + "_count") if not labels]
    total = [v for labels, v in _rows(series, name + "_sum") if not labels]
    if len(count) != 1:
        return None
    buckets = {}
    for labels, v in _rows(series, name + "_bucket"):
        try:
            bound = float(labels.get("le"))
        except (TypeError, ValueError):
            continue
        if bound != bound or bound == -float("inf"):
            continue
        if bound in buckets:
            buckets = {}
            break
        buckets[bound] = v
    return buckets, count[0], (total[0] if len(total) == 1 else None)


def _lanes(series):
    """{lane: {"capacity", "used", "peak", "cached"}} from the per-lane KV
    position gauges; {} when the engine publishes none (only the EXL3 and
    DSV4.1 servers call kv_pool_init, and at most 64 lanes get series)."""
    out = {}
    for field in ("capacity", "used", "peak", "cached"):
        for labels, v in _rows(series, f"{PREFIX}kv_lane_positions_{field}"):
            try:
                lane = int(labels.get("lane"))
            except (TypeError, ValueError):
                continue
            out.setdefault(lane, {})[field] = v
    return out


def _health(host, port):
    """(status, telemetry) from /health. A dead engine answers 503 with the same
    body ({"status": "dead", ...}); urllib raises on 503, so the body is read
    from the error. (None, {}) when nothing usable answers. Goes through
    common.http_get, looked up at call time, like every other fetch."""
    try:
        body = common.http_get(f"http://{host}:{port}/health")
    except urllib.error.HTTPError as e:
        try:
            body = e.read().decode("utf-8")
        except Exception:
            return None, {}
    except Exception:
        return None, {}
    try:
        h = json.loads(body)
    except Exception:
        return None, {}
    if not isinstance(h, dict):
        return None, {}
    status = h.get("status") if isinstance(h.get("status"), str) else None
    tel = h.get("telemetry") if isinstance(h.get("telemetry"), dict) else {}
    return status, tel


def _busy(s):
    """True when a request gauge counts something, False only when both are
    published and zero, None (unknown) otherwise."""
    traffic = [s.get("requests_running"), s.get("requests_waiting")]
    if any(v > 0 for v in traffic if v is not None):
        return True
    if all(v is not None for v in traffic):
        return False
    return None


def sample(host, port):
    """One veloGB10 sample: poll time + the Prometheus families + /health."""
    t0 = time.time()
    flat, series, _ = fetch_metrics_labeled(host, port, keep_buckets=True)
    s = {"t": t0, "_error": flat.get("_error")}
    if s["_error"]:
        return s
    if not any(name.startswith(PREFIX) for name in series):
        s["_error"] = "no velogb10_* series on /metrics"
        return s
    s.update(_scalars(series))
    build = [labels for labels, _ in _rows(series, PREFIX + "build_info")]
    s["build"] = build[0] if len(build) == 1 else {}
    s["finish"] = _by(series, "requests_total", "finish")
    s["over_cap"] = _by(series, "over_cap_arrivals_total", "disposition")
    s["lane_rounds"] = _by(series, "lane_pack_rounds_total", "arm")
    active = _rows(series, PREFIX + "lane_pack_active")
    s["lane_pack_active"] = (active[0][1], active[0][0].get("reason", "")) if len(active) == 1 else None
    s["lanes"] = _lanes(series)
    s["kv_bytes"] = _by(series, "kv_allocated_bytes", "kind")
    s["thermal"] = _by(series, "thermal_celsius", "which")
    s["turn_misses"] = _by(series, "turn_misses_total", "reason")
    s["hist"] = {short: _hist(series, base) for short, base in HISTOGRAMS.items()}
    s["busy"] = _busy(s)
    s["health"], s["tel"] = _health(host, port)
    return s


def _restarted(prev, cur):
    """Another process lifetime answers: uptime went backwards, another build
    answers, or a cumulative counter went backwards."""
    a, b = _finite(prev.get("uptime_seconds")), _finite(cur.get("uptime_seconds"))
    if a is not None and b is not None and b < a:
        return True
    ca = (prev.get("build") or {}).get("commit")
    cb = (cur.get("build") or {}).get("commit")
    if ca and cb and ca != cb:
        return True
    for key in MONOTONIC:
        x, y = _finite(prev.get(key)), _finite(cur.get(key))
        if x is not None and y is not None and y < x:
            return True
    return False


def _model_card(host, port):
    """(model id, max_model_len) from /v1/models, or (None, None)."""
    models = fetch_json(host, port, "/v1/models")
    if isinstance(models, dict) and isinstance(models.get("data"), list) and models["data"]:
        first = models["data"][0] if isinstance(models["data"][0], dict) else {}
        model = first.get("id") if isinstance(first.get("id"), str) and first.get("id") else None
        return model, _finite(first.get("max_model_len"))
    return None, None


def tick(stdscr, args, state):
    cur = sample(args.host, args.port)
    prev = state["prev"]
    if prev and not cur.get("_error") and _restarted(prev, cur):
        # the window's deltas would straddle two counter lifetimes, and the
        # new process may serve another model
        state["history"].clear()
        state["rate_hist"].clear()
        state["model_name"] = None
        prev = None
    if not state["model_name"] and not cur.get("_error"):
        state["model_name"], state["context_length"] = _model_card(args.host, args.port)
    if not cur.get("_error"):
        # The gap between poll starts is the previous tick plus the entrypoint's
        # getch() wait of up to one interval. A tick normally makes two fetches
        # (/metrics, /health), each with common.http_get's 5 s timeout, which
        # urllib applies per socket operation: a usual bound, not a hard one.
        # So a slow link without an outage usually stays within interval + 10 s;
        # a longer gap, also longer than 3 intervals, counts as an outage. While
        # the model is unknown, a tick makes a third fetch (/v1/models) and
        # usually takes up to 15 s; with the wait, its gap can then exceed the
        # cap at intervals under 8 s. A cap that is too tight only delays the
        # CHECK (the count restarts at 0), never shows a wrong one.
        cur["running_for"] = _running_for(prev, cur, max_gap=max(3.0 * args.interval, args.interval + 10.0))
        state["history"].append(cur)
    draw(stdscr, cur, prev, state["history"], state["start_time"], args.host, args.port,
         args.interval, state["model_name"], rate_hist=state["rate_hist"],
         ctx_len=state.get("context_length"))
    state["prev"] = cur if not cur.get("_error") else prev


# ---------------- derived values ----------------

def _delta(new, old, key):
    """Counter change between two samples; None when either side lacks it or it
    went backwards (a restart the tick did not catch)."""
    if new is None or old is None:
        return None
    a, b = _finite(old.get(key)), _finite(new.get(key))
    if a is None or b is None:
        return None
    d = b - a
    return d if d >= 0 else None


def _hist_delta(new, old, short, part):
    """Change of a histogram's count (part=1) or sum (part=2) between samples."""
    if new is None or old is None:
        return None
    hn, ho = (new.get("hist") or {}).get(short), (old.get("hist") or {}).get(short)
    if not hn or not ho or hn[part] is None or ho[part] is None:
        return None
    d = hn[part] - ho[part]
    return d if d >= 0 else None


def _dt(new, old):
    if new is None or old is None:
        return None
    d = new["t"] - old["t"]
    return d if d > 0 else None


def _div(num, den):
    """num / den, None when either is unknown or the denominator is not positive
    (a zero denominator is an absent measurement, not a zero ratio)."""
    num, den = _finite(num), _finite(den)
    if num is None or den is None or den <= 0:
        return None
    return num / den


def _running_for(prev, cur, max_gap=None):
    """Seconds (dashboard clock) for which requests_running has stayed above 0
    over consecutive polls: 0.0 at the first such poll, None when unpublished.
    A gap longer than max_gap since the previous good poll (an outage; tick
    keeps the last good sample as prev) restarts the count: what happened in
    between is unknown."""
    running = _finite(cur.get("requests_running"))
    if running is None:
        return None
    if running <= 0:
        return 0.0
    if prev is None or (_finite(prev.get("requests_running")) or 0) <= 0:
        return 0.0
    gap = cur["t"] - prev["t"]
    if gap < 0 or (max_gap is not None and gap > max_gap):
        return 0.0
    return (_finite(prev.get("running_for")) or 0.0) + gap


def _kv_growth(old, new):
    """(growth, counted, changed) between two polls.

    growth: KV positions added by the lanes that held a request at both polls
    and did not drop (`counted` of them). A lane's position is its request's
    prompt (prefilled so far, a prefix served from the cache included) plus
    the tokens it generated, so the growth is prefill and decode work together.
    changed: lanes that held a request at only one of the polls (one started,
    or one ended) or whose position dropped (it switched requests); their work
    in the interval is not counted. A lane that switched requests and still
    grew is counted, and then its growth can include the new request's cached
    prefix. growth is None when the engine publishes no usable per-lane
    position at both polls; 0.0 with nothing changed is a measurement."""
    if old is None or new is None:
        return None, 0, 0
    a, b = old.get("lanes") or {}, new.get("lanes") or {}
    if not a or not b:
        return None, 0, 0
    total, counted, changed, seen = 0.0, 0, 0, 0
    for lane, lb in b.items():
        ua, ub = _finite((a.get(lane) or {}).get("used")), _finite(lb.get("used"))
        if ua is None or ub is None:
            continue
        seen += 1
        if ua > 0 and ub >= ua:
            total += ub - ua
            counted += 1
        elif ua > 0 or ub > 0:
            changed += 1
    if not seen:
        return None, 0, 0
    return total, counted, changed


def _kv_rate(old, new):
    """Live KV growth per second for one poll interval, or None: unpublished,
    or no lane counted while some lane changed (the work is unknown, not 0)."""
    growth, counted, changed = _kv_growth(old, new)
    if growth is None or (counted == 0 and changed > 0):
        return None
    return _div(growth, _dt(new, old))


def _kv_window(history):
    """(growth, seconds) summed over the consecutive sample pairs of the window
    whose growth is known, as _kv_rate defines it: a pair without usable
    per-lane positions, or with no lane counted but some lane changed, is
    skipped in both sums, not read as 0 growth. (None, None) when no pair is
    known."""
    if history is None or len(history) < 2:
        return None, None
    items = list(history)
    total, secs, kept = 0.0, 0.0, 0
    for old, new in zip(items, items[1:]):
        g, counted, changed = _kv_growth(old, new)
        if g is None:
            continue
        dt = _dt(new, old)
        if dt is None or (counted == 0 and changed > 0):
            continue
        total += g
        secs += dt
        kept += 1
    return (total, secs) if kept else (None, None)


def _span(history):
    if history is None or len(history) < 2:
        return None, None
    return history[0], history[-1]


# ---------------- formatting ----------------

def _n(v, fmt=format_num):
    """Formatted measurement, or 'n/a' when the engine did not publish it."""
    f = _finite(v)
    return "n/a" if f is None else fmt(f)


def _i(v):
    return _n(v, lambda f: f"{int(f):,}")


def _pct(num, den, digits=1, gap="n/a"):
    p = _div(num, den)
    return gap if p is None else f"{p * 100:.{digits}f}%"


def _fixed(v, digits=1, gap="—"):
    f = _finite(v)
    return gap if f is None else f"{f:.{digits}f}"


def _lat(seconds):
    """format_latency() with two decimals below 10 ms: it rounds sub-ms values
    to '0ms', which would read as a measured zero."""
    if seconds is None:
        return "—"
    if seconds < 0.01:
        return f"{seconds * 1000:.2f}ms"
    return format_latency(seconds)


def _tps(v):
    return f"{format_speed(v)} tok/s"


def _hist_txt(h, fmt=_lat):
    """'avg … p50 … p90 … p99 … (n=…)' for one histogram triple.

    n/a: the engine did not publish the histogram; '—': nothing observed yet;
    '~' interpolated inside a bucket; '>' past the last finite bucket.
    """
    if not h:
        return "n/a (not reported)"
    buckets, count, total = h
    q = quantile_strs(buckets, count, fmt=fmt)
    avg = _div(total, count)
    avg_txt = "—" if avg is None else fmt(avg)
    return f"avg {avg_txt}  p50 {q[0]}  p90 {q[1]}  p99 {q[2]}  (n={_n(count)})"


def _fmt_map(mapping, order=(), sep=" · "):
    """'a 1 · b 2 · others 0': non-zero keys, known ones first in `order`, then
    any key the engine added. Zero entries are measurements, so they are
    summarised instead of dropped; an absent family is a gap, not zeros."""
    if not mapping:
        return "n/a (not reported)"
    keys = [k for k in order if k in mapping]
    keys += sorted(k for k in mapping if k not in keys)
    shown = [k for k in keys if mapping[k]]
    text = sep.join(f"{k} {format_num(mapping[k])}" for k in shown)
    if len(shown) < len(keys):
        text += (sep if text else "") + ("others 0" if shown else "all 0")
    return text


def _mode_txt(v):
    """TURNRESUME mode gauges: 0 off, 1 on, 2 asked for but fell back."""
    f = _finite(v)
    if f is None:
        return "n/a"
    return {0: "off", 1: "on", 2: "fell back"}.get(int(f), f"mode {int(f)}")


def _label(text, width=21):
    return f"{text:<{width}}"


def _draw_parts(stdscr, y, x, width, label, parts, sep=" · ", value_color=COLOR_VALUE, label_width=21):
    """One logical row of fields, wrapped onto continuation rows instead of
    clipped at the frame edge (a long-running server's counters widen every
    field). A field wider than a whole row is split at its own ' · '
    separators (a breakdown such as the finish reasons); an item still wider
    than the row breaks between words, and only a single word wider than the
    row is cut by characters. Returns the next y."""
    lab = _label(label, label_width)
    room = max(10, width - len(lab) - 4)      # "│ " + label + " " + one spare column
    fields = []
    for part in parts:
        if not part:
            continue
        if len(part) <= room:
            fields.append(part)
            continue
        for item in part.split(" · "):
            if len(item) <= room:
                fields.append(item)
                continue
            # an item still wider than the row breaks between words; only a
            # single word wider than the row is cut by characters
            chunk = ""
            for word in item.split(" "):
                while len(word) > room:
                    if chunk:
                        fields.append(chunk)
                        chunk = ""
                    fields.append(word[:room])
                    word = word[room:]
                candidate = word if not chunk else chunk + " " + word
                if chunk and len(candidate) > room:
                    fields.append(chunk)
                    chunk = word
                else:
                    chunk = candidate
            if chunk:
                fields.append(chunk)
    lines, line = [], ""
    for part in fields:
        candidate = part if not line else line + sep + part
        if line and len(candidate) > room:
            lines.append(line)
            line = part
        else:
            line = candidate
    if line:
        lines.append(line)
    for i, text in enumerate(lines or [""]):
        draw_row(stdscr, y, x, lab if i == 0 else _label("", label_width), text, width,
                 value_color=value_color)
        y += 1
    return y


# ---------------- drawing ----------------

def draw(stdscr, cur, prev, history, start_time, host, port, interval, model_name,
         rate_hist=None, ctx_len=None):
    stdscr.erase()
    height, width = stdscr.getmaxyx()
    x, y = 0, 0
    title = "veloGB10 Performance Dashboard"
    try:
        stdscr.addstr(y, x, "╔" + "═" * (width - 2) + "╗", curses.color_pair(COLOR_BORDER) | curses.A_BOLD)
        y += 1
        tpad = max(0, (width - 2 - len(title)) // 2)
        line = "║" + " " * tpad + title + " " * max(0, width - 2 - tpad - len(title)) + "║"
        stdscr.addstr(y, x, line[:width], curses.color_pair(COLOR_TITLE) | curses.A_BOLD)
        y += 1
        info = (f"  Backend: velogb10  Model: {model_name or 'unknown'}  Host: {host}:{port}"
                f"  Uptime: {format_uptime(time.time() - start_time)}")
        stdscr.addstr(y, x, "║" + info[: width - 2].ljust(width - 2) + "║", curses.color_pair(COLOR_DIM))
        y += 1
        stdscr.addstr(y, x, "╚" + "═" * (width - 2) + "╝", curses.color_pair(COLOR_BORDER) | curses.A_BOLD)
        y += 1
    except curses.error:
        pass

    if cur.get("_error"):
        try:
            stdscr.addstr(y, x, f"  Status: DOWN  {cur['_error']}"[:width],
                          curses.color_pair(COLOR_RED) | curses.A_BOLD)
        except curses.error:
            pass
        stdscr.refresh()
        return
    y += 1
    y = _draw_status(stdscr, y, x, width, cur, ctx_len)
    first, last = _span(history)
    y = _draw_throughput(stdscr, y, x, width, cur, prev, history, first, last, interval, rate_hist)
    y = _draw_kv(stdscr, y, x, width, cur)
    y = _draw_spec(stdscr, y, x, width, cur, first, last)
    y = _draw_prefix(stdscr, y, x, width, cur, first, last)
    y = _draw_latency(stdscr, y, x, width, cur)
    y = _draw_requests(stdscr, y, x, width, cur)
    y = _draw_host(stdscr, y, x, width, cur)

    try:
        stdscr.addstr(y, x, "─" * width, curses.color_pair(COLOR_BORDER))
        y += 1
        footer = (f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  |  q=quit  r=reset  c=clear rates  "
                  f"|  {interval}s refresh  |  window {len(history)} samples")
        stdscr.addstr(y, x, footer[:width], curses.color_pair(COLOR_DIM))
    except curses.error:
        pass
    stdscr.refresh()


def _draw_status(stdscr, y, x, width, cur, ctx_len):
    alive = _finite(cur.get("engine_alive"))
    health = cur.get("health")
    busy, age = _finite(cur.get("scheduler_busy")), _finite(cur.get("scheduler_last_step_age_seconds"))
    running = _finite(cur.get("requests_running"))
    running_for = _finite(cur.get("running_for"))
    if alive == 0 or health == "dead":
        state, color = "DEAD (engine stopped serving; /health answers 503)", COLOR_RED
    elif age is not None and age > STALL_AGE_S and busy == 1:
        # docs/OPERATIONS.md: the alert rule, verbatim (busy == 1 AND age > 120)
        state, color = f"POSSIBLE STALL (decoding; nothing completed for {age:.0f}s)", COLOR_RED
    elif (age is not None and age > STALL_AGE_S and busy != 1 and (running or 0) > 0
          and running_for is not None and running_for >= STALL_AGE_S):
        # the HELP text's second case (a stall in the first request's prefill).
        # A request arriving after a long idle reads running > 0 while the age
        # still counts the idle time, which OPERATIONS.md calls expected, so
        # this needs the requests to have stayed in flight for the threshold too
        state, color = f"CHECK (in flight {running_for:.0f}s; nothing completed for {age:.0f}s)", COLOR_RED
    elif alive is None and health is None:
        state, color = "n/a (no liveness gauge, /health unreadable)", COLOR_DIM
    elif cur.get("busy") is None:
        state, color = "OK (traffic gauges incomplete)", COLOR_DIM
    elif cur["busy"]:
        state, color = "OK (BUSY)", COLOR_WARN
    else:
        state, color = "OK (IDLE)", COLOR_GREEN
    try:
        stdscr.addstr(y, x, f"  Status: {state}"[:width], curses.color_pair(color) | curses.A_BOLD)
    except curses.error:
        pass
    y += 1
    build = cur.get("build") or {}
    commit = build.get("commit") or ""
    version = build.get("version")
    build_txt = "n/a" if not version else (f"v{version}" + (f" ({commit[:7]})" if commit and commit != "unknown" else "")
                                           + (" dirty" if build.get("dirty") == "1" else ""))
    tel = cur.get("tel") or {}
    up = _finite(cur.get("uptime_seconds"))
    parts = [f"engine up {format_uptime(up) if up is not None else 'n/a'}", f"build {build_txt}",
             f"TP {_i(tel.get('tp_width'))}", f"lanes {_i(cur.get('max_batch'))}",
             f"window {_n(ctx_len)} tok"]
    req = _finite(cur.get("max_batch_requested"))
    if req is not None and _finite(cur.get("max_batch")) is not None and req != cur["max_batch"]:
        parts.append(f"--max-batch {int(req)} capped")
    return _draw_plain(stdscr, y, x, width, parts, COLOR_DIM)


def _draw_plain(stdscr, y, x, width, parts, color, indent="  ", sep="   "):
    """Unboxed info fields, wrapped onto further rows instead of cut at the
    frame edge. Returns the next y."""
    room = max(10, width - len(indent) - 1)
    lines, line = [], ""
    for part in parts:
        candidate = part if not line else line + sep + part
        if line and len(candidate) > room:
            lines.append(line)
            line = part
        else:
            line = candidate
    if line:
        lines.append(line)
    for text in lines:
        try:
            stdscr.addstr(y, x, (indent + text)[:width], curses.color_pair(color))
        except curses.error:
            pass
        y += 1
    return y


def _hist_point(s):
    """(decode sum, decode count, prompt sum, prompt count) of the per-request
    histograms in one sample; None for a family the sample lacks."""
    out = []
    for short in ("decode_tps", "prefill_tps"):
        h = ((s or {}).get("hist") or {}).get(short)
        out += [h[2], h[1]] if h else [None, None]
    return tuple(out)


def _per_request(now, base, i):
    """Mean per-request rate of the requests finished between two histogram
    points (i = 0 decode, 2 prompt/TTFT), or None: no point, a missing or
    reset family, or no request finished (a gap, never a 0)."""
    if now is None or base is None or len(now) < i + 2 or len(base) < i + 2:
        return None
    s1, n1, s0, n0 = (_finite(v) for v in (now[i], now[i + 1], base[i], base[i + 1]))
    if None in (s1, n1, s0, n0) or s1 < s0:
        return None
    return _div(s1 - s0, n1 - n0)


def _spark(points):
    """common.sparkline, except that a window whose measured values are all 0
    draws them as ▁: sparkline() draws such a window entirely as gaps (·)."""
    if any(v is not None for v in points) and all(v is None or v <= 0 for v in points):
        return "".join("·" if v is None else "▁" for v in points)
    return sparkline(points)


def _draw_throughput(stdscr, y, x, width, cur, prev, history, first, last, interval, rate_hist):
    _, _, kv_changed = _kv_growth(prev, cur)
    kv_live = _kv_rate(prev, cur)
    kv_sum, kv_secs = _kv_window(history)
    kv_avg = _div(kv_sum, kv_secs)
    win_dt = _dt(last, first)
    # The engine publishes no complete live prefill or generation token count
    # (both token totals move at request end), so the TG and prompt charts plot
    # its own per-request rates: the mean over the requests that finished
    # since the previous chart point, a gap when none did. The base is the
    # last chart point, not the previous poll: a key press re-polls early, the
    # chart drops that sample, and a request finishing in it must still land
    # in the next point.
    point = _hist_point(cur)
    if rate_hist and len(rate_hist[-1]) >= 8:
        base = rate_hist[-1][4:8]
    else:
        base = _hist_point(prev) if prev is not None else None
    tg_req, pp_req = _per_request(point, base, 0), _per_request(point, base, 2)
    if rate_hist is not None:
        append_rate_sample(rate_hist, cur["t"], kv_live, tg_req, pp_req, *point, min_gap=interval * 0.9)

    draw_box_start(stdscr, y, x, width, "Throughput")
    y += 1
    live_color = COLOR_GOOD if (kv_live or 0) > 0 else COLOR_DIM
    y = _draw_parts(stdscr, y, x, width, "KV growth (live):", [
        f"{format_speed(kv_live)} pos/s   avg {format_speed(kv_avg)}",
        "prefill + decode of the lanes busy at both polls",
        f"{kv_changed} lane(s) skipped: request started, ended or switched" if kv_changed else ""],
        sep="   ", value_color=live_color)
    d_gen = _delta(last, first, "generation_tokens_total")
    d_prompt = _delta(last, first, "prompt_tokens_total")
    d_cached = _delta(last, first, "prompt_tokens_cached_total")
    y = _draw_parts(stdscr, y, x, width, "Finished (window):", [
        f"gen {_tps(_div(d_gen, win_dt))}",
        f"prompt {_tps(_div(d_prompt, win_dt))} ({_pct(d_cached, d_prompt, 0, '—')} cached)",
        "counted when a request ends"], sep="   ")
    d_dec_n = _hist_delta(last, first, "decode_tps", 1)
    d_dec_s = _hist_delta(last, first, "decode_tps", 2)
    d_pre_n = _hist_delta(last, first, "prefill_tps", 1)
    d_pre_s = _hist_delta(last, first, "prefill_tps", 2)
    y = _draw_parts(stdscr, y, x, width, "Per request (window):", [
        f"decode avg {_tps(_div(d_dec_s, d_dec_n))} (n={_n(d_dec_n)})",
        f"prompt/TTFT avg {_tps(_div(d_pre_s, d_pre_n))} (n={_n(d_pre_n)})",
        "(cached prompt and queue included)"], sep="   ")
    tel = cur.get("tel") or {}
    steps_live = _div(_delta(cur, prev, "scheduler_steps_total"), _dt(cur, prev))
    y = _draw_parts(stdscr, y, x, width, "Scheduler:", [
        f"{_fixed(steps_live)} rounds/s",
        f"step interval p50 {_fixed(tel.get('step_ms_p50'))} ms · p90 {_fixed(tel.get('step_ms_p90'))} ms",
        f"(last {_i(tel.get('step_samples'))} steps, start to start, idle gaps included)"], sep="   ")
    lanes = cur.get("lanes") or {}
    holding = None if not lanes else sum(1 for lane in lanes.values() if (lane.get("used") or 0) > 0)
    y = _draw_parts(stdscr, y, x, width, "Requests:", [
        f"running {_i(cur.get('requests_running'))}/{_i(cur.get('max_batch'))}",
        f"waiting {_i(cur.get('requests_waiting'))}",
        f"lanes holding KV {_i(holding)}/{_i(len(lanes) if lanes else None)}"])
    if rate_hist is not None and len(rate_hist) >= 2:
        series = [(name, [r[i] if len(r) > i else None for r in rate_hist])
                  for i, name in ((1, "KV growth"), (2, "TG/req"), (3, "Prompt/TTFT"))]

        def label_of(name, pts):
            return f"{name} 120s [{format_speed(max((v for v in pts if v is not None), default=None))}]:"

        # the bars show the newest points that fit, and the [peak] is taken over
        # exactly those points; 3 spare columns absorb a peak over fewer points
        # formatting wider (999.0 vs 1.0K)
        room = max(1, width - max(len(label_of(n, p)) for n, p in series) - 5 - 3)
        charts = [(label_of(name, pts[-room:]), pts[-room:]) for name, pts in series]
        pad = max(len(label) for label, _ in charts)
        for label, shown in charts:
            draw_row(stdscr, y, x, label.ljust(pad), f"[{_spark(shown)}]", width)
            y += 1
    draw_box_end(stdscr, y, x, width)
    return y + 1


def _draw_kv(stdscr, y, x, width, cur):
    draw_box_start(stdscr, y, x, width, "KV positions (one position = one token of one lane)")
    y += 1
    cap, used = _finite(cur.get("kv_positions_capacity")), _finite(cur.get("kv_positions_used"))
    pct = _div(used, cap)
    if pct is None:
        draw_row(stdscr, y, x, "KV in use:", "n/a (this server publishes no KV position gauges)", width,
                 value_color=COLOR_DIM)
    else:
        pct = max(0.0, pct * 100)
        draw_bar_row(stdscr, y, x, "KV in use:", pct, width,
                     COLOR_GREEN if pct < 70 else COLOR_WARN if pct < 90 else COLOR_RED)
    y += 1
    lanes = cur.get("lanes") or {}
    windows = [lane.get("capacity") for lane in lanes.values() if lane.get("capacity")]
    peaks = [lane.get("peak") for lane in lanes.values() if lane.get("peak") is not None]
    longest = _div(max(peaks), max(windows)) if peaks and windows else None
    y = _draw_parts(stdscr, y, x, width, "Positions:", [
        f"used {_n(used)} / {_n(cap)}",
        f"peak {_n(cur.get('kv_positions_peak'))}",
        f"kept by idle lanes for the prefix cache {_n(cur.get('kv_positions_cached'))}",
        f"longest lane context {_pct(longest, 1, 1) if longest is not None else 'n/a'} of its window"])
    parts = []
    for lane in sorted(lanes):
        d = lanes[lane]
        txt = f"L{lane} {_n(d.get('used'))}/{_n(d.get('capacity'))}"
        if d.get("peak") is not None:
            txt += f" pk {_n(d.get('peak'))}"
        if d.get("cached"):
            txt += f" kept {_n(d.get('cached'))}"
        parts.append(txt)
    y = _draw_parts(stdscr, y, x, width, "Per lane:", parts or ["n/a (not reported)"])
    kinds = cur.get("kv_bytes") or {}
    total = sum(kinds.values()) if kinds else None
    mode = _finite(cur.get("kv_vmm_mode"))
    mode_txt = "n/a" if mode is None else KV_POOL_MODES.get(int(mode), f"mode {int(mode)}")
    alloc = [f"{k} {format_bytes(kinds[k])}" for k in KV_KINDS if k in kinds]
    alloc += [f"{k} {format_bytes(v)}" for k, v in sorted(kinds.items()) if k not in KV_KINDS]
    y = _draw_parts(stdscr, y, x, width, "Allocated at boot:", (alloc or ["n/a (not reported)"]) + [
        f"= {_n(total, format_bytes)} ({_n(_div(total, cap), format_bytes)}/position"
        + (", this head's share" if (_finite((cur.get('tel') or {}).get('tp_width')) or 1) > 1 else "") + ")",
        f"backing {mode_txt}"] + ([f"pool mapped {_n(cur.get('kv_vmm_mapped_bytes'), format_bytes)}"
                                   f" / {_n(cur.get('kv_vmm_pool_bytes'), format_bytes)}"] if mode else []))
    draw_box_end(stdscr, y, x, width)
    return y + 1


def _draw_spec(stdscr, y, x, width, cur, first, last):
    draw_box_start(stdscr, y, x, width, "Speculation (the EXL3 server adds a request's counts when it ends)")
    y += 1
    d_draft = _delta(last, first, "spec_draft_tokens_total")
    d_acc = _delta(last, first, "spec_accepted_tokens_total")
    d_rounds = _delta(last, first, "spec_rounds_total")
    d_emit = _delta(last, first, "spec_emitted_tokens_total")
    acc_win = _div(d_acc, d_draft)
    acc_color = COLOR_VALUE if acc_win is None else COLOR_GREEN if acc_win >= 0.6 else COLOR_WARN
    y = _draw_parts(stdscr, y, x, width, "Draft acceptance:", [
        f"window {_pct(d_acc, d_draft, 1, '—')}",
        f"lifetime {_pct(cur.get('spec_accepted_tokens_total'), cur.get('spec_draft_tokens_total'))}"
        f" ({_n(cur.get('spec_accepted_tokens_total'))}/{_n(cur.get('spec_draft_tokens_total'))})"],
        value_color=acc_color)
    # emitted = accepted + 1 per round (HELP). On EXL3 a round is a lane-round:
    # round_account (exl3_serve/mtp_round.rs) adds 1 per lane, so a packed
    # verify serving two requests counts twice. emitted / rounds is therefore
    # tokens per request-round, as the engine's own [mtp-stats] tok/round.
    y = _draw_parts(stdscr, y, x, width, "Yield:", [
        f"window {_fixed(_div(d_emit, d_rounds), 2)} tok/round",
        f"lifetime {_fixed(_div(cur.get('spec_emitted_tokens_total'), cur.get('spec_rounds_total')), 2)}"
        f" ({_n(cur.get('spec_rounds_total'))} rounds)"])
    arms = cur.get("lane_rounds") or {}
    active = cur.get("lane_pack_active")
    if active is None:
        pack_txt = "packing n/a"
    elif active[0]:
        pack_txt = "packing active"
    else:
        pack_txt = "packing inactive" + (f" ({active[1]})" if active[1] else "")
    disabled = ("packed arm disabled after a failure (restart to re-enable)"
                if _finite(cur.get("lane_pack_disabled")) else "")
    y = _draw_parts(stdscr, y, x, width, "Rounds by arm:", [_fmt_map(arms, LANE_ARMS), pack_txt, disabled])
    tel = cur.get("tel") or {}
    mode = tel.get("mode") if isinstance(tel.get("mode"), str) else None
    win = []
    for key in ("mtp", "dflash2", "dflash"):
        sec = tel.get(key) if isinstance(tel.get(key), dict) else {}
        yld = _finite(sec.get("yield_tok_per_step"))
        if yld is not None:
            win.append(f"{key} yield {yld:.2f} tok/step")
    # Only the batch (NVFP4) paths call tel::publish_*; the EXL3 server never
    # does, so its /health mode stays "none" while speculation runs.
    if mode is None:
        mode_txt = "/health live window n/a"
    elif mode == "none":
        mode_txt = "no /health live window"
    else:
        mode_txt = f"/health live window {mode}" + (": " + ", ".join(win) if win else "")
    y = _draw_parts(stdscr, y, x, width, "MTP off / re-probe:", [
        f"off events {_n(cur.get('spec_mtp_off_events_total'))}",
        f"re-probes {_n(cur.get('spec_mtp_reprobes_total'))} (back on {_n(cur.get('spec_mtp_reprobe_ok_total'))})",
        mode_txt])
    draw_box_end(stdscr, y, x, width)
    return y + 1


def _draw_prefix(stdscr, y, x, width, cur, first, last):
    draw_box_start(stdscr, y, x, width, "Prefix cache")
    y += 1
    d_prompt = _delta(last, first, "prompt_tokens_total")
    d_cached = _delta(last, first, "prompt_tokens_cached_total")
    y = _draw_parts(stdscr, y, x, width, "Prompt cached:", [
        f"window {_pct(d_cached, d_prompt, 1, '—')}",
        f"lifetime {_pct(cur.get('prompt_tokens_cached_total'), cur.get('prompt_tokens_total'))}"
        f" ({_n(cur.get('prompt_tokens_cached_total'))} of {_n(cur.get('prompt_tokens_total'))} tok,"
        f" finished requests)"])
    y = _draw_parts(stdscr, y, x, width, "Prefix pool:", [
        f"{_n(cur.get('prefix_pool_bytes'), format_bytes)} / {_n(cur.get('prefix_pool_cap_bytes'), format_bytes)}",
        f"entries {_n(cur.get('prefix_pool_entries'))}",
        f"hits {_n(cur.get('prefix_pool_hits_total'))} ({_n(cur.get('prefix_pool_hit_tokens_total'))} tok)",
        f"misses {_n(cur.get('prefix_pool_misses_total'))}",
        f"evicted {_n(cur.get('prefix_pool_evictions_total'))}",
        f"refused {_n(cur.get('prefix_pool_refused_total'))}"])
    y = _draw_parts(stdscr, y, x, width, "Turn resume:", [
        f"resume {_mode_txt(cur.get('turn_mode_resume'))}"
        f" · next-turn prefill {_mode_txt(cur.get('turn_mode_next_turn_prefill'))}",
        f"hits {_n(cur.get('turn_hits_total'))} ({_n(cur.get('turn_hit_tokens_total'))} tok)",
        f"misses {_fmt_map(cur.get('turn_misses') or {}, TURN_MISS_ORDER)}"])
    y = _draw_parts(stdscr, y, x, width, "SSD spill:", [
        f"writes {_n(cur.get('kv_spill_writes_total'))}",
        f"hits {_n(cur.get('kv_spill_hits_total'))}",
        f"misses (recompute) {_n(cur.get('kv_spill_misses_recompute_total'))}",
        f"held {_n(cur.get('kv_spill_bytes'), format_bytes)}"])
    draw_box_end(stdscr, y, x, width)
    return y + 1


def _draw_latency(stdscr, y, x, width, cur):
    draw_box_start(stdscr, y, x, width, "Requests since boot (engine histograms, one sample per request)")
    y += 1
    hist = cur.get("hist") or {}
    rows = (("TTFT (queue+prefill):", hist.get("ttft"), _lat),
            ("End to end:", hist.get("e2e"), _lat),
            ("Decode tok/s:", hist.get("decode_tps"), format_speed),
            ("Prompt/TTFT tok/s:", hist.get("prefill_tps"), format_speed))
    for label, h, fmt in rows:
        y = _draw_parts(stdscr, y, x, width, label, [_hist_txt(h, fmt)])
    draw_box_end(stdscr, y, x, width)
    return y + 1


def _draw_requests(stdscr, y, x, width, cur):
    draw_box_start(stdscr, y, x, width, "Admission")
    y += 1
    finish = cur.get("finish") or {}
    total = sum(finish.values()) if finish else None
    y = _draw_parts(stdscr, y, x, width, "Finished:", [f"{_n(total)} total", _fmt_map(finish, FINISH_ORDER)])
    over = cur.get("over_cap") or {}
    y = _draw_parts(stdscr, y, x, width, "Beyond the lanes:", [
        f"queued {_n(over.get('queued'))}",
        f"refused at --max-waiting {_n(cur.get('requests_rejected_total'))}",
        f"streams cut for backlog {_n(cur.get('streams_cancelled_backlog_total'))}"])
    draw_box_end(stdscr, y, x, width)
    return y + 1


def _draw_host(stdscr, y, x, width, cur):
    draw_box_start(stdscr, y, x, width, "Host (head process)")
    y += 1
    y = _draw_parts(stdscr, y, x, width, "Memory:", [
        f"RSS {_n(cur.get('process_rss_bytes'), format_bytes)}",
        f"box available {_n(cur.get('mem_available_bytes'), format_bytes)}"
        f" (min since boot {_n(cur.get('mem_min_available_bytes'), format_bytes)})"])
    th = cur.get("thermal") or {}
    now, peak, soft = _finite(th.get("now")), _finite(th.get("peak")), _finite(th.get("soft"))
    guard = _finite(cur.get("thermal_guard"))
    # thermal.rs: the readings start at 0 ("no reading yet"), the soft/hard
    # limits keep built-in defaults until the guard starts, and counters()
    # publishes all four either way. So they are readings only while the guard
    # runs (thermal_guard 1; 0 = off, or not started) and above 0.
    if not guard:
        parts = [f"guard {'n/a' if guard is None else 'off or not started'} (no temperature readings)"]
        hot = False
    else:
        now = now if now else None
        peak = peak if peak else None
        hot = now is not None and soft is not None and now >= soft
        parts = [f"now {_fixed(now, 1, 'n/a')}°C", f"peak {_fixed(peak, 1, 'n/a')}°C",
                 f"limits soft {_fixed(soft, 0, 'n/a')} / hard {_fixed(th.get('hard'), 0, 'n/a')}°C",
                 "guard on"]
    y = _draw_parts(stdscr, y, x, width, "Thermal:", parts, value_color=COLOR_RED if hot else COLOR_VALUE)
    bad = sum(v for v in (_finite(cur.get("graph_capture_invalidated_total")),
                          _finite(cur.get("graph_capture_failed_total")),
                          _finite(cur.get("log_lines_dropped_total"))) if v)
    y = _draw_parts(stdscr, y, x, width, "Process:", [
        f"threads {_i(cur.get('thread_count'))}",
        f"fds {_i(cur.get('open_fds'))}",
        f"CUDA graphs {_i(cur.get('graph_cache_entries'))}",
        f"captures invalidated {_n(cur.get('graph_capture_invalidated_total'))}"
        f" / failed {_n(cur.get('graph_capture_failed_total'))}",
        f"log lines dropped {_n(cur.get('log_lines_dropped_total'))}"],
        value_color=COLOR_WARN if bad else COLOR_VALUE)
    draw_box_end(stdscr, y, x, width)
    return y + 1
