"""DGPP backend: dgpp_* Prometheus families plus the JSON /metrics snapshot.

DGPP (HawkBearPig/dgpp) answers /metrics (and /v1/metrics) with JSON and serves
the Prometheus text exposition at /metrics/prometheus. One poll reads both:

  /metrics/prometheus  counters, gauges, labelled breakdowns and the latency
                       histograms the JSON form cannot carry; every sample has
                       a model_name label naming the served model
  /metrics (JSON)      live prefill progress (prefill.requests), the NVMe cold
                       tier (nvme_cache) and the prefix-cache and admission
                       settings that the text form does not publish

Counters accumulate for the engine lifetime and reset when the engine is
recreated. The engine publishes no uptime gauge, so a counter that goes
backwards (or a different model or build answering on the port) marks a
restart, and the rate window is dropped instead of producing a negative rate.

Rank 0's counters already describe the whole tensor-parallel world; the
dgpp_rank_* families add each rank's own share. Metric meanings below follow
the engine's HELP text, docs/openai-compatibility.md and docs/operations.md;
the decode and prefill pace use the same formulas as the engine's own stats
log line (src/serve/serve_stats.cpp). Anything the engine does not publish
renders as an explicit gap, never as a fabricated zero.
"""

import curses
import json
import time
import urllib.error
from datetime import datetime

from . import common
from .common import (
    COLOR_BORDER, COLOR_DIM, COLOR_GOOD, COLOR_GREEN, COLOR_HEADER, COLOR_RED,
    COLOR_TITLE, COLOR_VALUE, COLOR_WARN, append_rate_sample, draw_bar_row,
    draw_box_end, draw_box_start, draw_row, fetch_json, fetch_metrics_labeled,
    format_bytes, format_latency, format_num, format_speed, format_uptime,
    quantile_strs, sparkline_fit,
)

PREFIX = "dgpp_"
PROM_PATH = "/metrics/prometheus"
JSON_PATH = "/metrics"

# Labels that say where a sample comes from rather than break a family down.
ORIGIN_LABELS = {"model_name"}

# key -> (family without the dgpp_ prefix, label match, combine label sets).
# TTFT is split by prefix_cache="hit"|"miss" over one bucket layout; summing
# the cumulative counts per bound gives the histogram of the union.
HISTOGRAMS = {
    "ttft": ("time_to_first_token_seconds", {}, True),
    "ttft_hit": ("time_to_first_token_seconds", {"prefix_cache": "hit"}, False),
    "ttft_miss": ("time_to_first_token_seconds", {"prefix_cache": "miss"}, False),
    "queue": ("request_queue_time_seconds", {}, False),
    "prep_queue": ("preparation_queue_time_seconds", {}, False),
    "prep_work": ("preparation_work_seconds", {}, False),
    "prefill": ("request_prefill_time_seconds", {}, False),
    "decode": ("request_decode_time_seconds", {}, False),
    "e2e": ("e2e_request_latency_seconds", {}, False),
    "tpot": ("request_time_per_output_token_seconds", {}, False),
    "itl": ("inter_token_latency_seconds", {}, False),
    "step": ("decode_step_duration_seconds", {}, False),
    "prompt_len": ("request_prompt_tokens", {}, False),
    "gen_len": ("request_generation_tokens", {}, False),
}

# Cumulative counters that only grow within one engine lifetime.
MONOTONIC = ("requests_total", "generation_tokens_total", "prompt_tokens_total",
             "decode_steps_total")

# dgpp_request_finished_total{reason}: the documented reasons, in display order.
FINISH_ORDER = ("eos", "stop", "length", "cancelled", "pool_exhausted", "none")

# Scheduler counters older than this are flagged: per the docs a long
# synchronous prefill can leave pool and cumulative counters unchanged.
STALE_SNAPSHOT_S = 5.0

PREFILL_ROWS = 3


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


def _scalar(series, name):
    """Value of a family's single series that no breakdown label splits.

    Several such series (two models answering on one port would produce them)
    are ambiguous, so the value is unknown rather than one of them.
    """
    rows = [v for labels, v in _rows(series, name) if set(labels) <= ORIGIN_LABELS]
    return rows[0] if len(rows) == 1 else None


def _scalars(series):
    """{short_name: value} for every unsplit dgpp_ family, prefix stripped.

    The three unprefixed spec_decode_* samples at the top of the exposition are
    skipped: the engine keeps them for old scrapers and dgpp_spec_decode_*
    carries the same counts.
    """
    out = {}
    for name in series:
        if not name.startswith(PREFIX) or name.endswith("_bucket"):
            continue
        v = _scalar(series, name)
        if v is not None:
            out[name[len(PREFIX):]] = v
    return out


def _by(series, name, label):
    """{label_value: summed value} for one labelled family."""
    out = {}
    for labels, v in _rows(series, name):
        key = labels.get(label)
        if key is not None:
            out[key] = out.get(key, 0.0) + v
    return out


def _by_int(series, name, label):
    """_by() with integer keys (slots, draft positions); other keys are dropped."""
    out = {}
    for key, v in _by(series, name, label).items():
        try:
            out[int(key)] = v
        except (TypeError, ValueError):
            continue
    return out


def _hist(series, family, match, combine):
    """(buckets, count, sum) for one histogram; count and sum are None when the
    engine did not publish them.

    buckets is {upper_bound: cumulative_count}. Without `combine`, several label
    sets are ambiguous; with it, label sets must share one bucket layout to be
    summed. Either failure, or a bound that is not a usable number, makes the
    histogram unusable ({}, None, None) instead of mixing unrelated series.
    """
    base = PREFIX + family
    groups = {}
    for labels, v in _rows(series, base + "_bucket", **match):
        try:
            bound = float(labels.get("le"))
        except (TypeError, ValueError):
            continue
        if bound != bound or bound == -float("inf"):
            continue
        key = tuple(sorted((k, x) for k, x in labels.items() if k != "le"))
        group = groups.setdefault(key, {})
        if bound in group:
            return {}, None, None
        group[bound] = v
    if len(groups) > 1:
        if not combine or len({tuple(sorted(g)) for g in groups.values()}) > 1:
            return {}, None, None
    buckets = {}
    for group in groups.values():
        for bound, c in group.items():
            buckets[bound] = buckets.get(bound, 0.0) + c

    def total(suffix):
        rows = _rows(series, base + suffix, **match)
        if not rows or (len(rows) > 1 and not combine):
            return None
        return sum(v for _, v in rows)

    return buckets, total("_count"), total("_sum")


def _ranks(series):
    """{rank: {short_name: value, "info": {...}}} from the dgpp_rank_* families."""
    ranks = {}
    stem = PREFIX + "rank_"
    for name in series:
        if not name.startswith(stem) or name.endswith("_bucket"):
            continue
        short = name[len(stem):]
        for labels, v in _rows(series, name):
            try:
                rank = int(labels.get("rank"))
            except (TypeError, ValueError):
                continue
            entry = ranks.setdefault(rank, {})
            if short == "info":
                entry["info"] = {k: x for k, x in labels.items() if k not in ("rank", "model_name")}
            else:
                entry[short] = v
    return ranks


def _busy(s):
    """True when an occupancy gauge counts something, False only when all three
    are published and zero, None (unknown) otherwise."""
    traffic = [s.get("num_requests_running"), s.get("num_requests_waiting"),
               s.get("num_requests_prefilling")]
    if any(v > 0 for v in traffic if v is not None):
        return True
    if all(v is not None for v in traffic):
        return False
    return None


def _health(host, port):
    """/health body as a dict, including the 503 body of a failed engine
    ({"status": "failed", "model": ..., "error": ...}); urllib raises on 503,
    so fetch_json() would drop the failure reason. Goes through
    common.http_get (looked up at call time) like every other fetch."""
    try:
        body = common.http_get(f"http://{host}:{port}/health")
    except urllib.error.HTTPError as e:
        try:
            body = e.read().decode("utf-8")
        except Exception:
            return None
    except Exception:
        return None
    try:
        h = json.loads(body)
    except Exception:
        return None
    return h if isinstance(h, dict) else None


def _dict(v):
    return v if isinstance(v, dict) else {}


def sample(host, port):
    """One DGPP sample: wall time + the Prometheus families + the JSON extras."""
    t0 = time.time()
    flat, series, model = fetch_metrics_labeled(host, port, keep_buckets=True, path=PROM_PATH)
    s = {"t": t0, "_error": flat.get("_error"), "model": model}
    if s["_error"]:
        # The server answered but has no text exposition: say so instead of a
        # bare 404, because the JSON route alone is not enough for this view.
        if str(s["_error"]).startswith("HTTP Error"):
            snap = fetch_json(host, port, JSON_PATH)
            if isinstance(snap, dict) and isinstance(snap.get("scheduler"), dict):
                s["_error"] = (f"{PROM_PATH}: {s['_error']} (JSON {JSON_PATH} answers; "
                               f"this dashboard needs the Prometheus route, DGPP v0.1.0+)")
        return s

    s.update(_scalars(series))
    build = [labels for labels, _ in _rows(series, PREFIX + "build_info")]
    s["build"] = build[0] if len(build) == 1 else {}
    s["finished"] = _by(series, PREFIX + "request_finished_total", "reason")
    s["replays_by_slots"] = _by_int(series, PREFIX + "decode_batch_replays_by_slots_total", "slots")
    s["pos_attempts"] = _by_int(series, PREFIX + "spec_decode_num_draft_tokens_per_pos_total", "position")
    s["pos_accepts"] = _by_int(series, PREFIX + "spec_decode_num_accepted_tokens_per_pos_total", "position")
    s["hist"] = {key: _hist(series, fam, match, combine)
                 for key, (fam, match, combine) in HISTOGRAMS.items()}
    s["ranks"] = _ranks(series)
    s["busy"] = _busy(s)

    snap = fetch_json(host, port, JSON_PATH)
    ok = isinstance(snap, dict) and isinstance(snap.get("scheduler"), dict)
    s["json"] = ok
    snap = snap if ok else {}
    service = _dict(snap.get("service"))

    failed = s.get("engine_failed")
    if failed is None and isinstance(service.get("engine_failed"), bool):
        failed = service["engine_failed"]
    s["failed"] = None if failed is None else bool(failed)
    s["failure"] = None
    if s["failed"]:
        reason = (_health(host, port) or {}).get("error")
        s["failure"] = reason if isinstance(reason, str) and reason else None

    prefill = snap.get("prefill")
    reqs = None
    if isinstance(prefill, dict) and isinstance(prefill.get("requests"), list):
        reqs = []
        for r in prefill["requests"]:
            if not isinstance(r, dict):
                continue
            entry = {k: _finite(r.get(k)) for k in (
                "slot", "prompt_tokens", "processed_tokens", "cached_tokens",
                "computed_tokens", "remaining_tokens", "elapsed_ms")}
            entry["id"] = r.get("id") if isinstance(r.get("id"), str) else None
            reqs.append(entry)
    s["prefill_reqs"] = reqs
    nvme = snap.get("nvme_cache")
    s["nvme"] = nvme if isinstance(nvme, dict) else None
    s["pc"] = _dict(snap.get("prefix_cache"))
    s["admission"] = _dict(service.get("admission"))
    return s


def _restarted(prev, cur):
    """A different engine lifetime answers: another model or build, or a
    cumulative counter that went backwards."""
    if prev.get("model") and cur.get("model") and prev["model"] != cur["model"]:
        return True
    a = (prev.get("build") or {}).get("git_sha")
    b = (cur.get("build") or {}).get("git_sha")
    if a and b and a != b:
        return True
    for key in MONOTONIC:
        x, y = prev.get(key), cur.get(key)
        if x is not None and y is not None and y < x:
            return True
    return False


def tick(stdscr, args, state):
    cur = sample(args.host, args.port)
    prev = state["prev"]
    if prev and not cur.get("_error") and _restarted(prev, cur):
        # the window's deltas would straddle two counter lifetimes
        state["history"].clear()
        state["rate_hist"].clear()
        prev = None
    if cur.get("model"):
        # every sample names the model, so a restart onto another model shows
        state["model_name"] = cur["model"]
    elif not state["model_name"] and not cur.get("_error") and not state.get("dgpp_health_probed"):
        state["dgpp_health_probed"] = True
        model = (_health(args.host, args.port) or {}).get("model")
        if isinstance(model, str) and model:
            state["model_name"] = model
    if not cur.get("_error"):
        state["history"].append(cur)
    draw(stdscr, cur, prev, state["history"], state["start_time"], args.host, args.port,
         args.interval, state["model_name"], rate_hist=state["rate_hist"])
    state["prev"] = cur if not cur.get("_error") else prev


# ---------------- derived values ----------------

def _delta(new, old, key):
    """Counter change between two samples; None when either side lacks it or it
    went backwards (a restart the tick did not catch)."""
    if new is None or old is None:
        return None
    a, b = old.get(key), new.get(key)
    if a is None or b is None:
        return None
    d = b - a
    return d if d >= 0 else None


def _t_counters(s):
    """When the sample's counters were true: the scheduler publishes them once
    per engine pass, so they are scheduler_snapshot_age_seconds older than the
    poll. A long synchronous prefill can leave the snapshot seconds old; the
    next fresh sample then carries all that work, and dividing it by the poll
    interval alone would overstate every rate. The poll time comes from this
    dashboard's clock, so each poll's varying network delay remains in the
    estimate (a short window's decode share can read a little above 100%)."""
    age = _finite(s.get("scheduler_snapshot_age_seconds"))
    return s["t"] - age if age is not None and age >= 0 else s["t"]


def _dt(new, old):
    """Seconds the counters' interval spans between two samples, or None.

    None also when that interval is under half the poll gap: the newer
    snapshot went stale during the gap (a synchronous prefill), so a few
    tokens over a few milliseconds would read as a spike, and one snapshot
    seen twice would flicker between 0 and a gap on network jitter. The
    engine's own stats line likewise closes no interval shorter than its
    period (serve_stats.cpp).
    """
    if new is None or old is None:
        return None
    d = _t_counters(new) - _t_counters(old)
    wall = new["t"] - old["t"]
    if d <= 0 or wall <= 0 or d < 0.5 * wall:
        return None
    return d


def _div(num, den):
    """num / den, None when either is unknown or the denominator is not positive
    (a zero denominator is an absent measurement, not a zero ratio)."""
    num, den = _finite(num), _finite(den)
    if num is None or den is None or den <= 0:
        return None
    return num / den


def _scale(v, k):
    return None if v is None else v * k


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


def _onoff(v):
    if isinstance(v, bool):
        return "on" if v else "off"
    f = _finite(v)
    return "n/a" if f is None else ("on" if f else "off")


def _ms_txt(ms):
    """A millisecond setting as a duration; 0 means the target is disabled."""
    f = _finite(ms)
    if f is None:
        return "n/a"
    return "off" if f == 0 else format_latency(f / 1000.0)


def _lat(seconds):
    """format_latency() with two decimals below 10 ms: it rounds sub-ms
    values to '0ms', which would read as a measured zero."""
    if seconds is None:
        return "—"
    if seconds < 0.01:
        return f"{seconds * 1000:.2f}ms"
    return format_latency(seconds)


def _avg_ms_txt(v):
    """An engine-computed average in ms. DGPP's avg() returns 0.0 when the
    op count behind it is zero (generation_service.cpp), and that count is
    not published, so 0 is the engine's placeholder for 'no ops yet'."""
    f = _finite(v)
    return "n/a" if f is None or f == 0 else f"{f:.1f}"


def _hist_txt(h, fmt=_lat):
    """'avg … p50 … p90 … p99 … (n=…)' for one histogram triple.

    n/a: the engine did not publish the histogram; '—': nothing observed yet;
    '~' interpolated inside a bucket; '>' past the last finite bucket.
    """
    buckets, count, total = h if h else ({}, None, None)
    if count is None:
        return "n/a (not reported)"
    q = quantile_strs(buckets, count, fmt=fmt)
    avg = _div(total, count)
    avg_txt = "—" if avg is None else fmt(avg)
    return f"avg {avg_txt}  p50 {q[0]}  p90 {q[1]}  p99 {q[2]}  (n={_n(count)})"


def _split_txt(name_a, a, name_b, b, fmt=_lat):
    """Two histograms on one row: 'a avg … p50 … p90 … · b avg … p50 … p90 …'.
    Each side degrades on its own (n/a unpublished, — nothing observed)."""
    def side(name, h):
        buckets, count, total = h or ({}, None, None)
        if count is None:
            return f"{name} n/a"
        q = quantile_strs(buckets, count, fmt=fmt, qs=(0.5, 0.9))
        avg = _div(total, count)
        return f"{name} avg {'—' if avg is None else fmt(avg)} p50 {q[0]} p90 {q[1]}"

    if (a or (None, None, None))[1] is None and (b or (None, None, None))[1] is None:
        return "n/a (not reported)"
    return f"{side(name_a, a)} · {side(name_b, b)}"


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


# ---------------- drawing ----------------

def _label(text, width=21):
    return f"{text:<{width}}"


def _draw_parts(stdscr, y, x, width, label, parts, sep=" · ", value_color=COLOR_VALUE, label_width=21):
    """One logical row of fields, wrapped onto continuation rows instead of
    clipped at the frame edge: a long-running engine's counters widen every
    field, and a clipped row hides whatever it cut. Fields are never split.
    Returns the next y."""
    lab = _label(label, label_width)
    room = max(10, width - len(lab) - 4)      # "│ " + label + " " + one spare column
    lines, line = [], ""
    for part in parts:
        if not part:
            continue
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


def draw(stdscr, cur, prev, history, start_time, host, port, interval, model_name,
         rate_hist=None):
    stdscr.erase()
    height, width = stdscr.getmaxyx()
    x, y = 0, 0
    title = "DGPP Performance Dashboard"
    try:
        stdscr.addstr(y, x, "╔" + "═" * (width - 2) + "╗", curses.color_pair(COLOR_BORDER) | curses.A_BOLD)
        y += 1
        tpad = max(0, (width - 2 - len(title)) // 2)
        line = "║" + " " * tpad + title + " " * max(0, width - 2 - tpad - len(title)) + "║"
        stdscr.addstr(y, x, line[:width], curses.color_pair(COLOR_TITLE) | curses.A_BOLD)
        y += 1
        info = (f"  Backend: dgpp  Model: {model_name or 'unknown'}  Host: {host}:{port}"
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
    y = _draw_status(stdscr, y, x, width, cur)
    first, last = _span(history)

    # ---- Live throughput ----
    win_dt = _dt(last, first)
    pp_live = _div(_delta(cur, prev, "prompt_tokens_computed_total"), _dt(cur, prev))
    tg_live = _div(_delta(cur, prev, "generation_tokens_total"), _dt(cur, prev))
    d_comp = _delta(last, first, "prompt_tokens_computed_total")
    d_gen = _delta(last, first, "generation_tokens_total")
    d_pre_s = _delta(last, first, "prefill_seconds_total")
    d_step_s = _delta(last, first, "decode_step_seconds_total")
    d_steps = _delta(last, first, "decode_steps_total")
    d_mixed_s = _delta(last, first, "mixed_seconds_total")
    pp_avg = _div(d_comp, win_dt)
    tg_avg = _div(d_gen, win_dt)
    if rate_hist is not None:
        append_rate_sample(rate_hist, cur["t"], pp_live, tg_live, min_gap=interval * 0.9)

    draw_box_start(stdscr, y, x, width, "Live Throughput (delta-sampled)")
    y += 1
    # Prefill counts the tokens actually computed (attached prefixes excluded),
    # as the engine's stats line does; the engine pace divides them by the time
    # spent inside prefill calls (dgpp_prefill_seconds_total).
    y = _draw_parts(stdscr, y, x, width, "Prefill PP (wall):", [
        f"{format_speed(pp_live)} tok/s   avg {format_speed(pp_avg)}",
        f"engine {format_speed(_div(d_comp, d_pre_s))} tok/s"
        f" · {_fixed(_div(_scale(d_pre_s, 1000.0), d_comp), 2)} ms/tok"], sep="   ")
    tg_color = COLOR_GOOD if (tg_live or 0) >= 30 else COLOR_WARN if (tg_live or 0) > 0 else COLOR_DIM
    # Engine pace = decode step time over generated tokens (which include each
    # prefill's first token, as in the engine's stats line), and per pass.
    y = _draw_parts(stdscr, y, x, width, "Decode TG (wall):", [
        f"{format_speed(tg_live)} tok/s   avg {format_speed(tg_avg)}",
        f"pace {_fixed(_div(_scale(d_step_s, 1000.0), d_gen))} ms/tok"
        f" · {_fixed(_div(_scale(d_step_s, 1000.0), d_steps))} ms/step"], sep="   ", value_color=tg_color)
    # Mixed passes share one walk with prefill: their time is inside both the
    # prefill and the decode seconds, so the two shares can add up past 100%.
    y = _draw_parts(stdscr, y, x, width, "Engine time (window):", [
        f"decode {_pct(d_step_s, win_dt, 0, '—')} · prefill {_pct(d_pre_s, win_dt, 0, '—')} of wall",
        f"(mixed {_pct(d_mixed_s, win_dt, 0, '—')} counted in both)"], sep="   ")
    y = _draw_parts(stdscr, y, x, width, "Slots:", [
        f"running {_i(cur.get('num_requests_running'))}/{_i(cur.get('max_concurrent_requests'))}",
        f"waiting {_i(cur.get('num_requests_waiting'))}/{_i(cur.get('queue_limit'))}",
        f"prefilling {_i(cur.get('num_requests_prefilling'))}",
        f"pending admit {_i(cur.get('pending_admissions'))} / cancel {_i(cur.get('pending_cancellations'))}"])
    if rate_hist is not None and len(rate_hist) >= 2:
        pp_pts = [r[1] for r in rate_hist]
        tg_pts = [r[2] for r in rate_hist]
        pp_max = max((v for v in pp_pts if v is not None), default=None)
        tg_max = max((v for v in tg_pts if v is not None), default=None)
        pp_label = f"PP 120s [{format_speed(pp_max)}]:"
        tg_label = f"TG 120s [{format_speed(tg_max)}]:"
        draw_row(stdscr, y, x, pp_label, f"[{sparkline_fit(pp_pts, width - len(pp_label) - 5)}]", width)
        y += 1
        draw_row(stdscr, y, x, tg_label, f"[{sparkline_fit(tg_pts, width - len(tg_label) - 5)}]", width)
        y += 1
    draw_box_end(stdscr, y, x, width)
    y += 1

    y = _draw_prefill(stdscr, y, x, width, cur)
    y = _draw_kv(stdscr, y, x, width, cur)
    y = _draw_decode(stdscr, y, x, width, cur, first, last)
    y = _draw_prefix(stdscr, y, x, width, cur, first, last)
    y = _draw_latency(stdscr, y, x, width, cur)
    y = _draw_requests(stdscr, y, x, width, cur)
    y = _draw_world(stdscr, y, x, width, cur, first, last)

    try:
        stdscr.addstr(y, x, "─" * width, curses.color_pair(COLOR_BORDER))
        y += 1
        footer = (f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  |  q=quit  r=reset  c=clear rates  "
                  f"|  {interval}s refresh  |  window {len(history)} samples")
        stdscr.addstr(y, x, footer[:width], curses.color_pair(COLOR_DIM))
    except curses.error:
        pass
    stdscr.refresh()


def _draw_status(stdscr, y, x, width, cur):
    if cur.get("failed"):
        text = f"  Status: FAILED  {cur.get('failure') or 'dgpp_engine_failed = 1 (the service refuses work)'}"
        color = COLOR_RED
    else:
        busy = cur.get("busy")
        if busy is None:
            state, color = "n/a (occupancy gauges incomplete)", COLOR_DIM
        elif busy:
            state, color = "BUSY", COLOR_WARN
        else:
            state, color = "IDLE", COLOR_GREEN
        if cur.get("failed") is None:
            # neither dgpp_engine_failed nor service.engine_failed is usable
            # (e.g. a peer listener): there is no evidence for "OK"
            text, color = f"  Status: n/a (engine_failed not reported) ({state})", COLOR_DIM
        else:
            text = f"  Status: OK ({state})"
    build = cur.get("build") or {}
    extras = []
    if build.get("version"):
        extras.append(f"v{build['version']}")
    if build.get("world_size"):
        extras.append(f"world {build['world_size']}")
    if build.get("admission"):
        extras.append(f"admission {build['admission']}")
    age = _finite(cur.get("scheduler_snapshot_age_seconds"))
    stale = age is not None and age > STALE_SNAPSHOT_S
    try:
        stdscr.addstr(y, x, text[:width], curses.color_pair(color) | curses.A_BOLD)
        col = len(text)
        if extras:
            tail = "   " + " · ".join(extras)
            stdscr.addstr(y, x + col, tail[: max(0, width - col)], curses.color_pair(COLOR_DIM))
            col += len(tail)
        if age is not None:
            tail = (f"   scheduler counters {format_latency(age)} old" if stale
                    else f" · snapshot {format_latency(age)} old")
            stdscr.addstr(y, x + col, tail[: max(0, width - col)],
                          curses.color_pair(COLOR_WARN if stale else COLOR_DIM))
    except curses.error:
        pass
    return y + 1


def _draw_prefill(stdscr, y, x, width, cur):
    """prefill.requests from the JSON form: one entry per prefilling choice,
    updated at chunk boundaries (so it advances during a synchronous prefill
    while the scheduler counters stay put)."""
    draw_box_start(stdscr, y, x, width, "Prefill in progress")
    y += 1
    reqs = cur.get("prefill_reqs")
    if not cur.get("json"):
        draw_row(stdscr, y, x, "Prefill:", "n/a (JSON /metrics unavailable)", width, value_color=COLOR_DIM)
        y += 1
    elif reqs is None:
        draw_row(stdscr, y, x, "Prefill:", "n/a (prefill.requests not reported)", width, value_color=COLOR_DIM)
        y += 1
    elif not reqs:
        draw_row(stdscr, y, x, "Prefill:",
                 f"none   (in-flight prompt {_n(cur.get('prefill_inflight_prompt_tokens'))} tok,"
                 f" {_n(cur.get('prefill_inflight_remaining_tokens'))} left)", width, value_color=COLOR_DIM)
        y += 1
    else:
        for r in reqs[:PREFILL_ROWS]:
            label = f"slot {_i(r['slot'])} {_n(r['processed_tokens'])}/{_n(r['prompt_tokens'])}"
            share = _div(r["processed_tokens"], r["prompt_tokens"])
            elapsed = _div(r["elapsed_ms"], 1000.0)
            suffix = (f"{_n(r['cached_tokens'])} cached, {_n(r['remaining_tokens'])} left,"
                      f" {_n(elapsed, lambda v: f'{v:.0f}s' if v >= 10 else format_latency(v))}")
            if share is None:
                draw_row(stdscr, y, x, label, f"n/a (prompt size not reported)   {suffix}", width,
                         value_color=COLOR_DIM)
            else:
                draw_bar_row(stdscr, y, x, label, share * 100.0, width, COLOR_HEADER, suffix=suffix)
            y += 1
        if len(reqs) > PREFILL_ROWS:
            draw_row(stdscr, y, x, "", f"+{len(reqs) - PREFILL_ROWS} more prefilling", width,
                     value_color=COLOR_DIM)
            y += 1
    draw_box_end(stdscr, y, x, width)
    return y + 1


def _draw_kv(stdscr, y, x, width, cur):
    draw_box_start(stdscr, y, x, width, "KV pool")
    y += 1
    total, used = cur.get("kv_pool_blocks_total"), cur.get("kv_pool_blocks_in_use")
    share = _div(used, total)
    if total is None or used is None:
        # the engine's own 0-1 ratio, only when the block gauges are missing:
        # it is a placeholder 0.0 for a 0-block pool (generation_service.cpp)
        share = _finite(cur.get("kv_cache_usage_perc"))
    if share is None:
        reason = ("pool reports 0 blocks" if _finite(total) == 0
                  else "engine reports no usable pool gauges")
        draw_row(stdscr, y, x, "KV blocks:", f"n/a ({reason})", width, value_color=COLOR_DIM)
    else:
        pct = share * 100.0
        color = COLOR_GREEN if pct < 70 else COLOR_WARN if pct < 90 else COLOR_RED
        draw_bar_row(stdscr, y, x, "KV blocks in use:", pct, width, color)
    y += 1
    # in_use counts blocks reserved by live requests AND cache entries
    y = _draw_parts(stdscr, y, x, width, "Blocks:", [
        f"{_i(used)} / {_i(total)} in use (live requests + cache entries)",
        f"pool {_n(cur.get('kv_pool_tokens'))} tok"], sep="   ")
    # PrefixCache::blocks_pinned() sums ceil(position / block) over every live
    # entry, so a block shared by several entries is counted once per entry and
    # the total can exceed the blocks in use; it is not a share of the pool.
    y = _draw_parts(stdscr, y, x, width, "Entries pin:", [
        f"{_i(cur.get('prefix_cache_blocks_pinned'))} blocks",
        "(summed per entry: shared blocks count once per entry)"], sep="   ")
    y = _draw_parts(stdscr, y, x, width, "Grow-on-demand:", [
        f"step {_n(cur.get('admission_window_tokens'))} tok",
        f"reservations grown {_n(cur.get('reservations_grown_total'))}",
        f"requests cut at pool exhaustion {_n(cur.get('requests_shed_pool_total'))}"])
    draw_box_end(stdscr, y, x, width)
    return y + 1


def _draw_decode(stdscr, y, x, width, cur, first, last):
    draw_box_start(stdscr, y, x, width, "Decode passes & MTP (positions: lifetime [window])")
    y += 1
    depth = _finite(cur.get("spec_decode_depth"))
    acc = cur.get("spec_decode_num_accepted_tokens_total")
    att = cur.get("spec_decode_num_draft_tokens_total")
    d_acc = _delta(last, first, "spec_decode_num_accepted_tokens_total")
    d_att = _delta(last, first, "spec_decode_num_draft_tokens_total")
    if depth == 0:
        draw_row(stdscr, y, x, _label("MTP acceptance:"), "off (depth 0)", width, value_color=COLOR_DIM)
        y += 1
    else:
        win = _div(d_acc, d_att)
        # an idle window is unknown, not poor acceptance; 0% accepted is poor
        color = COLOR_VALUE if win is None else COLOR_GREEN if win >= 0.7 else COLOR_WARN
        y = _draw_parts(stdscr, y, x, width, "MTP acceptance:", [
            f"window {_pct(d_acc, d_att, gap='—')}",
            f"lifetime {_pct(acc, att)} ({_n(acc)}/{_n(att)} draft tokens)",
            f"depth {_i(depth)}"], sep="   ", value_color=color)
    # The engine's stats line: tokens per request-pass = generated tokens over
    # the request-rows decode passes carried. Generated tokens also count each
    # prefill's first token (Scheduler::append_token at admission), which no
    # decode row produced, so the ratio is approximate and can pass 1 + depth.
    d_gen = _delta(last, first, "generation_tokens_total")
    d_rows = _delta(last, first, "decode_rows_total")
    y = _draw_parts(stdscr, y, x, width, "Yield ≈:", [
        f"window {_fixed(_div(d_gen, d_rows), 2)}"
        f" · lifetime {_fixed(_div(cur.get('generation_tokens_total'), cur.get('decode_rows_total')), 2, 'n/a')}",
        "tok/request-pass (generated ÷ decode rows)"])
    att_p, acc_p = cur.get("pos_attempts") or {}, cur.get("pos_accepts") or {}
    f_att, f_acc = (first or {}).get("pos_attempts") or {}, (first or {}).get("pos_accepts") or {}
    parts = []
    for p in sorted(set(att_p) | set(acc_p)):
        win = None
        if first is not None and p in f_att and p in f_acc and p in att_p and p in acc_p:
            d_a, d_t = acc_p[p] - f_acc[p], att_p[p] - f_att[p]
            # a counter that went backwards (an undetected restart) is no window
            win = _div(d_a, d_t) if d_a >= 0 and d_t >= 0 else None
        win_txt = "—" if win is None else f"{win * 100:.1f}%"
        parts.append(f"p{p + 1} {_pct(acc_p.get(p), att_p.get(p), gap='—')} [{win_txt}]")
    if parts:
        # up to eight positions (docs); the row wraps instead of clipping
        y = _draw_parts(stdscr, y, x, width, "By position:", parts, sep="  ")
    else:
        draw_row(stdscr, y, x, _label("By position:"), "n/a (no per-position counters)", width,
                 value_color=COLOR_DIM)
        y += 1
    # last_* gauges keep the last launch while idle or prefilling.
    y = _draw_parts(stdscr, y, x, width, "Last graph:", [
        f"{_i(cur.get('decode_batch_last_slots'))} slots · {_i(cur.get('decode_batch_last_active'))} active"
        f" · {_i(cur.get('decode_batch_last_rows_per_request'))} rows/request",
        "(kept while idle)"], sep="   ")
    d_steps = _delta(last, first, "decode_steps_total")
    d_pad = _delta(last, first, "decode_batch_padded_rows_total")
    d_grows = _delta(last, first, "decode_batch_rows_total")
    d_mixed = _delta(last, first, "mixed_steps_total")
    y = _draw_parts(stdscr, y, x, width, "Batch (window):", [
        f"{_fixed(_div(d_rows, d_steps), 2)} req/pass",
        f"padded rows {_pct(d_pad, d_grows, gap='—')}"
        f" (lifetime {_pct(cur.get('decode_batch_padded_rows_total'), cur.get('decode_batch_rows_total'))})",
        f"mixed {_pct(d_mixed, d_steps, gap='—')} of passes"])
    by_slots = cur.get("replays_by_slots") or {}
    if not by_slots:
        slot_parts = ["n/a (not reported)"]
    elif not any(by_slots.values()):
        slot_parts = ["none launched"]
    else:
        # all sixteen buckets are always published; zero buckets say nothing
        # about which graph families the engine supports, so they are hidden
        slot_parts = [f"{k}:{format_num(v)}" for k, v in sorted(by_slots.items()) if v]
    y = _draw_parts(stdscr, y, x, width, "Graphs by capacity:", slot_parts + ["(lifetime launches)"])
    y = _draw_parts(stdscr, y, x, width, "Lookup drafts:", [
        f"fused {_n(cur.get('spec_decode_num_lookup_fused_total'))}",
        f"agree-fused {_n(cur.get('spec_decode_num_lookup_agree_fused_total'))}",
        f"sampled-fused {_n(cur.get('spec_decode_num_lookup_sampled_fused_total'))}"])
    draw_box_end(stdscr, y, x, width)
    return y + 1


def _draw_prefix(stdscr, y, x, width, cur, first, last):
    pc = cur.get("pc") or {}
    settings = []
    if _finite(pc.get("min_tokens")) is not None:
        settings.append(f"floor {_i(pc.get('min_tokens'))} tok")
    if "head_cuts" in pc:
        settings.append(f"head cuts {_onoff(pc.get('head_cuts'))}")
    if "partial_hits_on" in pc:
        settings.append(f"partial hits {_onoff(pc.get('partial_hits_on'))}")
    draw_box_start(stdscr, y, x, width,
                   "Prefix cache" + (f" ({' · '.join(settings)})" if settings else ""))
    y += 1
    slots = _finite(cur.get("prefix_cache_slots"))
    hits, queries = cur.get("prefix_cache_hits_total"), cur.get("prefix_cache_queries_total")
    y = _draw_parts(stdscr, y, x, width, "Hits:", [
        f"{_i(hits)}/{_i(queries)} lookups ({_pct(hits, queries)})",
        f"partial {_n(cur.get('prefix_cache_partial_hits_total'))}",
        f"misses {_n(cur.get('prefix_cache_misses_total'))}",
        f"tokens saved {_n(cur.get('prefix_cache_tokens_saved_total'))}"], sep="   ",
        value_color=COLOR_DIM if slots == 0 else COLOR_VALUE)
    cached, prompt = cur.get("prompt_tokens_cached_total"), cur.get("prompt_tokens_total")
    y = _draw_parts(stdscr, y, x, width, "Prompt tokens cached:", [
        f"lifetime {_pct(cached, prompt)} ({_n(cached)}/{_n(prompt)})",
        f"window {_pct(_delta(last, first, 'prompt_tokens_cached_total'), _delta(last, first, 'prompt_tokens_total'), gap='—')}"],
        sep="   ")
    if slots == 0:
        entry_parts = ["off (0 slots)"]
    else:
        entry_parts = [f"{_i(cur.get('prefix_cache_entries'))}/{_i(slots)} slots",
                       f"key-pinned {_n(cur.get('prefix_cache_pinned'))}",
                       f"evictions {_n(cur.get('prefix_cache_evictions_total'))}",
                       f"duplicates {_n(cur.get('prefix_cache_duplicates_total'))}"]
    y = _draw_parts(stdscr, y, x, width, "Entries:", entry_parts, sep="   ")
    snap_bytes = _finite(cur.get("prefix_cache_snapshot_bytes"))
    y = _draw_parts(stdscr, y, x, width, "Snapshots:", [
        f"prefill cuts {_n(cur.get('prefix_cache_snapshots_total'))}",
        f"head {_n(cur.get('prefix_cache_head_snapshots_total'))}",
        f"close {_n(cur.get('prefix_cache_close_entries_total'))}",
        f"rolling {_n(cur.get('prefix_cache_rolling_snapshots_total'))}",
        f"hop {_n(cur.get('prefix_cache_hop_snapshots_total'))}",
        f"{'n/a' if snap_bytes is None else format_bytes(snap_bytes) + 'B'} each"], sep="  ")
    snap_ms = _scale(_div(cur.get("prefix_cache_arena_snapshot_seconds_total"),
                          cur.get("prefix_cache_arena_snapshots_total")), 1000.0)
    attach_ms = _scale(_div(cur.get("prefix_cache_arena_attach_seconds_total"),
                            cur.get("prefix_cache_arena_attaches_total")), 1000.0)
    y = _draw_parts(stdscr, y, x, width, "Arena copies:", [
        f"snapshot {_n(cur.get('prefix_cache_arena_snapshots_total'))} × {_fixed(snap_ms, 2)} ms avg",
        f"attach {_n(cur.get('prefix_cache_arena_attaches_total'))} × {_fixed(attach_ms, 2)} ms avg"], sep="   ")
    no_block = _finite(cur.get("prefix_cache_skipped_no_block_total"))
    # a rising no-block count means K/V pool pressure (HELP text), so it warns
    y = _draw_parts(stdscr, y, x, width, "Skipped snapshots:", [
        f"no block {_n(no_block)}",
        f"no slot {_n(cur.get('prefix_cache_skipped_no_slot_total'))}",
        f"hop fallback {_n(cur.get('prefix_cache_skipped_hop_fallback_total'))}",
        f"hop mismatch {_n(cur.get('prefix_cache_skipped_hop_mismatch_total'))}",
        f"image bytes {_n(cur.get('prefix_cache_skipped_image_bytes_total'))}"],
        value_color=COLOR_WARN if no_block else COLOR_VALUE)
    y = _draw_nvme(stdscr, y, x, width, cur)
    draw_box_end(stdscr, y, x, width)
    return y + 1


def _draw_nvme(stdscr, y, x, width, cur):
    """nvme_cache from the JSON form (the prefix cache's cold tier)."""
    nv = cur.get("nvme")
    label = _label("NVMe tier:")
    if not cur.get("json"):
        draw_row(stdscr, y, x, label, "n/a (JSON /metrics unavailable)", width, value_color=COLOR_DIM)
        return y + 1
    if nv is None or not isinstance(nv.get("enabled"), bool):
        draw_row(stdscr, y, x, label, "n/a (not reported)", width, value_color=COLOR_DIM)
        return y + 1
    if not nv["enabled"]:
        draw_row(stdscr, y, x, label, "off", width, value_color=COLOR_DIM)
        return y + 1
    share = _div(nv.get("pages_used"), nv.get("pages_total"))
    used_b, total_b = _finite(nv.get("bytes_used")), _finite(nv.get("bytes_total"))
    suffix = (f"{_n(used_b, format_bytes)}B / {_n(total_b, format_bytes)}B"
              f" · {_n(nv.get('entries'))} entries")
    if share is None:
        draw_row(stdscr, y, x, label, f"pages n/a   {suffix}", width, value_color=COLOR_DIM)
    else:
        draw_bar_row(stdscr, y, x, "NVMe pages used:", share * 100.0, width, COLOR_HEADER, suffix=suffix)
    y += 1
    # begun / committed by the world; failed on some rank; skipped for want of
    # room after evicting every unused entry (docs: "NVMe cache counters")
    spill_failed = _finite(nv.get("spill_failed"))
    y = _draw_parts(stdscr, y, x, width, "NVMe spills:", [
        f"{_n(nv.get('spilled'))}/{_n(nv.get('spills'))} committed"
        f" (failed {_n(spill_failed)}, skipped {_n(nv.get('spill_skipped'))})",
        f"evictions {_n(nv.get('evictions'))}"],
        value_color=COLOR_WARN if spill_failed else COLOR_VALUE)
    restore_failed = _finite(nv.get("restore_failed"))
    y = _draw_parts(stdscr, y, x, width, "NVMe restores:", [
        f"{_n(nv.get('restored'))}/{_n(nv.get('restores'))} committed (failed {_n(restore_failed)})",
        f"{_n(nv.get('tokens_restored'))} tok restored",
        f"ops pending {_n(nv.get('pending'))} / worker {_n(nv.get('worker_pending'))}"],
        value_color=COLOR_WARN if restore_failed else COLOR_VALUE)
    # bytes and op times are rank 0's own
    y = _draw_parts(stdscr, y, x, width, "NVMe I/O (rank 0):", [
        f"written {_n(nv.get('bytes_written'), format_bytes)}B",
        f"read {_n(nv.get('bytes_read'), format_bytes)}B",
        f"failures {_n(nv.get('failures'))}",
        f"avg spill {_avg_ms_txt(nv.get('spill_ms_avg'))} / restore {_avg_ms_txt(nv.get('restore_ms_avg'))} ms"])
    return y


def _draw_latency(stdscr, y, x, width, cur):
    """Cumulative engine-lifetime histograms, measured on rank 0's clock.
    Request histograms count choices and observe at the first token or at
    retire; a request shed before admission observes none of them."""
    hist = cur.get("hist") or {}
    draw_box_start(stdscr, y, x, width, "Latency (lifetime histograms)")
    y += 1
    rows = (
        ("TTFT (door→1st tok):", _hist_txt(hist.get("ttft"))),
        ("  by prefix cache:", _split_txt("hit", hist.get("ttft_hit"), "miss", hist.get("ttft_miss"))),
        ("Queue (door→slot):", _hist_txt(hist.get("queue"))),
        ("Prefill (slot→1st):", _hist_txt(hist.get("prefill"))),
        ("Decode (1st→retire):", _hist_txt(hist.get("decode"))),
        ("E2E (door→retire):", _hist_txt(hist.get("e2e"))),
        ("TPOT:", _hist_txt(hist.get("tpot"))),
        ("ITL (per pass):", _hist_txt(hist.get("itl"))),
        ("Decode step:", _hist_txt(hist.get("step"))),
        ("Request tokens:", _split_txt("prompt", hist.get("prompt_len"), "output", hist.get("gen_len"),
                                       fmt=format_num)),
    )
    for label, value in rows:
        # the " · " in the split rows is the only place a wrap may happen
        y = _draw_parts(stdscr, y, x, width, label, value.split(" · "),
                        value_color=COLOR_DIM if value.startswith("n/a") else COLOR_VALUE)
    draw_box_end(stdscr, y, x, width)
    return y + 1


def _draw_requests(stdscr, y, x, width, cur):
    draw_box_start(stdscr, y, x, width, "Requests & admission")
    y += 1
    # requests_total is incremented before the shed check (enqueue_group), so
    # it counts requests reaching admission, overload rejections included, once
    # even with n > 1; the finish reasons count choices (docs: "Prefill progress")
    y = _draw_parts(stdscr, y, x, width, "Requests:", [
        f"{_n(cur.get('requests_total'))} reached admission (shed included)",
        f"tool calls {_n(cur.get('tool_calls_total'))}"])
    y = _draw_parts(stdscr, y, x, width, "Finished choices:",
                    _fmt_map(cur.get("finished") or {}, FINISH_ORDER, sep="\0").split("\0"), sep="  ")
    failed = _finite(cur.get("requests_failed_total"))
    # shed = 503 at the door or at admission; rejected = 400-class refusals
    y = _draw_parts(stdscr, y, x, width, "Refused / cut:", [
        f"shed {_n(cur.get('requests_shed_total'))} (503)",
        f"pool-cut {_n(cur.get('requests_shed_pool_total'))}",
        f"cancelled {_n(cur.get('requests_cancelled_total'))}",
        f"failed {_n(failed)}",
        f"rejected {_n(cur.get('requests_rejected_total'))} (4xx)"],
        value_color=COLOR_RED if failed else COLOR_VALUE)
    # Soft objectives: a miss is not an engine error.
    y = _draw_parts(stdscr, y, x, width, "Latency targets:", [
        f"first token {_ms_txt(cur.get('admission_first_token_target_ms'))}"
        f" → {_n(cur.get('first_token_target_misses_total'))} misses",
        f"decode gap {_ms_txt(cur.get('admission_decode_gap_target_ms'))}"
        f" → {_n(cur.get('decode_gap_target_misses_total'))} misses",
        "(soft)"], sep="   ")
    adm = cur.get("admission") or {}
    auto = adm.get("prefill_budget_automatic")
    auto_txt = "automatic" if auto is True else "fixed" if auto is False else "n/a"
    limit = _finite(cur.get("prefill_adaptive_limit_tokens"))
    limit_txt = "n/a" if limit is None else ("0 (fixed budgeting)" if limit == 0 else format_num(limit))
    y = _draw_parts(stdscr, y, x, width, "Prefill budget:", [
        f"busy {_i(cur.get('admission_prefill_budget_tokens'))}"
        f" / idle {_i(cur.get('admission_prefill_idle_budget_tokens'))} tok, {auto_txt}",
        f"limit {limit_txt}",
        f"early admission {_onoff(cur.get('admission_prefill_early_admission'))}"])
    # computed/available = offered work executed once unused final-tail
    # capacity is removed; computed/budget also counts capacity left when
    # prompts finish (docs/operations.md). Budgeted advances only.
    comp, avail, budget = (cur.get("prefill_chunk_computed_tokens_total"),
                           cur.get("prefill_chunk_available_tokens_total"),
                           cur.get("prefill_chunk_budget_tokens_total"))
    # decode pass: the decoders' own pass the controller takes out of the
    # allowance before sizing a chunk, at the last tick's load; 0 with no
    # decoders, none measured or fixed budgeting (HELP text), so 0 is "none"
    dpass = _finite(cur.get("prefill_decode_pass_ms"))
    dpass_txt = "n/a" if dpass is None else ("none" if dpass == 0 else f"{dpass:.1f} ms")
    y = _draw_parts(stdscr, y, x, width, "Prefill chunks:", [
        f"computed {_pct(comp, avail)} of available, {_pct(comp, budget)} of budget",
        f"decode pass {dpass_txt}"])
    hist = cur.get("hist") or {}
    pq, pw = hist.get("prep_queue") or ({}, None, None), hist.get("prep_work") or ({}, None, None)
    payload = _finite(cur.get("preparation_payload_bytes"))
    y = _draw_parts(stdscr, y, x, width, "Preparation:", [
        f"{_i(cur.get('preparation_workers'))} workers",
        f"{_i(cur.get('preparation_pending'))} pending",
        f"{'n/a' if payload is None else format_bytes(payload) + 'B'} payload",
        f"stage wait {_n(_div(pq[2], pq[1]), _lat)} / work {_n(_div(pw[2], pw[1]), _lat)}"])
    draw_box_end(stdscr, y, x, width)
    return y + 1


def _draw_world(stdscr, y, x, width, cur, first, last):
    """dgpp_rank_*: each rank's own share. Ranks run every step together, so a
    step time higher on one rank than the others points at that rank's GPU or
    link (docs: "Per-rank families")."""
    ranks = cur.get("ranks") or {}
    draw_box_start(stdscr, y, x, width, "World (per-rank families)")
    y += 1
    if not ranks:
        draw_row(stdscr, y, x, "Ranks:", "n/a (no dgpp_rank_* families)", width, value_color=COLOR_DIM)
        y += 1
    f_ranks = (first or {}).get("ranks") or {}
    l_ranks = (last or {}).get("ranks") or {}
    for rank in sorted(ranks):
        r = ranks[rank]
        life = _scale(_div(r.get("decode_step_seconds_total"), r.get("decode_steps_total")), 1000.0)
        win = None
        if rank in f_ranks and rank in l_ranks:
            win = _scale(_div(_delta(l_ranks[rank], f_ranks[rank], "decode_step_seconds_total"),
                              _delta(l_ranks[rank], f_ranks[rank], "decode_steps_total")), 1000.0)
        age = _finite(r.get("snapshot_age_seconds"))
        y = _draw_parts(stdscr, y, x, width, f"rank {rank}:", [
            f"step {_fixed(win)} ms (lifetime {_fixed(life, 1, 'n/a')})",
            f"prefill {_n(r.get('prefill_seconds_total'), lambda v: f'{v:.1f}s')}",
            f"{_n(r.get('collectives_total'))} collectives",
            f"age {_n(age, format_latency)}"], label_width=8)
    try:
        world = int((cur.get("build") or {}).get("world_size"))
    except (TypeError, ValueError):
        world = None
    if world is not None and ranks and world > len(ranks):
        # rank 0 appends only its own families; a peer serves no HTTP API and
        # has a listener only when the deployment sets ports.metrics (off by
        # default), so this cannot claim the peers publish anything
        y = _draw_parts(stdscr, y, x, width, "", [
            f"{world - len(ranks)} peer rank(s) not shown",
            "(only on a ports.metrics listener, if configured)"],
            sep=" ", value_color=COLOR_DIM, label_width=0)
    draw_box_end(stdscr, y, x, width)
    return y + 1
