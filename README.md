# EngineMetrics

A zero-dependency curses TUI that shows **real-time inference-engine
metrics** for **vLLM**, **TensorFold**, **mlx-serve**, **oMLX**, **Splash**,
**HyperFlare**, **DGPP** and **veloGB10** servers.
Like `htop` for your LLM engine.

```
╔══════════════════════════════════════════════════════════════════════╗
║                    TensorFold Performance Dashboard                  ║
║  Backend: tensorfold  Model: glm-5.3-flash  Host: 192.168.1.8:8100   ║
╚══════════════════════════════════════════════════════════════════════╝
  Status: OK (BUSY)
┌─ Live Throughput (delta-sampled) ──────────────────────────────────┐
│ Prefill PP (engine): 1,331 tok/s   avg 1,290                       │
│ Decode TG (engine):  62.7 tok/s   avg 58.4                         │
│ TG live (wall):      100.9 tok/s   avg 96.2                        │
│ Streams: decoding 1  prefilling 0  filling 0  paused 0  / max 4    │
│ PP 120s [1.33K]: [····▁▁▂▄█▆▅▄▃▂▁·]                                │
│ TG 120s [100.9]: [·····▄▅▆▇█▇▆▅▄▃·]                                │
└────────────────────────────────────────────────────────────────────┘
┌─ Live Cache ───────────────────────────────────────────────────────┐
│ Pool occupancy:  11.6%  [░░░░░░░░░░░░░░░░░░░░░░░░░░░]              │
│ Spill fill:  40.5%  [████████████░░░░░░░░░░]  51.8/128 GiB         │
│ RAM pool                          SSD spill tier (streaming)       │
│ Pool: 1.4M / 2.1M rows free 741K  Stored: 51.8 GiB (63 entries)    │
│ Kept prompts: 32 (3.0G)           Written: 5.8 GiB · 13 writes     │
│ Stream KV ratio: 0.0%             Loaded: 0.4 GiB · 41.3K tok      │
│ Context window: 1.0M              Restore p50/p95: 62.7 / 62.7 ms  │
│                                   Failures: 0 · Disk free: 1.69T   │
│ Restore 120s [8.5K]: [·····▄▅▆▇█▆▅▄▃·]                             │
└────────────────────────────────────────────────────────────────────┘
┌─ Latency (cumulative) ─────────────────────────────────────────────┐
│ Latency: avg 4.08s   p50 ~2.46s  p90 ~8.60s  p99 ~37.95s  (n=588)  │
│ TTFT: avg 1.85s   p50 ~1.52s  p90 ~4.14s  p99 ~9.42s  (n=588)      │
│ MTP Acceptance: 48.9%  (70,755/144,736)                            │
│ Cache Hit (tokens): 75.4%  (1.4M/1.9M)                             │
└────────────────────────────────────────────────────────────────────┘
┌─ Cache reuse ──────────────────────────────────────────────────────┐
│ Kept bytes: 3.0G  kept_bytes_cap 0                                 │
│ Kept mix: own 17  shared 15  chats 17  rows 1.2M                   │
│ Prefix waits: 0 waits  0 tok not re-prefilled                      │
│ Chats continued (not own turn): 0 streams  0 tok prefilled         │
└────────────────────────────────────────────────────────────────────┘
```

## Layout

```
engine_metrics.py      entrypoint: argparse + curses loop + backend dispatch
engines/
  __init__.py          registry (ENGINES) + detect_backend()
  common.py            HTTP, parsing, formatting, rate math, draw helpers
  vllm.py              vLLM backend
  tensorfold.py        TensorFold backend
  mlx_serve.py         mlx-serve backend
  omlx.py              oMLX backend
  splash.py            Splash backend (Apple silicon, /status JSON)
  hyperflare.py        HyperFlare backend (flare_* /metrics + ?format=json mirror)
  dgpp.py              DGPP backend (dgpp_* /metrics/prometheus + JSON /metrics)
  velogb10.py          veloGB10 backend (velogb10_* /metrics + /health telemetry)
tests/render_test.py   headless single-frame render harness
tests/fixtures/        captured DGPP and veloGB10 responses for the offline *-fixture tests
```

## Why

vLLM ships a full Prometheus `/metrics` endpoint. **TensorFold does not (yet)** — it
exposes a partial `tensorfold:*` metric surface plus a rich JSON `/health`. **mlx-serve**
emits both `vllm:*` compat counters and its own `mlx_serve:*` natives. **oMLX**
(omlx-server) has no Prometheus at all — it exposes a JSON admin API with per-slot
in-flight telemetry. **Splash** (incoai/splash, the Apple-silicon Metal/ANE engine)
ships a Prometheus `/metrics` endpoint, but its JSON `/status` endpoint carries the
same counters plus richer gauges (scheduler states, KV page pool, memory governor,
thermal state), so the dashboard reads `/status` and delta-samples the cumulative
counters. **DGPP** answers `/metrics` with JSON and serves Prometheus text at
`/metrics/prometheus`; the dashboard reads both (the JSON form alone carries live
prefill progress and the NVMe cold tier). **veloGB10** serves Prometheus text on
`/metrics` and decode telemetry on `/health`, but counts tokens only when a
request finishes, so the dashboard adds a live rate from the KV positions that
running requests hold. This dashboard works with **all eight**,
auto-detected, so you
keep one monitoring tool across engines. Where engines only expose cumulative
counters, it delta-samples between polls to derive live rates — no agent, no
exporter, no dependencies.

## Supported backends

| Backend | Detection | What you get |
|---|---|---|
| **vLLM** | `vllm:*` keys in `/metrics` | Live PP/TG (engine-time + wall-clock, delta-sampled), 120s sparklines, batch shape (tokens/step), KV occupancy + pool tokens, prefix-cache hit rates (live + cumulative), MTP/spec acceptance with τ and per-position decay, ITL/TTFT/E2E/queue latency with p50/p90/p99 percentiles, preemption warnings, finish-reason accounting, scheduler fairness gauges, tool-call traffic profile, model card from `cache_config_info` |
| **TensorFold** | `backend: "tensorfold"` in `/health` | Live PP/TG (engine-time + wall-clock), 120s sparklines, stream states, shared-pool occupancy, kept prompts, MTP acceptance + drafted/kept tokens per round, TTFT/latency averages plus p50/p90/p99 interpolated from the `/metrics` histogram buckets (`~` = estimate inside a coarse bucket, `>` = tail beyond the last finite bucket), cache-hit %, engine-reported `iteration_s`, multi-prefill stats, cache-reuse panel (kept bytes/mix, prefix waits, continued chats), SSD spill tier panel (stored/written/loaded/restored, fill bar via `--spill-cap`, restore p50/p95, failures, 120s restore sparkline) |
| **mlx-serve** | `mlx_serve:*` keys in `/metrics` (checked before `vllm:*` — mlx-serve emits both) | Live TG (wall-clock, from the `*_live` gauge that includes in-flight slots) and PP (from the prefill counter), in-flight prefill progress bar, GPU util + memory footprint, model card (alias/id, arch/quant/ctx/MTP/resident), 120s sparklines, prefix-cache hit rates, TTFT/latency/E2E p50/p90/p99 from the histogram buckets (`~` = interpolated, `>` = tail beyond the last finite bucket), prompt/output token size distributions, failed/rejected counters with engine-restart detection, ANE layers/int8 bytes row, `/props` panel (memory, batching, MTP/PLD, engine settings) |
| **oMLX** | `engine_pool` in `/health` (fallback: `models_discovered` in `/api/status`) | Live TG from per-slot `tokens_per_second` (in-flight), native prefill progress bar with ETA (`processed`/`total`/`speed`), loaded-model cards (engine_type/ctx/size), memory pool + pressure levels, cache efficiency, engine cumulative TPS averages, device info (chip/GPU cores), custom-kernel availability |
| **Splash** | `splash_*` keys in `/metrics` (dashboard reads the JSON `/status` mirror) | Live PP/TG (engine-time + wall-clock, delta-sampled), 120s sparklines, scheduler streams + decode batch-width mix (b1–b4), admission queue, KV page-pool occupancy + extent stats, prompt-cache hit rate + state store, memory governor + thermal state, TTFT/ITL p50/p95, DFlash2 draft acceptance, last-batch detail, device card (chip/GPU cores/ANE split) |
| **HyperFlare** | `flare_*` keys in `/metrics` | Live PP/TG (wall-clock, delta-sampled), engine's own 60s TG gauge, 120s sparklines, request slots + HTTP admission, KV page pool with checkpoint retention split, snapshot pool, GPU and host prefix-cache hit rates, host store tiers (DRAM/NVMe), copy-out/copy-in bytes, host lookup histograms (missing tokens, estimated prefill/transfer p50–p99), speculative decode acceptance + planned verification depth (window deltas), drafts by source and depth, scheduler executions by reason with per-execution time, CUDA graph launches by kind, HTTP requests by API, first-response median from the `/metrics?format=json` mirror, model card from `/v1/models` |
| **DGPP** | JSON `/metrics` with `scheduler` + `service` sections (rank 0), or `dgpp_*` keys in `/metrics` (a peer's `ports.metrics` listener) | Live PP/TG (wall-clock, delta-sampled, dated by the scheduler snapshot age) with the engine's own pace (ms/tok, ms/step), engine time share (decode/prefill/mixed), 120s sparklines, slots + admission queue, live prefill progress bars from `prefill.requests`, KV block pool, MTP acceptance (window + lifetime, per draft position) and tokens per request-pass, decode-graph batch shape (rows/pass, padded rows, launches by graph capacity), prefix cache (hits, cached prompt share, entries, snapshot kinds, arena copy times, skip reasons) + NVMe cold tier, TTFT (split by prefix-cache hit/miss), queue, prefill, decode, E2E, TPOT, ITL and step-time p50/p90/p99 from the histograms, request outcomes by finish reason, latency-target misses, prefill budget and chunk utilisation, preparation workers, per-rank step time and collectives, engine-failure reason from `/health` |
| **veloGB10** | `velogb10_*` keys in `/metrics` | Live KV-position growth of the lanes busy at both polls (every scheduler step; prefill and decode together), 120s sparklines of that growth and of the engine's per-request decode (TG/req) and prompt/TTFT rates, finished-request gen/prompt tok/s and the engine's own per-request decode and prompt/TTFT tok/s over the window, scheduler rounds/s and the step interval p50/p90 from `/health`, running/waiting requests and lanes holding KV, KV positions (in use, peak, kept for the prefix cache, per lane, longest context vs the window, bytes allocated at boot, KV-pool backing), speculation acceptance and yield (window + lifetime), rounds by lane-pack arm, MTP off/re-probe counts, cached prompt share, prefix pool, turn resume and SSD spill counters, TTFT/E2E/decode/prefill histograms with p50/p90/p99, finish reasons, over-cap and backlog counters, host memory, thermal state and leak tripwires, a dead-engine (503 `/health`) and stall warning, model card from `/v1/models` |

Auto-detection can be overridden with `--engine {vllm,tensorfold,mlx-serve,omlx,splash,hyperflare,dgpp,velogb10}`.

## Install & run

Python 3.8+, stdlib only (curses, urllib, json, re). No pip installs.

```bash
python3 engine_metrics.py --host 192.168.1.8 --port 8100          # TensorFold
python3 engine_metrics.py --host localhost --port 8000            # oMLX / mlx-serve (auto-detected)
python3 engine_metrics.py --host localhost --port 8000 --engine omlx   # forced
python3 engine_metrics.py --port 8001                           # Splash (default port 8000; auto-detected)
python3 engine_metrics.py --port 8045                           # DGPP rank 0 (auto-detected)
python3 engine_metrics.py --port 9000                           # veloGB10 head (auto-detected)
```

| Flag | Default | |
|---|---|---|
| `--host` | `localhost` | Engine host |
| `--port` | `8100` | Engine port |
| `--engine` | `auto` | Force backend (`vllm` / `tensorfold` / `mlx-serve` / `omlx` / `splash` / `hyperflare` / `dgpp` / `velogb10`) instead of auto-detect |
| `--interval` | `2` | Refresh seconds |
| `--window` | `15` | Rate-averaging window (samples) |
| `--spill-cap` | — | TensorFold spill-tier capacity in GiB; fallback for the `Spill fill` bar when `/health` has no `spill.gib` (the engine's configured `SPILL_GIB` is preferred) |

Keys: `q` quit · `r` reset uptime · `c` clear rate history/sparklines.

## How the TensorFold numbers are derived

TensorFold's counters are **cumulative** (finished requests), so the dashboard
delta-samples between polls:

- **PP (engine)** = Δ`prompt_tokens_total` / Δ`prefill_seconds_total` — engine-time
  prefill throughput of requests that *finished* in the window. Shows `—` when no
  request finished (honest gap, not a fake 0).
- **TG live (wall)** = Δ`completion_tokens_total` / Δwall-clock — the health
  completion counter **includes in-flight replies**, so this is the true live
  decode rate you feel in the terminal.
- **TG (engine)** = Δ`generation_tokens_total` / Δ`decode_seconds_total`.
- **Live cache** = (`pool_tokens` − `pool_free_tokens`) / `pool_tokens` — shared
  cache-pool occupancy — plus per-stream `kv_cache_usage_ratio` and `kept_prompts`.
- **MTP acceptance** = `accepted_total` / `drafted_total` — TensorFold counts
  drafted *tokens* (not rounds), so no vLLM-style ×k multiplier.
- **Drafted/kept per round** = `drafted_total` / `rounds_total` and
  `accepted_total` / `rounds_total`. Both counters are "of finished requests" per
  their HELP text, so this is a ratio of engine counters, not the engine's
  configured MTP depth: the worked-on engine runs native MTP3, yet the observed
  ratio exceeds 3, so the row is named after what it measures rather than after a
  depth setting. `rounds_total` of 0 (fresh engine, or a server that reports no
  rounds at all) renders `n/a`.
- **`iteration_s`** = the engine's own field, shown under its raw key. The unit is
  assumed to be seconds from the `_s` suffix and the value is formatted with
  `format_latency`; no averaging window is claimed and nothing is said about what
  one iteration covers. A reported `0` renders `0ms` (data, not a gap); the row is
  omitted when the value is absent, negative, or not a finite number.
- **SSD spill tier** (patch 0088's disk cache, `/health` → `spill`; engines
  without it keep the old single-column panel): `Stored` is `stored_bytes`,
  `Written`/`Loaded` are cumulative `written_bytes`/`loaded_bytes` with
  `(+X/s)` wall-rate deltas between polls — hidden when the window had no
  progress (honest gap) and suppressed after an engine restart's negative
  delta. `Restored` tokens = `loaded_tokens`; `Restore p50/p95` are the
  engine's own restore-latency percentiles; failure counters and disk free
  round out the health picture. The `Spill fill` bar uses the engine's
  `/health` `spill.gib` (its configured `SPILL_GIB`); `--spill-cap GIB` is a
  fallback for older engines — never guessed. The
  `Restore 120s` sparkline samples restored tok/s exactly like the PP/TG ones.
- **Latency rows** = `request_latency_seconds` / `time_to_first_token_seconds`:
  the average is histogram sum ÷ count; p50/p90/p99 are interpolated from the
  cumulative `_bucket` counts with the same helper the vLLM backend uses. `~`
  marks an estimate inside a coarse bucket, `>` means the quantile falls past the
  last finite bucket (only a lower bound is knowable), `—` means the server
  exposes no buckets or nothing has finished yet. These are lifetime-cumulative,
  not windowed. Assumption: one label set per histogram (verified against the
  engine this was built on); with several label sets the percentiles render `—`
  rather than a silently mixed series (the average and `n` still come from the
  flat last-wins sum/count).
- **Cache reuse panel** = the `/health` reuse keys. `kept_bytes`, `kept_bytes_cap`
  and `kept_mix` publish no HELP text, so they are shown under their own key
  names and never interpreted: a reported `kept_bytes_cap 0` is displayed as `0`
  rather than dropped or called "unlimited", and `kept_mix` keeps its
  `own`/`shared`/`chats`/`rows` keys. `prefix_waits`/`prefix_wait_tokens` and
  `chats_continued`/`chats_continued_prefill_tokens` are labelled from their
  `/metrics` HELP text (requests that waited for a prefix another request was
  prefilling, and the prompt tokens they did not prefill again; streams that
  continued *without* resuming their own turn state, and the tokens they
  prefilled — that is a cache miss that prefills again, not a healthy reuse).
  Every field is rendered independently: half of a counter pair being absent
  prints `n/a` instead of `0`, a malformed or non-finite value counts as absent,
  and the whole panel is omitted when the engine reports nothing. It is drawn
  below Totals so a short terminal clips this panel before the main ones.

## How the vLLM numbers are derived

vLLM ships a full Prometheus surface (~60 metric families). The dashboard
delta-samples the cumulative counters between polls — the same technique as the
TensorFold backend, no agent or exporter needed:

- **TG live (wall)** = Δ`vllm:generation_tokens_total` / Δwall-clock.
- **TG (engine)** = Δ`generation_tokens_total` / Δ`request_decode_time_seconds_sum`.
- **PP (wall / engine)** = Δ`prompt_tokens_total` over Δwall-clock or
  Δ`request_prefill_time_seconds_sum`; **PP computed** uses
  `request_prefill_kv_computed_tokens` (prefix-cache restores excluded).
- **Batch shape** = Δ`iteration_tokens_total_sum` / Δ`iteration_tokens_total_count`
  — average tokens per engine step.
- **Spec decode** = Δaccepted / Δdraft_tokens (rate), 1 + Δaccepted / Δdrafts (τ),
  Δdraft_tokens / Δdrafts (k); per-position decay from the
  `*_per_pos_total{position=N}` counter pairs. Cumulative fallbacks shown when
  the window has no drafts.
- **Latency** = histogram Δsum / Δcount for window averages (TTFT, ITL,
  time/token, E2E, queue); **percentiles** from `_bucket` deltas with linear
  interpolation inside the bucket.
- **Cache** = `kv_cache_usage_perc` gauge × `kv_cache_size_tokens` from
  `cache_config_info` labels (pool row); token/query hit rates from
  `prompt_tokens_cached_total` and `prefix_cache_{hits,queries}_total` deltas.
- **Honest gaps**: `—` when a window has no progress (idle engine, no finished
  requests) or when counters went backwards (engine restart). Never a fake 0.

## How the mlx-serve numbers are derived

mlx-serve emits `vllm:*` compat counters **plus** `mlx_serve:*` natives. The
dashboard uses the natives where they're strictly better:

- **TG live (wall)** = Δ`mlx_serve:generation_tokens_live` / Δwall-clock — a gauge
  that includes in-flight slots, so this is the true live decode rate you feel in
  the terminal (mlx-serve has no decode-seconds counter, so no engine-time TG).
- **PP (wall)** = Δ`mlx_serve:prefill_tokens_total` / Δwall-clock — counts only
  prefill tokens actually computed (prefix-cache restores excluded), the correct
  prefill tok/s numerator.
- **Prefill progress** = `mlx_serve:prefill_tokens_live` / `mlx_serve:prefill_tokens_expected`
  — a live bar for the in-flight prefill; `idle` when nothing is prefilling.
- **Model card** = first `loaded` entry in `/v1/models`; the human `alias` is the
  title and the hash `id` stays on its own line when both exist and differ
  (entries without an alias show their readable id). Arch/quant/ctx/MTP/resident
  bytes follow. Shows red `NOT LOADED` when the idle-evictor has unloaded
  everything, and with no card at all the row reads `unknown` without claiming a
  load state.
- **Prefix cache** — token hit rate = `mlx_serve:prefix_cache_tokens_total` /
  `vllm:prompt_tokens_total`; query hit rate = `vllm:prefix_cache_hits_total` /
  `vllm:prefix_cache_queries_total`. An absent restored counter renders `n/a` for
  the count and `—` for the token rate; a zero denominator renders `—` for the
  rate while counts stay numeric. Never a fake 0%.
- **Percentiles** = p50/p90/p99 interpolated from the cumulative `vllm:*` buckets
  (E2E, TTFT, prefill, decode, and the prompt/output token size distributions).
  `~` marks an estimate inside a coarse bucket, `>` a tail beyond the last finite
  bucket where only a lower bound is knowable, `—` no buckets or no finished
  requests. Averages come from the same histograms (sum ÷ count).
- **Failed / rejected** = `mlx_serve:request_failed_total` /
  `mlx_serve:request_rejected_total`; an absent counter reads `n/a`, never 0.
- **Restarts** = a change in `mlx_serve:process_start_time_seconds` larger than 1s
  flags `(engine restarted)` and clears the history and rate windows, so no rate
  spans the counter reset. The timestamp itself renders under `Engine started`,
  with `n/a` for absent or unusable values. A backward delta that no restart
  explains (a counter reset the start metric cannot prove, or a cancelled
  in-flight slot) renders `—`, never a negative rate.
- **ANE** = `mlx_serve:ane_layers` / `mlx_serve:ane_int8_bytes`; `off` only when
  the engine publishes them as zero, `n/a` when they are absent.
- **`/props` panel** = memory (peak/weights/kv/available, max safe context),
  batching `max_group`, engine settings (version, kv_quant, prefill_chunk,
  max_concurrent), MTP depth/adaptive, PLD draft/key length, and the
  `prefix_cache` byte counters under their raw key names. Every field is
  type-checked: missing or non-numeric values read `n/a`, and the panel is hidden
  entirely when `/props` is unavailable or not an object.
- **Serial decode** = `mlx_serve:decode_serial_total{reason=...}` breakdown
  (top 3 non-zero reasons) — why batched decode fell back to serial.
- **GPU / footprint** = `mlx_serve:gpu_utilization_pct` and `mlx_serve:memory_mb`
  (phys_footprint), plus `mlx_active_bytes` / `mlx_cache_bytes` / `ngram_warm_bytes`.

## How the oMLX numbers are derived

oMLX (omlx-server v0.7+) has **no Prometheus endpoint** — it exposes a JSON admin
API. The key insight: `/api/status` totals are **finished-request counters** (zero
delta during an in-flight stream), but `/admin/api/activity` carries per-slot
in-flight telemetry:

- **TG live** = Σ `generating[].tokens_per_second` across all loaded models —
  engine-computed instantaneous rate per in-flight slot.
- **Prefill progress** = `prefilling[].processed / .total` with engine-computed
  `.speed` and `.eta` — a native progress bar, no delta-sampling needed.
- **Averages** = `avg_prefill_tps` / `avg_generation_tps` from `/api/status`
  (engine cumulative).
- **Memory** = `model_memory_used/max` pool bar + `memory_pressure` block
  (current/soft/hard, `pressure_level` colored ok/warn/critical).
- **Cache** = `cache_efficiency` and `total_cached_tokens`/`total_prompt_tokens`.
- **Models** = `/v1/models/status` (loaded, engine_type, context length, sizes).
- **Device** = `/admin/api/device-info` (chip, GPU cores, memory) and
  `custom_kernels` availability from `/api/status`.

## How the Splash numbers are derived

Splash (incoai/splash, Apple-silicon Metal/ANE engine) ships a Prometheus
`/metrics` endpoint, but its JSON `/status` endpoint (schema_version 6) is the
same data plus richer gauges — the dashboard reads `/status` in a single fetch
per poll. Its counters are **cumulative** (process-lifetime), so live rates are
delta-sampled between polls:

- **PP (engine)** = Δ`prefill_input_tokens` / Δ`prefill_wall_ms` — engine-time
  prefill throughput of the window.
- **TG (engine)** = Δ`decode_output_tokens` / Δ`decode_wall_ms`; **TG live
  (wall)** = Δ`decode_output_tokens` / Δwall-clock — the rate you feel.
- **Lifetime** column = the engine's own cumulative `*_tokens_per_second`
  gauges — a stable reference when the window is idle.
- **Last batch** = `current_prefill_batch` / `current_decode_batch` gauges
  (width, tokens, tok/s, drafted/accepted for speculative batches).
- **Batch width mix** = `decode_batches_by_width` b1–b4 ÷ `decode_batches`
  (max width from `memory_plan.budget.maximum_batch_width`).
- **KV pool** = `kv.pages_allocated` ÷ `memory_plan.budget.kv_capacity_pages`
  occupancy, with active/cached/free split and extent alloc/release/compact
  counters.
- **Prompt cache** = `cache.hit_rate` (+ hits/cold misses), `reused_tokens`,
  `kv_hit_tokens`, and the persistent state store (`state.entries/bytes/in_use/
  active_lanes/evictions`); SSD cache block count when `--max-cache-disk` is on.
- **Memory** = `memory_governor.charged_bytes` ÷ `limit_bytes` bar, plus
  `memory_actual` current/peak, host-available bytes, and the
  `memory_pressure` / `thermal_state` gauges.
- **Latency** = `metrics.ttft_ms` / `metrics.itl_ms` p50/p95 (rolling gauges
  with sample counts); HTTP/preparation/native-queue averages from the
  cumulative histogram sum ÷ count in `latency`.
- **DFlash2 acceptance** = `metrics.draft_acceptance_rate` gauge with the
  `accepted_draft_tokens` / `drafted_tokens` cumulative counters behind it.
- **Weights** = `weights.released` flips the line to a red/yellow RELEASED
  state when the idle-evictor has unloaded the model (default: after 10 m).
- **Honest gaps**: `—` when a window has no counter progress (idle engine),
  same convention as the other backends.

## How the HyperFlare numbers are derived

HyperFlare (NVIDIA/hyperflare-inference) publishes Prometheus text at `/metrics`;
its `/health` is just `{"status": "ok"}`. Each poll reads two forms of the same
metrics route — the Prometheus text (labelled families) and its JSON mirror
(`?format=json`, which alone carries the first-response median and the drafter
flags) — plus a one-off `/v1/models` read. Its counters are **cumulative**, so
live rates are delta-sampled between polls, and an engine restart (uptime going
backwards) drops the window instead of reporting a negative rate:

- **PP (wall)** = Δ`flare_prefill_tokens_total` / Δwall — prompt tokens consumed
  by completed prefill, excluding padding and prefix reuse.
- **TG (wall)** = Δ`flare_generated_tokens_total` / Δwall — committed generated
  tokens; both counters move when work completes, so the rate steps.
- **TG (engine 60s)** = `flare_generated_tokens_last_minute` ÷ 60 — the engine's
  own minute window, refreshed every five seconds.
- **KV pool** = `flare_total_kv_pages` − `flare_free_kv_pages` −
  `flare_cached_kv_pages`: the total counts the pool *before* checkpoint
  retention, and checkpoint pages are neither free nor request-owned.
- **Prefix cache** = hits ÷ lookups for `flare_cache_*_total` (GPU checkpoints)
  and `flare_host_cache_*_total` (host store); reused tokens, copy bytes and the
  measured copy rates come from the same families. `store_skipped_total` counts
  duplicates and retries, not dropped records.
- **Acceptance and DEPTH** = window deltas, as the engine's own dashboard defines
  them: mean acceptance length = 1 + Δ`flare_accepted_draft_tokens_total` ÷
  Δ`flare_draft_request_rounds_total` (the bonus token is not part of the
  accepted counter); DEPTH = Δ`flare_verification_draft_tokens_total` ÷
  Δ`flare_verification_request_rounds_total`.
- **Host histograms** = the only histograms the engine publishes
  (`missing_tokens`, `estimated_prefill_ns`, `estimated_transfer_ns`); `~` is
  interpolated inside a bucket, `>` lies past the last finite bucket.
- **First response** = `first_response.median_seconds` from the JSON mirror of the
  same route (`/metrics?format=json`): server-side time from HTTP admission to
  the first offered answer or reasoning text over a 60 s window. A build without
  the JSON form leaves the row at `n/a`.
- **Checkpoint overhead** = `flare_checkpoint_extra_work_nanoseconds_total`,
  which charges *predicted* extra prefill and copy work — not a GPU timing.
- **Honest gaps**: `—`/`n/a` when a window has no counter progress or the engine
  publishes nothing usable (`decode_weight_bytes` is zero when the core declares
  no per-step weight read).

## How the DGPP numbers are derived

DGPP (HawkBearPig/dgpp) answers `/metrics` and `/v1/metrics` with JSON and serves
the same counters as Prometheus text at `/metrics/prometheus` (since v0.1.0), with
the latency histograms the JSON form cannot carry. Each poll reads the text form
(counters, gauges, labelled breakdowns, histograms; every sample carries the
`model_name` label) and the JSON form (`prefill.requests`, `nvme_cache`, the
prefix-cache and admission settings). Read rank 0: its counters already describe
the whole tensor-parallel world, and `dgpp_rank_*` adds each rank's own share.

Counters reset when the engine is recreated, and the engine publishes no uptime,
so the dashboard treats a counter going backwards, or another model or build on
the port, as a restart and drops the rate window. The scheduler publishes its
counters once per engine pass, so each sample is dated at poll time minus
`dgpp_scheduler_snapshot_age_seconds`: a long synchronous prefill can hold that
snapshot seconds old, and the next fresh sample must not squeeze all that work
into one poll interval. When the counters span less than half the poll gap (the
newer snapshot went stale during it), the rate is shown as `—` instead of a
spike, as the engine's own stats line closes no interval shorter than its
period. The formulas follow that stats log line (`src/serve/serve_stats.cpp`):

- **PP (wall)** = Δ`dgpp_prompt_tokens_computed_total` / Δt (attached prefixes
  excluded); **engine** PP = the same tokens / Δ`dgpp_prefill_seconds_total`.
- **TG (wall)** = Δ`dgpp_generation_tokens_total` / Δt; **pace** =
  Δ`dgpp_decode_step_seconds_total` per generated token and per decode pass.
  Generated tokens include each prefill's first token, as in the engine's line.
- **Engine time** = Δdecode and Δprefill seconds as a share of wall time.
  `dgpp_mixed_seconds_total` (passes sharing a walk with prefill) is inside both,
  so the shares can add up past 100%. The poll time comes from the dashboard's
  clock, so each poll's varying network delay stays in the estimate and a short
  window can read a little above 100% for decode alone.
- **MTP acceptance** = Δaccepted / Δdraft tokens (`dgpp_spec_decode_*`), per
  position from the `{position}` families; **yield ≈** = generated tokens /
  `dgpp_decode_rows_total` (tokens per request-pass). The numerator also counts
  each prefill's first token, which no decode row produced, so the ratio is
  approximate and can exceed 1 + depth.
- **Batch** = decode rows per pass, padded rows / graph rows
  (`dgpp_decode_batch_*`), launches by graph capacity (zero buckets hidden: all
  sixteen are always published).
- **KV pool** = `dgpp_kv_pool_blocks_in_use` / `_total` (live requests and cache
  entries). `dgpp_prefix_cache_blocks_pinned` sums ceil(position / block) over
  every live entry, so a block shared by several entries counts once per entry
  and the figure can exceed the blocks in use; it is shown as a count, never
  subtracted from the pool.
- **Prefix cache** = hits / `dgpp_prefix_cache_queries_total`; cached prompt
  share = `dgpp_prompt_tokens_cached_total` / `dgpp_prompt_tokens_total`; arena
  copy averages = the `_seconds_total` counters / their counts. A rising
  `skipped_no_block` count (shown in yellow) means pool pressure.
- **Latency** = lifetime histograms on rank 0's clock (`~` interpolated inside a
  bucket, `>` past the last finite bucket). TTFT hit and miss share one bucket
  layout, so the overall TTFT sums them per bound.
- **Prefill chunks** = computed / available and computed / budget tokens of the
  budgeted advances, as `docs/operations.md` defines them. **Latency targets** are
  soft objectives: a miss is not an engine error.
- **Requests** = `dgpp_requests_total`, which the engine increments before its
  shed check: requests that reached admission, 503 overload rejections included.
- **Failure**: `dgpp_engine_failed = 1` (or JSON `service.engine_failed`) turns
  the status red and shows the reason from the 503 `/health` body; when neither
  is published (a peer listener), the status reads `n/a`, not `OK`.
- **Honest gaps**: `n/a` when the engine publishes nothing usable (NaN and
  Infinity included), `—` when a window has no progress. Engine placeholders are
  gaps too: the NVMe average op times are `0.0` until rank 0 has run an op, and
  `kv_cache_usage_perc` is `0.0` for a 0-block pool.
- **Layout**: a row whose fields do not fit the terminal width wraps onto a
  continuation row instead of being cut off.

## How the veloGB10 numbers are derived

veloGB10 (sf-stav/veloGB10) serves the Prometheus text exposition on `/metrics`
and `{"status", "telemetry"}` JSON on `/health`, which answers 503 with
`"status": "dead"` once the engine is dead. `/v1/models` names the model and its
window (`max_model_len`); `/metrics` carries no model label. Under tensor
parallelism, the head process serves the API and the metrics; the other nodes only log.

The server updates two groups of values at different times, and every rate
depends on which group it uses:

- **Counted when a request ends** (`src/metrics/req.rs`): `velogb10_requests_total`,
  the prompt, cached-prompt and generation token totals, and the four request
  histograms. On the EXL3 server, the `velogb10_spec_*` totals also arrive
  at request end. A rate built on these reads 0 during a long request and
  spikes when it finishes.
- **Published every step**: the KV position gauges (per lane, once per scheduler
  step, prefill chunk and admission), `velogb10_scheduler_*`, requests
  running/waiting and uptime.

So the dashboard shows both kinds, each named for what it measures:

- **KV growth (live)** = Σ over lanes of Δ`velogb10_kv_lane_positions_used` / Δt,
  for the lanes that held a request at both polls and whose position did not
  drop. A lane's position is its request's prompt (prefilled so far, a prefix
  served from the cache included) plus the tokens it generated, so the growth
  combines prefill and decode work. A lane that held a request at only one of
  the polls (the request started or ended in between) or whose position
  dropped (it switched requests) is left out, and the row names how many lanes
  were left out. When no lane is counted but some lane changed, the rate is `—`,
  because the work is unknown; it is never shown as 0. So each request's first and last
  interval is missing, and short requests are undercounted. A lane that
  switched requests and still grew is counted, and then its growth can include
  the new request's cached prefix. On a live server with 2 concurrent streams,
  the dashboard measured 105–118 positions/s, and the clients measured
  114 tok/s. `avg` is the growth over the window's known intervals divided by
  their time; an interval whose growth is unknown counts in neither.
- **Finished (window)** = Δ generation and prompt token totals / window time:
  the tokens of the requests that finished inside the window.
- **Per request (window)** = Δ`_sum` / Δ`_count` of the engine's
  `decode_tokens_per_second` histogram (each request's generated tokens after
  the first, over the time after its first token) and of
  `prefill_tokens_per_second`. The engine computes that one as the whole prompt
  (the cached prefix included) / TTFT (queueing included), so it is not a pure
  prefill speed. Each average shows its own `n`.
- **Charts**: the server publishes no complete live counter of prefill or
  generated tokens. The engine counts every emitted token internally but does
  not export that count. Both token totals move at request end, and
  `velogb10_spec_lanes_arm_tok_total` moves live but counts only metered steps
  (MTP on, 2 or more busy lanes, no prefill in the step, not settling, and no
  request finished or cancelled during the step: `exl3_serve/step.rs`). So the `KV growth 120s` chart
  plots the live growth above, and `TG/req 120s` / `Prompt/TTFT 120s` plot the
  per-request rates above: each point is the mean over the requests that
  finished since the previous chart point. A key press re-polls early, and the
  chart drops that sample, so the base is the last chart point, not the
  previous poll, and a request that finished in the dropped sample still
  lands in the next point. `·` marks an interval in which no request finished;
  the dashboard never plots it as 0. A window whose measured values are all 0 draws `▁`, not `·`.
  The `[peak]` label is the maximum of the drawn points. In a live check, each
  TG/req point matched the decode rate that the client measured for the
  requests that finished in that interval (27.9, 40.9, and 46.9 = the mean of
  54.0 and 39.8 tok/s).
- **Step interval** = `step_ms_p50/p90` from `/health`: the time between
  consecutive decode-step starts over the last 256 steps. Nothing resets the
  previous timestamp between requests, so the first step after an idle gap
  records that gap.
- **Speculation**: acceptance = Δaccepted / Δdraft tokens; yield =
  Δ`velogb10_spec_emitted_tokens_total` / Δ`velogb10_spec_rounds_total`, where
  emitted = accepted + 1 per round (HELP text). On the EXL3 server a round is a
  lane-round: `round_account` adds 1 per lane, so a packed verify that serves
  two requests counts twice, and the yield is tokens per request-round, as in
  the engine's own `[mtp-stats]` log line. The EXL3 server never publishes a
  live `/health` speculation window (only the NVFP4 paths call
  `tel::publish_*`), so the panel shows `no /health live window` there instead
  of a bare `none` that would read as "speculation off".
- **Requests running/waiting**: the server computes running as `min(in flight,
  --max-batch)` from the HTTP handlers' in-flight count, which includes a request
  for its whole handler lifetime. **Lanes holding KV** counts lanes whose
  position is above 0.
- **KV positions**: one position is one token of one lane's context; every lane
  owns a window of `--max-seq-len` positions and cannot borrow from another,
  so the longest lane context against its window is the figure that sizes
  `--max-seq-len` (`docs/OPERATIONS.md`). The bytes per position are the
  `velogb10_kv_allocated_bytes` sum / capacity.
- **Prompt cached** = `velogb10_prompt_tokens_cached_total` /
  `velogb10_prompt_tokens_total` (finished requests). The prefix pool and
  turn-resume counters are separate mechanisms: they can stay at 0 while lanes
  serve most of the cached prompt tokens.
- **Status**: `DEAD` when `velogb10_engine_alive` is 0 or `/health` says `dead`.
  `POSSIBLE STALL` (red) is exactly the rule in `docs/OPERATIONS.md`:
  `scheduler_busy == 1` and `scheduler_last_step_age_seconds > 120`. The HELP text
  adds a second case: requests running while nothing completes, a stall in the
  first request's prefill. But a request that arrives after a long idle reads
  running > 0 while the age still counts the idle time, which OPERATIONS.md
  calls expected. So `CHECK` (also red) appears only when requests have also
  stayed in flight for 120 s by the dashboard's own clock. A gap since the
  last good poll longer than both three poll intervals and one interval plus
  10 s counts as an outage and restarts that count. Without an outage, a poll
  usually takes at most 10 s: it makes two fetches, each with a 5 s timeout
  that urllib applies per socket operation. The wait for the next poll adds
  up to one interval. While the model is unknown, a third fetch
  (`/v1/models`) runs, and such a poll usually takes up to 15 s; with the
  wait, its gap can then exceed the cap at intervals under 8 s. A slower poll
  only delays the CHECK; it cannot show a wrong one. A high age while the
  server is idle-waiting is never flagged.
- **Restarts**: `velogb10_uptime_seconds` going backwards, another build
  commit, or a cumulative counter going backwards drops the rate window and
  re-reads the model card.
- **Honest gaps**: `n/a` when the server publishes nothing usable (NaN
  included). An engine that does not report KV positions (the NVFP4 server does
  not call `kv_pool_init`) shows `n/a` for the KV panel and the live growth. `—`
  means that a window had no progress. The engine's placeholders are gaps too: the
  thermal readings start at 0.0 and the soft/hard limits keep built-in defaults
  until the thermal guard runs (`src/thermal.rs`), so they are shown only while
  `velogb10_thermal_guard` is 1 and a reading is above 0. Under TP, the
  allocated bytes (and the bytes per position) are the head process's share.
- **Layout**: the rows inside the panels and the info row under the status
  wrap onto continuation rows instead of being cut off. Over-long fields break
  between words. The header, the status line and the footer are cut at the
  edge, as in the other backends.

## Notes

- Works over plain HTTP to any reachable engine endpoint (LAN or SSH-tunneled).
- Sparklines are session-local (last 120 s while the TUI runs), `·` marks gaps.
- Handles engine down/restart gracefully (auto re-detects backend, waits).
- Tested against: vLLM (OpenAI-compatible serving), TensorFold on 2× DGX Spark
  (GB10) serving GLM-5.3-Flash NVFP4 with native MTP3, mlx-serve on Apple M5 Max
  serving Qwen3.8-Flash-Next 4-bit with MTP, oMLX (omlx-server v0.7) on Apple
  M5 Max serving Qwen3.6-35B-A3B / Qwen2.5-7B, Splash 1.3.1 on Apple M5 Max
  serving mlx-community/Qwen3.8-27B-8bit (int8 KV, DFlash2 draft, ANE FFN split),
  HyperFlare over an SSH tunnel on localhost:8045 serving glm-5.3-flash
  (GLM-5.3-Flash-FP4-Local, 1M context), DGPP 0.2.1 (two-rank world) over an
  SSH tunnel on localhost:8045 serving glm-5.3-flash and qwen3.8-flash-next,
  veloGB10 0.8.1 (EXL3, TP=2, 3 lanes) on port 9000 serving qwen3.8-flash-next.

## License

MIT
