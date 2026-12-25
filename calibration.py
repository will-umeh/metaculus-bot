#!/usr/bin/env python3
"""Calibration layer (DRAFT - not wired into main.py, submits nothing).

Plan, as described in the participation form:
  1. Pull every question this bot forecast in MiniBench / FutureEval, with the bot's
     last forecast before close and the resolution (only resolved questions count).
  2. Binary: fit a logistic recalibration  p' = sigmoid(a + b*logit(p)).
     b < 1 means the bot is overconfident (shrink toward 50%); b > 1 means underconfident.
     Multiple choice: same idea via temperature scaling on log-probabilities.
     Numeric/discrete: compare where the resolution fell in the bot's CDF (PIT histogram);
     a U-shape means intervals are too narrow, a hump means too wide.
  3. Only adopt parameters if there are >= MIN_RESOLVED resolved questions AND the
     recalibrated forecasts beat the raw ones on held-out log score (cross-validation).
     Until then the bot keeps submitting raw forecasts.
  4. Once adopted, apply in main.py after aggregation and before posting.

Usage:
  uv run python calibration.py            # report; writes calibration_params.json if enough data
Never prints secrets; reads METACULUS_TOKEN from the environment.

Fetching: post details are requested concurrently (WORKERS at a time) with a per-request
timeout and bounded retries, plus an overall deadline, so one slow post cannot hang the run.
The previous version fetched every post sequentially and timed out.
"""
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

BOT_ID = 316306
TOURNAMENTS = ["minibench", "fall-futureeval-2026"]
MIN_RESOLVED = 30
WORKERS = 6
REQ_TIMEOUT = 20
RETRIES = 6
DEADLINE_S = 600
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "calibration_params.json")
SNAPSHOT = os.path.join(HERE, "data", "bot_forecast_snapshot.json")

SESSION = requests.Session()
START = time.monotonic()


def api(path, **params):
    last = None
    for i in range(RETRIES):
        if time.monotonic() - START > DEADLINE_S:
            raise TimeoutError(f"overall deadline {DEADLINE_S}s exceeded")
        try:
            r = SESSION.get(
                "https://www.metaculus.com/api/" + path,
                headers={"Authorization": "Token " + os.environ["METACULUS_TOKEN"]},
                params=params,
                timeout=REQ_TIMEOUT,
            )
            if r.status_code == 429 or r.status_code >= 500:
                last = RuntimeError(f"HTTP {r.status_code} on {path}")
                time.sleep(min(20, 2 * (i + 1) ** 2))
                continue
            r.raise_for_status()
            return r.json()
        except (requests.Timeout, requests.ConnectionError) as e:
            last = e
            time.sleep(min(10, 1.5 * (i + 1)))
    raise RuntimeError(f"failed {path}: {last}")


def list_post_ids(tournament):
    ids, offset = [], 0
    while True:
        page = api("posts/", tournaments=tournament, limit=100, offset=offset)
        res = page.get("results") or []
        ids += [p["id"] for p in res]
        if not page.get("next") or not res:
            break
        offset += len(res)
    return list(dict.fromkeys(ids))


def questions_of(detail):
    if detail.get("question"):
        return [detail["question"]]
    group = detail.get("group_of_questions") or {}
    out = []
    for g in group.get("questions") or []:
        out.append(g.get("question") or g)
    return [q for q in out if q]


def collect():
    rows, failures = [], []
    for t in TOURNAMENTS:
        ids = list_post_ids(t)
        details = []
        with ThreadPoolExecutor(WORKERS) as ex:
            futs = {ex.submit(api, f"posts/{i}/"): i for i in ids}
            failed_ids = []
            for f in as_completed(futs):
                try:
                    details.append(f.result())
                except Exception:
                    failed_ids.append(futs[f])
            # Rate limits (HTTP 429) are retried one at a time, slowly, before giving up.
            for i in failed_ids:
                time.sleep(3)
                try:
                    details.append(api(f"posts/{i}/"))
                except Exception as e:
                    failures.append((t, i, str(e)[:160]))
        for d in details:
            for q in questions_of(d):
                hist = (q.get("my_forecasts") or {}).get("history") or []
                if not hist:
                    continue
                last = hist[-1]
                rows.append({
                    "tournament": t,
                    "post": d.get("id"),
                    "title": d.get("title"),
                    "type": q.get("type"),
                    "status": q.get("status"),
                    "resolution": q.get("resolution"),
                    "options": q.get("options"),
                    "scheduled_resolve_time": q.get("scheduled_resolve_time"),
                    "actual_resolve_time": q.get("actual_resolve_time"),
                    "forecast_values": last.get("forecast_values"),
                    "n_forecasts": len(hist),
                    "score_data": (q.get("my_forecasts") or {}).get("score_data") or {},
                })
    return rows, failures


def logit(p):
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def fit_logistic(ps, ys, iters=500, lr=0.1):
    a, b = 0.0, 1.0
    n = len(ps)
    for _ in range(iters):
        ga = gb = 0.0
        for p, y in zip(ps, ys):
            x = logit(p)
            q = 1 / (1 + math.exp(-(a + b * x)))
            ga += q - y
            gb += (q - y) * x
        a -= lr * ga / n
        b -= lr * gb / n
    return a, b


def log_score_binary(p, y):
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p if y == 1 else 1 - p)


def is_resolved(r):
    return r["status"] == "resolved" and r["resolution"] not in (None, "ambiguous")


def report(rows):
    print("questions forecast by bot:", len(rows))
    by = {}
    for r in rows:
        by.setdefault((r["tournament"], r["status"]), 0)
        by[(r["tournament"], r["status"])] += 1
    for k in sorted(by):
        print(f"  {k[0]} {k[1]}: {by[k]}")
    resolved = [r for r in rows if is_resolved(r)]
    print("resolved with a visible outcome:", len(resolved))
    peers = []
    for r in resolved:
        sd = r["score_data"]
        peer = sd.get("peer_score")
        if peer is not None:
            peers.append(peer)
        print(
            f"  [{r['tournament']}] {r['post']} {r['type']} res={r['resolution']!r} "
            f"peer={None if peer is None else round(peer, 2)} "
            f"baseline={None if sd.get('baseline_score') is None else round(sd['baseline_score'], 2)} "
            f"| {(r['title'] or '')[:90]}"
        )
    if peers:
        print(f"mean peer score: {sum(peers)/len(peers):.2f} over {len(peers)} questions; sum {sum(peers):.2f}")
    return resolved


def main():
    rows, failures = collect()
    if failures:
        print(f"WARNING: {len(failures)} post details failed to download")
        for f in failures[:10]:
            print("  ", f)
    resolved = report(rows)
    os.makedirs(os.path.dirname(SNAPSHOT), exist_ok=True)
    with open(SNAPSHOT, "w") as f:
        json.dump({"generated_unix": time.time(), "failures": failures, "rows": rows}, f, indent=1)
    print("wrote", SNAPSHOT)

    by_type = {}
    for r in resolved:
        by_type.setdefault(r["type"], []).append(r)
    print("resolved questions forecast by bot:", len(resolved), {k: len(v) for k, v in by_type.items()})

    binary = [r for r in resolved if r["type"] == "binary" and r["resolution"] in ("yes", "no")]
    params = {"status": "inactive", "reason": "", "binary": None}
    if len(binary) < MIN_RESOLVED:
        params["reason"] = f"only {len(binary)} resolved binary questions (< {MIN_RESOLVED}); keep raw forecasts"
        print(params["reason"])
    else:
        ps = [r["forecast_values"][1] for r in binary]  # binary forecast_values = [P(no), P(yes)]
        ys = [1 if r["resolution"] == "yes" else 0 for r in binary]
        raw = cal = 0.0
        k = 5
        for f in range(k):
            tr = [i for i in range(len(ps)) if i % k != f]
            te = [i for i in range(len(ps)) if i % k == f]
            a, b = fit_logistic([ps[i] for i in tr], [ys[i] for i in tr])
            for i in te:
                raw += log_score_binary(ps[i], ys[i])
                pc = 1 / (1 + math.exp(-(a + b * logit(ps[i]))))
                cal += log_score_binary(pc, ys[i])
        a, b = fit_logistic(ps, ys)
        print(f"binary n={len(ps)} fitted a={a:.3f} b={b:.3f}; CV log score raw={raw:.2f} calibrated={cal:.2f}")
        if cal > raw:
            params.update(status="active", binary={"a": a, "b": b})
        else:
            params["reason"] = "recalibration did not improve held-out log score; keep raw forecasts"
    with open(OUT, "w") as f:
        json.dump(params, f, indent=2)
    print("wrote", OUT, "status:", params["status"])
    print(f"elapsed {time.monotonic() - START:.1f}s")


if __name__ == "__main__":
    sys.exit(main())
