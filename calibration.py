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
"""
import json
import math
import os
import sys

import requests

BOT_ID = 316306
TOURNAMENTS = ["minibench", "fall-futureeval-2026"]
MIN_RESOLVED = 30
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration_params.json")


def api(path, **params):
    h = {"Authorization": "Token " + os.environ["METACULUS_TOKEN"]}
    r = requests.get("https://www.metaculus.com/api/" + path, headers=h, params=params, timeout=60)
    r.raise_for_status()
    return r.json()


def collect():
    rows = []
    for t in TOURNAMENTS:
        posts, offset = [], 0
        while True:
            page = api("posts/", tournaments=t, limit=100, offset=offset)
            posts += page["results"]
            if not page.get("next"):
                break
            offset += 100
        for p in posts:
            d = api(f"posts/{p['id']}/")
            qs = [d["question"]] if d.get("question") else [
                g.get("question") for g in ((d.get("group_of_questions") or {}).get("questions") or [])
            ]
            for q in qs:
                if not q or q.get("status") != "resolved" or q.get("resolution") in (None, "ambiguous"):
                    continue
                hist = (q.get("my_forecasts") or {}).get("history") or []
                if not hist:
                    continue
                last = hist[-1]
                rows.append({
                    "post": p["id"], "type": q.get("type"), "resolution": q.get("resolution"),
                    "options": q.get("options"),
                    "forecast_values": last.get("forecast_values"),
                })
    return rows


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


def main():
    rows = collect()
    by_type = {}
    for r in rows:
        by_type.setdefault(r["type"], []).append(r)
    print("resolved questions forecast by bot:", len(rows), {k: len(v) for k, v in by_type.items()})

    binary = [r for r in rows if r["type"] == "binary" and r["resolution"] in ("yes", "no")]
    params = {"status": "inactive", "reason": "", "binary": None}
    if len(binary) < MIN_RESOLVED:
        params["reason"] = f"only {len(binary)} resolved binary questions (< {MIN_RESOLVED}); keep raw forecasts"
        print(params["reason"])
    else:
        ps = [r["forecast_values"][1] for r in binary]  # binary forecast_values = [P(no), P(yes)]
        ys = [1 if r["resolution"] == "yes" else 0 for r in binary]
        # 5-fold cross-validation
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


if __name__ == "__main__":
    sys.exit(main())
