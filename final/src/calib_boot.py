"""Player-level bootstrap intervals for the calibration error and for where the
flexible models gain (share of the gain from games with |d| > 400).

Reads results/test_<month>.npz written by score.py and uses the same pigeonhole
(player) bootstrap as boot_test.py: each player gets an independent Poisson(1)
weight and each game the product of its two players' weights. The calibration
error is lib.calib_error with game weights; a bin is kept when it has at least
200 games in the original sample, so the set of bins is fixed across resamples.

Usage: python -I src/calib_boot.py results/ 2000
Writes results/calib_boot.json.
"""

import json
import sys

import numpy as np

SEED = 20261211
MODELS = ["elo", "pooled", "bytc", "rating", "spline", "boost", "ordinal"]
LO, HI, WIDTH, MIN_N = -600, 600, 50, 200


def main(R, B):
    out = {"B": B, "scheme": "player", "months": {}}
    for month in ("2015-02", "2015-03"):
        z = np.load(f"{R}/test_{month}.npz")
        d, S = z["d"].astype(float), z["S"].astype(float)
        wid, bid = z["wid"], z["bid"]
        npl = int(max(wid.max(), bid.max())) + 1
        ok = (d >= LO) & (d < HI)
        b = np.floor((d[ok] - LO) / WIDTH).astype(int)
        nb = (HI - LO) // WIDTH
        use = np.bincount(b, minlength=nb) >= MIN_N
        P = {m: z["P_" + m].astype(float)[ok] for m in MODELS}
        So = S[ok]
        big = np.abs(d) > 400
        L = {m: z["L_" + m].astype(float) for m in ("bytc", "spline", "boost")}

        def stats(w):
            wo = w[ok]
            n = np.bincount(b, weights=wo, minlength=nb)
            so = np.bincount(b, weights=wo * So, minlength=nb)
            r = {}
            for m in MODELS:
                sp = np.bincount(b, weights=wo * P[m], minlength=nb)
                r["calib_" + m] = float(np.abs(so[use] - sp[use]).sum() / n[use].sum())
            for m in ("spline", "boost"):
                g = w * (L["bytc"] - L[m])
                r["bigshare_" + m] = float(g[big].sum() / g.sum())
            r["bigfrac"] = float(w[big].sum() / w.sum())
            return r

        point = stats(np.ones(len(d)))
        rng = np.random.default_rng([SEED, int(month[5:7])])
        draws = {k: [] for k in point}
        for _ in range(B):
            pw = rng.poisson(1.0, npl).astype(float)
            r = stats(pw[wid] * pw[bid])
            for k, v in r.items():
                draws[k].append(v)
        out["months"][month] = {k: {"point": point[k], "ci": [float(np.percentile(draws[k], 2.5)),
                                                               float(np.percentile(draws[k], 97.5))]}
                                for k in point}
        # paired difference Elo minus baseline calibration error
        dd = np.array(draws["calib_elo"]) - np.array(draws["calib_bytc"])
        out["months"][month]["calib_elo_minus_base"] = {"point": point["calib_elo"] - point["calib_bytc"],
                                                        "ci": [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))]}
        print(month, {k: round(v["point"], 4) for k, v in out["months"][month].items()}, flush=True)
    json.dump(out, open(f"{R}/calib_boot.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
