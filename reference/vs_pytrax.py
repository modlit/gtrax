"""gtrax against pytrax on black-and-white images.

With a sharp segmentation (every voxel pore or solid) gtrax's walk is pytrax's walk, so on the
same image the two should give the same tortuosity up to random-walk noise. This script makes
binary images with PoreSpy, runs pytrax 0.1.2 on each, runs gtrax's engine natively on the same
bytes (the ignored Rust test `walk_raw_volume`), and fits both sets of mean squared displacements
the same two ways:

- pytrax's fit: least squares through the origin over the whole walk (what pytrax reports);
- gtrax's fit: least squares with an intercept over the second half (what gtrax shows).

Run from apps/gtrax, in an environment with pytrax 0.1.2, porespy 3.3.1 and numpy:
    python reference/vs_pytrax.py

The run quoted in the gtrax write-up is saved in vs_pytrax.txt and vs_pytrax.json.
"""

import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import porespy as ps
import pytrax as pt

HERE = os.path.dirname(os.path.abspath(__file__))
CRATE = os.path.dirname(HERE)

CASES = [
    # name, shape, porosity, blobiness, steps, walkers
    ("2D blobs", (256, 256), 0.6, 1.5, 20000, 10000),
    ("3D blobs, flattened in z", (96, 96, 96), 0.5, (1, 1, 3), 20000, 10000),
]
SEEDS = [1, 2, 3, 4, 5]
STRIDE = 10


def fit_origin(t, y):
    """pytrax: slope through the origin over every record."""
    return float(np.dot(t, y) / np.dot(t, t))


def fit_second_half(t, y):
    """gtrax: slope with an intercept over the second half of the records."""
    h = len(t) // 2
    return float(np.polyfit(t[h:], y[h:], 1)[0])


def taus(t, axial, nd):
    """Tortuosity per axis by both fits. axial[:, k] is the mean of dx_k^2."""
    return {
        "origin": [1 / fit_origin(t, nd * axial[:, k]) for k in range(nd)],
        "second_half": [1 / fit_second_half(t, nd * axial[:, k]) for k in range(nd)],
    }


def run_pytrax(im, steps, walkers, seed):
    np.random.seed(seed)
    rw = pt.RandomWalk(im.astype(int), seed=False)
    rw.run(nt=steps, nw=walkers, stride=STRIDE)
    rw.calc_msd()
    # Record k holds the position after k * STRIDE + 1 steps.
    t = np.arange(0, steps, STRIDE) + 1.0
    return taus(t, rw.axial_msd, im.ndim)


def run_gtrax(im, steps, walkers, seed):
    # gtrax reads x fastest; pytrax indexes [axis0, axis1, axis2]. Writing the array in Fortran
    # order makes gtrax's x, y, z the same as pytrax's axes 0, 1, 2.
    dims = list(im.shape) + [1] * (3 - im.ndim)
    grey = np.where(im, 0, 255).astype(np.uint8)
    with tempfile.TemporaryDirectory() as tmp:
        raw, out = os.path.join(tmp, "im.raw"), os.path.join(tmp, "out.json")
        grey.ravel(order="F").tofile(raw)
        env = dict(
            os.environ,
            GTRAX_RAW=raw,
            GTRAX_OUT=out,
            GTRAX_DIMS=",".join(map(str, dims)),
            GTRAX_WALKERS=str(walkers),
            GTRAX_STEPS=str(steps),
            GTRAX_SEED=str(seed),
        )
        subprocess.run(
            ["cargo", "test", "--release", "-q", "walk_raw_volume", "--", "--ignored"],
            cwd=CRATE,
            env=env,
            check=True,
            capture_output=True,
        )
        with open(out) as f:
            res = json.load(f)
    rec = np.array(res["rec"])
    out = taus(rec[:, 0], rec[:, 1 : 1 + im.ndim], im.ndim)
    out["own"] = res["tau"]
    return out


def summary(runs, key, nd):
    v = np.array([r[key] for r in runs])
    return v.mean(axis=0), v.std(axis=0, ddof=1) / np.sqrt(len(runs))


def main():
    rows = []
    for name, shape, eps, blob, steps, walkers in CASES:
        im = ps.generators.blobs(shape=list(shape), porosity=eps, blobiness=blob, seed=0)
        nd = im.ndim
        print(
            f"\n{name}: {shape}, porosity {im.mean():.3f}, {steps} steps, {walkers} walkers, "
            f"{len(SEEDS)} seeds",
            flush=True,
        )
        t0 = time.time()
        p = [run_pytrax(im, steps, walkers, s) for s in SEEDS]
        t1 = time.time()
        g = [run_gtrax(im, steps, walkers, s) for s in SEEDS]
        t2 = time.time()
        print(f"  pytrax {t1 - t0:.0f} s, gtrax {t2 - t1:.0f} s (including cargo)")
        for key in ("origin", "second_half"):
            pm, pe = summary(p, key, nd)
            gm, ge = summary(g, key, nd)
            for k in range(nd):
                diff = gm[k] / pm[k] - 1
                sig = np.hypot(pe[k] / pm[k], ge[k] / gm[k])
                print(
                    f"  {key:11s} axis {k}: pytrax {pm[k]:.3f} ± {pe[k]:.3f}   "
                    f"gtrax {gm[k]:.3f} ± {ge[k]:.3f}   diff {100 * diff:+.1f}% "
                    f"(± {100 * sig:.1f}%)"
                )
                rows.append(
                    {
                        "case": name,
                        "fit": key,
                        "axis": k,
                        "pytrax": pm[k],
                        "pytrax_se": pe[k],
                        "gtrax": gm[k],
                        "gtrax_se": ge[k],
                        "diff": diff,
                        "diff_se": sig,
                    }
                )
        gm, _ = summary(g, "own", nd)
        print("  gtrax's own reading: " + ", ".join(f"{v:.3f}" for v in gm))
    with open(os.path.join(HERE, "vs_pytrax.json"), "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    sys.exit(main())
