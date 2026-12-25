#!/usr/bin/env python3
"""Layered baseline only. Keep the round-5 2-D forward and change the PCS basis.

Schedules use nx x nz @ cutoff_Hz, e.g. 1x10@10,1x20@10,10x50@25.
'known@10' uses true interfaces for a separate diagnostic. Never warm-start
blind inversions with it. The CPU self-test does not launch an OpenCL solver.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import lsq_linear, minimize

MON = Path(__file__).resolve().parents[1]
ROOT = MON.parents[1]
sys.path[:0] = [str(MON), str(ROOT / "src")]

from case import PCS_KEYS, PCS_LIMITS, pcs_to_dv, save_arrays, save_json
from invert import Lowpass, data_term, pressure


def basis(n, kind):
    if not 1 <= n <= 100:
        raise ValueError("control count must be in [1,100]")
    if n == 100:  # explicit release to grid values for all schedules
        return np.eye(100)
    if n == 1 or kind == "block":
        return np.eye(n)[np.arange(100) * n // 100]
    k = min(3 if kind == "spline" else 1, n - 1)
    knots = np.r_[np.zeros(k), np.linspace(0, 1, n - k + 1), np.ones(k)]
    return BSpline(knots, np.eye(n), k)(np.linspace(0, 1, 100))


class Grid:
    def __init__(self, token, kind="linear", xi=.1, beta=1.):
        if token == "known":
            self.x = np.ones((100, 1))
            self.z = np.eye(3)[np.searchsorted([37, 65], np.arange(100), side="right")]
        else:
            nx, nz = map(int, token.split("x"))
            self.x, self.z = basis(nx, kind), basis(nz, kind)
        self.shape = (3, self.z.shape[1], self.x.shape[1])
        self.scale = np.sqrt([1., xi, beta])[:, None, None]
        self.d = np.broadcast_to(self.scale, self.shape).ravel()
        self.lo, self.hi = np.repeat(np.array(PCS_LIMITS).T, self.d.size // 3, axis=1) / self.d

    def expand(self, y):
        return self.z @ (y.reshape(self.shape) * self.scale) @ self.x.T

    def transpose(self, g):
        return ((self.z.T @ g @ self.x) * self.scale).ravel()

    def project(self, m):
        # Separable least squares followed by clipping of control values.
        c = np.linalg.pinv(self.z) @ m @ np.linalg.pinv(self.x).T
        return np.clip(c.ravel() / self.d, self.lo, self.hi)


def penalty(m, reg):
    dx = np.diff(m, axis=-1)
    factor = reg / dx.size
    g = np.zeros_like(m)
    g[..., :-1] -= factor * dx
    g[..., 1:] += factor * dx
    return .5 * factor * np.sum(dx**2), g


def stack(m):
    return np.stack([m[k] for k in PCS_KEYS])


def as_model(m):
    return dict(zip(PCS_KEYS, m))


class Objective:
    def __init__(self, grid, wave, obs, cutoff, reg):
        self.grid, self.wave, self.obs, self.reg = grid, wave, obs, reg
        self.lp = Lowpass(obs.shape[0], cutoff)
        self.norm = float(np.linalg.norm(self.lp.apply(obs).astype(float)))
        if not np.isfinite(self.norm) or self.norm <= 0:
            raise ValueError("invalid observation energy")
        self.nf = self.na = 0

    def fg(self, y):
        m = self.grid.expand(y)
        self.nf += 1
        self.na += 1
        loss, g = data_term(self.wave, as_model(m), self.obs, self.lp, self.norm**-2)
        p, gp = penalty(m, self.reg)
        grad = self.grid.transpose(stack(g) + gp)
        if not np.isfinite(loss + p) or not np.isfinite(grad).all():
            raise FloatingPointError("invalid objective/gradient")
        return float(loss + p), grad

    def predict(self, y):
        self.nf += 1
        return pressure(self.wave, pcs_to_dv(as_model(self.grid.expand(y)))).copy()

    def filtered(self, diff):
        return self.lp.apply(diff).astype(float).ravel() / self.norm

    def value(self, y):
        r = self.filtered(self.predict(y) - self.obs)
        return float(.5 * (r @ r) + penalty(self.grid.expand(y), self.reg)[0])


def check_gradient(obj, y):
    rng = np.random.default_rng(2023)
    f, g = obj.fg(y)
    rows = []
    for i, name in enumerate(PCS_KEYS):
        v = np.zeros(obj.grid.shape)
        v[i] = rng.choice([-1., 1.], size=v[i].shape)
        v = v.ravel() / obj.grid.d
        exact = float(g @ v)
        for h in (1e-3, 3e-4, 1e-4, 3e-5):
            if (y - h * abs(v) < obj.grid.lo).any() or (y + h * abs(v) > obj.grid.hi).any():
                continue
            fd = (obj.value(y + h*v) - obj.value(y - h*v)) / (2*h)
            rows.append(dict(key=name, h=h, adjoint=exact, fd=fd,
                             relative=abs(fd-exact)/max(abs(fd), abs(exact), 1e-15)))
    return dict(objective=f, checks=rows, forward=obj.nf, adjoint=obj.na)


def solve_lbfgs(obj, y, iterations):
    grid = obj.grid
    history = []
    last = None

    def evaluate(x):
        nonlocal last
        try:
            f, g = obj.fg(x)
        except FloatingPointError:
            if last is None:
                raise
            history.append(dict(rejected=True, forward=obj.nf))
            return 1e30, last.copy()
        last = g
        history.append(dict(objective=f, gradient_l2=float(np.linalg.norm(g)), forward=obj.nf))
        return f, g

    result = minimize(evaluate, y, method="L-BFGS-B", jac=True,
                      bounds=list(zip(grid.lo, grid.hi)),
                      options=dict(maxiter=iterations, maxls=20, ftol=1e-10, gtol=1e-9))
    return result.x, result.nit, str(result.message), history


def solve_gn(obj, y, iterations, h):
    """Small 1-D controls only. Horizontal penalty vanishes on this subspace."""
    grid = obj.grid
    if y.size > 30 or grid.shape[2] != 1:
        raise ValueError("dense GN requires nx=1 and <=30 variables")
    # Physical PCS variables. Damping and trust bounds use physical scales.
    scales = np.repeat([.3, .3, 1.], y.size // 3)
    hist = []
    pred = obj.predict(y)
    r = obj.filtered(pred - obj.obs)
    jac = np.empty((y.size, r.size))
    for it in range(iterations):
        f = float(.5 * (r @ r))
        for j in range(y.size):
            step = h if (grid.hi[j]-y[j])*grid.d[j] >= h else -h
            trial = y.copy()
            trial[j] += step / grid.d[j]
            jac[j] = obj.filtered(obj.predict(trial) - pred) / step
        H, g = jac @ jac.T, jac @ r
        peak = float(np.max(np.diag(H)))
        if not np.isfinite(peak) or peak <= 0:
            raise FloatingPointError("invalid Jacobian, check FD step")
        L = np.linalg.cholesky(H + 1e-11*peak*np.eye(y.size))
        rhs = np.r_[-np.linalg.solve(L, g), np.zeros_like(y)]
        bounds = (np.maximum((grid.lo-y)*grid.d, -.2*scales),
                  np.minimum((grid.hi-y)*grid.d, .2*scales))
        row = dict(objective=f, gradient_l2_physical=float(np.linalg.norm(g)),
                   condition_JtJ=float(np.linalg.cond(H)), forward=obj.nf)
        if not np.isfinite(row["condition_JtJ"]):
            row["condition_JtJ"] = None
        hist.append(row)
        for damp in (1e-7, 1e-5, 1e-3, .1, 10.):
            mat = np.vstack((L.T, np.diag(np.sqrt(damp*peak)/scales)))
            result = lsq_linear(mat, rhs, bounds=bounds, method="bvls")
            if not result.success:
                continue
            trial = np.clip(y + result.x/grid.d, grid.lo, grid.hi)
            try:
                new_pred = obj.predict(trial)
            except FloatingPointError:
                continue
            new_r = obj.filtered(new_pred - obj.obs)
            new_f = float(.5 * (new_r @ new_r))
            if new_f < f:
                row.update(damping=damp, accepted=new_f)
                y, pred, r = trial, new_pred, new_r
                break
        else:
            return y, it, "no improving damped step", hist
    return y, iterations, "iteration limit", hist


def self_test():
    rng = np.random.default_rng(17)
    worst = [0., 0.]
    for kind in ("linear", "block", "spline"):
        for token in ("known", "1x10", "10x20", "25x100", "100x100"):
            grid = Grid(token, kind)
            y = rng.uniform(grid.lo, grid.hi)
            v = rng.normal(size=y.shape)
            v /= np.linalg.norm(v)
            g = rng.normal(size=(3, 100, 100))
            m = grid.expand(y)
            np.testing.assert_allclose(grid.project(m), y, atol=1e-11)
            for a, (lo, hi) in zip(m, PCS_LIMITS):
                assert a.min() >= lo-1e-12 and a.max() <= hi+1e-12
            lhs, rhs = np.sum(grid.expand(v)*g), v @ grid.transpose(g)
            err = abs(lhs-rhs)/max(abs(lhs), abs(rhs), 1.)
            worst[0] = max(worst[0], err)
            def fun(x):
                a = grid.expand(x)
                return .5 * np.sum(a**2)/a.size + penalty(a, .7)[0]
            exact = v @ grid.transpose(m/m.size + penalty(m, .7)[1])
            fd = (fun(y + 1e-4*v) - fun(y - 1e-4*v))/2e-4
            worst[1] = max(worst[1], abs(fd-exact))
    assert worst[0] < 1e-10 and worst[1] < 1e-9, worst

    class Toy:
        grid = Grid("known")
        nf = 0
        obs = np.repeat([.25, .15, .4], 3)

        def predict(self, y):
            self.nf += 1
            return y*self.grid.d

        def filtered(self, x):
            return x

        def fg(self, y):
            r = self.predict(y)-self.obs
            return float(.5*(r @ r)), r*self.grid.d

    toy = Toy()
    start = np.repeat([.30, .05, .2], 3)/toy.grid.d
    for solver, args in ((solve_lbfgs, ()), (solve_gn, (1e-4,))):
        y = solver(toy, start, 20, *args)[0]
        np.testing.assert_allclose(toy.predict(y), toy.obs, atol=1e-5)
    print("PASS 15 grid tests and two toy solves. Max dot / FD errors:", worst)


def metrics(m, truth):
    rows = {}
    for k, a in zip(PCS_KEYS, m):
        err = a - truth[k]
        rmse = float(np.sqrt(np.mean(err**2)))
        rows[k] = dict(rmse=rmse, nrmse=rmse/float(np.ptp(truth[k])),
                       layers=[dict(mean=float(a[s].mean()),
                                    rmse=float(np.sqrt(np.mean(err[s]**2))))
                               for s in (slice(0, 37), slice(37, 65), slice(65, 100))])
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--check-only", action="store_true", help="directional checks at M0")
    ap.add_argument("--plot", action="store_true", help="render Fig. 4/5 with fixed paper scales")
    ap.add_argument("--device")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--schedule", default="1x10@10")
    ap.add_argument("--basis", choices=["linear", "block", "spline"], default="linear")
    ap.add_argument("--solver", choices=["lbfgs", "gn"], default="lbfgs")
    ap.add_argument("--iterations", type=int, default=10)
    ap.add_argument("--fd-step", type=float, default=3e-4, help="physical PCS step for GN")
    ap.add_argument("--fdom", type=float, default=30.)
    ap.add_argument("--xi", type=float, default=.1)
    ap.add_argument("--beta", type=float, default=1.)
    ap.add_argument("--reg", type=float, default=.01, help="horizontal Tikhonov")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if not args.out or not args.device:
        ap.error("specify --device and a fresh --out directory")
    if not (args.iterations > 0 and 0 < args.fd_step <= .01 and args.reg >= 0
            and 0 < args.fdom < 500 and args.xi > 0 and args.beta > 0):
        ap.error("invalid solver settings")
    stages = []
    for stage in args.schedule.split(","):
        token, hz = stage.split("@")
        grid = Grid(token, args.basis, args.xi, args.beta)
        if not 0 < float(hz) < 500:
            ap.error("invalid cutoff")
        if args.solver == "gn" and (grid.d.size > 30 or grid.shape[2] != 1):
            ap.error("GN requires nx=1 and nz<=10")
        stages.append((token, float(hz), grid))
    known = [s[0] == "known" for s in stages]
    if any(known) and not all(known):
        ap.error("keep known-interface diagnostics separate")
    if args.check_only and args.plot:
        ap.error("--check-only has no reconstruction to plot")
    os.environ["PYOPENCL_CTX"] = args.device
    from round5_common import build_wave, backend_fingerprint, sha256_arrays, sha256_file
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    wave, pcs, elastic, initial, params, src, rec, *_ = build_wave(args.device, args.fdom)
    obs = pressure(wave, elastic[0]).copy()
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                            capture_output=True, text=True).stdout.strip()
    config = dict(vars(args), out=str(out), known_interfaces=any(known),
                  forward=params, chpr=100, bounds=PCS_LIMITS,
                  sources=src.tolist(), receivers=rec.tolist())
    save_json(out/"run.json", dict(commit=commit, config=config,
              device=wave.queue.device.name, backend=backend_fingerprint(),
              script=sha256_file(Path(__file__)), observation=sha256_arrays(bl=obs)))
    save_arrays(out/"models.npz", **{
        f"{prefix}_{key}": values
        for prefix, model in zip(("pcs_bl", "pcs_ml", "dv_bl", "dv_ml",
                                  "initial_dv", "initial_pcs"),
                                 (*pcs, *elastic, pcs_to_dv(initial), initial))
        for key, values in model.items()})
    folder = out/"pcs_baseline"
    folder.mkdir()
    m = stack(initial)
    t0 = time.perf_counter()
    bands = []
    for i, (token, cutoff, grid) in enumerate(stages, 1):
        start = time.perf_counter()
        obj = Objective(grid, wave, obs, cutoff, args.reg)
        y = grid.project(m)
        row = dict(band=i, grid=token, cutoff_Hz=cutoff, variables=y.size,
                   transfer_rms=float(np.sqrt(np.mean((grid.expand(y)-m)**2))))
        if args.check_only:
            row.update(check_gradient(obj, y))
        else:
            f0 = obj.value(y)
            if args.solver == "gn":
                y, nit, message, history = solve_gn(obj, y, args.iterations, args.fd_step)
            else:
                y, nit, message, history = solve_lbfgs(obj, y, args.iterations)
            m = grid.expand(y)
            row.update(iterations=nit, status=message, objective_initial=f0,
                       objective_final=obj.value(y), forward=obj.nf, adjoint=obj.na,
                       metrics=metrics(m, pcs[0]))
            save_json(folder/f"history_{i:02d}.json", history)
            save_arrays(folder/f"band_{i:02d}.npz", y=y,
                        **{f"bl_{k}": a for k, a in zip(PCS_KEYS, m)})
        row["seconds"] = time.perf_counter()-start
        print(json.dumps(row), flush=True)
        bands.append(row)
        summary = dict(commit=commit, elapsed_s=time.perf_counter()-t0,
                       bands=bands, complete=False)
        save_json(out/"summary.json", summary)
    if not args.check_only:
        save_arrays(folder/"final.npz", **{f"bl_{k}": a for k, a in zip(PCS_KEYS, m)})

        if args.plot:
            from figures import Paper, display
            models = [display({**a, **pcs_to_dv(a)}) for a in (pcs[0], initial, as_model(m))]
            paper = Paper(out/"figures", False, models[0])
            paper.maps(4, [("BL", models[-1], j, "base") for j in (0, 3)])
            paper.curves(5, models)
            save_json(out/"figures"/"audit.json", paper.audit)
    summary["complete"] = True
    save_json(out/"summary.json", summary)


if __name__ == "__main__":
    main()
