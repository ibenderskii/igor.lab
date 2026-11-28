#!/usr/bin/env python3
"""Fit single-chain contact models against an MD-consistent contact observable (Phase 4/5).

This is the "pairstat" counterpart of ``fit_lattice_contact_model_parallel.py``.
It changes ONLY the observable used to compare the lattice with MD; the model
contract (MODEL_REGISTRY, potentials u(m,T;N) and the local-coordination state
potential), the loss functions and the Rg rebinning are imported unchanged from
the legacy fitter, which itself is not modified.

Observable (see pairstat_common.py / isaw_pair_stats.py):

    C_model = L_local + C_long,  C_long = sum_{|i-j| >= s_long} K(d^2)
    L_local ~ Normal(lam * n_loc, v * n_loc)     (empirical local pairs; n_loc may be 0)

Exact reweighting: P(m, C_long, Rg | T) ∝ P0(m, C_long, Rg) exp[-u(m,T)] (scalar
models) or exp[-u(X,T)] over coordination states (local_coordination_saturation).

Comparison grids (identical to the legacy fitter):
* contacts: unit bins centred on integers in raw MD-count space, spanning the
  union of the target range and the model support; the target density is
  integrated with the legacy ``rebin_pdf_mass_to_integer_bins``.
* Rg: the model grid rg_scale * rg_edges; the target is rebinned onto it with the
  legacy ``rebin_pdf_to_mass``.
* loss: the legacy JS (eps-clipped, nats); the objective is the SUM over
  training temperatures of JS_C + rg_weight * JS_Rg (legacy convention), and
  per-temperature bits are reported separately.

With tables built using ``--kernel legacy`` and ``--local-term fixed:1,0`` this
reproduces the legacy objective (tests/test_pairstat_legacy_equivalence.py).

Robustness suite: multi-start L-BFGS-B (legacy start scheme), temperature
bootstrap, 16 validation splits, lambda_Rg scan, restart spread and a numerical
Hessian.  N=30 may be fitted; keep it out of transfer analysis (standing scope).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fit_lattice_contact_model_parallel as legacy  # noqa: E402
import pairstat_common as pc  # noqa: E402

RG_SCALE_DEFAULT = 0.46320503312590167
LN2 = math.log(2.0)
LOCAL_BOUNDS = [(0.0, 1.0), (0.0, 0.25)]   # lam per local pair, v per local pair (s(r) in [0,1])
LOCAL_X0 = [0.8, 0.02]


# ---------------------------------------------------------------------------
# Problem definition
# ---------------------------------------------------------------------------

class PairstatProblem:
    def __init__(self, tables: Path, target: Path, model: str, local_mode: str,
                 local_fixed: Tuple[float, float], rg_scale: float, rg_weight: float,
                 fit_rg: bool, Tref: Optional[float], Tscale: Optional[float], T0: Optional[float]):
        self.tables_path, self.target_path = Path(tables), Path(target)
        tb = np.load(tables, allow_pickle=False)
        if str(tb["schema"]) != pc.PAIRSTAT_TABLE_SCHEMA:
            raise ValueError(f"{tables}: not a pairstat table file")
        self.kernel = json.loads(str(tb["kernel_spec"]))
        self.N = int(tb["N"])
        self.n_loc = int(tb["n_local_pairs"])
        self.mv = np.asarray(tb["m_values"], dtype=float)
        self.P0_m = np.asarray(tb["P0_m"], dtype=float)
        self.P0_m_obs = np.asarray(tb["P0_m_obs"], dtype=float)
        self.x0, self.dx = float(tb["obs_fine_x0"]), float(tb["obs_fine_width"])
        self.x_fine = self.x0 + self.dx * np.arange(self.P0_m_obs.shape[1])
        self.P0_m_rg = np.asarray(tb["P0_m_rg"], dtype=float)
        self.rg_edges_lat = np.asarray(tb["rg_edges"], dtype=float)
        self.state_contacts = np.asarray(tb["state_contacts"], dtype=float)
        self.state_hist = np.asarray(tb["state_histograms"], dtype=float)
        self.state_mass = np.asarray(tb["state_mass"], dtype=float)
        self.so_state = np.asarray(tb["state_obs_state"], dtype=np.int64)
        self.so_bin = np.asarray(tb["state_obs_bin"], dtype=np.int64)
        self.so_mass = np.asarray(tb["state_obs_mass"], dtype=float)
        self.sr_state = np.asarray(tb["state_rg_state"], dtype=np.int64)
        self.sr_bin = np.asarray(tb["state_rg_bin"], dtype=np.int64)
        self.sr_mass = np.asarray(tb["state_rg_mass"], dtype=float)
        self.tables_sha = pc.sha256(self.tables_path)
        tgt = pc.load_target(target)
        self.target = tgt
        self.temps = tgt["temps"]
        self.target_sha = pc.sha256(self.target_path)
        # model contract
        if model not in legacy.MODEL_REGISTRY:
            raise ValueError(f"unknown model {model!r}")
        self.model = model
        self.spec = legacy.MODEL_REGISTRY[model]
        Tmin, Tmax = float(self.temps.min()), float(self.temps.max())
        self.Tref = float(Tref) if Tref is not None else 0.5 * (Tmin + Tmax)
        self.Tscale = float(Tscale) if Tscale is not None else max(Tmax - Tmin, 1.0)
        if model == "heat_capacity":
            self.Tref = float(T0) if T0 is not None else self.Tref
        self.local_dependent = bool(self.spec.get("configuration_dependent"))
        if self.local_dependent:
            self.state_u = legacy.make_contact_state_u_fn(model, self.Tref, self.Tscale, self.N)
            self.u_fn = None
        else:
            self.u_fn = legacy.make_contact_u_fn(model, self.Tref, self.Tscale, self.N)
            self.state_u = None
        # local term
        if self.n_loc == 0 and local_mode != "none":
            local_mode = "none"
        if local_mode == "none" and self.n_loc != 0:
            raise ValueError(f"the kernel has {self.n_loc} local pairs; choose --local-term fit or fixed")
        self.local_mode = local_mode
        self.local_fixed = tuple(float(v) for v in local_fixed)
        self.n_model = len(self.spec["param_names"])
        self.n_local_free = 2 if local_mode == "fit" else 0
        self.bounds = [tuple(b) for b in self.spec["bounds"]] + (LOCAL_BOUNDS if local_mode == "fit" else [])
        # grids
        self.rg_scale, self.rg_weight, self.fit_rg = float(rg_scale), float(rg_weight), bool(fit_rg)
        self._build_contact_grid()
        self.rg_edges_model = self.rg_scale * self.rg_edges_lat
        self.p_obs_rg = np.array([legacy.rebin_pdf_to_mass(tgt["rg_centers"], tgt["rg_hists"][k],
                                                           self.rg_edges_model) for k in range(self.temps.size)])
        self.prep_ct_all = legacy._prepare_target_rows(self.p_obs_ct)
        self.prep_rg_all = legacy._prepare_target_rows(self.p_obs_rg)
        self._M_cache: Dict[Tuple[float, float], np.ndarray] = {}
        self.support_m = self.P0_m > 0
        self.support_state = self.state_mass > 0
        self.use_data_start = True

    # ------------------------------------------------------------------
    def _local_extent(self) -> Tuple[float, float]:
        if self.local_mode == "none":
            return 0.0, 0.0
        if self.local_mode == "fixed":
            lam, v = self.local_fixed
            sd = math.sqrt(max(v, 0.0) * self.n_loc)
            return lam * self.n_loc - 8 * sd, lam * self.n_loc + 8 * sd
        sd = math.sqrt(LOCAL_BOUNDS[1][1] * self.n_loc)
        return LOCAL_BOUNDS[0][0] * self.n_loc - 8 * sd, LOCAL_BOUNDS[0][1] * self.n_loc + 8 * sd

    def _build_contact_grid(self) -> None:
        cen = self.target["ct_centers"]
        edges = legacy.centers_to_edges(cen)
        t_lo = int(np.floor(edges[0] + 0.5)); t_hi = int(np.ceil(edges[-1] - 0.5))
        has = self.P0_m_obs.sum(0) > 0
        x_lo, x_hi = float(self.x_fine[has].min()), float(self.x_fine[has].max())
        l_lo, l_hi = self._local_extent()
        m_lo = int(np.floor(x_lo + l_lo + 0.5)); m_hi = int(np.ceil(x_hi + l_hi - 0.5))
        self.c_lo, self.c_hi = min(t_lo, m_lo), max(t_hi, m_hi)
        self.c_vals = np.arange(self.c_lo, self.c_hi + 1, dtype=float)
        self.p_obs_ct = np.array([legacy.rebin_pdf_mass_to_integer_bins(
            cen, self.target["ct_hists"][k], m_min=self.c_lo, m_max=self.c_hi)[1]
            for k in range(self.temps.size)])
        self.target_range = (t_lo, t_hi)

    def local_matrix(self, lam: float, v: float) -> np.ndarray:
        """(n_fine, n_bins) map from the C_long fine grid to unit bins of C = L + C_long."""
        key = (float(lam), float(v))
        M = self._M_cache.get(key)
        if M is not None:
            return M
        mu = lam * self.n_loc
        lo_e = self.c_vals - 0.5; hi_e = self.c_vals + 0.5
        y = self.x_fine[:, None] + mu
        if v <= 0.0 or self.n_loc == 0:
            M = ((y >= lo_e[None, :]) & (y < hi_e[None, :])).astype(float)
        else:
            sd = math.sqrt(v * self.n_loc)
            M = ndtr((hi_e[None, :] - y) / sd) - ndtr((lo_e[None, :] - y) / sd)
        if len(self._M_cache) > 64:
            self._M_cache.clear()
        self._M_cache[key] = M
        return M

    def split(self, z: np.ndarray) -> Tuple[np.ndarray, float, float]:
        params = np.asarray(z[: self.n_model], dtype=float)
        if self.local_mode == "fit":
            lam, v = float(z[self.n_model]), float(z[self.n_model + 1])
        elif self.local_mode == "fixed":
            lam, v = self.local_fixed
        else:
            lam, v = 0.0, 0.0
        return params, lam, v

    def predict(self, z: np.ndarray, T: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(contact mass on c_vals, Rg mass on the model grid, C_long fine mass) at T."""
        params, lam, v = self.split(z)
        if self.local_dependent:
            u_at = legacy._local_u_at(self.state_u, params,
                                      {"contacts": self.state_contacts, "histograms": self.state_hist})
            u = np.asarray(u_at(float(T)), dtype=float)
            factor = np.exp(legacy._stabilized_exponent(-u, self.support_state))
            fine = np.bincount(self.so_bin, weights=self.so_mass * factor[self.so_state],
                               minlength=self.x_fine.size)
            rgm = np.bincount(self.sr_bin, weights=self.sr_mass * factor[self.sr_state],
                              minlength=self.rg_edges_lat.size - 1)
        else:
            u = np.asarray(self.u_fn(params, float(T), self.mv), dtype=float)
            wm = np.exp(legacy._stabilized_exponent(-u, self.support_m))
            fine = wm @ self.P0_m_obs
            rgm = wm @ self.P0_m_rg
        Z = float(fine.sum())
        if not np.isfinite(Z) or Z <= 0:
            raise FloatingPointError("nonpositive partition sum")
        fine = fine / Z
        rgm = rgm / float(rgm.sum())
        ct = fine @ self.local_matrix(lam, v)
        return ct, rgm, fine

    def objective(self, z: np.ndarray, idx: Sequence[int], rg_weight: Optional[float] = None) -> float:
        wrg = self.rg_weight if rg_weight is None else float(rg_weight)
        total = 0.0
        js = legacy._js_prepared
        try:
            for k in idx:
                ct, rgm, _ = self.predict(z, float(self.temps[k]))
                total += js(self.prep_ct_all[k][0], self.prep_ct_all[k][1], ct)
                if self.fit_rg:
                    total += wrg * js(self.prep_rg_all[k][0], self.prep_rg_all[k][1], rgm)
        except (FloatingPointError, ValueError):
            return 1e6
        return float(total) if np.isfinite(total) else 1e6

    def per_temperature(self, z: np.ndarray) -> List[Dict[str, float]]:
        rows = []
        rg_c_model = 0.5 * (self.rg_edges_model[1:] + self.rg_edges_model[:-1])
        tC = pc.target_contact_mean(self.target); tR = pc.target_rg_mean(self.target)
        for k, T in enumerate(self.temps):
            ct, rgm, _ = self.predict(z, float(T))
            jc = legacy._js_prepared(self.prep_ct_all[k][0], self.prep_ct_all[k][1], ct)
            jr = legacy._js_prepared(self.prep_rg_all[k][0], self.prep_rg_all[k][1], rgm)
            pobs = self.p_obs_ct[k]
            rows.append(dict(T=float(T), js_contacts_nats=jc, js_rg_nats=jr,
                             js_contacts_bits=jc / LN2, js_rg_bits=jr / LN2,
                             model_C_mean=float(ct @ self.c_vals), target_C_mean=float(tC[k]),
                             model_rg_mean=float(rgm @ rg_c_model), target_rg_mean=float(tR[k]),
                             target_mass_outside_model_support=float(pobs[ct <= 1e-14].sum()),
                             model_mass_outside_target_range=float(
                                 ct[(self.c_vals < self.target_range[0]) | (self.c_vals > self.target_range[1])].sum())))
        return rows

    def local_start(self) -> Tuple[float, float]:
        """Data-driven start for the nuisance local term.

        lam0 places the model mean at the coolest (least collapsed) target
        temperature when the long-range part takes its athermal mean; v0 is small.
        The model-parameter starts follow the legacy scheme unchanged.
        """
        if self.local_mode != "fit":
            return 0.0, 0.0
        athermal_long = float(self.P0_m_obs.sum(0) @ self.x_fine)
        c_cool = float(pc.target_contact_mean(self.target)[int(np.argmin(self.temps))])
        lam0 = (c_cool - athermal_long) / max(self.n_loc, 1)
        return float(np.clip(lam0, LOCAL_BOUNDS[0][0] + 0.01, LOCAL_BOUNDS[0][1] - 0.01)), 0.01

    def data_driven_start(self) -> Optional[np.ndarray]:
        """Start from the contact-matched linear bias b*(T).

        For every target temperature, b*(T) is the linear bias at which the
        baseline reproduces the target mean contact count (local term at its
        start value).  An h/T - s line is fitted to b*(T) and mapped onto the
        model's parameters with every non-linear/cooperative term at zero (all
        models in the registry nest the linear potential), or a polynomial in
        x = (T - Tref)/Tscale for poly2/poly3.  Returns None if b* is undefined.
        """
        lam0, _ = self.local_start()
        bgrid = np.linspace(0.6, -1.5, 2101)
        mean_obs_m = (self.P0_m_obs @ self.x_fine) / np.where(self.P0_m > 0, self.P0_m, 1.0)
        L = np.log(np.where(self.P0_m > 0, self.P0_m, 1e-300))[None, :] - np.outer(bgrid, self.mv)
        L -= L.max(1, keepdims=True); W = np.exp(L); W /= W.sum(1, keepdims=True)
        c_b = W @ mean_obs_m; o = np.argsort(c_b)
        tgt = pc.target_contact_mean(self.target) - lam0 * self.n_loc
        if tgt.min() < c_b.min() or tgt.max() > c_b.max():
            return None
        bstar = np.interp(tgt, c_b[o], bgrid[o])
        T = self.temps
        h, s0 = np.linalg.lstsq(np.stack([1.0 / T, -np.ones_like(T)], 1), bstar, rcond=None)[0]
        name = self.model
        if name == "tc_scale":
            mp = [s0, h / s0] if s0 != 0 else list(self.spec["x0"])
        elif name in ("poly2", "poly3"):
            x = (T - self.Tref) / self.Tscale
            deg = 2 if name == "poly2" else 3
            mp = list(np.polyfit(x, bstar, deg)[::-1])
        else:
            mp = [h, s0] + [0.0] * (self.n_model - 2)
            if name in ("saturating_cooperative_contact", "local_coordination_saturation"):
                mp[3] = float(self.spec["x0"][3])     # q_sat start (A0 = 0 makes it inert)
        z = mp + ([lam0, 0.01] if self.local_mode == "fit" else [])
        lo = np.array([b[0] for b in self.bounds]); hi = np.array([b[1] for b in self.bounds])
        return np.clip(np.asarray(z, dtype=float), lo, hi)

    def x0_list(self, n_restarts: int, seed: int, extra: Sequence[np.ndarray] = ()) -> List[np.ndarray]:
        """Legacy start scheme for the model parameters (registry x0, then uniform
        draws within bounds from default_rng(seed)); the local term, when fitted,
        starts at :meth:`local_start` (randomly perturbed for the uniform starts)."""
        rng = np.random.default_rng(seed)
        lam0, v0 = self.local_start()
        nm = self.n_model
        base = list(self.spec["x0"]) + ([lam0, v0] if self.local_mode == "fit" else [])
        out = [np.array(base, dtype=float)] + [np.asarray(e, dtype=float) for e in extra]
        dd = self.data_driven_start() if self.use_data_start else None
        if dd is not None:
            out.append(dd)
        while len(out) < max(1, n_restarts) + len(extra) + (1 if dd is not None else 0):
            z = [rng.uniform(lo, hi) for lo, hi in self.bounds[:nm]]
            if self.local_mode == "fit":
                z += [float(np.clip(lam0 * rng.uniform(0.8, 1.2), *LOCAL_BOUNDS[0])),
                      float(rng.uniform(0.001, 0.05))]
            out.append(np.array(z, dtype=float))
        return out

    def fit(self, idx: Sequence[int], x0s: Sequence[np.ndarray], rg_weight: Optional[float] = None,
            maxiter: int = legacy.DEFAULT_MAXITER):
        recs, best = [], None
        for x0 in x0s:
            r = minimize(self.objective, x0, args=(list(idx), rg_weight), method="L-BFGS-B",
                         bounds=self.bounds, options={"maxiter": maxiter})
            recs.append(dict(success=bool(r.success), objective=float(r.fun), n_iter=int(r.nit),
                             message=str(r.message), params=[float(v) for v in r.x],
                             x0=[float(v) for v in x0]))
            if r.success and np.isfinite(r.fun) and (best is None or r.fun < best.fun):
                best = r
        if best is None:
            raise RuntimeError("all restarts failed: " + "; ".join(sorted({x["message"] for x in recs})))
        return best, recs


# ---------------------------------------------------------------------------
# Robustness suite
# ---------------------------------------------------------------------------

def split_schemes(n: int, seed: int) -> List[Tuple[str, np.ndarray]]:
    idx = np.arange(n); out = []
    for ph in range(3):
        out.append((f"every_third_phase{ph}", idx[idx % 3 == ph]))
    thirds = np.array_split(idx, 3)
    for name, blk in zip(("blocked_low", "blocked_mid", "blocked_high"), thirds):
        out.append((name, blk))
    for f in range(5):
        out.append((f"interleaved_5fold_{f}", idx[idx % 5 == f]))
    rng = np.random.default_rng(seed)
    for r in range(5):
        out.append((f"random_holdout_{r}", np.sort(rng.choice(n, size=max(1, n // 4), replace=False))))
    return out   # 16 validation sets


def numerical_hessian(f, x, bounds, rel=1e-4):
    x = np.asarray(x, float); n = x.size
    h = np.maximum(np.abs(x), 1.0) * rel
    H = np.zeros((n, n))
    f0 = f(x)
    for i in range(n):
        for j in range(i, n):
            def at(di, dj):
                y = x.copy(); y[i] += di; y[j] += dj
                return f(y)
            if i == j:
                H[i, i] = (at(h[i], 0) - 2 * f0 + at(-h[i], 0)) / h[i] ** 2
            else:
                H[i, j] = H[j, i] = (at(h[i], h[j]) - at(h[i], -h[j]) - at(-h[i], h[j]) + at(-h[i], -h[j])) / (4 * h[i] * h[j])
    return H


_BOOT_CTX = {}


def _boot_one(b: int):
    prob, best_x, seed, n_restarts = _BOOT_CTX["prob"], _BOOT_CTX["x"], _BOOT_CTX["seed"], _BOOT_CTX["nr"]
    rng = np.random.default_rng(seed + 1000003 * (b + 1))
    idx = rng.integers(0, prob.temps.size, prob.temps.size)
    x0s = [best_x] + prob.x0_list(n_restarts, seed + b)[1:]
    res, _ = prob.fit(idx, x0s)
    return b, idx.tolist(), [float(v) for v in res.x], float(res.fun)


def run_bootstrap(prob: PairstatProblem, best_x, B: int, workers: int, seed: int, n_restarts: int):
    _BOOT_CTX.update(prob=prob, x=np.asarray(best_x, float), seed=seed, nr=n_restarts)
    if workers > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(workers) as pool:
            out = pool.map(_boot_one, range(B))
    else:
        out = [_boot_one(b) for b in range(B)]
    return sorted(out)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def write_csv(path: Path, rows: List[Dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def bias_by_temperature(prob: PairstatProblem, params: np.ndarray) -> List[float]:
    raw_b = prob.spec["raw_b_fn"]
    return [float(raw_b(params, float(T), prob.Tref, prob.Tscale)) for T in prob.temps]


def fit_summary(prob: PairstatProblem, best, recs, per_T, args) -> Dict:
    params, lam, v = prob.split(best.x)
    names = list(prob.spec["param_names"])
    derived = {}
    if prob.spec.get("derived_Tc") is not None:
        tc = prob.spec["derived_Tc"](params)
        derived["Tc"] = None if tc is None else float(tc)
    b_T = bias_by_temperature(prob, params)
    n_T = len(per_T)
    obs_block = dict(
        schema="contact_observable_v1", mode="pairstat",
        kernel=prob.kernel, tables=str(prob.tables_path), tables_sha256=prob.tables_sha,
        s_long=int(pc.long_range_min_sep(prob.kernel)), n_local_pairs=prob.n_loc,
        local_term=dict(mode=prob.local_mode, lam_per_pair=float(lam), v_per_pair=float(v),
                        model="L ~ Normal(lam*n_loc, v*n_loc), independent of the lattice state"),
        comparison_grid=dict(contacts=f"unit bins centred on integers, raw MD-count space [{prob.c_lo}, {prob.c_hi}]",
                             rg="model grid rg_scale*rg_edges (legacy convention)"),
        transfer_rule="carry lam_per_pair and v_per_pair from this fit when the target definition has local pairs; never refit them at the target N",
    )
    return dict(
        timestamp=datetime.now(timezone.utc).isoformat(),
        model_api_version=int(legacy.MODEL_API_VERSION),
        remd_path=str(prob.target_path), target_sha256=prob.target_sha,
        baseline_path=str(prob.tables_path),
        model=prob.model, model_description=prob.spec["description"],
        param_names=names, params={n: float(x) for n, x in zip(names, params)}, derived=derived,
        loss="js", optimization_success=bool(best.success), optimization_message=str(best.message),
        optimization_iterations=int(best.nit), optimization_objective_value=float(best.fun),
        objective_units="sum over training temperatures of JS_C + rg_weight*JS_Rg, nats (legacy convention)",
        mean_combined_bits_per_T=float(np.mean([r["js_contacts_bits"] + prob.rg_weight * r["js_rg_bits"] for r in per_T])),
        mean_contact_js_bits_per_T=float(np.mean([r["js_contacts_bits"] for r in per_T])),
        mean_rg_js_bits_per_T=float(np.mean([r["js_rg_bits"] for r in per_T])),
        Tref=prob.Tref, Tscale=prob.Tscale, contact_offset=None, contact_observable=obs_block,
        n_temps=n_T, temps_all=[float(t) for t in prob.temps],
        fit_rg=prob.fit_rg, rg_weight=prob.rg_weight, rg_scale=prob.rg_scale,
        kappa_bend=0.0, bending_enabled=False,
        potential_kind=prob.spec["potential_kind"], potential_definition=prob.spec["potential_definition"],
        potential_normalization=prob.spec["potential_normalization"],
        quadratic_normalization=prob.spec["quadratic_normalization"], m_ref=int(prob.spec["m_ref"]),
        configuration_dependent=bool(prob.spec["configuration_dependent"]),
        state_observable=prob.spec["state_observable"], fit_chain_length=prob.N,
        reduced_bias_by_temperature=b_T, linear_coefficient_by_temperature=b_T,
        restarts=recs, generator="fit_pairstat_contact_model.py",
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", type=Path, required=True, help="REMD-distribution-schema target npz")
    ap.add_argument("--tables", type=Path, required=True, help="<prefix>_<kernel>_tables.npz")
    ap.add_argument("--model", default="hs", choices=sorted(legacy.MODEL_REGISTRY))
    ap.add_argument("--local-term", default="fit",
                    help="fit | none | fixed:LAM,V (per local pair)")
    ap.add_argument("--rg-scale", type=float, default=RG_SCALE_DEFAULT)
    ap.add_argument("--rg-weight", type=float, default=0.5)
    ap.add_argument("--no-fit-rg", action="store_true")
    ap.add_argument("--Tref", type=float, default=None)
    ap.add_argument("--Tscale", type=float, default=None)
    ap.add_argument("--T0", type=float, default=None)
    ap.add_argument("--train-temps", default=None, help="comma-separated target temperatures to fit (default all)")
    ap.add_argument("--n-restarts", type=int, default=8)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--init-from-fit-summary", type=Path, default=None, help="add a warm start")
    ap.add_argument("--no-data-start", action="store_true",
                    help="do not add the contact-matched b*(T) start (start set then equals the legacy scheme)")
    ap.add_argument("--bootstrap", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--splits", action="store_true", help="run the 16 validation splits")
    ap.add_argument("--rg-weight-scan", default=None, help="e.g. 0,0.1,0.25,0.5,1,2,4")
    ap.add_argument("--hessian", action="store_true")
    ap.add_argument("--outdir", type=Path, required=True)
    a = ap.parse_args()

    if a.local_term.startswith("fixed:"):
        lam, v = (float(x) for x in a.local_term.split(":", 1)[1].split(","))
        mode, fixed = "fixed", (lam, v)
    elif a.local_term in ("fit", "none"):
        mode, fixed = a.local_term, (0.0, 0.0)
    else:
        ap.error("--local-term must be fit, none, or fixed:LAM,V")
    prob = PairstatProblem(a.tables, a.target, a.model, mode, fixed, a.rg_scale, a.rg_weight,
                           not a.no_fit_rg, a.Tref, a.Tscale, a.T0)
    mode = prob.local_mode  # tables without local pairs (e.g. yagasaki_step) force "none"
    prob.use_data_start = not a.no_data_start
    if a.train_temps:
        want = [float(x) for x in a.train_temps.split(",")]
        idx = [int(np.argmin(np.abs(prob.temps - t))) for t in want]
        if any(abs(prob.temps[i] - t) > 1e-6 for i, t in zip(idx, want)):
            ap.error("--train-temps must be temperatures present in the target")
    else:
        idx = list(range(prob.temps.size))
    a.outdir.mkdir(parents=True, exist_ok=True)
    extra = []
    if a.init_from_fit_summary is not None:
        s = json.load(open(a.init_from_fit_summary))
        p0 = [s["params"][n] for n in prob.spec["param_names"]]
        if mode == "fit":
            lt = s.get("contact_observable", {}).get("local_term", {})
            p0 += [lt.get("lam_per_pair", LOCAL_X0[0]), lt.get("v_per_pair", LOCAL_X0[1])]
        lo = np.array([b[0] for b in prob.bounds]); hi = np.array([b[1] for b in prob.bounds])
        extra.append(np.clip(np.asarray(p0, float), lo, hi))
    print(f"model={a.model} N={prob.N} kernel={prob.kernel.get('name')} local={mode} n_loc={prob.n_loc} "
          f"temps={len(idx)} contact grid [{prob.c_lo},{prob.c_hi}] (target {prob.target_range})")
    best, recs = prob.fit(idx, prob.x0_list(a.n_restarts, a.seed, extra))
    per_T = prob.per_temperature(best.x)
    summ = fit_summary(prob, best, recs, per_T, a)
    summ["train_temps"] = [float(prob.temps[i]) for i in idx]
    ok = [r for r in recs if r["success"]]
    summ["restart_spread_objective"] = float(max(r["objective"] for r in ok) - min(r["objective"] for r in ok))
    params, lam, v = prob.split(best.x)
    print(f"best objective {best.fun:.6f} nats (sum); combined {summ['mean_combined_bits_per_T']:.4f} bits/T; "
          f"params {np.round(params, 5).tolist()} lam={lam:.4f} v={v:.4f}")
    write_csv(a.outdir / "per_temperature.csv", per_T)
    write_csv(a.outdir / "restarts.csv", [{k: (json.dumps(v_) if isinstance(v_, list) else v_) for k, v_ in r.items()} for r in recs])
    with open(a.outdir / "fit_params.csv", "w") as f:
        f.write("parameter,value\n")
        for n, x in zip(prob.spec["param_names"], params):
            f.write(f"{n},{x!r}\n")
        f.write(f"lam_per_pair,{lam!r}\nv_per_pair,{v!r}\n")
    if a.hessian:
        H = numerical_hessian(lambda z: prob.objective(z, idx), best.x, prob.bounds)
        ev = np.linalg.eigvalsh(H)
        with np.errstate(invalid="ignore", divide="ignore"):
            Hi = np.linalg.pinv(H); sd = np.sqrt(np.abs(np.diag(Hi))); corr = Hi / np.outer(sd, sd)
        summ["hessian"] = dict(eigenvalues=ev.tolist(), condition_number=float(abs(ev).max() / max(abs(ev).min(), 1e-300)),
                               correlation=corr.tolist())
    if a.splits:
        rows = []
        for name, val in split_schemes(prob.temps.size, a.seed):
            tr = [i for i in idx if i not in set(val.tolist())]
            r, _ = prob.fit(tr, [best.x] + prob.x0_list(2, a.seed)[1:])
            rows.append(dict(split=name, n_train=len(tr), n_val=int(val.size),
                             train_loss_per_T=float(prob.objective(r.x, tr) / len(tr)),
                             val_loss_per_T=float(prob.objective(r.x, val.tolist()) / val.size),
                             **{f"p{j}": float(x) for j, x in enumerate(r.x)}))
            print(f"split {name}: val {rows[-1]['val_loss_per_T']:.5f} nats/T")
        write_csv(a.outdir / "split_sensitivity.csv", rows)
    if a.rg_weight_scan:
        rows = []
        for wv in [float(x) for x in a.rg_weight_scan.split(",")]:
            r, _ = prob.fit(idx, [best.x] + prob.x0_list(2, a.seed)[1:], rg_weight=wv)
            pt = prob.per_temperature(r.x)
            rows.append(dict(rg_weight=wv, contact_js_bits_per_T=float(np.mean([q["js_contacts_bits"] for q in pt])),
                             rg_js_bits_per_T=float(np.mean([q["js_rg_bits"] for q in pt])),
                             **{f"p{j}": float(x) for j, x in enumerate(r.x)}))
        write_csv(a.outdir / "rg_weight_scan.csv", rows)
    if a.bootstrap > 0:
        out = run_bootstrap(prob, best.x, a.bootstrap, a.workers, a.seed, 2)
        P = np.array([o[2] for o in out])
        names = list(prob.spec["param_names"]) + (["lam_per_pair", "v_per_pair"] if mode == "fit" else [])
        summ["bootstrap"] = dict(n=int(len(out)), median={n: float(np.median(P[:, j])) for j, n in enumerate(names)},
                                 ci95={n: [float(np.percentile(P[:, j], 2.5)), float(np.percentile(P[:, j], 97.5))]
                                       for j, n in enumerate(names)},
                                 correlation=np.corrcoef(P.T).tolist() if P.shape[1] > 1 else None)
        write_csv(a.outdir / "bootstrap_params.csv",
                  [dict(replicate=o[0], objective=o[3], **{n: o[2][j] for j, n in enumerate(names)}) for o in out])
    with open(a.outdir / "fit_summary.json", "w") as f:
        json.dump(summ, f, indent=2, default=float)
    print(f"wrote {a.outdir / 'fit_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
