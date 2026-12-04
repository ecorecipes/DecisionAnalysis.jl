#!/usr/bin/env python3
"""Independent Python / SciPy (`scipy.optimize.linprog`) parity verification for
DecisionAnalysis.jl v0.1.5 capabilities:

1. Guardrailed VOI (`guardrailed_value`, `guardrailed_evpi`, `guardrailed_evppi`,
   `guardrailed_evsi`, `guardrailed_enbs`, and LP dual shadow prices).
2. Credal EVPI envelope primal & minimax-regret dual LPs (`robust_evpi`,
   `evpi_envelope_model`, `evpi_envelope_dual_model`).
3. Conjunctive multi-experiment algebra, screening (`conjunctive_voi_screen`), and
   non-additive budgeted study-portfolio selection (`select_studies_under_budget`).
4. Multi-frame VOI (`value_frame_voi`).

Run from the repository root with a Python environment providing NumPy and SciPy, e.g.:
    python validation/parity_scipy.py
"""

from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.optimize import linprog

TOL = 1e-11


def kron_likelihood(L1: np.ndarray, L2: np.ndarray) -> np.ndarray:
    """Column-wise Kronecker product matching `joint_experiment`."""
    nz1, ns = L1.shape
    nz2 = L2.shape[0]
    out = np.empty((nz1 * nz2, ns), dtype=float)
    for j in range(ns):
        out[:, j] = np.kron(L1[:, j], L2[:, j])
    return out


def evpi_py(Q: np.ndarray, p: np.ndarray) -> float:
    return float(np.dot(p, np.max(Q, axis=0)) - np.max(Q @ p))


def evsi_py(Q: np.ndarray, p: np.ndarray, L: np.ndarray) -> float:
    v0 = float(np.max(Q @ p))
    informed = sum(float(np.max(Q @ (p * L[z, :]))) for z in range(L.shape[0]))
    return informed - v0


def guardrailed_lp_scipy(
    Q: np.ndarray,
    p: np.ndarray,
    g_payoffs: list[np.ndarray],
    thresholds: list[float],
    confidences: list[float],
) -> tuple[float, np.ndarray, float, np.ndarray]:
    """Solve primal and dual chance-constrained guardrail LPs via scipy.optimize.linprog."""
    na = Q.shape[0]
    m = len(g_payoffs)
    eu = Q @ p
    sat = np.zeros((m, na), dtype=float)
    for k in range(m):
        for a in range(na):
            sat[k, a] = float(np.sum(p[g_payoffs[k][a, :] >= thresholds[k]]))

    # Primal: max eu^T mu  s.t. sum(mu) = 1, sat @ mu >= confidences, mu >= 0
    res_p = linprog(
        c=-eu,
        A_ub=-sat,
        b_ub=-np.asarray(confidences, dtype=float),
        A_eq=np.ones((1, na), dtype=float),
        b_eq=np.array([1.0]),
        bounds=[(0.0, None)] * na,
        method="highs",
    )
    assert res_p.success, f"Primal guardrail LP failed: {res_p.message}"
    mixed_val = float(-res_p.fun)

    # Dual: min y0 - sum(c_k y_k)  s.t. -y0 + sum(s_{k,a} y_k) <= -eu_a, y_k >= 0, y0 free
    c_dual = np.concatenate(([1.0], -np.asarray(confidences, dtype=float)))
    A_dual = np.hstack((-np.ones((na, 1), dtype=float), sat.T))
    b_dual = -eu
    bounds_dual = [(None, None)] + [(0.0, None)] * m
    res_d = linprog(
        c=c_dual,
        A_ub=A_dual,
        b_ub=b_dual,
        bounds=bounds_dual,
        method="highs",
    )
    assert res_d.success, f"Dual guardrail LP failed: {res_d.message}"
    dual_val = float(res_d.fun)
    assert abs(mixed_val - dual_val) < TOL, f"Duality gap: {mixed_val} vs {dual_val}"
    return mixed_val, res_p.x, float(res_d.x[0]), res_d.x[1:]


def credal_evpi_envelope_scipy(
    Q: np.ndarray, priors: np.ndarray
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Solve primal and minimax-regret dual EVPI-envelope LPs via scipy.optimize.linprog."""
    na, ns = Q.shape
    K = priors.shape[0]
    E = Q @ priors.T  # na x K
    best_by_state = np.max(Q, axis=0)
    perfect = priors @ best_by_state  # K
    members = perfect - np.max(E, axis=0)
    lower = float(np.min(members))

    # Primal: max sum(m_k * lam_k) - w  s.t. sum(lam) = 1, E @ lam - w <= 0, lam >= 0, w free
    c_p = np.concatenate((-perfect, [1.0]))
    A_ub_p = np.hstack((E, -np.ones((na, 1), dtype=float)))
    b_ub_p = np.zeros(na, dtype=float)
    A_eq_p = np.hstack((np.ones((1, K), dtype=float), np.zeros((1, 1), dtype=float)))
    b_eq_p = np.array([1.0])
    bounds_p = [(0.0, None)] * K + [(None, None)]
    res_p = linprog(
        c=c_p,
        A_ub=A_ub_p,
        b_ub=b_ub_p,
        A_eq=A_eq_p,
        b_eq=b_eq_p,
        bounds=bounds_p,
        method="highs",
    )
    assert res_p.success, f"Primal EVPI envelope LP failed: {res_p.message}"
    upper = float(-res_p.fun)
    lam = res_p.x[:K]
    upper_prior = lam @ priors

    # Dual: min alpha  s.t. sum(mu) = 1, -alpha - E^T @ mu <= -perfect, mu >= 0, alpha free
    c_d = np.concatenate((np.zeros(na, dtype=float), [1.0]))
    A_ub_d = np.hstack((-E.T, -np.ones((K, 1), dtype=float)))
    b_ub_d = -perfect
    A_eq_d = np.hstack((np.ones((1, na), dtype=float), np.zeros((1, 1), dtype=float)))
    b_eq_d = np.array([1.0])
    bounds_d = [(0.0, None)] * na + [(None, None)]
    res_d = linprog(
        c=c_d,
        A_ub=A_ub_d,
        b_ub=b_ub_d,
        A_eq=A_eq_d,
        b_eq=b_eq_d,
        bounds=bounds_d,
        method="highs",
    )
    assert res_d.success, f"Dual EVPI envelope LP failed: {res_d.message}"
    assert abs(upper - float(res_d.fun)) < TOL
    return lower, upper, upper_prior, res_d.x[:na]


def run_julia_benchmarks(repo_root: Path) -> dict:
    julia_script = r"""
using DecisionAnalysis, Random

function _to_json(x)
    if x isa Bool
        return x ? "true" : "false"
    elseif x isa Real
        return string(Float64(x))
    elseif x isa AbstractString || x isa Symbol
        return "\"" * escape_string(string(x)) * "\""
    elseif x isa AbstractVector
        return "[" * join((_to_json(v) for v in x), ", ") * "]"
    elseif x isa AbstractDict
        return "{" * join(("\"" * string(k) * "\": " * _to_json(v) for (k, v) in x), ", ") * "}"
    end
    error("unsupported type $(typeof(x))")
end

# 1. Guardrailed VOI benchmarks
actions = [:coerced, :adapt, :sq]
states = [:mild, :mod, :sev]
p = FiniteBelief(states, [1//2, 1//4, 1//4])
pt_u = PayoffTable(actions, states, [100//1 92//1 84//1; 80//1 80//1 80//1; 50//1 50//1 50//1])
pt_r1 = PayoffTable(actions, states, [12//1 4//1 2//1; 15//1 14//1 12//1; 11//1 11//1 9//1])
pt_r2 = PayoffTable(actions, states, [5//1 2//1 -4//1; 4//1 4//1 3//1; 2//1 1//1 1//1])
dp = DecisionProblem(pt_u, p; baseline=:sq)
g1 = ChanceGuardrail(:basin, pt_r1, 10//1, 4//5)
g2 = ChanceGuardrail(:react, pt_r2, 0//1, 4//5)
g_sure = ChanceGuardrail(:basin, pt_r1, 10//1, 1//1)
e_g = Experiment([4//5 1//5 0//1; 1//5 3//5 1//5; 0//1 1//5 4//5]; states, cost=3//2)
aud = guardrail_audit(dp, [g1, g2])

# Pooling-loss witness
dp_pool = DecisionProblem(PayoffTable([:r, :s], [:s0, :s1], [10//1 10//1; 0//1 0//1]), [1//2, 1//2])
g_pool = ChanceGuardrail(:res, PayoffTable([:r, :s], [:s0, :s1], [1//1 0//1; 1//1 1//1]), 1//1, 1//2)

# 2. Credal EVPI envelope benchmarks
pt_c = PayoffTable([:wait, :act, :hedge], [:lo, :mid, :hi],
    [0//1 -20//1 -100//1; -30//1 -30//1 -30//1; -10//1 -15//1 -60//1])
cred_c = CredalSet([:lo, :mid, :hi],
    [[3//5, 1//5, 1//5], [1//5, 1//5, 3//5], [1//5, 3//5, 1//5]])
dp_c = DecisionProblem(pt_c, cred_c)
rv_c = robust_evpi(dp_c)
dsol_c = solve_program(evpi_envelope_dual_model(dp_c))

# 3. Conjunctive XOR + 5-experiment portfolio benchmarks
pt_xor = PayoffTable([:even, :odd], [:s00, :s01, :s10, :s11], [1//1 0 0 1; 0 1 1 0])
dp_xor = DecisionProblem(pt_xor, [1//4, 1//4, 1//4, 1//4])
ex1 = Experiment([1 1 0 0; 0 0 1 1]; states=state_labels(dp_xor), cost=1//10)
ex2 = Experiment([1 0 1 0; 0 1 0 1]; states=state_labels(dp_xor), cost=1//10)
ex3 = Experiment([4//5 1//5 1//5 4//5; 1//5 4//5 4//5 1//5]; states=state_labels(dp_xor), cost=1//4)
scr_xor = conjunctive_voi_screen(dp_xor, [ex1, ex2]; names=[:b1, :b2])
scr_xor3 = conjunctive_voi_screen(dp_xor, [ex1, ex2, ex3]; names=[:b1, :b2, :d])
port_xor = select_studies_under_budget(dp_xor, [ex1, ex2, ex3], 1//4; names=[:b1, :b2, :d])

rng = Xoshiro(2026)
dp_port = DecisionProblem(
    PayoffTable([:a1, :a2, :a3], [:s1, :s2, :s3], [10//1 0 4; 3 8 2; 0 5 11]),
    [1//2, 1//4, 1//4]
)
exps_port = [
    Experiment(random_experiment(rng, 2, 3; T=Rational{Int}).likelihood;
               states=[:s1, :s2, :s3], cost=(k//4))
    for k in 1:5
]
budgets = [0//1, 1//2, 1//1, 2//1, 5//1]
port_results = [
    begin
        r = select_studies_under_budget(dp_port, exps_port, B)
        Dict(
            "budget" => Float64(B),
            "selected" => r.selected_indices .- 1,
            "joint_evsi" => Float64(r.joint_evsi),
            "total_cost" => Float64(r.total_cost),
            "joint_enbs" => Float64(r.joint_enbs),
        )
    end for B in budgets
]

# 4. Multi-frame VOI benchmark
bel_mf = FiniteBelief([:lo, :hi], [3//5, 2//5])
pt_f1 = PayoffTable([:wait, :treat], [:lo, :hi], [0//1 -100//1; -30//1 -30//1])
pt_f2 = PayoffTable([:wait, :treat], [:lo, :hi], [0//1 -60//1; -25//1 -25//1])
e_mf = Experiment([9//10 1//10; 1//10 9//10]; states=[:lo, :hi], cost=2//1)
rep_mf = value_frame_voi((; health=pt_f1, budget=pt_f2), bel_mf; experiments=(; assay=e_mf))

out = Dict(
    "guardrail" => Dict(
        "v0_int" => Float64(guardrailed_value(dp, [g1, g2]; mixed=true)),
        "evpi_int" => Float64(guardrailed_evpi(dp, [g1, g2]; mixed=true)),
        "evppi_int" => Float64(guardrailed_evppi(dp, [:mild, :rest, :rest], [g1, g2]; mixed=true)),
        "evsi_int" => Float64(guardrailed_evsi(dp, e_g, [g1, g2]; mixed=true)),
        "enbs_int" => Float64(guardrailed_enbs(dp, e_g, [g1, g2]; mixed=true)),
        "dual_y0" => Float64(aud.dual_y0),
        "dual_y" => Float64.(aud.dual_y),
        "v0_sure" => Float64(guardrailed_value(dp, [g_sure]; mixed=true)),
        "evpi_sure" => Float64(guardrailed_evpi(dp, [g_sure]; mixed=true)),
        "evsi_sure" => Float64(guardrailed_evsi(dp, e_g, [g_sure]; mixed=true)),
        "pool_evpi" => Float64(guardrailed_evpi(dp_pool, [g_pool]; mixed=true)),
    ),
    "credal" => Dict(
        "lower" => Float64(rv_c.lower),
        "upper" => Float64(rv_c.upper),
        "upper_prior" => Float64.(rv_c.upper_prior),
        "dual_mu" => Float64.(dsol_c.values.μ),
        "dual_alpha" => Float64(dsol_c.values.α),
    ),
    "xor" => Dict(
        "evpi" => Float64(scr_xor.evpi),
        "single_evsi" => Float64.(scr_xor.single_evsi),
        "pair12_evsi" => Float64(scr_xor.pairs[1].evsi),
        "pair12_synergy" => Float64(scr_xor.pairs[1].synergy),
        "hidden" => scr_xor.hidden_conjunctive_value,
        "hidden_with_direct" => scr_xor3.hidden_conjunctive_value,
        "port_selected" => port_xor.selected_indices .- 1,
        "port_enbs" => Float64(port_xor.joint_enbs),
    ),
    "portfolio" => Dict(
        "likelihoods" => [[Float64.(e.likelihood[r, :]) for r in axes(e.likelihood, 1)] for e in exps_port],
        "costs" => [Float64(e.cost) for e in exps_port],
        "results" => port_results,
    ),
    "multiframe" => Dict(
        "evpi" => Float64.(rep_mf.evpi),
        "evsi" => Float64.(vec(rep_mf.evsi)),
        "enbs" => Float64.(vec(rep_mf.enbs)),
        "always_positive_enbs" => String.(rep_mf.always_positive_enbs),
    ),
)
println(_to_json(out))
"""
    proc = subprocess.run(
        ["julia", "+1.13", f"--project={repo_root}", "-e", julia_script],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        raise subprocess.CalledProcessError(proc.returncode, proc.args)
    return json.loads(proc.stdout.strip().splitlines()[-1])


def verify_all(jl: dict) -> int:
    checks = 0

    # --- 1. Guardrailed VOI & LP duality parity ---
    Q = np.array([[100.0, 92.0, 84.0], [80.0, 80.0, 80.0], [50.0, 50.0, 50.0]])
    p = np.array([0.5, 0.25, 0.25])
    R1 = np.array([[12.0, 4.0, 2.0], [15.0, 14.0, 12.0], [11.0, 11.0, 9.0]])
    R2 = np.array([[5.0, 2.0, -4.0], [4.0, 4.0, 3.0], [2.0, 1.0, 1.0]])
    L_g = np.array([[0.8, 0.2, 0.0], [0.2, 0.6, 0.2], [0.0, 0.2, 0.8]])
    cost_g = 1.5

    v0_int, _, y0_int, y_int = guardrailed_lp_scipy(Q, p, [R1, R2], [10.0, 0.0], [0.8, 0.8])
    assert abs(jl["guardrail"]["v0_int"] - v0_int) < TOL
    assert abs(jl["guardrail"]["dual_y0"] - y0_int) < TOL
    assert np.allclose(jl["guardrail"]["dual_y"], y_int, atol=TOL)
    checks += 3

    # Guardrailed EVPI (c = 0.8)
    vpi_int = sum(
        p[j] * guardrailed_lp_scipy(Q, np.eye(3)[j], [R1, R2], [10.0, 0.0], [0.8, 0.8])[0]
        for j in range(3)
    )
    assert abs(jl["guardrail"]["evpi_int"] - (vpi_int - v0_int)) < TOL
    checks += 1

    # Guardrailed EVPPI for partition [:mild, :rest, :rest]
    p_cell1 = np.array([1.0, 0.0, 0.0])
    p_cell2 = np.array([0.0, 0.5, 0.5])
    vppi_int = (
        0.5 * guardrailed_lp_scipy(Q, p_cell1, [R1, R2], [10.0, 0.0], [0.8, 0.8])[0]
        + 0.5 * guardrailed_lp_scipy(Q, p_cell2, [R1, R2], [10.0, 0.0], [0.8, 0.8])[0]
    )
    assert abs(jl["guardrail"]["evppi_int"] - (vppi_int - v0_int)) < TOL
    checks += 1

    # Guardrailed EVSI & ENBS (c = 0.8)
    vsi_int = 0.0
    for z in range(L_g.shape[0]):
        joint = p * L_g[z, :]
        pz = float(np.sum(joint))
        if pz > 0:
            vsi_int += pz * guardrailed_lp_scipy(Q, joint / pz, [R1, R2], [10.0, 0.0], [0.8, 0.8])[0]
    evsi_int = vsi_int - v0_int
    assert abs(jl["guardrail"]["evsi_int"] - evsi_int) < TOL
    assert abs(jl["guardrail"]["enbs_int"] - (evsi_int - cost_g)) < TOL
    checks += 2

    # Sure guardrail (c = 1.0)
    v0_s = guardrailed_lp_scipy(Q, p, [R1], [10.0], [1.0])[0]
    vpi_s = sum(p[j] * guardrailed_lp_scipy(Q, np.eye(3)[j], [R1], [10.0], [1.0])[0] for j in range(3))
    vsi_s = 0.0
    for z in range(L_g.shape[0]):
        joint = p * L_g[z, :]
        pz = float(np.sum(joint))
        if pz > 0:
            vsi_s += pz * guardrailed_lp_scipy(Q, joint / pz, [R1], [10.0], [1.0])[0]
    assert abs(jl["guardrail"]["v0_sure"] - v0_s) < TOL
    assert abs(jl["guardrail"]["evpi_sure"] - (vpi_s - v0_s)) < TOL
    assert abs(jl["guardrail"]["evsi_sure"] - (vsi_s - v0_s)) < TOL
    assert -TOL <= (vsi_s - v0_s) <= (vpi_s - v0_s) + TOL
    checks += 4

    # Pooling-loss negative guardrailed EVPI witness
    Q_pool = np.array([[10.0, 10.0], [0.0, 0.0]])
    R_pool = np.array([[1.0, 0.0], [1.0, 1.0]])
    p_pool = np.array([0.5, 0.5])
    v0_pool = guardrailed_lp_scipy(Q_pool, p_pool, [R_pool], [1.0], [0.5])[0]
    vpi_pool = sum(
        0.5 * guardrailed_lp_scipy(Q_pool, np.eye(2)[j], [R_pool], [1.0], [0.5])[0]
        for j in range(2)
    )
    assert abs(jl["guardrail"]["pool_evpi"] - (vpi_pool - v0_pool)) < TOL
    assert abs((vpi_pool - v0_pool) - (-2.5)) < TOL
    checks += 2

    # --- 2. Credal EVPI envelope primal & dual LP parity ---
    Q_c = np.array([[0.0, -20.0, -100.0], [-30.0, -30.0, -30.0], [-10.0, -15.0, -60.0]])
    P_c = np.array([[0.6, 0.2, 0.2], [0.2, 0.2, 0.6], [0.2, 0.6, 0.2]])
    low_c, up_c, up_p_c, dual_mu_c = credal_evpi_envelope_scipy(Q_c, P_c)
    assert abs(jl["credal"]["lower"] - low_c) < TOL
    assert abs(jl["credal"]["upper"] - up_c) < TOL
    assert abs(jl["credal"]["dual_alpha"] - up_c) < TOL
    assert np.allclose(jl["credal"]["upper_prior"], up_p_c, atol=TOL)
    # Verify dual minimax-regret certificate inequality at all generators
    E_c = Q_c @ P_c.T
    perf_c = P_c @ np.max(Q_c, axis=0)
    mu_jl = np.asarray(jl["credal"]["dual_mu"], dtype=float)
    assert abs(np.sum(mu_jl) - 1.0) < TOL and np.all(mu_jl >= -TOL)
    assert np.all(perf_c - mu_jl @ E_c <= up_c + TOL)
    checks += 6

    # --- 3. Conjunctive XOR & exact 2^5 portfolio parity ---
    Q_xor = np.array([[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 1.0, 0.0]])
    p_xor = np.full(4, 0.25)
    L1_xor = np.array([[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]])
    L2_xor = np.array([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]])
    assert abs(jl["xor"]["evpi"] - evpi_py(Q_xor, p_xor)) < TOL
    assert abs(jl["xor"]["single_evsi"][0] - evsi_py(Q_xor, p_xor, L1_xor)) < TOL
    assert abs(jl["xor"]["single_evsi"][1] - evsi_py(Q_xor, p_xor, L2_xor)) < TOL
    ev_j_xor = evsi_py(Q_xor, p_xor, kron_likelihood(L1_xor, L2_xor))
    assert abs(jl["xor"]["pair12_evsi"] - ev_j_xor) < TOL
    assert abs(jl["xor"]["pair12_synergy"] - ev_j_xor) < TOL
    assert jl["xor"]["hidden"] is True
    assert jl["xor"]["hidden_with_direct"] is False
    assert jl["xor"]["port_selected"] == [0, 1]
    assert abs(jl["xor"]["port_enbs"] - 0.3) < TOL
    checks += 8

    Q_port = np.array([[10.0, 0.0, 4.0], [3.0, 8.0, 2.0], [0.0, 5.0, 11.0]])
    p_port = np.array([0.5, 0.25, 0.25])
    Ls_port = [np.asarray(L, dtype=float) for L in jl["portfolio"]["likelihoods"]]
    costs_port = [float(c) for c in jl["portfolio"]["costs"]]
    for entry in jl["portfolio"]["results"]:
        B = float(entry["budget"])
        best_enbs = 0.0
        for mask in range(1, 1 << len(Ls_port)):
            idxs = [i for i in range(len(Ls_port)) if (mask >> i) & 1]
            c_tot = sum(costs_port[i] for i in idxs)
            if c_tot > B + 1e-12:
                continue
            L_cur = Ls_port[idxs[0]]
            for i in idxs[1:]:
                L_cur = kron_likelihood(L_cur, Ls_port[i])
            en = evsi_py(Q_port, p_port, L_cur) - c_tot
            if en > best_enbs:
                best_enbs = en
        assert abs(entry["joint_enbs"] - best_enbs) < TOL, (
            f"Budget {B}: Julia={entry['joint_enbs']} vs Python={best_enbs}"
        )
        checks += 1

    # --- 4. Multi-frame VOI parity ---
    p_mf = np.array([0.6, 0.4])
    Q_f1 = np.array([[0.0, -100.0], [-30.0, -30.0]])
    Q_f2 = np.array([[0.0, -60.0], [-25.0, -25.0]])
    L_mf = np.array([[0.9, 0.1], [0.1, 0.9]])
    assert abs(jl["multiframe"]["evpi"][0] - evpi_py(Q_f1, p_mf)) < TOL
    assert abs(jl["multiframe"]["evpi"][1] - evpi_py(Q_f2, p_mf)) < TOL
    evsi_mf = [evsi_py(Q_f1, p_mf, L_mf), evsi_py(Q_f2, p_mf, L_mf)]
    assert np.allclose(jl["multiframe"]["evsi"], evsi_mf, atol=TOL)
    assert np.allclose(jl["multiframe"]["enbs"], [v - 2.0 for v in evsi_mf], atol=TOL)
    assert jl["multiframe"]["always_positive_enbs"] == ["assay"]
    checks += 5

    return checks


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    if len(sys.argv) == 2:
        jl = json.loads(Path(sys.argv[1]).read_text())
    else:
        jl = run_julia_benchmarks(repo_root)
    n_checks = verify_all(jl)
    print(f"SciPy parity PASSED: {n_checks}/{n_checks} checks within tol={TOL:.0e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
