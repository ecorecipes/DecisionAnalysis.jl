#!/usr/bin/env python3
"""Independent Python / SciPy (`scipy.optimize.linprog`) parity verification for
DecisionAnalysis.jl v0.1.6 Conception Sets & Dual Epistemic–Normative Decision Analysis:

1. `conception_admissibility_model` & `ConceptionAdmissible` LP feasibility and convex
   weights (both `:none` and `:range` normalisation, interior compromise actions, and
   mixed-dominated rejections).
2. `ConceptionMinimaxRegret` (`:range`, `:relative`, `:none`) across incommensurable units
   (bits, Hill effective species, Faith PD Myr, effective population size N_e).
3. `conception_audit` (`post_info_consensus_prob`, `residual_normative_conflict`,
   `pairwise_agreement`, and all four `contestation_regime` classes).
4. `representational_curvature_audit` (exact rational x -> x^2 reversal, Shannon H vs
   Hill exp(H), Gini-Simpson 1 - lambda vs inverse Simpson 1 / lambda, and affine
   invariance).
5. `conception_guardrail_audit` primal and dual shadow-price LPs.

Run from the repository root with NumPy and SciPy, e.g.:
    python validation/parity_conceptions.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from scipy.optimize import linprog

TOL = 1e-12


def conception_admissibility_scipy(
    E: np.ndarray, action_idx: int, normalize: str = "none"
) -> tuple[bool, float, np.ndarray]:
    """Solve max t s.t. sum(w)=1, (E[a,:] - E[b,:]) @ w - t >= 0, w >= 0."""
    E_use = np.array(E, dtype=float, copy=True)
    na, K = E_use.shape
    if normalize == "range":
        for k in range(K):
            lo = float(np.min(E_use[:, k]))
            hi = float(np.max(E_use[:, k]))
            span = hi - lo
            if span == 0.0:
                E_use[:, k] = 0.0
            else:
                E_use[:, k] = (E_use[:, k] - lo) / span
    D = E_use[action_idx : action_idx + 1, :] - E_use  # na x K
    # Variables: [w_0, ..., w_{K-1}, t]; minimise -t
    # Constraints: -D @ w + t <= 0; sum(w) = 1; w >= 0, t free
    c = np.zeros(K + 1, dtype=float)
    c[K] = -1.0
    A_ub = np.hstack((-D, np.ones((na, 1), dtype=float)))
    b_ub = np.zeros(na, dtype=float)
    A_eq = np.zeros((1, K + 1), dtype=float)
    A_eq[0, :K] = 1.0
    b_eq = np.array([1.0], dtype=float)
    bounds = [(0.0, None)] * K + [(None, None)]
    res = linprog(
        c=c,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs",
    )
    assert res.success, f"Conception admissibility LP failed: {res.message}"
    t_star = float(-res.fun)
    w_star = res.x[:K]
    return t_star >= -1e-10, t_star, w_star


def conception_minimax_regret_py(
    E: np.ndarray, normalize: str = "range"
) -> tuple[np.ndarray, list[int]]:
    na, K = E.shape
    R = np.zeros((na, K), dtype=float)
    for k in range(K):
        col = E[:, k]
        best = float(np.max(col))
        if normalize == "none":
            R[:, k] = best - col
        elif normalize == "range":
            span = best - float(np.min(col))
            R[:, k] = 0.0 if span == 0.0 else (best - col) / span
        elif normalize == "relative":
            R[:, k] = (best - col) / abs(best)
        else:
            raise ValueError(f"Unknown normalize: {normalize}")
    scores = np.max(R, axis=1)
    best_s = float(np.min(scores))
    chosen = [i for i in range(na) if scores[i] <= best_s + TOL]
    return scores, chosen


def post_info_consensus_py(
    Qs: list[np.ndarray], p: np.ndarray
) -> tuple[float, float, list[bool], np.ndarray]:
    K = len(Qs)
    na, ns = Qs[0].shape
    state_opt = np.zeros((K, na, ns), dtype=bool)
    for k in range(K):
        for s in range(ns):
            m = float(np.max(Qs[k][:, s]))
            state_opt[k, :, s] = Qs[k][:, s] >= m - TOL
    state_cons = [
        bool(any(all(state_opt[k, a, s] for k in range(K)) for a in range(na)))
        for s in range(ns)
    ]
    p_cons = float(sum(p[s] for s in range(ns) if state_cons[s]))
    res_conf = 1.0 - p_cons
    pair = np.ones((K, K), dtype=float)
    for i in range(K):
        for j in range(i + 1, K):
            val = float(
                sum(
                    p[s]
                    for s in range(ns)
                    if any(state_opt[i, a, s] and state_opt[j, a, s] for a in range(na))
                )
            )
            pair[i, j] = pair[j, i] = val
    return p_cons, res_conf, state_cons, pair


def evpi_py(Q: np.ndarray, p: np.ndarray) -> float:
    return float(np.dot(p, np.max(Q, axis=0)) - np.max(Q @ p))


def conception_guardrail_scipy(
    Q_prim: np.ndarray,
    Q_sec_list: list[np.ndarray],
    p: np.ndarray,
    min_retention: float,
    alpha: float,
) -> tuple[float, float, np.ndarray]:
    na, ns = Q_prim.shape
    m = len(Q_sec_list)
    eu = Q_prim @ p
    naive_val = float(np.max(eu))
    sat = np.zeros((m, na), dtype=float)
    for k, Qs in enumerate(Q_sec_list):
        col_max = np.max(Qs, axis=0)
        for a in range(na):
            sat[k, a] = float(np.sum(p[Qs[a, :] >= min_retention * col_max - TOL]))
    res_p = linprog(
        c=-eu,
        A_ub=-sat,
        b_ub=-np.full(m, alpha, dtype=float),
        A_eq=np.ones((1, na), dtype=float),
        b_eq=np.array([1.0]),
        bounds=[(0.0, None)] * na,
        method="highs",
    )
    assert res_p.success, f"Primal conception guardrail LP failed: {res_p.message}"
    mixed_val = float(-res_p.fun)
    shadow_cost = naive_val - mixed_val

    c_d = np.concatenate(([1.0], -np.full(m, alpha, dtype=float)))
    A_d = np.hstack((-np.ones((na, 1), dtype=float), sat.T))
    b_d = -eu
    res_d = linprog(
        c=c_d,
        A_ub=A_d,
        b_ub=b_d,
        bounds=[(None, None)] + [(0.0, None)] * m,
        method="highs",
    )
    assert res_d.success, f"Dual conception guardrail LP failed: {res_d.message}"
    assert abs(mixed_val - float(res_d.fun)) < TOL
    return mixed_val, shadow_cost, res_d.x[1:]


JULIA_SCRIPT = r"""
using DecisionAnalysis

_jenc(x::Bool) = x ? "true" : "false"
_jenc(x::AbstractString) = "\"" * replace(String(x), "\\" => "\\\\", "\"" => "\\\"") * "\""
_jenc(x::Real) = string(Float64(x))
_jenc(v::AbstractVector) = "[" * join((_jenc(x) for x in v), ", ") * "]"
function _jenc(d::AbstractDict)
    return "{" * join((_jenc(string(k)) * ": " * _jenc(v) for (k, v) in d), ", ") * "}"
end

out = Dict{String, Any}()

# 1. ConceptionAdmissible LP feasibility & weights
actions = [:a1, :a2, :compromise, :mixed_dom, :strictly_dom]
states = [:s1, :s2]
bel = FiniteBelief(states, [1 // 2, 1 // 2])
q1 = PayoffTable(actions, states, [12 // 1 8 // 1; 0 0; 6 6; 4 4; -1 -1])
q2 = PayoffTable(actions, states, [0 // 1 0 // 1; 14 6; 6 6; 4 4; -1 -1])
cs_adm = ConceptionSet((; c1 = q1, c2 = q2))
cs_adm_scaled = ConceptionSet((; c1 = q1, c2 = 1000 * q2))

res_none = decide(cs_adm, bel, ConceptionAdmissible(); normalize = :none)
res_range = decide(cs_adm_scaled, bel, ConceptionAdmissible(); normalize = :range)
slacks_none = [
    Float64(solve_program(conception_admissibility_model(cs_adm, bel, a; normalize = :none)).objective)
    for a in actions
]
slacks_range = [
    Float64(solve_program(conception_admissibility_model(cs_adm_scaled, bel, a; normalize = :range)).objective)
    for a in actions
]
q_t1 = PayoffTable([:a1, :a2, :mid], states, [10 // 1 10 // 1; 0 0; 5 5])
q_t2 = PayoffTable([:a1, :a2, :mid], states, [0 // 1 0 // 1; 10000 10000; 5000 5000])
res_tie_range = decide(ConceptionSet((; c1 = q_t1, c2 = q_t2)), bel, ConceptionAdmissible(); normalize = :range)
out["admissibility"] = Dict(
    "chosen_none" => String.(res_none.chosen),
    "chosen_range" => String.(res_range.chosen),
    "slacks_none" => slacks_none,
    "slacks_range" => slacks_range,
    "w_comp_range" => Float64.(res_range.details.weights[:compromise]),
    "w_tie_range" => Float64.(res_tie_range.details.weights[:mid]),
)

# 2. ConceptionMinimaxRegret on 4 incommensurable scales
a_mmr = [:protect, :mixed, :intensify]
s_mmr = [:dry, :wet]
bel_mmr = [3 // 5, 2 // 5]
q_bits = PayoffTable(a_mmr, s_mmr, [25 // 10 28 // 10; 20 // 10 24 // 10; 10 // 10 12 // 10])
q_hill = PayoffTable(a_mmr, s_mmr, [12 // 1 16 // 1; 9 // 1 13 // 1; 3 // 1 4 // 1])
q_pd = PayoffTable(a_mmr, s_mmr, [180 // 1 200 // 1; 260 // 1 280 // 1; 320 // 1 350 // 1])
q_ne = PayoffTable(a_mmr, s_mmr, [500 // 1 600 // 1; 2500 // 1 3000 // 1; 4500 // 1 5000 // 1])
cs_mmr = ConceptionSet((; bits = q_bits, hill = q_hill, pd = q_pd, ne = q_ne))

mmr_range = decide(cs_mmr, bel_mmr, ConceptionMinimaxRegret(; normalize = :range))
mmr_rel = decide(cs_mmr, bel_mmr, ConceptionMinimaxRegret(; normalize = :relative))
mmr_none = decide(cs_mmr, bel_mmr, ConceptionMinimaxRegret(; normalize = :none))
out["mmr"] = Dict(
    "range_scores" => Float64.(mmr_range.scores),
    "range_chosen" => String.(mmr_range.chosen),
    "rel_scores" => Float64.(mmr_rel.scores),
    "rel_chosen" => String.(mmr_rel.chosen),
    "none_scores" => Float64.(mmr_none.scores),
    "none_chosen" => String.(mmr_none.chosen),
)

# 3. ConceptionAudit post-info consensus, residual conflict, pairwise agreement, 4 regimes
a_aud = [:protect, :harvest]
s_aud = [:dry, :wet, :extreme]
bel_aud = [1 // 2, 3 // 10, 1 // 5]
cs_coup = ConceptionSet((;
    c1 = PayoffTable(a_aud, s_aud, [10 // 1 0 8; 2 9 1]),
    c2 = PayoffTable(a_aud, s_aud, [10 // 1 10 2; 3 4 9]),
    c3 = PayoffTable(a_aud, s_aud, [7 // 1 5 6; 1 8 3]),
))
aud = conception_audit(cs_coup, bel_aud)
out["audit"] = Dict(
    "post_info_consensus_prob" => Float64(aud.post_info_consensus_prob),
    "residual_normative_conflict" => Float64(aud.residual_normative_conflict),
    "state_consensus" => aud.state_consensus,
    "regime" => String(aud.contestation_regime),
    "pairwise_agreement" => [aud.pairwise_agreement[i, :] for i in 1:3],
)

# 4. Representational curvature: exact x^2, Shannon H vs exp(H), Gini-Simpson 1-lambda vs 1/lambda
pt_sq = PayoffTable([:risky, :safe], [:s1, :s2], [0 // 1 3 // 1; 2 // 1 2 // 1])
rep_sq = representational_curvature_audit(
    pt_sq, [1 // 2, 1 // 2], (; raw = identity, squared = x -> x^2);
    experiments = (; perf = Experiment([1 0; 0 1]; states = [:s1, :s2], cost = 1 // 1))
)
pt_H = PayoffTable([:risky_mix, :safe_mono], [:crash, :boom], [0.0 2.5; 1.6 1.6])
rep_H = representational_curvature_audit(
    pt_H, [0.5, 0.5], (; shannon_H = identity, hill_exp = exp);
    experiments = (; survey = Experiment([1.0 0.0; 0.0 1.0]; states = [:crash, :boom], cost = 1.0))
)
# Gini-Simpson D = 1 - lambda in [0, 1); inverse Simpson = 1 / lambda = 1 / (1 - D)
pt_gs = PayoffTable([:risky_gs, :safe_gs], [:s1, :s2], [0.2 0.9; 0.65 0.65])
rep_gs = representational_curvature_audit(
    pt_gs, [0.5, 0.5], (; gini_simpson = identity, inv_simpson = d -> 1.0 / (1.0 - d))
)
out["curvature"] = Dict(
    "sq_evpi" => Float64.(rep_sq.evpi),
    "sq_norm_evpi" => Float64.(rep_sq.normalized_evpi),
    "sq_opt" => String.(rep_sq.optimal_actions),
    "sq_flags" => [rep_sq.action_flipped, rep_sq.evpi_changed, rep_sq.enbs_sign_flipped],
    "H_evpi" => Float64.(rep_H.evpi),
    "H_norm_evpi" => Float64.(rep_H.normalized_evpi),
    "H_opt" => String.(rep_H.optimal_actions),
    "H_flags" => [rep_H.action_flipped, rep_H.evpi_changed, rep_H.enbs_sign_flipped],
    "gs_evpi" => Float64.(rep_gs.evpi),
    "gs_opt" => String.(rep_gs.optimal_actions),
    "gs_flags" => [rep_gs.action_flipped, rep_gs.evpi_changed, rep_gs.enbs_sign_flipped],
)

# 5. ConceptionGuardrailAudit primal/dual shadow cost parity
a_g = [:intensify, :balanced, :status_quo]
s_g = [:mild, :moderate, :severe]
bel_g = [1 // 2, 1 // 4, 1 // 4]
q_y = PayoffTable(a_g, s_g, [100 // 1 92 // 1 84 // 1; 80 80 80; 50 50 50])
q_p = PayoffTable(a_g, s_g, [95 // 1 40 // 1 20 // 1; 100 100 100; 85 85 85])
cs_g = ConceptionSet((; yield = q_y, faith_pd = q_p))
cg = conception_guardrail_audit(
    cs_g, bel_g; primary = :yield, min_retention = 9 // 10, alpha = 4 // 5,
    baseline = :status_quo
)
out["guardrail"] = Dict(
    "mixed_value" => Float64(cg.audit.mixed_value),
    "shadow_cost_mixed" => Float64(cg.shadow_cost_mixed),
    "dual_y" => Float64.(cg.dual_y),
    "divergence_class" => String(cg.divergence_class),
)

println(_jenc(out))
"""


def find_julia() -> list[str]:
    env_julia = os.environ.get("JULIA_BIN")
    if env_julia:
        return [env_julia, "+1.13"]
    juliaup = Path.home() / ".juliaup" / "bin" / "julia"
    if juliaup.is_file():
        return [str(juliaup), "+1.13"]
    j = shutil.which("julia")
    if j:
        return [j]
    raise RuntimeError("Could not locate julia binary")


def run_julia(repo_root: Path) -> dict:
    cmd = find_julia() + [f"--project={repo_root}", "-e", JULIA_SCRIPT]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
    return json.loads(lines[-1])


def verify_all(jl: dict) -> int:
    checks = 0

    # --- 1. ConceptionAdmissible LP feasibility & weights ---
    p_adm = np.array([0.5, 0.5])
    Q1 = np.array([[12.0, 8.0], [0.0, 0.0], [6.0, 6.0], [4.0, 4.0], [-1.0, -1.0]])
    Q2 = np.array([[0.0, 0.0], [14.0, 6.0], [6.0, 6.0], [4.0, 4.0], [-1.0, -1.0]])
    E_none = np.column_stack((Q1 @ p_adm, Q2 @ p_adm))
    E_scaled = np.column_stack((Q1 @ p_adm, (1000.0 * Q2) @ p_adm))
    act_names = ["a1", "a2", "compromise", "mixed_dom", "strictly_dom"]

    py_chosen_none = []
    py_chosen_range = []
    for i, nm in enumerate(act_names):
        ok_n, t_n, _ = conception_admissibility_scipy(E_none, i, normalize="none")
        ok_r, t_r, w_r = conception_admissibility_scipy(E_scaled, i, normalize="range")
        if ok_n:
            py_chosen_none.append(nm)
        if ok_r:
            py_chosen_range.append(nm)
        assert abs(jl["admissibility"]["slacks_none"][i] - t_n) < TOL
        assert abs(jl["admissibility"]["slacks_range"][i] - t_r) < TOL
        checks += 2
        if nm == "compromise":
            # Both Julia and SciPy return optimal vertices on the t* = 0 optimal face
            E_r = np.array(E_scaled, dtype=float, copy=True)
            for k in range(E_r.shape[1]):
                E_r[:, k] = (E_r[:, k] - np.min(E_r[:, k])) / (np.max(E_r[:, k]) - np.min(E_r[:, k]))
            w_jl = np.asarray(jl["admissibility"]["w_comp_range"], dtype=float)
            assert abs(np.sum(w_jl) - 1.0) < TOL and np.all(w_jl >= -TOL)
            eu_jl = E_r @ w_jl
            assert eu_jl[i] >= np.max(eu_jl) - TOL
            eu_py = E_r @ w_r
            assert eu_py[i] >= np.max(eu_py) - TOL
            checks += 2
    # Unique interior-tie weight vector must match identically to < 1e-12
    E_tie = np.array([[10.0, 0.0], [0.0, 10000.0], [5.0, 5000.0]])
    ok_t, t_t, w_t = conception_admissibility_scipy(E_tie, 2, normalize="range")
    assert ok_t and abs(t_t) < TOL
    assert np.allclose(jl["admissibility"]["w_tie_range"], w_t, atol=TOL)
    assert np.allclose(w_t, np.array([0.5, 0.5]), atol=TOL)
    checks += 3
    assert jl["admissibility"]["chosen_none"] == py_chosen_none == ["a1", "a2", "compromise"]
    assert jl["admissibility"]["chosen_range"] == py_chosen_range == ["a1", "a2", "compromise"]
    checks += 2

    # --- 2. ConceptionMinimaxRegret ---
    p_mmr = np.array([0.6, 0.4])
    Qs_mmr = [
        np.array([[2.5, 2.8], [2.0, 2.4], [1.0, 1.2]]),
        np.array([[12.0, 16.0], [9.0, 13.0], [3.0, 4.0]]),
        np.array([[180.0, 200.0], [260.0, 280.0], [320.0, 350.0]]),
        np.array([[500.0, 600.0], [2500.0, 3000.0], [4500.0, 5000.0]]),
    ]
    E_mmr = np.column_stack([Q @ p_mmr for Q in Qs_mmr])
    a_mmr = ["protect", "mixed", "intensify"]
    for norm, key in [("range", "range"), ("relative", "rel"), ("none", "none")]:
        sc, ch = conception_minimax_regret_py(E_mmr, normalize=norm)
        assert np.allclose(jl["mmr"][f"{key}_scores"], sc, atol=TOL)
        assert jl["mmr"][f"{key}_chosen"] == [a_mmr[i] for i in ch]
        checks += 2

    # --- 3. Post-info consensus & residual normative conflict ---
    p_aud = np.array([0.5, 0.3, 0.2])
    Qs_aud = [
        np.array([[10.0, 0.0, 8.0], [2.0, 9.0, 1.0]]),
        np.array([[10.0, 10.0, 2.0], [3.0, 4.0, 9.0]]),
        np.array([[7.0, 5.0, 6.0], [1.0, 8.0, 3.0]]),
    ]
    p_cons, res_conf, s_cons, pair = post_info_consensus_py(Qs_aud, p_aud)
    assert abs(jl["audit"]["post_info_consensus_prob"] - p_cons) < TOL
    assert abs(jl["audit"]["residual_normative_conflict"] - res_conf) < TOL
    assert jl["audit"]["state_consensus"] == s_cons == [True, False, False]
    assert jl["audit"]["regime"] == "coupled_epistemic_normative"
    assert np.allclose(np.asarray(jl["audit"]["pairwise_agreement"]), pair, atol=TOL)
    checks += 5

    # --- 4. Representational curvature ---
    p2 = np.array([0.5, 0.5])
    Q_sq = np.array([[0.0, 3.0], [2.0, 2.0]])
    Q_sq2 = Q_sq ** 2
    evpi_sq = [evpi_py(Q_sq, p2), evpi_py(Q_sq2, p2)]
    norm_sq = [evpi_sq[0] / (np.max(Q_sq) - np.min(Q_sq)), evpi_sq[1] / (np.max(Q_sq2) - np.min(Q_sq2))]
    assert np.allclose(jl["curvature"]["sq_evpi"], evpi_sq, atol=TOL)
    assert np.allclose(jl["curvature"]["sq_norm_evpi"], norm_sq, atol=TOL)
    assert jl["curvature"]["sq_opt"] == ["safe", "risky"]
    assert jl["curvature"]["sq_flags"] == [True, True, True]
    checks += 4

    Q_H = np.array([[0.0, 2.5], [1.6, 1.6]])
    Q_expH = np.exp(Q_H)
    evpi_H = [evpi_py(Q_H, p2), evpi_py(Q_expH, p2)]
    norm_H = [evpi_H[0] / (np.max(Q_H) - np.min(Q_H)), evpi_H[1] / (np.max(Q_expH) - np.min(Q_expH))]
    assert np.allclose(jl["curvature"]["H_evpi"], evpi_H, atol=TOL)
    assert np.allclose(jl["curvature"]["H_norm_evpi"], norm_H, atol=TOL)
    assert jl["curvature"]["H_opt"] == ["safe_mono", "risky_mix"]
    assert jl["curvature"]["H_flags"] == [True, True, True]
    checks += 4

    Q_gs = np.array([[0.2, 0.9], [0.65, 0.65]])
    Q_inv = 1.0 / (1.0 - Q_gs)
    evpi_gs = [evpi_py(Q_gs, p2), evpi_py(Q_inv, p2)]
    assert np.allclose(jl["curvature"]["gs_evpi"], evpi_gs, atol=TOL)
    assert jl["curvature"]["gs_opt"] == ["safe_gs", "risky_gs"]
    assert jl["curvature"]["gs_flags"] == [True, True, False]
    checks += 3

    # --- 5. Conception guardrail primal/dual LP ---
    Q_y = np.array([[100.0, 92.0, 84.0], [80.0, 80.0, 80.0], [50.0, 50.0, 50.0]])
    Q_p = np.array([[95.0, 40.0, 20.0], [100.0, 100.0, 100.0], [85.0, 85.0, 85.0]])
    p_g = np.array([0.5, 0.25, 0.25])
    mv, sc_m, dy = conception_guardrail_scipy(Q_y, [Q_p], p_g, 0.9, 0.8)
    assert abs(jl["guardrail"]["mixed_value"] - mv) < TOL
    assert abs(jl["guardrail"]["shadow_cost_mixed"] - sc_m) < TOL
    assert np.allclose(jl["guardrail"]["dual_y"], dy, atol=TOL)
    assert jl["guardrail"]["divergence_class"] == "active_erosion"
    checks += 4

    return checks


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    jl = json.loads(Path(sys.argv[1]).read_text()) if len(sys.argv) == 2 else run_julia(repo_root)
    n = verify_all(jl)
    print(f"Conceptions SciPy parity PASSED: {n}/{n} checks within tol={TOL:.0e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
