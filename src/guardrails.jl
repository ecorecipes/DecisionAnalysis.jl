# Chance-constrained Safe Minimum Standard (SMS) guardrails, exact shadow-cost curves,
# dual shadow-price linear programmes, and Blackwell proxy-monitor bounds.
#
# Rather than forcing an unobservable or normatively incommensurable side-effect (such as
# latent ecological resilience) into a scalar utility exchange rate with a measurable
# objective, guardrails maximise expected observable utility subject to probabilistic
# chance constraints `P_p(R_k(a, θ) >= τ_k) >= c_k` (and optional expectation floors),
# returning the exact shadow cost in measurable outcome units and exact LP dual shadow
# prices `y_k >= 0`.
#
# Exact when the inputs are rational (Lean `DecisionAnalysisProofs/Finite/Guardrails.lean`).

"""
    ChanceGuardrail(name, payoff, threshold, min_prob; min_expected=nothing)

A probabilistic Safe Minimum Standard (chance constraint) on a secondary or latent metric
`payoff::PayoffTable` over the same actions and states as a primary [`DecisionProblem`](@ref):

    P_p(payoff[a, θ] ≥ threshold) ≥ min_prob

with an optional expectation floor `E_p[payoff[a, θ]] ≥ min_expected`.

Exact rational arithmetic is preserved whenever `payoff`, `threshold`, `min_prob`, and
`min_expected` are exact (`Integer` or `Rational`).
"""
struct ChanceGuardrail{T <: Real}
    name::Symbol
    payoff::PayoffTable{T}
    threshold::T
    min_prob::T
    min_expected::Union{Nothing, T}

    function ChanceGuardrail(
            name::Symbol,
            payoff::PayoffTable{T1},
            threshold::T2,
            min_prob::T3;
            min_expected::Union{Nothing, Real} = nothing
        ) where {T1 <: Real, T2 <: Real, T3 <: Real}
        isfinite(threshold) ||
            throw(ArgumentError("guardrail threshold must be finite, got $threshold"))
        (isfinite(min_prob) && 0 <= min_prob <= 1) ||
            throw(ArgumentError("guardrail min_prob must lie in [0, 1], got $min_prob"))
        if min_expected !== nothing && !isfinite(min_expected)
            throw(ArgumentError("guardrail min_expected must be finite, got $min_expected"))
        end
        T = min_expected === nothing ? promote_type(T1, T2, T3) :
            promote_type(T1, T2, T3, typeof(min_expected))
        pt = T === T1 ? payoff : PayoffTable(payoff.actions, payoff.states, T.(payoff.Q))
        me = min_expected === nothing ? nothing : convert(T, min_expected)
        return new{T}(name, pt, convert(T, threshold), convert(T, min_prob), me)
    end
end

"""
    guardrail_satisfaction(payoff::PayoffTable, belief::FiniteBelief, threshold) -> Vector
    guardrail_satisfaction(guardrail::ChanceGuardrail, belief::FiniteBelief) -> Vector

Exact satisfaction probability `s(a) = Σ_{θ : Q[a, θ] ≥ threshold} p(θ)` for every action
in `payoff` under `belief` (Lean `guardrailSatProb`). Preserves exact rational arithmetic
when `belief` has rational probabilities.
"""
function guardrail_satisfaction(
        payoff::PayoffTable, belief::FiniteBelief, threshold::Real
    )
    payoff.states == belief.states ||
        throw(LabelMismatchError("states of payoff and belief", payoff.states, belief.states))
    isfinite(threshold) ||
        throw(ArgumentError("guardrail threshold must be finite, got $threshold"))
    p = belief.probabilities
    Q = payoff.Q
    P = eltype(p)
    na = size(Q, 1)
    out = Vector{P}(undef, na)
    for a in 1:na
        acc = zero(P)
        for j in axes(Q, 2)
            if Q[a, j] >= threshold
                acc += p[j]
            end
        end
        out[a] = acc
    end
    return out
end

function guardrail_satisfaction(g::ChanceGuardrail, belief::FiniteBelief)
    return guardrail_satisfaction(g.payoff, belief, g.threshold)
end

function _validate_guardrails(
        problem::DecisionProblem,
        guardrails::AbstractVector{<:ChanceGuardrail},
        fn::Symbol
    )
    _no_sample(problem, fn)
    p = _prior(problem, fn)
    isempty(guardrails) &&
        throw(ArgumentError("$fn requires at least one ChanceGuardrail"))
    seen = Set{Symbol}()
    for g in guardrails
        g.name in seen &&
            throw(ArgumentError("duplicate guardrail name :$(g.name)"))
        push!(seen, g.name)
        _check_same_labels(problem.payoff, g.payoff)
    end
    return p
end

"""
    guardrail_dual_model(problem::DecisionProblem,
                         guardrails::AbstractVector{<:ChanceGuardrail}) -> DecisionProgram

The exact LP dual of the chance-constrained Safe Minimum Standard programme
([`constrained_policy_model`](@ref)) for `problem` and `guardrails`:

    minimise    y₀ − Σ_k c_k y_k − Σ_j b_j w_j
    subject to  y₀ − Σ_k s_{k,a} y_k − Σ_j e_{j,a} w_j ≥ E_a    for every feasible action a,
                y_k ≥ 0,  w_j ≥ 0,  y₀ free,

where `E_a = E_p[Q[a, θ]]`, `s_{k,a} = P_p(R_k[a, θ] ≥ τ_k)`, `c_k = min_prob`,
`e_{j,a} = E_p[R_j[a, θ]]`, and `b_j = min_expected` (for guardrails carrying an expectation
floor).

Every optimal dual multiplier `y_k ≥ 0` is the exact marginal **shadow price** of tightening
guardrail `k`'s confidence level (Lean `guardrail_weak_duality`,
`guardrail_strong_duality_optimal`, `dual_sensitivity_lower_bound`).

Shape: `1 + m + r` variables (`variables.y0`, `variables.y`, `variables.w`) and `n_a`
action constraints (`constraints.dual_action`).
"""
function guardrail_dual_model(
        problem::DecisionProblem,
        guardrails::AbstractVector{<:ChanceGuardrail}
    )
    p = _validate_guardrails(problem, guardrails, :guardrail_dual_model)
    Q = _feasible_Q(problem)
    na = size(Q, 1)
    eu = Q * p

    m = length(guardrails)
    P = eltype(p)
    T_rhs = mapreduce(g -> typeof(g.min_prob), promote_type, guardrails)
    T_exp = eltype(eu)
    for g in guardrails
        T_exp = promote_type(T_exp, eltype(g.payoff.Q), P)
        if g.min_expected !== nothing
            T_exp = promote_type(T_exp, typeof(g.min_expected))
        end
    end

    ch_coeffs = Vector{Vector{P}}(undef, m)
    ch_rhs = Vector{T_rhs}(undef, m)
    exp_coeffs = Vector{Vector{T_exp}}()
    exp_rhs = T_exp[]

    for (k, g) in enumerate(guardrails)
        M = _feasible_rows(problem, g.payoff.Q)
        sat = Vector{P}(undef, na)
        for a in 1:na
            acc = zero(P)
            for j in axes(M, 2)
                if M[a, j] >= g.threshold
                    acc += p[j]
                end
            end
            sat[a] = acc
        end
        ch_coeffs[k] = sat
        ch_rhs[k] = T_rhs(g.min_prob)
        if g.min_expected !== nothing
            eg = T_exp.(M * p)
            push!(exp_coeffs, collect(eg))
            push!(exp_rhs, T_exp(g.min_expected))
        end
    end

    T = _program_type(promote_type(eltype(eu), P, T_rhs, T_exp))
    r = length(exp_coeffs)
    model = JuMP.GenericModel{T}()
    y0 = JuMP.@variable(model, base_name = "y0")
    y = JuMP.@variable(model, [1:m], lower_bound = zero(T), base_name = "y")
    w = JuMP.@variable(model, [1:r], lower_bound = zero(T), base_name = "w")

    dual_action = [
        JuMP.@constraint(
            model,
            y0 -
                sum(T(ch_coeffs[k][a]) * y[k] for k in 1:m; init = zero(T)) -
                sum(T(exp_coeffs[j][a]) * w[j] for j in 1:r; init = zero(T)) >=
                T(eu[a])
        ) for a in 1:na
    ]
    JuMP.@objective(
        model,
        Min,
        y0 -
            sum(T(ch_rhs[k]) * y[k] for k in 1:m; init = zero(T)) -
            sum(T(exp_rhs[j]) * w[j] for j in 1:r; init = zero(T))
    )
    return DecisionProgram(
        :guardrail_dual,
        model,
        (; y0, y, w),
        (; dual_action)
    )
end

"""
    GuardrailAudit{T, P, D}

Structured result of [`guardrail_audit`](@ref) separating unconstrained optimisation of a
measurable objective from probabilistic Safe Minimum Standard guardrails.

Fields:
- `actions::Vector{Symbol}` — feasible action labels.
- `naive_action::Symbol` — unconstrained Bayes-optimal action on the primary objective.
- `naive_value::T` — unconstrained maximum expected primary payoff `act_now_value(problem)`.
- `expected_primary::Vector{T}` — expected primary payoff per feasible action.
- `guardrail_names::Vector{Symbol}` — names of the audited [`ChanceGuardrail`](@ref)s.
- `satisfaction::Matrix{P}` — `m × n_a` matrix of `P_p(R_k(a, θ) ≥ τ_k)`.
- `expected_guardrails::Matrix{T}` — `m × n_a` matrix of `E_p[R_k(a, θ)]`.
- `naive_violates::Vector{Symbol}` — guardrail names breached by `naive_action`.
- `naive_degrades_baseline::Vector{Symbol}` — guardrail names whose expected value under
  `naive_action` falls strictly below `baseline` (`E_p[R_k(naive)] < E_p[R_k(baseline)]`;
  empty when `baseline === nothing`).
- `guardrail_breach_detected::Bool` — `true` iff `!isempty(naive_violates)` (`naive_action`
  misses at least one Safe Minimum Standard threshold).
- `baseline_erosion_detected::Bool` — `true` iff `!isempty(naive_degrades_baseline)`
  (`naive_action` actively erodes at least one guardrail axis below `baseline`, i.e., strict
  coerced resilience).
- `divergence_class::Symbol` — three-way classification of `naive_action`:
  `:active_erosion` (erodes at least one axis below `baseline`), `:guardrail_shortfall`
  (improves or preserves all axes relative to `baseline` yet still breaches a guardrail
  threshold), or `:aligned` (no breach and no erosion).
- `coerced_detected::Bool` — umbrella divergence flag (`guardrail_breach_detected ||
  baseline_erosion_detected`, i.e., `divergence_class !== :aligned`), retained for backward
  compatibility; inspect `baseline_erosion_detected` and `divergence_class` to separate
  active baseline erosion from guardrail shortfall.
- `feasible::Bool` — whether the chance-constrained mixed policy LP is feasible.
- `mixed_policy::Vector{D}` — optimal simplex weights `μ*` over `actions` (empty if infeasible).
- `mixed_value::Union{Nothing, D}` — optimal constrained mixed expected primary payoff.
- `shadow_cost_mixed::Union{Nothing, D}` — `naive_value - mixed_value ≥ 0` (exact when rational).
- `pure_action::Union{Nothing, Symbol}` — best single action satisfying all guardrails.
- `pure_value::Union{Nothing, T}` — expected primary payoff of `pure_action`.
- `shadow_cost_pure::Union{Nothing, T}` — `naive_value - pure_value ≥ shadow_cost_mixed ≥ 0`.
- `dual_y0::Union{Nothing, D}` — optimal dual intercept `y₀` from [`guardrail_dual_model`](@ref).
- `dual_y::Vector{D}` — optimal dual shadow prices `y_k ≥ 0` per chance guardrail.
- `dual_w::Vector{D}` — optimal dual shadow prices `w_j ≥ 0` per expectation floor.
- `exact::Bool` — `true` when primal and dual solutions were verified in exact arithmetic.
"""
struct GuardrailAudit{T <: Real, P <: Real, D <: Real}
    actions::Vector{Symbol}
    naive_action::Symbol
    naive_value::T
    expected_primary::Vector{T}
    guardrail_names::Vector{Symbol}
    satisfaction::Matrix{P}
    expected_guardrails::Matrix{T}
    naive_violates::Vector{Symbol}
    naive_degrades_baseline::Vector{Symbol}
    guardrail_breach_detected::Bool
    baseline_erosion_detected::Bool
    divergence_class::Symbol
    coerced_detected::Bool
    feasible::Bool
    mixed_policy::Vector{D}
    mixed_value::Union{Nothing, D}
    shadow_cost_mixed::Union{Nothing, D}
    pure_action::Union{Nothing, Symbol}
    pure_value::Union{Nothing, T}
    shadow_cost_pure::Union{Nothing, T}
    dual_y0::Union{Nothing, D}
    dual_y::Vector{D}
    dual_w::Vector{D}
    exact::Bool
end

"""
    guardrail_audit(problem::DecisionProblem,
                    guardrails::AbstractVector{<:ChanceGuardrail};
                    baseline=problem.baseline, optimizer=nothing,
                    rounding_tol=(1e-8, 1e-10, 1e-12), atol=nothing) -> GuardrailAudit

Audit the unconstrained Bayes-optimal action of `problem` against probabilistic Safe
Minimum Standard `guardrails`, solving both [`constrained_policy_model`](@ref) and its
exact dual [`guardrail_dual_model`](@ref).

Returns a [`GuardrailAudit`](@ref) reporting naive guardrail breaches, coerced-resilience
detection, the optimal mixed chance-constrained policy, the optimal pure compliant action,
both mixed and pure **shadow costs** (`naive_value - constrained_value ≥ 0`), and the dual
marginal shadow prices `y_k ≥ 0`. Exact rational arithmetic is preserved end to end when
the inputs are rational and `optimizer === nothing` (Lean
`DecisionAnalysisProofs/Finite/Guardrails.lean`).
"""
function guardrail_audit(
        problem::DecisionProblem,
        guardrails::AbstractVector{<:ChanceGuardrail};
        baseline::Union{Nothing, Symbol, AbstractString} = problem.baseline,
        optimizer = nothing,
        rounding_tol = _ROUNDING_TOLS,
        atol::Union{Nothing, Real} = nothing
    )
    p = _validate_guardrails(problem, guardrails, :guardrail_audit)
    Q = _feasible_Q(problem)
    actions = feasible_actions(problem)
    na = length(actions)
    m = length(guardrails)

    eu_raw = Q * p
    T_val = eltype(eu_raw)
    for g in guardrails
        T_val = promote_type(T_val, eltype(g.payoff.Q), eltype(p), typeof(g.threshold))
        if g.min_expected !== nothing
            T_val = promote_type(T_val, typeof(g.min_expected))
        end
    end
    eu = T_val.(eu_raw)
    P_val = promote_type(eltype(p), mapreduce(g -> typeof(g.min_prob), promote_type, guardrails))

    naive_idx = argmax(eu)
    naive_action = actions[naive_idx]
    naive_value = eu[naive_idx]

    base_idx = nothing
    if baseline !== nothing
        bl = Symbol(baseline)
        base_idx = findfirst(==(bl), actions)
        base_idx === nothing &&
            throw(InvalidBaselineError(bl, actions))
    end

    sat_mat = Matrix{P_val}(undef, m, na)
    exp_mat = Matrix{T_val}(undef, m, na)
    gnames = Symbol[g.name for g in guardrails]

    tol_p = atol === nothing ? (_is_exact(P_val) ? zero(P_val) : P_val(1.0e-9)) : P_val(atol)
    tol_e = atol === nothing ? (_is_exact(T_val) ? zero(T_val) : T_val(1.0e-9)) : T_val(atol)

    chance_tuples = Tuple{PayoffTable, Real, Real}[]
    exp_tuples = Tuple{PayoffTable, Symbol, Real}[]
    naive_violates = Symbol[]
    naive_degrades_baseline = Symbol[]
    pure_ok = trues(na)

    for (k, g) in enumerate(guardrails)
        M = _feasible_rows(problem, g.payoff.Q)
        eg = T_val.(M * p)
        for a in 1:na
            exp_mat[k, a] = eg[a]
            acc = zero(P_val)
            for j in axes(M, 2)
                if M[a, j] >= g.threshold
                    acc += p[j]
                end
            end
            sat_mat[k, a] = acc
        end
        push!(chance_tuples, (g.payoff, g.threshold, g.min_prob))
        if g.min_expected !== nothing
            push!(exp_tuples, (g.payoff, :>=, g.min_expected))
        end

        breach = sat_mat[k, naive_idx] + tol_p < g.min_prob
        if g.min_expected !== nothing && exp_mat[k, naive_idx] + tol_e < g.min_expected
            breach = true
        end
        breach && push!(naive_violates, g.name)

        if base_idx !== nothing && exp_mat[k, naive_idx] + tol_e < exp_mat[k, base_idx]
            push!(naive_degrades_baseline, g.name)
        end

        for a in 1:na
            if sat_mat[k, a] + tol_p < g.min_prob
                pure_ok[a] = false
            end
            if g.min_expected !== nothing && exp_mat[k, a] + tol_e < g.min_expected
                pure_ok[a] = false
            end
        end
    end

    guardrail_breach = !isempty(naive_violates)
    baseline_erosion = !isempty(naive_degrades_baseline)
    divergence_class = if baseline_erosion
        :active_erosion
    elseif guardrail_breach
        :guardrail_shortfall
    else
        :aligned
    end
    coerced = guardrail_breach || baseline_erosion

    # Solve primal chance-constrained policy LP
    prog = constrained_policy_model(problem; constraints = exp_tuples, chance = chance_tuples)
    sol = solve_program(prog; optimizer, rounding_tol)
    D_val = _program_type(promote_type(T_val, P_val))

    feasible = sol.status === :optimal
    mixed_policy = D_val[]
    mixed_value = nothing
    shadow_cost_mixed = nothing
    dual_y0 = nothing
    dual_y = D_val[]
    dual_w = D_val[]
    is_exact = false

    if feasible
        μ_raw = sol.values.μ
        mixed_policy = D_val[D_val(x) for x in μ_raw]
        mv = zero(D_val)
        for a in 1:na
            mv += mixed_policy[a] * D_val(eu[a])
        end
        mixed_value = mv
        sc_m = D_val(naive_value) - mv
        shadow_cost_mixed = (!_is_exact(D_val) && sc_m < zero(D_val) && abs(sc_m) <= D_val(1.0e-9)) ?
            zero(D_val) : sc_m

        # Solve dual LP for exact shadow prices (y₀, y, w)
        dprog = guardrail_dual_model(problem, guardrails)
        dsol = solve_program(dprog; optimizer, rounding_tol)
        if dsol.status === :optimal
            dual_y0 = D_val(dsol.values.y0)
            dual_y = D_val[D_val(v) for v in dsol.values.y]
            dual_w = D_val[D_val(v) for v in dsol.values.w]
            is_exact = sol.exact && dsol.exact
        else
            is_exact = sol.exact
        end
    else
        is_exact = sol.exact
    end

    # Best pure feasible action
    pure_action = nothing
    pure_value = nothing
    shadow_cost_pure = nothing
    best_idx = 0
    for a in 1:na
        if pure_ok[a] && (best_idx == 0 || eu[a] > eu[best_idx])
            best_idx = a
        end
    end
    if best_idx != 0
        pure_action = actions[best_idx]
        pure_value = eu[best_idx]
        shadow_cost_pure = naive_value - eu[best_idx]
    end

    return GuardrailAudit{T_val, P_val, D_val}(
        actions,
        naive_action,
        naive_value,
        eu,
        gnames,
        sat_mat,
        exp_mat,
        naive_violates,
        naive_degrades_baseline,
        guardrail_breach,
        baseline_erosion,
        divergence_class,
        coerced,
        feasible,
        mixed_policy,
        mixed_value,
        shadow_cost_mixed,
        pure_action,
        pure_value,
        shadow_cost_pure,
        dual_y0,
        dual_y,
        dual_w,
        is_exact
    )
end

"""
    shadow_cost_curve(problem::DecisionProblem,
                      guardrails::AbstractVector{<:ChanceGuardrail},
                      confidences::AbstractVector{<:Real};
                      optimizer=nothing, rounding_tol=(1e-8, 1e-10, 1e-12))

Sweep a shared guardrail confidence level `c ∈ confidences ⊆ [0, 1]` across `guardrails`
and evaluate [`guardrail_audit`](@ref) at each level.

Returns a vector of named tuples `(; min_prob, feasible, mixed_value, shadow_cost_mixed,
pure_value, shadow_cost_pure, pure_action, dual_y)`.

By LP monotonicity (Lean `shadowCost_monotone_in_confidence` and
`pure_shadowCost_ge_mixed_shadowCost`), whenever feasible:

    0 ≤ shadow_cost_mixed(c₁) ≤ shadow_cost_mixed(c₂)   for c₁ ≤ c₂,
    shadow_cost_mixed(c) ≤ shadow_cost_pure(c).
"""
function shadow_cost_curve(
        problem::DecisionProblem,
        guardrails::AbstractVector{<:ChanceGuardrail},
        confidences::AbstractVector{<:Real};
        optimizer = nothing,
        rounding_tol = _ROUNDING_TOLS
    )
    _validate_guardrails(problem, guardrails, :shadow_cost_curve)
    isempty(confidences) &&
        throw(ArgumentError("confidences cannot be empty"))
    results = map(confidences) do c
        (isfinite(c) && 0 <= c <= 1) ||
            throw(ArgumentError("confidence level must lie in [0, 1], got $c"))
        scaled = [
            ChanceGuardrail(
                g.name, g.payoff, g.threshold, c; min_expected = g.min_expected
            ) for g in guardrails
        ]
        aud = guardrail_audit(problem, scaled; optimizer, rounding_tol)
        return (;
            min_prob = c,
            feasible = aud.feasible,
            mixed_value = aud.mixed_value,
            shadow_cost_mixed = aud.shadow_cost_mixed,
            pure_value = aud.pure_value,
            shadow_cost_pure = aud.shadow_cost_pure,
            pure_action = aud.pure_action,
            dual_y = aud.dual_y,
        )
    end
    return results
end

"""
    proxy_monitor_bound(proxy::Experiment, reference::Experiment,
                        payoff::Union{PayoffTable, DecisionProblem};
                        optimizer=nothing, rounding_tol=(1e-8, 1e-10, 1e-12))

Audit how much decision-making value can be lost by relying on a noisy `proxy` monitoring
channel instead of a `reference` stress-test or diagnostic experiment when evaluating
`payoff` (e.g., a latent resilience or side-effect payoff table).

Returns `(; deficiency, is_garbling, within_state_range, value_gap_bound)`:
- `deficiency`: Le Cam deficiency `δ(proxy, reference)` (`deficiency(proxy, reference)`),
- `is_garbling`: `true` iff `proxy` is an exact Blackwell garbling of `reference`
  (`is_garbling(proxy, reference)`),
- `within_state_range`: `largest_regret(payoff)`, the sharpest within-state spread `B`,
- `value_gap_bound`: `within_state_range * deficiency`, bounding
  `evsi(reference) - evsi(proxy)` uniformly over all priors (Lean
  `IsDeficientWithin.evsi_le`, `proxy_monitor_deficiency_gap_bound`).
"""
function proxy_monitor_bound(
        proxy::Experiment,
        reference::Experiment,
        payoff::Union{PayoffTable, DecisionProblem};
        optimizer = nothing,
        rounding_tol = _ROUNDING_TOLS
    )
    _check_same_states(proxy, reference)
    δ = deficiency(proxy, reference; optimizer, rounding_tol)
    garb = is_garbling(proxy, reference; optimizer, rounding_tol)
    B = largest_regret(payoff)
    bound = deficiency_value_bound(payoff, δ)
    return (;
        deficiency = δ,
        is_garbling = garb,
        within_state_range = B,
        value_gap_bound = bound,
    )
end

# Guardrailed value of information
# --------------------------------

function _guardrailed_value_for_prior(
        problem::DecisionProblem,
        guardrails::AbstractVector{<:ChanceGuardrail},
        p::AbstractVector{<:Real};
        mixed::Bool,
        optimizer,
        rounding_tol,
        atol::Union{Nothing, Real},
        context::AbstractString
    )
    Q = _feasible_Q(problem)
    na = size(Q, 1)
    eu_raw = Q * p
    T_val = eltype(eu_raw)
    for g in guardrails
        T_val = promote_type(T_val, eltype(g.payoff.Q), eltype(p), typeof(g.threshold))
        if g.min_expected !== nothing
            T_val = promote_type(T_val, typeof(g.min_expected))
        end
    end
    eu = T_val.(eu_raw)
    P_val = promote_type(
        eltype(p), mapreduce(g -> typeof(g.min_prob), promote_type, guardrails)
    )

    if !mixed
        tol_p = atol === nothing ? (_is_exact(P_val) ? zero(P_val) : P_val(1.0e-9)) :
            P_val(atol)
        tol_e = atol === nothing ? (_is_exact(T_val) ? zero(T_val) : T_val(1.0e-9)) :
            T_val(atol)
        pure_ok = trues(na)
        for g in guardrails
            M = _feasible_rows(problem, g.payoff.Q)
            eg = g.min_expected === nothing ? nothing : T_val.(M * p)
            for a in 1:na
                pure_ok[a] || continue
                acc = zero(P_val)
                for j in axes(M, 2)
                    if M[a, j] >= g.threshold
                        acc += p[j]
                    end
                end
                if acc + tol_p < g.min_prob
                    pure_ok[a] = false
                elseif eg !== nothing && eg[a] + tol_e < g.min_expected
                    pure_ok[a] = false
                end
            end
        end
        best_idx = 0
        for a in 1:na
            if pure_ok[a] && (best_idx == 0 || eu[a] > eu[best_idx])
                best_idx = a
            end
        end
        best_idx == 0 &&
            throw(NoFeasibleActionError("no pure action satisfies all guardrails $context"))
        return eu[best_idx]
    end

    chance_tuples = Tuple{PayoffTable, Real, Real}[
        (g.payoff, g.threshold, g.min_prob) for g in guardrails
    ]
    exp_tuples = Tuple{PayoffTable, Symbol, Real}[
        (g.payoff, :>=, g.min_expected) for g in guardrails if g.min_expected !== nothing
    ]
    sub = DecisionProblem(
        problem.payoff, FiniteBelief(problem.payoff.states, p),
        problem.feasible, problem.baseline
    )
    prog = constrained_policy_model(sub; constraints = exp_tuples, chance = chance_tuples)
    sol = solve_program(prog; optimizer, rounding_tol)
    sol.status === :infeasible &&
        throw(NoFeasibleActionError("no mixed policy satisfies all guardrails $context"))
    sol.status === :optimal || throw(LinearProgramError(:guardrailed_value, sol.status))
    exact_input = _is_exact(promote_type(T_val, P_val))
    exact_input && !sol.exact &&
        throw(
        ExactVerificationError(
            :guardrailed_value,
            "the rounded solution of the floating-point optimiser is not " *
                "certified optimal"
        )
    )
    D_val = _program_type(promote_type(T_val, P_val))
    μ = sol.values.μ
    mv = zero(D_val)
    for a in 1:na
        mv += D_val(μ[a]) * D_val(eu[a])
    end
    return mv
end

function _is_sure_guardrails(guardrails::AbstractVector{<:ChanceGuardrail})
    return all(g -> isone(g.min_prob) && g.min_expected === nothing, guardrails)
end

"""
    guardrailed_value(problem::DecisionProblem,
                      guardrails::AbstractVector{<:ChanceGuardrail};
                      mixed=true, optimizer=nothing,
                      rounding_tol=(1e-8, 1e-10, 1e-12), atol=nothing)

The optimal expected observable utility of `problem` subject to every
[`ChanceGuardrail`](@ref) in `guardrails` under the problem's single prior.

- `mixed = true` (default): optimises over randomised (mixed) policies `μ ∈ Δ(A)` via
  [`constrained_policy_model`](@ref), preserving exact `Rational{BigInt}` arithmetic when
  inputs are rational and `optimizer === nothing`.
- `mixed = false`: optimises over pure compliant feasible actions only.

Throws [`NoFeasibleActionError`](@ref) if no compliant policy (or pure action) exists.
"""
function guardrailed_value(
        problem::DecisionProblem,
        guardrails::AbstractVector{<:ChanceGuardrail};
        mixed::Bool = true,
        optimizer = nothing,
        rounding_tol = _ROUNDING_TOLS,
        atol::Union{Nothing, Real} = nothing
    )
    p = _validate_guardrails(problem, guardrails, :guardrailed_value)
    return _guardrailed_value_for_prior(
        problem, guardrails, p;
        mixed, optimizer, rounding_tol, atol,
        context = "under the belief"
    )
end

"""
    guardrailed_evpi(problem::DecisionProblem,
                     guardrails::AbstractVector{<:ChanceGuardrail};
                     mixed=true, optimizer=nothing,
                     rounding_tol=(1e-8, 1e-10, 1e-12), atol=nothing)

The expected value of perfect information under posterior-chance-constrained
[`ChanceGuardrail`](@ref)s:

    guardrailed_evpi = Σ_{θ : p(θ) > 0} p(θ) · V_guard(δ_θ) − V_guard(p),

where `V_guard(δ_θ)` is [`guardrailed_value`](@ref) under the point posterior `δ_θ` at
state `θ`.

Throws [`NoFeasibleActionError`](@ref) if the prior problem or any state `θ` with
`p(θ) > 0` admits no compliant policy. When every guardrail is a sure constraint
(`min_prob == 1` and `min_expected === nothing`) on a state-wise feasible problem,
`guardrailed_evpi ≥ 0` (Lean `guardrailed_evpi_nonneg`). For interior chance levels
`0 < min_prob < 1`, posterior-wise enforcement can be strictly stricter than ex-ante
pooling and the difference is returned as computed, never clamped (Lean
`expost_guardrailed_evpi_neg_witness`). Preserves exact rationals when inputs are exact
and `optimizer === nothing`.
"""
function guardrailed_evpi(
        problem::DecisionProblem,
        guardrails::AbstractVector{<:ChanceGuardrail};
        mixed::Bool = true,
        optimizer = nothing,
        rounding_tol = _ROUNDING_TOLS,
        atol::Union{Nothing, Real} = nothing
    )
    p = _validate_guardrails(problem, guardrails, :guardrailed_evpi)
    v0 = _guardrailed_value_for_prior(
        problem, guardrails, p;
        mixed, optimizer, rounding_tol, atol,
        context = "under the prior"
    )
    states = problem.payoff.states
    nθ = length(states)
    informed = zero(promote_type(typeof(v0), eltype(p)))
    for j in 1:nθ
        iszero(p[j]) && continue
        δ = Int[k == j ? 1 : 0 for k in 1:nθ]
        vj = _guardrailed_value_for_prior(
            problem, guardrails, δ;
            mixed, optimizer, rounding_tol, atol,
            context = "in state :$(states[j])"
        )
        informed += p[j] * vj
    end
    val = informed - v0
    if !_is_exact(typeof(val)) && _is_sure_guardrails(guardrails)
        scale = max(abs(informed), abs(v0), maximum(abs, _feasible_Q(problem)))
        return _clamp_nonneg_float(val, scale)
    end
    return val
end

function _conditional_cell_prior(
        p::AbstractVector{T}, cols::Vector{Int}, mass::T, nθ::Int
    ) where {T <: Real}
    P_cond = T <: Integer ? Rational{promote_type(Int, T)} : T
    p_cell = fill(zero(P_cond), nθ)
    for j in cols
        p_cell[j] = _div(p[j], mass)
    end
    return p_cell
end

"""
    guardrailed_evppi(problem::DecisionProblem, partition::AbstractVector,
                      guardrails::AbstractVector{<:ChanceGuardrail};
                      mixed=true, optimizer=nothing,
                      rounding_tol=(1e-8, 1e-10, 1e-12), atol=nothing)

The expected value of partial perfect information about `partition` under
posterior-chance-constrained [`ChanceGuardrail`](@ref)s:

    guardrailed_evppi = Σ_{C : P(C) > 0} P(C) · V_guard(p(· | C)) − V_guard(p),

where `p(· | C)` is the exact Bayes-conditioned belief on cell `C` of `partition`.
Throws [`NoFeasibleActionError`](@ref) if the prior or any positive-probability cell is
infeasible. Preserves exact rationals when inputs are exact and `optimizer === nothing`.
"""
function guardrailed_evppi(
        problem::DecisionProblem,
        partition::AbstractVector,
        guardrails::AbstractVector{<:ChanceGuardrail};
        mixed::Bool = true,
        optimizer = nothing,
        rounding_tol = _ROUNDING_TOLS,
        atol::Union{Nothing, Real} = nothing
    )
    p = _validate_guardrails(problem, guardrails, :guardrailed_evppi)
    nθ = length(problem.payoff.states)
    length(partition) == nθ ||
        throw(
        ArgumentError(
            "the partition has $(length(partition)) entries for the " *
                "$nθ states of the payoff table"
        )
    )
    v0 = _guardrailed_value_for_prior(
        problem, guardrails, p;
        mixed, optimizer, rounding_tol, atol,
        context = "under the prior"
    )
    cells = _cell_columns(partition)
    P_cond = eltype(p) <: Integer ? Rational{promote_type(Int, eltype(p))} : eltype(p)
    informed = zero(promote_type(typeof(v0), P_cond))
    for (ci, cols) in enumerate(cells)
        mass = sum(p[j] for j in cols; init = zero(eltype(p)))
        iszero(mass) && continue
        p_cell = _conditional_cell_prior(p, cols, mass, nθ)
        vc = _guardrailed_value_for_prior(
            problem, guardrails, p_cell;
            mixed, optimizer, rounding_tol, atol,
            context = "in partition cell $ci ($(partition[first(cols)]))"
        )
        informed += mass * vc
    end
    val = informed - v0
    if !_is_exact(typeof(val)) && _is_sure_guardrails(guardrails)
        scale = max(abs(informed), abs(v0), maximum(abs, _feasible_Q(problem)))
        return _clamp_nonneg_float(val, scale)
    end
    return val
end

"""
    guardrailed_evsi(problem::DecisionProblem, experiment::Experiment,
                     guardrails::AbstractVector{<:ChanceGuardrail};
                     mixed=true, optimizer=nothing,
                     rounding_tol=(1e-8, 1e-10, 1e-12), atol=nothing)

The expected value of sample information of `experiment` under
posterior-chance-constrained [`ChanceGuardrail`](@ref)s:

    guardrailed_evsi = Σ_{z : P(z) > 0} P(z) · V_guard(p(· | z)) − V_guard(p),

where `p(· | z)` is the exact Bayesian posterior from [`bayes_invert`](@ref). Signals of
probability zero contribute zero; throws [`NoFeasibleActionError`](@ref) if the prior or
any positive-probability signal posterior is infeasible.

For sure guardrails (`min_prob == 1`, `min_expected === nothing`) on a state-wise feasible
problem, `0 ≤ guardrailed_evsi ≤ guardrailed_evpi` (Lean `guardrailed_evsi_nonneg`,
`guardrailed_evsi_le_evpi`). Preserves exact rationals when inputs are exact and
`optimizer === nothing`.
"""
function guardrailed_evsi(
        problem::DecisionProblem,
        experiment::Experiment,
        guardrails::AbstractVector{<:ChanceGuardrail};
        mixed::Bool = true,
        optimizer = nothing,
        rounding_tol = _ROUNDING_TOLS,
        atol::Union{Nothing, Real} = nothing
    )
    p = _validate_guardrails(problem, guardrails, :guardrailed_evsi)
    _check_states(experiment, problem.payoff.states, "payoff table")
    v0 = _guardrailed_value_for_prior(
        problem, guardrails, p;
        mixed, optimizer, rounding_tol, atol,
        context = "under the prior"
    )
    inv = bayes_invert(FiniteBelief(problem.payoff.states, p), experiment)
    informed = zero(promote_type(typeof(v0), eltype(inv.marginal)))
    for z in eachindex(inv.marginal)
        pz = inv.marginal[z]
        iszero(pz) && continue
        post = inv.posteriors[z]
        post === nothing && continue
        vz = _guardrailed_value_for_prior(
            problem, guardrails, post.probabilities;
            mixed, optimizer, rounding_tol, atol,
            context = "after signal :$(experiment.signals[z])"
        )
        informed += pz * vz
    end
    val = informed - v0
    if !_is_exact(typeof(val)) && _is_sure_guardrails(guardrails)
        scale = max(abs(informed), abs(v0), maximum(abs, _feasible_Q(problem)))
        return _clamp_nonneg_float(val, scale; extra_tol = 1.0e-7)
    end
    return val
end

"""
    guardrailed_enbs(problem::DecisionProblem, experiment::Experiment,
                     guardrails::AbstractVector{<:ChanceGuardrail};
                     population=1, mixed=true, optimizer=nothing,
                     rounding_tol=(1e-8, 1e-10, 1e-12), atol=nothing)

The guardrailed expected net benefit of sampling:
`population · guardrailed_evsi(problem, experiment, guardrails; ...) − experiment.cost`.
Preserves exact rational arithmetic when inputs are exact and `optimizer === nothing`.
"""
function guardrailed_enbs(
        problem::DecisionProblem,
        experiment::Experiment,
        guardrails::AbstractVector{<:ChanceGuardrail};
        population::Real = 1,
        mixed::Bool = true,
        optimizer = nothing,
        rounding_tol = _ROUNDING_TOLS,
        atol::Union{Nothing, Real} = nothing
    )
    (isfinite(population) && population >= 0) ||
        throw(ArgumentError("the population must be nonnegative and finite, got $population"))
    return population * guardrailed_evsi(
        problem, experiment, guardrails;
        mixed, optimizer, rounding_tol, atol
    ) - experiment.cost
end
