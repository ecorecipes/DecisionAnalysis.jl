# Exact value of information on finite problems. The definitions below are a contract
# with the Lean development (theorem tier T); change neither side alone.
#
#   act-now value   V0        = max_a Σ_θ p(θ) Q[a, θ]
#   value(e)                  = Σ_z max_a Σ_θ p(θ) L[z, θ] Q[a, θ]      (joint form)
#   EVSI(e)                   = value(e) − V0
#   EVPI                      = Σ_θ p(θ) max_a Q[a, θ] − V0
#   EVPPI(partition)          = Σ_cells max_a Σ_{θ ∈ cell} p(θ) Q[a, θ] − V0
#
# `two_stage_value` is derived from these (the largest, over first stages, of the
# informed value of the problem restricted to that first stage) and has no Lean
# counterpart of its own.
#
# The joint form has no division, so a signal of probability zero contributes zero and
# needs no special case.

# Clamp tiny floating-point roundoff below zero on single-prior quantities that are
# theoretically nonnegative. Exact (Integer / Rational) values pass through untouched.
function _clamp_nonneg_float(val, scale; extra_tol = 0.0)
    _is_exact(typeof(val)) && return val
    if val isa AbstractFloat
        tol = max(64 * eps(typeof(val)), 1.0e-12, extra_tol) *
            max(one(val), abs(float(scale)))
        if (val < zero(val) && -tol <= val) || (iszero(val) && signbit(val))
            return zero(val)
        end
    end
    return val
end

# The rows of the feasible actions of a matrix with one row for each action: the
# matrix itself, uncopied, when every action is feasible. Callers only read it.
function _feasible_rows(problem::DecisionProblem, M::AbstractMatrix)
    return all(problem.feasible) ? M : M[problem.feasible, :]
end
_feasible_Q(problem::DecisionProblem) = _feasible_rows(problem, problem.payoff.Q)
# The gains of the feasible actions over the action in row `row`, state by state.
function _gains_over(problem::DecisionProblem, row::Integer)
    return _feasible_Q(problem) .- view(problem.payoff.Q, row:row, :)
end

"""
    act_now_value(problem::DecisionProblem)

The value of deciding now, with no further information: the largest expected utility,
`V0 = max_a Σ_θ p(θ) Q[a, θ]`, over the feasible actions. Needs a single prior
([`FiniteBelief`](@ref), [`SampleBelief`](@ref) or [`PointBelief`](@ref)).
"""
function act_now_value(problem::DecisionProblem)
    return maximum(_feasible_Q(problem) * _prior(problem, :act_now_value))
end

"""
    value_with_information(problem::DecisionProblem, experiment::Experiment)

The value of observing the signal of `experiment` and then choosing the best action
for it:

    value(e) = Σ_z max_a Σ_θ p(θ) L[z, θ] Q[a, θ].

This is the joint form: the posterior is never formed, nothing is divided by `P(z)`,
and a signal of probability zero contributes exactly zero. The cost of the experiment
is not subtracted (see [`enbs`](@ref)). Needs a single prior.
"""
function value_with_information(problem::DecisionProblem, experiment::Experiment)
    _check_states(experiment, problem.payoff.states, "payoff table")
    p = _prior(problem, :value_with_information)
    Q = _feasible_Q(problem)
    L = experiment.likelihood
    return sum(maximum(Q * (p .* view(L, z, :))) for z in axes(L, 1))
end

"""
    evsi(problem::DecisionProblem, experiment::Experiment)

The expected value of sample information: what observing the signal of `experiment`
before choosing is worth, gross of its cost,

    EVSI = value(e) − V0,

with `value(e)` from [`value_with_information`](@ref) and `V0` from
[`act_now_value`](@ref). What is learned is the signal of this experiment about the
states of this problem.

Under a single prior, `0 ≤ EVSI ≤ EVPI`, and a garbling of an experiment
([`garble`](@ref)) has an EVSI no larger than the original (Blackwell). Both
statements are for a single prior; under a credal set neither holds in general, and
[`robust_evsi`](@ref) can be negative.

```jldoctest
julia> p = DecisionProblem(PayoffTable([0 -100; -30 -30]), [3 // 5, 2 // 5]);

julia> evsi(p, Experiment([4//5 1//5; 1//5 4//5]))
44//5
```
"""
function evsi(problem::DecisionProblem, experiment::Experiment)
    informed = value_with_information(problem, experiment)
    v0 = act_now_value(problem)
    val = informed - v0
    _is_exact(typeof(val)) && return val
    scale = max(abs(informed), abs(v0), maximum(abs, _feasible_Q(problem)))
    return _clamp_nonneg_float(val, scale; extra_tol = 1.0e-7)
end

"""
    information_can_change_decision(problem::DecisionProblem, experiment::Experiment;
                                    atol=0, rtol) -> Bool

Whether observing the signal of `experiment` can change what is done: `true` exactly
when **no single action is optimal after every signal of positive probability**. When
it is `false`, one action is best whatever is observed, the experiment cannot change
the decision, and it is worth nothing.

This is equivalent to a positive value of sample information,

    information_can_change_decision(problem, e)  ⟺  evsi(problem, e) > 0,

for a single prior (theorem `evsi_eq_zero_iff` of the Lean development: EVSI is zero
exactly when one action maximises `Σ_θ p(θ) L[z, θ] Q[a, θ]` for every signal `z`).
The check does not compute the EVSI: it intersects, over the signals of positive
probability, the sets of actions that are optimal after each. Ties count: an action
that is only tied for best after some signal is still optimal after it.

Optimality after a signal is judged with the tie tolerance of [`decide`](@ref)
(`max(atol, rtol · max|score|)`; zero by default for exact problems, where the
equivalence is exact, and `rtol = sqrt(eps)` in floating point, where it holds up to
that tolerance). Needs a single prior.

```jldoctest
julia> p = DecisionProblem(PayoffTable([0 -100; -30 -30]), [3 // 5, 2 // 5]);

julia> information_can_change_decision(p, Experiment([4//5 1//5; 1//5 4//5]))
true

julia> information_can_change_decision(p, Experiment([1//2 1//2; 1//2 1//2]))
false
```
"""
function information_can_change_decision(
        problem::DecisionProblem, experiment::Experiment;
        atol::Real = 0,
        rtol::Union{Nothing, Real} = nothing
    )
    _check_states(experiment, problem.payoff.states, "payoff table")
    p = _prior(problem, :information_can_change_decision)
    Q = _feasible_Q(problem)
    L = experiment.likelihood
    rtol_eff = rtol === nothing ?
        _default_rtol(promote_type(eltype(Q), eltype(p), eltype(L))) : rtol
    always_best = trues(size(Q, 1))
    for z in axes(L, 1)
        joint = p .* view(L, z, :)
        iszero(sum(joint)) && continue
        scores = Q * joint
        best = _select(Optimize(), scores, :max, _tolerance(scores, atol, rtol_eff))
        always_best .&= [a in best for a in eachindex(scores)]
    end
    return !any(always_best)
end

"""
    evpi(problem::DecisionProblem)

The expected value of perfect information about the state:

    EVPI = Σ_θ p(θ) max_a Q[a, θ] − V0.

It is nonnegative, equals the smallest [`expected_regret`](@ref), and bounds the
[`evsi`](@ref) of every experiment on the same states. Needs a single prior; for a
[`CredalSet`](@ref) use [`robust_evpi`](@ref).

If the payoff table was built from a stochastic simulator with few replicates per
cell, every maximum is taken over noisy cells: the act-now value and the value with
perfect information are each biased upwards, and the chosen action is on average
worth less than its reported score. EVPI is the difference of the two, so the sign
of its bias is not determined in general. With exact payoffs and a sampled belief,
EVPI is biased downwards. This is a property of the table, not corrected here; see
[`VOIEstimate`](@ref) for the estimates of both biases.

```jldoctest
julia> evpi(DecisionProblem(PayoffTable([0 -100; -30 -30]), [3 // 5, 2 // 5]))
18//1
```
"""
function evpi(problem::DecisionProblem)
    p = _prior(problem, :evpi)
    Q = _feasible_Q(problem)
    best = [maximum(view(Q, :, j)) for j in axes(Q, 2)]
    informed = dot(p, best)
    v0 = maximum(Q * p)
    val = informed - v0
    _is_exact(typeof(val)) && return val
    scale = max(abs(informed), abs(v0), maximum(abs, Q))
    return _clamp_nonneg_float(val, scale)
end

# The columns of each cell of a partition of the states, cells in order of first
# appearance: one pass, where a `findall` for each cell would be quadratic.
function _cell_columns(partition::AbstractVector)
    place = Dict{eltype(partition), Int}()
    columns = Vector{Int}[]
    for (j, cell) in enumerate(partition)
        k = get!(place, cell) do
            push!(columns, Int[])
            return length(columns)
        end
        push!(columns[k], j)
    end
    return columns
end

"""
    evppi(problem::DecisionProblem, partition::AbstractVector)

The expected value of partial perfect information: the value of learning **which
cell of a partition** the state lies in, and nothing more. `partition` has one entry
per state of the payoff table, in order; states with equal entries are in the same
cell (for example the value of one focal parameter when the state is a tuple of
parameters).

    EVPPI = Σ_cells max_a Σ_{θ ∈ cell} p(θ) Q[a, θ] − V0.

The one-cell partition gives zero and the partition into single states gives
[`evpi`](@ref); refining a partition never lowers the value. Needs a single prior.

```jldoctest
julia> p = DecisionProblem(PayoffTable([0 -10 -60 -150; -20 -20 -25 -90]),
                           [1 // 2, 3 // 10, 3 // 20, 1 // 20]);

julia> evppi(p, [:mild, :mild, :severe, :severe])
33//4
```
"""
function evppi(problem::DecisionProblem, partition::AbstractVector)
    n = size(problem.payoff, 2)
    length(partition) == n ||
        throw(
        ArgumentError(
            "the partition has $(length(partition)) entries for the " *
                "$n states of the payoff table"
        )
    )
    p = _prior(problem, :evppi)
    Q = _feasible_Q(problem)
    informed = sum(
        cols -> maximum(view(Q, :, cols) * view(p, cols)),
        _cell_columns(partition)
    )
    v0 = maximum(Q * p)
    val = informed - v0
    _is_exact(typeof(val)) && return val
    scale = max(abs(informed), abs(v0), maximum(abs, Q))
    return _clamp_nonneg_float(val, scale)
end

"""
    hypothesis_partition(states, hypothesis)
    hypothesis_partition(problem::DecisionProblem, hypothesis)

The two-cell partition that a perfect test of one hypothesis reveals: the state
`hypothesis` on its own, and every other state together (labelled `:other`). Passed to
[`evppi`](@ref) it gives the value of confirming or refuting that hypothesis, with the
weights of the remaining states kept in proportion when it is refuted. This is the
quantity that Runge, Converse and Lyons (2011) and Eze et al. (2023) call "EVPXI" for
a hypothesis; it is an EVPPI over a particular partition, not a new definition, and it
is not the value of learning one parameter of a state that is a tuple of parameters.

```jldoctest
julia> p = DecisionProblem(PayoffTable([4 0 0; 1 2 3]), [1 // 2, 1 // 4, 1 // 4]);

julia> hypothesis_partition(p, :s1)
3-element Vector{Symbol}:
 :s1
 :other
 :other

julia> evppi(p, hypothesis_partition(p, :s1)), evpi(p)
(5//4, 5//4)
```
"""
function hypothesis_partition(states::AbstractVector, hypothesis)
    labels = _labels(states)
    h = Symbol(hypothesis)
    h in labels ||
        throw(ArgumentError("the hypothesis $(repr(h)) is not one of the states $labels"))
    h === :other &&
        throw(
        ArgumentError(
            "a state named :other cannot be the hypothesis, because " *
                ":other labels the cell of the remaining states"
        )
    )
    return Symbol[s === h ? h : :other for s in labels]
end
function hypothesis_partition(problem::DecisionProblem, hypothesis)
    return hypothesis_partition(problem.payoff.states, hypothesis)
end

"""
    two_stage_value(problem::DecisionProblem, first_stage::AbstractVector;
                    partition=nothing)

The value of a two-stage (adaptive) policy in which a first-stage action is chosen on
the prior, the cell of `partition` that holds the state is then learned, and the
second-stage action is chosen knowing it.

The actions of `problem` are the complete two-stage courses of action, and
`first_stage` has one entry per action of the payoff table, in order, naming its
first-stage component; actions with equal entries share a first stage. With `G` the
set of first stages,

    value = max_{g ∈ G} Σ_cells max_{a : first_stage[a] = g} Σ_{θ ∈ cell} p(θ) Q[a, θ].

`partition` is as in [`evppi`](@ref); the default is the partition into single states
(the state is learned exactly after the first stage). The result is a named tuple:
`value`; `first_stages` and `values`, the value of committing to each first stage;
`chosen`, every first stage that attains `value`, in order of appearance; `act_now`,
the value `V0` of the best single course of action that ignores what is learned
(the best fixed strategy when every fixed strategy is among the actions); and `gain`,
`value − act_now`. Infeasible actions are left out.

Always `act_now ≤ value ≤ act_now + EVPPI(partition)`: learning after the first stage
cannot beat learning before it. The share `gain / evppi(problem, partition)` is the
part of the value of information that the adaptive policy recovers. This is derived
from the definitions at the top of `src/voi.jl` (it is the largest, over first stages,
of the informed value of the problem restricted to that first stage). Needs a single
prior.

```jldoctest
julia> Q = [-4 -9; -5 -6; -8 -3; -8 -7];   # courses: (a,a), (a,b), (b,b), (b,a)

julia> p = DecisionProblem(PayoffTable([:aa, :ab, :bb, :ba], [:s1, :s2], Q), [1 // 2, 1 // 2]);

julia> r = two_stage_value(p, [:a, :a, :b, :b]);

julia> r.value, r.chosen, r.act_now, r.gain
(-5//1, [:a], -11//2, 1//2)
```
"""
function two_stage_value(
        problem::DecisionProblem, first_stage::AbstractVector;
        partition::Union{Nothing, AbstractVector} = nothing
    )
    m, n = size(problem.payoff)
    length(first_stage) == m ||
        throw(
        ArgumentError(
            "first_stage has $(length(first_stage)) entries for the " *
                "$m actions of the payoff table"
        )
    )
    cells = partition === nothing ? collect(1:n) : partition
    length(cells) == n ||
        throw(
        ArgumentError(
            "the partition has $(length(cells)) entries for the " *
                "$n states of the payoff table"
        )
    )
    p = _prior(problem, :two_stage_value)
    Q = problem.payoff.Q
    stages = unique(first_stage[problem.feasible])
    columns = _cell_columns(cells)
    values = map(stages) do g
        rows = findall(i -> problem.feasible[i] && isequal(first_stage[i], g), 1:m)
        return sum(maximum(view(Q, rows, cols) * view(p, cols)) for cols in columns)
    end
    value = maximum(values)
    tol = _tolerance(values, 0, _default_rtol(eltype(values)))
    act_now = maximum(_feasible_Q(problem) * p)
    raw_gain = value - act_now
    gain = _is_exact(typeof(raw_gain)) ? raw_gain :
        _clamp_nonneg_float(
            raw_gain,
            max(
                abs(value), abs(act_now),
                maximum(abs, _feasible_Q(problem))
            )
        )
    return (;
        value, first_stages = stages, values,
        chosen = stages[values .>= value - tol], act_now, gain,
    )
end

# Helper to parse an implementation probability distribution over feasible actions.
function _implementation_weights(problem::DecisionProblem, impl, what::AbstractString)
    actions = feasible_actions(problem)
    na = length(actions)
    w = if impl isa AbstractVector{<:Real}
        length(impl) == na ||
            throw(ArgumentError("$what has $(length(impl)) entries for $na feasible actions"))
        collect(impl)
    else
        pairs_list = _named_items(impl, Real, what)
        lookup = Dict(pairs_list)
        for a in keys(lookup)
            a in actions ||
                throw(ArgumentError("$what names $a, which is not a feasible action ($actions)"))
        end
        T = promote_type(Int, (typeof(v) for v in values(lookup))...)
        [get(lookup, a, zero(T)) for a in actions]
    end
    all(v -> isfinite(v) && v >= 0, w) ||
        throw(ArgumentError("$what probabilities must be finite and nonnegative"))
    s = sum(w)
    s > 0 || throw(ArgumentError("$what probabilities must have positive sum"))
    return [_div(v, s) for v in w]
end

"""
    evim(problem::DecisionProblem; implementation, target=nothing) -> NamedTuple
    evim(problem::DecisionProblem, experiment::Experiment; implementation) -> NamedTuple

The **expected value of implementation** (Fenwick, Claxton and Sculpher 2008, *Health
Economics* 17:741): how much expected utility is gained by moving from current imperfect
adoption `implementation` (probabilities across feasible actions, as a vector or
`action => probability` collection) to either:

- **perfect implementation** (`target = nothing`, default): always taking the optimal
  act-now action, `EVPIM = V₀ − Σ_a π_a E[Q_a] ≥ 0`;
- **specific implementation** (`target = π′`): moving to adoption profile `π′`,
  `EVSIM = Σ_a (π′_a − π_a) E[Q_a]`;
- **information plus perfect implementation** (with `experiment::Experiment`):
  `value_with_information(problem, experiment) − Σ_a π_a E[Q_a] = EVSI + EVPIM`
  (Lean `evpim_nonneg`, `evsim_le_evpim`, `evim_with_experiment_eq_add`).

Exact in, exact out on rationals (Lean `evmiEnsemble_nonneg`, `evmiEnsemble_eq_zero_iff`,
`evmiPair_nonneg`, `evmiPair_eq_zero_iff`). Needs a single prior.
"""
function evim(problem::DecisionProblem; implementation, target = nothing)
    p = _prior(problem, :evim)
    eu = _feasible_Q(problem) * p
    π0 = _implementation_weights(problem, implementation, "implementation")
    current_value = dot(π0, eu)
    if target === nothing
        opt_value = maximum(eu)
        raw = opt_value - current_value
        val = _is_exact(typeof(raw)) ? raw :
            _clamp_nonneg_float(raw, max(abs(opt_value), abs(current_value)))
        return (;
            value = val, current_value, target_value = opt_value,
            implementation = π0,
        )
    end
    π1 = _implementation_weights(problem, target, "target")
    target_value = dot(π1, eu)
    return (;
        value = target_value - current_value, current_value, target_value,
        implementation = π0, target = π1,
    )
end
function evim(problem::DecisionProblem, experiment::Experiment; implementation)
    base = evim(problem; implementation)
    evsi_val = evsi(problem, experiment)
    return (;
        value = base.value + evsi_val, evim = base.value, evsi = evsi_val,
        current_value = base.current_value,
        informed_value = base.target_value + evsi_val,
        implementation = base.implementation,
    )
end

"""
    evmi(problems, weights=nothing) -> NamedTuple
    evmi(approximate::DecisionProblem, truth::DecisionProblem) -> NamedTuple

The **expected value of model improvement** (structural uncertainty):

- Given a collection `problems` of rival [`DecisionProblem`](@ref)s sharing the same
  feasible actions (each with a single prior) and model `weights` (equal when `nothing`,
  normalised), computes the value of learning which structural model is true:
  `EVMI = Σ_m w_m max_a E_m[Q_a] − max_a Σ_m w_m E_m[Q_a] ≥ 0`.
  Returns `(; value, act_now_value, informed_value, model_values, chosen_without,
  chosen_per_model, weights)`.
- Given two problems `(approximate, truth)` over the same feasible actions, computes the
  value of replacing the approximate model by `truth`, evaluated under `truth`:
  `max_a E_truth[Q_a] − E_truth[Q_{a_approx}] ≥ 0` (worst-case tie over `a_approx`
  reported alongside the first-choice evaluation).

Exact in, exact out on rationals (Lean `evmiEnsemble_nonneg`, `evmiEnsemble_eq_zero_iff`,
`evmiPair_nonneg`, `evmiPair_eq_zero_iff`).
"""
function evmi(
        problems::AbstractVector{<:DecisionProblem},
        weights::Union{Nothing, AbstractVector{<:Real}} = nothing
    )
    isempty(problems) && throw(ArgumentError("evmi needs at least one model problem"))
    actions = feasible_actions(first(problems))
    for pr in problems
        feasible_actions(pr) == actions ||
            throw(
            LabelMismatchError(
                "feasible actions of rival models", actions,
                feasible_actions(pr)
            )
        )
    end
    K = length(problems)
    w = weights === nothing ? fill(1 // K, K) : _normalise_weights(collect(weights))
    length(w) == K ||
        throw(ArgumentError("$(length(w)) weights for $K model problems"))
    E_cols = [aggregate(Expectation(), pr) for pr in problems]
    E = reduce(hcat, E_cols)
    avg = E * w
    tol_avg = _tolerance(avg, 0, _default_rtol(eltype(avg)))
    v_avg = maximum(avg)
    chosen_without = actions[findall(>=(v_avg - tol_avg), avg)]
    model_vals = [maximum(c) for c in E_cols]
    chosen_per_model = [
        begin
            t = _tolerance(c, 0, _default_rtol(eltype(c)))
            actions[findall(>=(maximum(c) - t), c)]
        end
            for c in E_cols
    ]
    v_informed = dot(w, model_vals)
    raw = v_informed - v_avg
    val = _is_exact(typeof(raw)) ? raw :
        _clamp_nonneg_float(raw, max(abs(v_informed), abs(v_avg), maximum(abs, E)))
    return (;
        value = val, act_now_value = v_avg, informed_value = v_informed,
        model_values = model_vals, chosen_without, chosen_per_model, weights = w,
    )
end
function evmi(approximate::DecisionProblem, truth::DecisionProblem)
    actions = feasible_actions(approximate)
    actions == feasible_actions(truth) ||
        throw(
        LabelMismatchError(
            "feasible actions of approximate and truth problems",
            actions, feasible_actions(truth)
        )
    )
    eu_approx = aggregate(Expectation(), approximate)
    eu_truth = aggregate(Expectation(), truth)
    t_a = _tolerance(eu_approx, 0, _default_rtol(eltype(eu_approx)))
    t_t = _tolerance(eu_truth, 0, _default_rtol(eltype(eu_truth)))
    a_approx = findfirst(>=(maximum(eu_approx) - t_a), eu_approx)
    best_truth = maximum(eu_truth)
    chosen_truth = actions[findall(>=(best_truth - t_t), eu_truth)]
    raw = best_truth - eu_truth[a_approx]
    val = _is_exact(typeof(raw)) ? raw :
        _clamp_nonneg_float(raw, max(abs(best_truth), abs(eu_truth[a_approx])))
    return (;
        value = val,
        approximate_action = actions[a_approx], truth_actions = chosen_truth,
        value_under_approximate_choice = eu_truth[a_approx], optimal_value = best_truth,
    )
end

"""
    enbs(problem::DecisionProblem, experiment::Experiment; population=1)

The expected net benefit of sampling: `population · EVSI − cost`, where `cost` is the
cost of the experiment and `population` scales the per-decision value to the number
of decisions the information serves.

This is meaningful **only for additive payoffs**: the payoff must be in the same
units as the cost, and paying the cost must shift every payoff by the same amount
whatever the action and state. When utility is not additive in the cost (a
risk-averse utility of wealth, for example) the cost belongs in the outcome, as part
of each payoff of a larger problem that has "run the experiment" among its actions,
and this function does not apply.
"""
function enbs(problem::DecisionProblem, experiment::Experiment; population::Real = 1)
    population >= 0 ||
        throw(ArgumentError("the population must be nonnegative, got $population"))
    return population * evsi(problem, experiment) - experiment.cost
end

# Robust value of information
# ---------------------------

"""
    RobustVOI

The value of information under a [`CredalSet`](@ref), as returned by
[`robust_evpi`](@ref) and [`robust_evsi`](@ref). Two different objects are kept
apart. Fields:

- `quantity`: `:evpi` or `:evsi`.
- `rule`: the rule under which the rule-specific value is computed.
- `act_now`: the rule's value of deciding now.
- `informed`: the rule's value of the strategy that waits for the information.
- `value`: `informed − act_now`, the **rule-specific** value. It may be negative and
  is returned as computed, never clamped.
- `members`: the single-prior value ([`evpi`](@ref) or [`evsi`](@ref)) at each
  generating point of the credal set, in order.
- `lower`, `upper`: the **envelope** of the single-prior EVPI over the whole credal
  set. For `:evsi` both are `nothing`: EVSI is neither convex nor concave in the
  prior, so neither end of its envelope is found at a generating point, and
  version 0.1 does not compute it.
- `upper_prior`: a prior in the credal set **at which the upper EVPI is attained**:
  the probabilities of the states, in the order of the payoff table, of the mixture
  of the generating points found by the programme of
  [`evpi_envelope_model`](@ref), so that `evpi` under it equals `upper`. It is the
  belief in the set under which learning the state is worth most, and it is often an
  interior prior, not a generating point. It need not be unique. `nothing` for
  `:evsi`.
"""
struct RobustVOI{R <: AbstractRule, T, E, P}
    quantity::Symbol
    rule::R
    act_now::T
    informed::T
    value::T
    members::Vector{T}
    lower::E
    upper::E
    upper_prior::P
end

# The parts of a rule that a rule-specific robust value can use.
function _prior_rule(rule::AbstractRule, operation::Symbol)
    ok = rule isa DecisionRule && rule.selector isa Optimize &&
        rule.metric.transform isa IdentityTransform &&
        rule.metric.scenarios === nothing &&
        rule.metric.summary isa
        Union{Expectation, LowerExpectation, UpperExpectation, AlphaMaxmin}
    ok ||
        throw(
        ArgumentError(
            "$operation needs a rule that maximises an aggregate of " *
                "utilities over priors, such as GammaMaximin() or " *
                "DecisionRule(AlphaMaxmin(α)); got $(_rule_name(rule))"
        )
    )
    return rule.metric.summary
end

function _credal_view(problem::DecisionProblem, operation::Symbol)
    v = _view(problem)
    v.priors === nothing &&
        throw(
        BeliefFormError(
            operation, v.form,
            "a scenario set carries no probabilities; supply a " *
                "CredalSet"
        )
    )
    v.form === :PointBelief && return _View(
        _feasible_Q(problem),
        [_prior(problem, operation)], v.form
    )
    return v
end

# Largest single-prior EVPI over the convex hull of the priors, by the programme of
# `evpi_envelope_model`, with the weights on the generating points that attain it.
function _evpi_upper(
        E::AbstractMatrix, perfect::AbstractVector; optimizer = nothing,
        rounding_tol = _ROUNDING_TOLS
    )
    T = promote_type(eltype(E), eltype(perfect))
    sol = solve_program(_evpi_envelope_program(E, perfect); optimizer, rounding_tol)
    sol.status === :optimal || throw(LinearProgramError(:evpi_envelope, sol.status))
    _is_exact(T) && !sol.exact &&
        throw(
        ExactVerificationError(
            :evpi_envelope,
            "the rounded solution of the floating-point " *
                "optimiser is not certified optimal"
        )
    )
    return _from_big(T, sol.objective), sol.values.λ
end

"""
    robust_evpi(problem::DecisionProblem; rule=GammaMaximin(), optimizer=nothing,
                rounding_tol=(1e-8, 1e-10, 1e-12)) -> RobustVOI

The value of perfect information when the belief is a [`CredalSet`](@ref). Two
objects are returned in one [`RobustVOI`](@ref), because a single "robust EVPI"
conflates them.

**The rule-specific value.** `rule` must maximise an aggregate over priors
([`GammaMaximin`](@ref), `DecisionRule(UpperExpectation())` or
`DecisionRule(AlphaMaxmin(α))`). Acting now is worth the rule's best score. With
perfect information the best payoff `max_a Q[a, θ]` is obtained in each state, and
that state-contingent payoff is aggregated over the priors in the same way. `value`
is the difference.

**The envelope.** `lower` and `upper` are the smallest and largest single-prior
[`evpi`](@ref) over the whole set. EVPI is concave in the prior, so the smallest is
attained at a generating point (`lower == minimum(members)`), while the largest may
lie at an interior prior and is found by the linear programme of
[`evpi_envelope_model`](@ref) (`upper ≥ maximum(members)`); `upper_prior` is a prior
of the set at which it is attained. `optimizer` and
`rounding_tol` are passed to [`solve_program`](@ref); with a floating-point
optimiser on an exact problem the optimum must be certified exactly, or
[`ExactVerificationError`](@ref) is thrown.

A [`FiniteBelief`](@ref) is treated as a one-point credal set; every number then
equals [`evpi`](@ref).
"""
function robust_evpi(
        problem::DecisionProblem; rule::AbstractRule = GammaMaximin(),
        optimizer = nothing, rounding_tol = _ROUNDING_TOLS
    )
    agg = _prior_rule(rule, :robust_evpi)
    v = _credal_view(problem, :robust_evpi)
    Q = v.Q
    best = [maximum(view(Q, :, j)) for j in axes(Q, 2)]
    act_now = maximum(_aggregate(agg, Q, v))
    informed = only(_aggregate(agg, permutedims(best), v))
    E = _expectations(Q, v.priors)
    perfect = [dot(q, best) for q in v.priors]
    max_Q = maximum(abs, Q)
    members = [
        begin
            ek = maximum(view(E, :, k))
            raw = perfect[k] - ek
            _is_exact(typeof(raw)) ? raw :
                _clamp_nonneg_float(raw, max(abs(perfect[k]), abs(ek), max_Q))
        end
            for k in eachindex(perfect)
    ]
    act_now, informed, least = promote(act_now, informed, minimum(members))
    most, λ = _evpi_upper(E, perfect; optimizer, rounding_tol)
    lower, upper = promote(least, most)
    P = eltype(first(v.priors))
    upper_prior = [
        _from_big(P, sum(λ[k] * v.priors[k][j] for k in eachindex(λ)))
            for j in axes(Q, 2)
    ]
    return RobustVOI(
        :evpi, rule, act_now, informed, informed - act_now,
        collect(typeof(least), members), lower, upper, upper_prior
    )
end

"""
    robust_evsi(problem::DecisionProblem, experiment::Experiment;
                rule=GammaMaximin()) -> RobustVOI

The value of an experiment when the belief is a [`CredalSet`](@ref), under a rule
that maximises an aggregate over priors (as for [`robust_evpi`](@ref)).

The decision-maker updates every prior in the set by Bayes' rule on the signal
(priors that give the signal probability zero drop out), applies `rule` to the
posterior set, and takes its [`first_choice`](@ref). That fixes a strategy, one
action per signal. `informed` is the rule's value of that strategy evaluated before
the signal is seen, by aggregating its expected payoff over the prior set; `act_now`
is the rule's best score without the signal; `value` is the difference.

**`value` can be negative**, and is returned as computed. Updating a set of priors
can widen it (dilation), the posterior choices need not form the strategy the rule
would have picked in advance, and so the signal can be worth less than nothing to
this decision-maker. Blackwell monotonicity is a statement about single priors.

`members` holds the single-prior [`evsi`](@ref) at each generating point. `lower` and
`upper` are `nothing`; see [`RobustVOI`](@ref).
"""
function robust_evsi(
        problem::DecisionProblem, experiment::Experiment;
        rule::AbstractRule = GammaMaximin()
    )
    agg = _prior_rule(rule, :robust_evsi)
    _check_states(experiment, problem.payoff.states, "payoff table")
    v = _credal_view(problem, :robust_evsi)
    Q, L = v.Q, experiment.likelihood
    scores = _aggregate(agg, Q, v)
    act_now = maximum(scores)
    # The state-contingent expected payoff of the strategy: w[θ] = Σ_z L[z, θ] Q[a_z, θ].
    w = zeros(promote_type(eltype(Q), eltype(L)), size(Q, 2))
    tol_type = promote_type(eltype(Q), eltype(L), eltype(first(v.priors)))
    for z in axes(L, 1)
        posteriors = [q .* view(L, z, :) for q in v.priors]
        posteriors = [q ./ sum(q) for q in posteriors if !iszero(sum(q))]
        # A signal that no prior allows contributes nothing whatever is chosen.
        isempty(posteriors) && continue
        s = _aggregate(agg, Q, _View(Q, posteriors, :CredalSet))
        a = first(
            _select(
                Optimize(), s, :max,
                _tolerance(s, 0, _default_rtol(tol_type))
            )
        )
        w .+= view(L, z, :) .* view(Q, a, :)
    end
    informed = only(_aggregate(agg, permutedims(w), v))
    E = _expectations(Q, v.priors)
    max_Q = maximum(abs, Q)
    members = [
        begin
            inf_k = sum(maximum(Q * (q .* view(L, z, :))) for z in axes(L, 1))
            ek = maximum(view(E, :, k))
            raw = inf_k - ek
            _is_exact(typeof(raw)) ? raw :
                _clamp_nonneg_float(
                    raw, max(abs(inf_k), abs(ek), max_Q);
                    extra_tol = 1.0e-7
                )
        end
            for (k, q) in enumerate(v.priors)
    ]
    act_now, informed, m = promote(act_now, informed, first(members))
    return RobustVOI(
        :evsi, rule, act_now, informed, informed - act_now,
        collect(typeof(m), members), nothing, nothing, nothing
    )
end

# Conjunctive multi-experiment VOI screening and budgeted portfolio selection
# ---------------------------------------------------------------------------

const _ConjunctivePairEntry{V, N} = NamedTuple{
    (:indices, :names, :evsi, :enbs, :synergy),
    Tuple{Tuple{Int, Int}, Tuple{Symbol, Symbol}, V, N, V},
}
const _ConjunctiveTripleEntry{V, N} = NamedTuple{
    (:indices, :names, :evsi, :enbs, :synergy),
    Tuple{Tuple{Int, Int, Int}, Tuple{Symbol, Symbol, Symbol}, V, N, V},
}

"""
    ConjunctiveVOIScreen{V, N}

Structured result of [`conjunctive_voi_screen`](@ref), screening single experiments,
pairs, and (when `max_order ≥ 3`) triples for conjunctive (superadditive) value of
information.

Fields:
- `names::Vector{Symbol}` — experiment names, in input order.
- `evpi::V` — exact [`evpi`](@ref) of the problem.
- `single_evsi::Vector{V}` — [`evsi`](@ref) of each individual experiment.
- `single_enbs::Vector{N}` — [`enbs`](@ref) of each individual experiment.
- `pairs` — vector of `(; indices, names, evsi, enbs, synergy)` entries for all
  `i < j`, where `synergy = evsi(eᵢ ⊗ eⱼ) − evsi(eᵢ) − evsi(eⱼ)`.
- `triples` — vector of `(; indices, names, evsi, enbs, synergy)` entries for all
  `i < j < k` when `max_order ≥ 3` (empty otherwise), where
  `synergy = evsi(eᵢ ⊗ eⱼ ⊗ eₖ) − evsi(eᵢ) − evsi(eⱼ) − evsi(eₖ)`.
- `superadditive_pairs::Vector{Tuple{Symbol, Symbol}}` — pairs with strictly positive
  synergy (`synergy > tol`).
- `max_synergy::V` — largest synergy found across all screened pairs and triples
  (`zero(V)` if none were screened).
- `hidden_conjunctive_value::Bool` — `true` when every individual experiment has
  vanishing EVSI (`maximum(single_evsi) ≤ tol`) yet at least one screened joint
  experiment has strictly positive EVSI (`> tol`).
"""
struct ConjunctiveVOIScreen{V <: Real, N <: Real}
    names::Vector{Symbol}
    evpi::V
    single_evsi::Vector{V}
    single_enbs::Vector{N}
    pairs::Vector{_ConjunctivePairEntry{V, N}}
    triples::Vector{_ConjunctiveTripleEntry{V, N}}
    superadditive_pairs::Vector{Tuple{Symbol, Symbol}}
    max_synergy::V
    hidden_conjunctive_value::Bool
end

function _experiment_names(
        experiments::AbstractVector{<:Experiment},
        names::Union{Nothing, AbstractVector}
    )
    m = length(experiments)
    if names === nothing
        return _default_labels("e", m)
    end
    labs = _labels(names)
    length(labs) == m ||
        throw(ArgumentError("$(length(labs)) names for $m experiments"))
    allunique(labs) ||
        throw(ArgumentError("experiment names must be distinct, got $labs"))
    return labs
end

"""
    conjunctive_voi_screen(problem::DecisionProblem,
                           experiments::AbstractVector{<:Experiment};
                           names=nothing, max_order=2, atol=nothing) -> ConjunctiveVOIScreen

Screen a collection of candidate `experiments` for **conjunctive (non-additive) value of
information** on a single-prior `problem`. Computes [`evpi`](@ref), every individual
[`evsi`](@ref) and [`enbs`](@ref), every pair `joint_experiment(eᵢ, eⱼ)` (when
`max_order ≥ 2`), and every triple (when `max_order ≥ 3`), together with exact synergy
`evsi(eᵢ ⊗ eⱼ) − evsi(eᵢ) − evsi(eⱼ)`.

When `hidden_conjunctive_value` is `true`, screening studies one at a time sees zero
value (`maximum(single_evsi) ≤ tol`), even though combining two or more experiments
unlocks strictly positive decision value (Lean `conjunctive_superadditivity_exists`).

Exact rational arithmetic is preserved for rational problems and experiments; `atol`
defaults to zero for exact types and `1e-12` for floating-point types.

```jldoctest
julia> pt = PayoffTable([:even, :odd], [:s00, :s01, :s10, :s11], [1 0 0 1; 0 1 1 0]);

julia> p = DecisionProblem(pt, [1 // 4, 1 // 4, 1 // 4, 1 // 4]);

julia> e1 = Experiment([1 1 0 0; 0 0 1 1]; signals=[:x0, :x1], states=state_labels(p));

julia> e2 = Experiment([1 0 1 0; 0 1 0 1]; signals=[:y0, :y1], states=state_labels(p));

julia> s = conjunctive_voi_screen(p, [e1, e2]; names=[:bit1, :bit2]);

julia> s.single_evsi, s.pairs[1].synergy, s.hidden_conjunctive_value
(Rational{Int64}[0, 0], 1//2, true)
```
"""
function conjunctive_voi_screen(
        problem::DecisionProblem,
        experiments::AbstractVector{<:Experiment};
        names::Union{Nothing, AbstractVector} = nothing,
        max_order::Integer = 2,
        atol::Union{Nothing, Real} = nothing
    )
    isempty(experiments) &&
        throw(ArgumentError("conjunctive_voi_screen requires at least one experiment"))
    max_order >= 1 ||
        throw(ArgumentError("max_order must be at least 1, got $max_order"))
    if atol !== nothing && !(isfinite(atol) && atol >= 0)
        throw(ArgumentError("atol must be finite and nonnegative, got $atol"))
    end
    _prior(problem, :conjunctive_voi_screen)
    for e in experiments
        _check_states(e, problem.payoff.states, "payoff table")
    end
    exp_names = _experiment_names(experiments, names)
    m = length(experiments)

    evpi_val = evpi(problem)
    raw_single_evsi = [evsi(problem, e) for e in experiments]
    raw_single_enbs = [enbs(problem, e) for e in experiments]

    V = promote_type(typeof(evpi_val), mapreduce(typeof, promote_type, raw_single_evsi))
    N = promote_type(V, mapreduce(typeof, promote_type, raw_single_enbs))

    raw_pairs = Tuple{Tuple{Int, Int}, Tuple{Symbol, Symbol}, Real, Real, Real}[]
    if max_order >= 2 && m >= 2
        for i in 1:(m - 1), j in (i + 1):m
            ej = joint_experiment(experiments[i], experiments[j])
            ev_ij = evsi(problem, ej)
            en_ij = ev_ij - ej.cost
            syn_ij = ev_ij - raw_single_evsi[i] - raw_single_evsi[j]
            V = promote_type(V, typeof(ev_ij), typeof(syn_ij))
            N = promote_type(N, typeof(en_ij))
            push!(raw_pairs, ((i, j), (exp_names[i], exp_names[j]), ev_ij, en_ij, syn_ij))
        end
    end

    raw_triples = Tuple{
        Tuple{Int, Int, Int}, Tuple{Symbol, Symbol, Symbol}, Real, Real, Real,
    }[]
    if max_order >= 3 && m >= 3
        for i in 1:(m - 2), j in (i + 1):(m - 1), k in (j + 1):m
            ej = joint_experiment(
                Experiment[experiments[i], experiments[j], experiments[k]]
            )
            ev_ijk = evsi(problem, ej)
            en_ijk = ev_ijk - ej.cost
            syn_ijk = ev_ijk - raw_single_evsi[i] - raw_single_evsi[j] - raw_single_evsi[k]
            V = promote_type(V, typeof(ev_ijk), typeof(syn_ijk))
            N = promote_type(N, typeof(en_ijk))
            push!(
                raw_triples,
                (
                    (i, j, k),
                    (exp_names[i], exp_names[j], exp_names[k]),
                    ev_ijk, en_ijk, syn_ijk,
                )
            )
        end
    end

    V_evpi = convert(V, evpi_val)
    s_evsi = V[convert(V, v) for v in raw_single_evsi]
    s_enbs = N[convert(N, v) for v in raw_single_enbs]
    pairs_out = _ConjunctivePairEntry{V, N}[
        (
            indices = idx, names = nms, evsi = convert(V, ev),
            enbs = convert(N, en), synergy = convert(V, syn),
        ) for (idx, nms, ev, en, syn) in raw_pairs
    ]
    triples_out = _ConjunctiveTripleEntry{V, N}[
        (
            indices = idx, names = nms, evsi = convert(V, ev),
            enbs = convert(N, en), synergy = convert(V, syn),
        ) for (idx, nms, ev, en, syn) in raw_triples
    ]

    tol = atol === nothing ? (_is_exact(V) ? zero(V) : float(V)(1.0e-12)) : atol
    super_pairs = Tuple{Symbol, Symbol}[
        entry.names for entry in pairs_out if entry.synergy > tol
    ]
    max_syn = zero(V)
    has_higher = !isempty(pairs_out) || !isempty(triples_out)
    max_higher_evsi = zero(V)
    if has_higher
        first_set = false
        for entry in pairs_out
            if !first_set || entry.synergy > max_syn
                max_syn = entry.synergy
                first_set = true
            end
            entry.evsi > max_higher_evsi && (max_higher_evsi = entry.evsi)
        end
        for entry in triples_out
            if !first_set || entry.synergy > max_syn
                max_syn = entry.synergy
                first_set = true
            end
            entry.evsi > max_higher_evsi && (max_higher_evsi = entry.evsi)
        end
    end
    hidden = has_higher && (maximum(s_evsi) <= tol) && (max_higher_evsi > tol)
    return ConjunctiveVOIScreen{V, N}(
        exp_names, V_evpi, s_evsi, s_enbs, pairs_out, triples_out,
        super_pairs, max_syn, hidden
    )
end

"""
    StudyPortfolioResult{V, C, E}

Result of [`select_studies_under_budget`](@ref), selecting the subset of studies that
maximises true joint non-additive expected net benefit of sampling
`evsi(⊗_{k ∈ S} e_k) − Σ_{k ∈ S} cost_k` subject to `Σ_{k ∈ S} cost_k ≤ budget`.

Fields:
- `selected_indices::Vector{Int}` — 1-based sorted indices of the selected experiments.
- `selected_names::Vector{Symbol}` — names of the selected experiments.
- `joint_experiment::E` — the combined [`Experiment`](@ref) (`nothing` if no study is
  selected).
- `joint_evsi::V` — true joint [`evsi`](@ref) of the selected portfolio (`0` if empty).
- `total_cost::C` — total cost `Σ_{k ∈ S} cost_k`.
- `joint_enbs::V` — `joint_evsi − total_cost ≥ 0`.
- `budget::C` — the budget limit.
- `additive_evsi_sum::V` — `Σ_{k ∈ S} evsi(e_k)`, for comparison against `joint_evsi`.
- `synergy::V` — `joint_evsi − additive_evsi_sum`.
- `evaluated_subsets::Int` — number of subsets evaluated during search.
- `method::Symbol` — `:exact` or `:greedy`.
"""
struct StudyPortfolioResult{V <: Real, C <: Real, E <: Union{Nothing, Experiment}}
    selected_indices::Vector{Int}
    selected_names::Vector{Symbol}
    joint_experiment::E
    joint_evsi::V
    total_cost::C
    joint_enbs::V
    budget::C
    additive_evsi_sum::V
    synergy::V
    evaluated_subsets::Int
    method::Symbol
end

struct _PortfolioNode{T <: Real}
    next_pos::Int
    weights::Matrix{T}
    cost::T
    indices::Vector{Int}
end

function _step_joint_weights(W::Matrix{T}, L::Matrix{T}) where {T <: Real}
    nz1, nθ = size(W)
    nz2 = size(L, 1)
    kept_rows = Vector{T}[]
    sizehint!(kept_rows, nz1 * nz2)
    @inbounds for z1 in 1:nz1, z2 in 1:nz2
        nonzero = false
        for j in 1:nθ
            if !iszero(W[z1, j]) && !iszero(L[z2, j])
                nonzero = true
                break
            end
        end
        nonzero || continue
        row = Vector{T}(undef, nθ)
        for j in 1:nθ
            row[j] = W[z1, j] * L[z2, j]
        end
        push!(kept_rows, row)
    end
    isempty(kept_rows) && return zeros(T, 1, nθ)
    out = Matrix{T}(undef, length(kept_rows), nθ)
    @inbounds for (r, row) in enumerate(kept_rows), j in 1:nθ
        out[r, j] = row[j]
    end
    return out
end

function _evsi_from_weights(
        Q::Matrix{T}, W::Matrix{T}, v0::T, q_scale::Float64
    ) where {T <: Real}
    na, nθ = size(Q)
    informed = zero(T)
    @inbounds for z in axes(W, 1)
        best = zero(T)
        for a in 1:na
            acc = zero(T)
            for j in 1:nθ
                acc += Q[a, j] * W[z, j]
            end
            if a == 1 || acc > best
                best = acc
            end
        end
        informed += best
    end
    val = informed - v0
    if _is_exact(T)
        return val
    end
    return _clamp_nonneg_float(
        val, max(abs(float(informed)), abs(float(v0)), q_scale); extra_tol = 1.0e-7
    )
end

function _portfolio_better(
        enbs1::T, cost1::T, idx1::Vector{Int},
        enbs2::T, cost2::T, idx2::Vector{Int}, tol::T
    ) where {T <: Real}
    if enbs1 > enbs2 + tol
        return true
    elseif enbs2 > enbs1 + tol
        return false
    elseif cost1 < cost2 - tol
        return true
    elseif cost2 < cost1 - tol
        return false
    elseif length(idx1) != length(idx2)
        return length(idx1) < length(idx2)
    else
        return idx1 < idx2
    end
end

function _solve_study_portfolio(
        Q::Matrix{T}, p::Vector{T}, Ls::Vector{Matrix{T}},
        costs::Vector{T}, budget::T, evpi_val::T, v0::T,
        method::Symbol
    ) where {T <: Real}
    nθ = length(p)
    q_scale = _is_exact(T) ? 0.0 : Float64(maximum(abs, Q))
    tol = _is_exact(T) ? zero(T) :
        T(1.0e-11 * max(1.0, abs(Float64(evpi_val)), abs(Float64(v0)), q_scale))

    cand = Int[i for i in eachindex(Ls) if costs[i] <= budget]
    best_indices = Int[]
    best_evsi = zero(T)
    best_cost = zero(T)
    best_enbs = zero(T)
    evaluated = 1

    isempty(cand) && return best_indices, evaluated

    W0 = Matrix{T}(undef, 1, nθ)
    @inbounds for j in 1:nθ
        W0[1, j] = p[j]
    end

    if method === :greedy
        cur_W = W0
        cur_cost = zero(T)
        cur_enbs = zero(T)
        chosen = Int[]
        used = falses(length(cand))
        while true
            pick = 0
            pick_W = cur_W
            pick_cost = cur_cost
            pick_enbs = cur_enbs
            for pos in eachindex(cand)
                used[pos] && continue
                idx = cand[pos]
                new_cost = cur_cost + costs[idx]
                new_cost <= budget || continue
                W_try = _step_joint_weights(cur_W, Ls[idx])
                ev_try = _evsi_from_weights(Q, W_try, v0, q_scale)
                en_try = ev_try - new_cost
                evaluated += 1
                if en_try > pick_enbs + tol ||
                        (
                        pick != 0 && abs(en_try - pick_enbs) <= tol &&
                            new_cost < pick_cost - tol
                    )
                    pick = pos
                    pick_W = W_try
                    pick_cost = new_cost
                    pick_enbs = en_try
                end
            end
            pick == 0 && break
            used[pick] = true
            push!(chosen, cand[pick])
            cur_W = pick_W
            cur_cost = pick_cost
            cur_enbs = pick_enbs
        end
        sort!(chosen)
        return chosen, evaluated
    end

    # Exact branch-and-bound maximising true joint ENBS using the Blackwell upper bound
    # `evsi(S') <= evpi_val` and cost monotonicity `cost(S') >= cost(S)`.
    nc = length(cand)
    suffix_min_cost = Vector{T}(undef, nc)
    suffix_min_cost[nc] = costs[cand[nc]]
    for pos in (nc - 1):-1:1
        suffix_min_cost[pos] = min(costs[cand[pos]], suffix_min_cost[pos + 1])
    end

    stack = _PortfolioNode{T}[_PortfolioNode{T}(1, W0, zero(T), Int[])]
    while !isempty(stack)
        node = pop!(stack)
        for pos in node.next_pos:nc
            idx = cand[pos]
            new_cost = node.cost + costs[idx]
            new_cost <= budget || continue
            ub_here = evpi_val - new_cost
            if ub_here < best_enbs - tol
                continue
            end
            W_new = _step_joint_weights(node.weights, Ls[idx])
            ev_new = _evsi_from_weights(Q, W_new, v0, q_scale)
            en_new = ev_new - new_cost
            evaluated += 1
            new_indices = copy(node.indices)
            push!(new_indices, idx)
            if _portfolio_better(
                    en_new, new_cost, new_indices, best_enbs, best_cost, best_indices, tol
                )
                best_evsi = ev_new
                best_cost = new_cost
                best_enbs = en_new
                best_indices = new_indices
            end
            if pos < nc
                min_next_cost = new_cost + suffix_min_cost[pos + 1]
                if min_next_cost <= budget &&
                        evpi_val - min_next_cost >= best_enbs - tol &&
                        ev_new < evpi_val - tol
                    push!(stack, _PortfolioNode{T}(pos + 1, W_new, new_cost, new_indices))
                end
            end
        end
    end
    sort!(best_indices)
    return best_indices, evaluated
end

"""
    select_studies_under_budget(problem::DecisionProblem,
                                experiments::AbstractVector{<:Experiment},
                                budget::Real; names=nothing,
                                method=:exact) -> StudyPortfolioResult

Select a portfolio of studies `S ⊆ {1, …, m}` maximising **true joint non-additive ENBS**,

    EVSI(⊗_{k ∈ S} e_k) − Σ_{k ∈ S} cost_k,

subject to `Σ_{k ∈ S} cost_k ≤ budget` (with the empty portfolio achieving `0`).

Unlike additive knapsack heuristics, this accounts for both **redundancy** (subadditivity)
and **conjunctive synergy** (superadditivity) between experiments.

- `method = :exact` (default): exact branch-and-bound using the Blackwell upper bound
  `EVSI(S′) ≤ EVPI` and cost monotonicity `cost(S′) ≥ cost(S)` to prune dominated
  subtrees without sacrificing optimality.
- `method = :greedy`: forward greedy selection by marginal joint ENBS gain (faster for
  large collections, though it can miss conjunctive portfolios whose single studies have
  zero EVSI).

Preserves exact rational arithmetic when `problem`, `experiments`, and `budget` are exact.
"""
function select_studies_under_budget(
        problem::DecisionProblem,
        experiments::AbstractVector{<:Experiment},
        budget::Real;
        names::Union{Nothing, AbstractVector} = nothing,
        method::Symbol = :exact
    )
    isempty(experiments) &&
        throw(ArgumentError("select_studies_under_budget requires at least one experiment"))
    (isfinite(budget) && budget >= 0) ||
        throw(ArgumentError("the budget must be nonnegative and finite, got $budget"))
    method in (:exact, :greedy) ||
        throw(ArgumentError("method must be :exact or :greedy, got :$method"))
    p = _prior(problem, :select_studies_under_budget)
    for (i, e) in enumerate(experiments)
        _check_states(e, problem.payoff.states, "payoff table")
        e.cost >= 0 ||
            throw(
            ArgumentError(
                "experiment $i has negative cost $(e.cost); " *
                    "select_studies_under_budget requires nonnegative study costs"
            )
        )
    end
    exp_names = _experiment_names(experiments, names)
    Q = _feasible_Q(problem)
    all_exact = _is_exact(eltype(Q)) && _is_exact(eltype(p)) &&
        _is_exact(typeof(budget)) &&
        all(e -> _is_exact(eltype(e)) && _is_exact(typeof(e.cost)), experiments)

    if all_exact
        T = _BigRat
        Q_w = Matrix{T}(T.(Q))
        p_w = T[T(x) for x in p]
        Ls_w = Matrix{T}[Matrix{T}(T.(e.likelihood)) for e in experiments]
        costs_w = T[T(e.cost) for e in experiments]
        B_w = T(budget)
        evpi_w = T(evpi(problem))
        v0_w = T(act_now_value(problem))
        selected, evaluated = _solve_study_portfolio(
            Q_w, p_w, Ls_w, costs_w, B_w, evpi_w, v0_w, method
        )
    else
        Q_w = Matrix{Float64}(Float64.(Q))
        p_w = Float64[Float64(x) for x in p]
        Ls_w = Matrix{Float64}[Matrix{Float64}(Float64.(e.likelihood)) for e in experiments]
        costs_w = Float64[Float64(e.cost) for e in experiments]
        B_w = Float64(budget)
        evpi_w = Float64(evpi(problem))
        v0_w = Float64(act_now_value(problem))
        selected, evaluated = _solve_study_portfolio(
            Q_w, p_w, Ls_w, costs_w, B_w, evpi_w, v0_w, method
        )
    end

    sel_names = exp_names[selected]
    C = promote_type(typeof(budget), mapreduce(e -> typeof(e.cost), promote_type, experiments))
    if isempty(selected)
        V = promote_type(typeof(evpi(problem)), C)
        return StudyPortfolioResult{V, C, Nothing}(
            selected, sel_names, nothing, zero(V), zero(C), zero(V),
            convert(C, budget), zero(V), zero(V), evaluated, method
        )
    end
    ej = joint_experiment(Experiment[experiments[i] for i in selected])
    j_evsi = evsi(problem, ej)
    tot_cost = sum(experiments[i].cost for i in selected)
    add_sum = sum(evsi(problem, experiments[i]) for i in selected)
    V = promote_type(typeof(j_evsi), typeof(tot_cost), typeof(add_sum), C)
    j_evsi_v = convert(V, j_evsi)
    j_enbs_v = j_evsi_v - convert(V, tot_cost)
    add_sum_v = convert(V, add_sum)
    syn_v = j_evsi_v - add_sum_v
    return StudyPortfolioResult{V, C, typeof(ej)}(
        selected, sel_names, ej, j_evsi_v, convert(C, tot_cost), j_enbs_v,
        convert(C, budget), add_sum_v, syn_v, evaluated, method
    )
end

# Multi-frame value of information
# --------------------------------

"""
    ValueFrameVOIReport{V, N}

Structured result of [`value_frame_voi`](@ref), comparing optimal actions, [`evpi`](@ref),
and optional experiment [`evsi`](@ref) and [`enbs`](@ref) across rival stakeholder value
frames sharing a common belief.

Fields:
- `frames::Vector{Symbol}` — stakeholder value frame names, in order.
- `actions::Vector{Symbol}` — shared action labels.
- `optimal_actions::Vector{Symbol}` — [`first_choice`](@ref) Bayes-optimal action in each
  frame.
- `chosen_actions::Vector{Vector{Symbol}}` — full set of tied Bayes-optimal actions in
  each frame.
- `act_now_values::Vector{V}` — [`act_now_value`](@ref) in each frame.
- `evpi::Vector{V}` — [`evpi`](@ref) in each frame.
- `frame_robust_actions::Vector{Symbol}` — actions that are Bayes-optimal in **every**
  value frame (in table order).
- `all_frames_agree::Bool` — `true` iff `!isempty(frame_robust_actions)`.
- `experiments::Vector{Symbol}` — evaluated experiment names (empty if none supplied).
- `evsi::Matrix{V}` — `n_frames × n_experiments` matrix of [`evsi`](@ref).
- `enbs::Matrix{N}` — `n_frames × n_experiments` matrix of [`enbs`](@ref).
- `always_positive_evsi::Vector{Symbol}` — experiments with strictly positive EVSI in
  every frame.
- `always_positive_enbs::Vector{Symbol}` — frame-robust studies with strictly positive
  ENBS in every frame.
- `any_positive_enbs::Vector{Symbol}` — experiments with strictly positive ENBS in at
  least one frame.
"""
struct ValueFrameVOIReport{V <: Real, N <: Real}
    frames::Vector{Symbol}
    actions::Vector{Symbol}
    optimal_actions::Vector{Symbol}
    chosen_actions::Vector{Vector{Symbol}}
    act_now_values::Vector{V}
    evpi::Vector{V}
    frame_robust_actions::Vector{Symbol}
    all_frames_agree::Bool
    experiments::Vector{Symbol}
    evsi::Matrix{V}
    enbs::Matrix{N}
    always_positive_evsi::Vector{Symbol}
    always_positive_enbs::Vector{Symbol}
    any_positive_enbs::Vector{Symbol}
end

"""
    value_frame_voi(payoffs_by_frame, belief; experiments=nothing, baseline=nothing,
                    atol=nothing) -> ValueFrameVOIReport

Evaluate optimal actions, [`evpi`](@ref), and (when `experiments` are supplied)
[`evsi`](@ref) and [`enbs`](@ref) across rival stakeholder value frames sharing the same
actions, states, and single-prior `belief`.

- `payoffs_by_frame`: a named collection (`NamedTuple`, `AbstractDict`, or vector of
  `name => PayoffTable` pairs) of [`PayoffTable`](@ref)s with identical action and state
  labels.
- `belief`: a [`FiniteBelief`](@ref), [`PointBelief`](@ref), [`SampleBelief`](@ref), or
  probability vector over the shared states.
- `experiments`: optional named collection or vector of [`Experiment`](@ref)s.
- `baseline`: optional shared baseline action label.

Identifies **frame-robust actions** (`frame_robust_actions`, optimal under every frame)
and **frame-robust studies** (`always_positive_enbs`, strictly net-beneficial under every
frame). Preserves exact rational arithmetic when all payoffs, belief, and experiments are
exact.
"""
function value_frame_voi(
        payoffs_by_frame,
        belief::Union{AbstractBelief, AbstractVector{<:Real}};
        experiments = nothing,
        baseline::Union{Nothing, Symbol, AbstractString} = nothing,
        atol::Union{Nothing, Real} = nothing
    )
    if atol !== nothing && !(isfinite(atol) && atol >= 0)
        throw(ArgumentError("atol must be finite and nonnegative, got $atol"))
    end
    named_frames = _named_items(payoffs_by_frame, PayoffTable, "value frames")
    isempty(named_frames) &&
        throw(ArgumentError("value_frame_voi requires at least one value frame"))
    first_pt = last(first(named_frames))
    for (_, pt) in named_frames
        _check_same_labels(first_pt, pt)
    end
    bel = belief isa AbstractVector{<:Real} ?
        FiniteBelief(first_pt.states, belief) : belief

    named_exps = if experiments === nothing
        Pair{Symbol, Experiment}[]
    elseif experiments isa AbstractVector{<:Experiment}
        Pair{Symbol, Experiment}[
            Symbol("e", i) => experiments[i] for i in eachindex(experiments)
        ]
    else
        _named_items(experiments, Experiment, "experiments")
    end
    for (_, e) in named_exps
        _check_states(e, first_pt.states, "payoff table")
    end

    nf = length(named_frames)
    ne = length(named_exps)
    frame_names = Symbol[first(p) for p in named_frames]
    exp_names = Symbol[first(p) for p in named_exps]
    actions = copy(first_pt.actions)

    opt_actions = Vector{Symbol}(undef, nf)
    chosen_list = Vector{Vector{Symbol}}(undef, nf)
    raw_v0 = Vector{Real}(undef, nf)
    raw_evpi = Vector{Real}(undef, nf)
    raw_evsi = Matrix{Real}(undef, nf, ne)
    raw_enbs = Matrix{Real}(undef, nf, ne)

    for (f, (_, pt)) in enumerate(named_frames)
        prob = DecisionProblem(pt, bel; baseline)
        _prior(prob, :value_frame_voi)
        res = decide(prob, MaxExpectedUtility())
        opt_actions[f] = first_choice(res)
        chosen_list[f] = copy(res.chosen)
        raw_v0[f] = act_now_value(prob)
        raw_evpi[f] = evpi(prob)
        for (k, (_, ex)) in enumerate(named_exps)
            raw_evsi[f, k] = evsi(prob, ex)
            raw_enbs[f, k] = enbs(prob, ex)
        end
    end

    V = promote_type(
        mapreduce(typeof, promote_type, raw_v0),
        mapreduce(typeof, promote_type, raw_evpi)
    )
    if ne > 0
        V = promote_type(V, mapreduce(typeof, promote_type, raw_evsi))
        N = promote_type(V, mapreduce(typeof, promote_type, raw_enbs))
    else
        N = V
    end

    v0_vec = V[convert(V, x) for x in raw_v0]
    evpi_vec = V[convert(V, x) for x in raw_evpi]
    evsi_mat = Matrix{V}(undef, nf, ne)
    enbs_mat = Matrix{N}(undef, nf, ne)
    for f in 1:nf, k in 1:ne
        evsi_mat[f, k] = convert(V, raw_evsi[f, k])
        enbs_mat[f, k] = convert(N, raw_enbs[f, k])
    end

    robust_actions = Symbol[a for a in actions if all(ch -> a in ch, chosen_list)]
    tol_v = atol === nothing ? (_is_exact(V) ? zero(V) : float(V)(1.0e-12)) : atol
    tol_n = atol === nothing ? (_is_exact(N) ? zero(N) : float(N)(1.0e-12)) : atol

    pos_evsi = Symbol[
        exp_names[k] for k in 1:ne if all(f -> evsi_mat[f, k] > tol_v, 1:nf)
    ]
    pos_enbs = Symbol[
        exp_names[k] for k in 1:ne if all(f -> enbs_mat[f, k] > tol_n, 1:nf)
    ]
    any_enbs = Symbol[
        exp_names[k] for k in 1:ne if any(f -> enbs_mat[f, k] > tol_n, 1:nf)
    ]

    return ValueFrameVOIReport{V, N}(
        frame_names, actions, opt_actions, chosen_list,
        v0_vec, evpi_vec, robust_actions, !isempty(robust_actions),
        exp_names, evsi_mat, enbs_mat, pos_evsi, pos_enbs, any_enbs
    )
end

# The bridge to influence diagrams
# --------------------------------

"""
    normal_form(model; states=nothing, baseline=nothing, multi_objective=false, atol=1e-9) -> NamedTuple

The **normal form** of a single-decision influence diagram: the payoff table and
belief that the diagram defines, as a [`DecisionProblem`](@ref), and the decision's
information as an [`Experiment`](@ref). `model` is an `InfluenceDiagramModel` of
InfluenceDiagrams.jl (`github.com/ecorecipes/InfluenceDiagrams.jl`); the method lives
in a weak-dependency extension, so load that package first
([`MissingExtensionError`](@ref) otherwise). InfluenceDiagrams.jl is not a dependency
of this package.

- The **actions** are the states of the decision's action variable.
- The **state** `θ` is the joint value of the chance variables named in `states`; by
  default, every chance variable that could be observed before the decision (those
  not downstream of it). The belief is their joint distribution, `p(θ)`.
- The **payoff** is the conditional expected total utility,
  `Q[a, θ] = E[U | do(a), θ]`, summing the additive utility nodes of the diagram.
- The **experiment** describes what the decision already observes: its information
  variables that are not part of the state, with likelihood `L[z, θ] = P(z | θ)`;
  `nothing` when there are none.

The result is `(; problem, experiment, decision, action, states, information,
observed)`. When `multi_objective = true`, it also includes `objectives`, a `NamedTuple`
mapping each utility node name to its own [`PayoffTable`](@ref) for use with
[`ParetoFront`](@ref) or [`combine_payoffs`](@ref). With it, the structural quantities
of the diagram are values of information on a payoff table:

- `decide(problem, MaxExpectedUtility())` is the best action with no information;
- `evsi(problem, experiment)` is the value of what the decision observes (the
  diagram's `expected_value_of_information` for those variables, from none);
- `evpi(problem)` is the value of observing the whole state (its
  `expected_value_of_perfect_information` from no information), and
  `evpi(problem) − evsi(problem, experiment)` what is left to learn.

`states` must carry everything the information tells about the utility
(`E[U | a, θ, z] = E[U | a, θ]`), otherwise `ArgumentError` is thrown: add the
variables the utility depends on. Marginals are computed by variable elimination
(`BayesianNetworkInference.VariableElimination`), so diagrams with many chance nodes
and bounded treewidth scale without enumerating the full joint distribution. Utilities
are whatever the diagram's utility nodes hold; this package takes the payoff's unit as
given.

    normal_form(network; decision, states, outcome, observed=(), baseline=nothing) -> NamedTuple
    normal_form((; action = network, ...); states, outcome, observed=(), baseline=nothing)
    normal_form((; hypothesis = (; action = network, ...), ...); outcome, observed=(), prior=nothing, baseline=nothing)
    normal_form(dynamic_model; decision, states, outcome, observed=(), signal_of=:current, baseline=nothing)

**From Bayesian networks.** An influence diagram becomes a Bayesian network once its
decision is made, so a decision problem is also a set of networks, one for each action.
The networks are `BayesModel`s (or a lag-1 `DynamicBayesModel`) of BayesianNetworks.jl
(`github.com/ecorecipes/BayesianNetworks.jl`), which is not a dependency of this package:
load it first. When `BayesianNetworkInference` is also loaded, marginals automatically
use variable elimination instead of brute-force joint enumeration.

- **One network with a management node**: `decision` names the node, its states are the
  actions, and each action's network is the intervention `do(decision = action)`.
- **A named collection**, one network per action, for networks built or elicited
  separately.
- **Hypotheses**: a named collection of such collections. The states are then the
  hypotheses (rival networks, or several experts' networks), the payoff is each action's
  expected outcome under each, and the belief is `prior` over them, or a
  [`ScenarioSet`](@ref) when there is none, so that only the rules that need no
  probabilities apply. When `observed` is given (upstream of the decision, with the same
  distribution across actions within each hypothesis), `experiment` and per-variable
  `experiments` carry the model-discrimination likelihoods `P(z | hypothesis)` for
  [`evsi`](@ref).
- **Dynamic Bayesian network (`DynamicBayesModel`, lag 1)**: extracts a sequential
  decision problem for [`adaptive_management`](@ref). Returns `(; problem, experiments,
  transitions, signal_of, decision, actions, states, observed)`, where `transitions` maps
  each action to its column-stochastic state transition matrix
  `T[θ′, θ] = P(states_1 = θ′ | states_0 = θ, do(decision_0 = a))` and `experiments`
  maps each action to its observation [`Experiment`](@ref) (or `nothing` when `observed`
  is empty).

`states` names the variables that form the state, and `observed` those that could be
seen before deciding. For static networks neither may depend on the action: their joint
distribution must be the same in every network, which is checked (`ArgumentError`
otherwise; a variable downstream of the decision fails it). `outcome` gives the payoff,
a network having no utility of its own: `variable => values`, one number for each state
(a vector, or a named tuple by state), or `(variables...) => array` with one axis per
variable, or a list of such terms, which are added. A term may include the decision
node, for what an action uses up. The payoff is `Q[a, θ] = E[outcome | action a, state θ]`.

For static networks the result is `(; problem, experiment, experiments, actions, states,
observed)` (and `decision` for the first form): `experiments` holds one
[`Experiment`](@ref) for each observed variable alone, so that
`evsi(problem, experiments.X)` for every `X` says which variable is worth monitoring,
and `experiment` is all of them together (`nothing` with none). As for a diagram, the
state must carry everything an observation says about the outcome.
"""
function normal_form(model; kw...)
    # A collection of networks, or one: the other bridge.
    networks = model isa Union{NamedTuple, AbstractDict, AbstractVector{<:Pair}} ||
        nameof(typeof(model)) in (:BayesModel, :DynamicBayesModel)
    return throw(
        MissingExtensionError(
            :normal_form,
            networks ? :BayesianNetworks : :InfluenceDiagrams
        )
    )
end
