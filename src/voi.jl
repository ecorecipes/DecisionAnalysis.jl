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
