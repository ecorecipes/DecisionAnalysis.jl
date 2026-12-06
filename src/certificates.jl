# Certificates for Lean: one decision problem and the numbers the package claims for
# it, as exact rationals in JSON. The schema is a contract with the Lean checker and is
# written down in docs/src/certificates.md; change neither side alone.

"""
    CERTIFICATE_SCHEMA

The schema identifier written into every certificate, `"decision-certificate/1"`.
"""
const CERTIFICATE_SCHEMA = "decision-certificate/1"

_rational_string(x::Bool) = x ? "1" : "0"
_rational_string(x::Integer) = string(x)
function _rational_string(x::Rational)
    return isone(denominator(x)) ? string(numerator(x)) :
        string(numerator(x), "/", denominator(x))
end

function _json_string(s::AbstractString)
    str::String = s isa String ? s : String(s)
    io = IOBuffer()
    print(io, '"')
    for c in str
        if c == '"'
            print(io, "\\\"")
        elseif c == '\\'
            print(io, "\\\\")
        elseif c == '\n'
            print(io, "\\n")
        elseif c == '\r'
            print(io, "\\r")
        elseif c == '\t'
            print(io, "\\t")
        elseif c < ' '
            print(io, "\\u", string(UInt16(c); base = 16, pad = 4))
        else
            print(io, c)
        end
    end
    print(io, '"')
    return String(take!(io))
end

_json(x::Real) = _json_string(_rational_string(x))
_json(x::Symbol) = _json_string(String(x))
_json(v::AbstractVector) = "[" * join((_json(x) for x in v), ", ") * "]"
_json(M::AbstractMatrix) = "[" * join((_json(M[i, :]) for i in axes(M, 1)), ", ") * "]"
# Zero-based indices are JSON numbers, not rationals-as-strings.
_json_indices(v::AbstractVector{<:Integer}) = "[" * join(v .- 1, ", ") * "]"

function _write_object(io::IO, pairs, indent::Int)
    pad = " "^indent
    println(io, "{")
    for (i, (key, value)) in enumerate(pairs)
        print(io, pad, "  ", _json_string(key), ": ", value)
        println(io, i == length(pairs) ? "" : ",")
    end
    print(io, pad, "}")
    return nothing
end

function _require_exact(what::AbstractString, A::AbstractArray)
    _is_exact(eltype(A)) || throw(InexactCertificateError(what, eltype(A)))
    return nothing
end

# A certificate states exact numbers for a finite problem; a sample is an estimate.
function _no_sample(problem::DecisionProblem, operation::Symbol)
    problem.belief isa SampleBelief &&
        throw(
        BeliefFormError(
            operation, :SampleBelief,
            "a certificate states exact numbers for a finite problem " *
                "and a sample gives estimates; if the draws are the whole " *
                "population, build the problem with FiniteBelief(sample)"
        )
    )
    return nothing
end

"""
    export_decision_certificate(io::IO, problem::DecisionProblem; experiment=nothing)
    export_decision_certificate(path::AbstractString, problem; experiment=nothing)

Write a certificate for `problem`: the data of the problem and the numbers this
package claims for it, as JSON with schema `"decision-certificate/1"`
([`CERTIFICATE_SCHEMA`](@ref)), for an independent checker (the Lean development)
to recompute in exact arithmetic.

The problem must be exact: payoffs, prior and likelihood of `Rational` or integer
type, otherwise [`InexactCertificateError`](@ref) is thrown. It needs a single prior
([`FiniteBelief`](@ref) or [`PointBelief`](@ref)). Only the feasible actions are
written, and action indices in the claims refer to that list.

Every number is a string `"n/d"` in lowest terms, or `"n"` when the denominator is
one; action indices are JSON integers counted **from zero**. The object holds
`schema`, `actions`, `states`, `payoff` (rows = actions), `prior`, with an experiment
`signals` and `likelihood` (rows = signals), and `claims`: `expected_utility`,
`act_now_value`, `bayes_actions`, `regret` (rows = actions), `expected_regret`,
`max_regret`, `minimax_regret_actions`, `evpi`, and with an experiment
`value_with_information` and `evsi`. The manual page "Certificates" gives the
definition of each claim.

The path form returns the path; the `IO` form returns `nothing`.
"""
function export_decision_certificate(
        io::IO, problem::DecisionProblem;
        experiment::Union{Nothing, Experiment} = nothing
    )
    _no_sample(problem, :export_decision_certificate)
    prior = _prior(problem, :export_decision_certificate)
    Q = _feasible_Q(problem)
    _require_exact("payoff", Q)
    _require_exact("prior", prior)
    if experiment !== nothing
        _check_states(experiment, problem.payoff.states, "payoff table")
        _require_exact("likelihood", experiment.likelihood)
    end
    # Exact ties only: the checker compares rationals for equality.
    bayes = decide(problem, MaxExpectedUtility(); atol = 0, rtol = 0)
    minimax = decide(problem, MinimaxRegret(); atol = 0, rtol = 0)
    actions = feasible_actions(problem)
    indices(result) = findall(in(result.chosen), actions)
    claims = Pair{String, String}[
        "expected_utility" => _json(bayes.scores),
        "act_now_value" => _json(act_now_value(problem)),
        "bayes_actions" => _json_indices(indices(bayes)),
        "regret" => _json(_regret_matrix(Q)),
        "expected_regret" => _json(_regret_matrix(Q) * prior),
        "max_regret" => _json(
            vec(
                maximum(
                    _regret_matrix(Q);
                    dims = 2
                )
            )
        ),
        "minimax_regret_actions" => _json_indices(indices(minimax)),
        "evpi" => _json(evpi(problem)),
    ]
    if experiment !== nothing
        push!(
            claims,
            "value_with_information" => _json(
                value_with_information(
                    problem,
                    experiment
                )
            ),
            "evsi" => _json(evsi(problem, experiment))
        )
    end
    top = Pair{String, String}[
        "schema" => _json_string(CERTIFICATE_SCHEMA),
        "actions" => _json(actions),
        "states" => _json(problem.payoff.states),
        "payoff" => _json(Q), "prior" => _json(prior),
    ]
    if experiment !== nothing
        push!(
            top, "signals" => _json(experiment.signals),
            "likelihood" => _json(experiment.likelihood)
        )
    end
    claims_io = IOBuffer()
    _write_object(claims_io, claims, 2)
    push!(top, "claims" => String(take!(claims_io)))
    _write_object(io, top, 0)
    println(io)
    return nothing
end

function export_decision_certificate(
        path::AbstractString, problem::DecisionProblem;
        experiment::Union{Nothing, Experiment} = nothing
    )
    open(path, "w") do io
        return export_decision_certificate(io, problem; experiment)
    end
    return path
end

# Witnesses
# ---------
#
# What the linear programmes find, written so that a checker can confirm the answer
# without trusting the solver. Both are verified here in exact arithmetic before a byte
# is written.

"""
    GARBLING_WITNESS_SCHEMA

The schema identifier of a garbling witness, `"garbling-witness/1"`.
"""
const GARBLING_WITNESS_SCHEMA = "garbling-witness/1"

"""
    EADMISSIBLE_WITNESS_SCHEMA

The schema identifier of an E-admissibility witness, `"e-admissible-witness/1"`.
"""
const EADMISSIBLE_WITNESS_SCHEMA = "e-admissible-witness/1"

function _to_path(f, path::AbstractString)
    open(f, path, "w")
    return path
end

"""
    export_garbling_witness(io::IO, e′::Experiment, e::Experiment; optimizer=nothing,
                            rounding_tol=(1e-8, 1e-10, 1e-12))
    export_garbling_witness(path::AbstractString, e′, e; optimizer=nothing,
                            rounding_tol=(1e-8, 1e-10, 1e-12))

Write the proof that `e′` is a garbling of `e`: the two likelihoods and the matrix
`G` found by [`is_garbling_of`](@ref), as JSON with schema `"garbling-witness/1"`
([`GARBLING_WITNESS_SCHEMA`](@ref)). The object holds `schema`, `experiment` (the
likelihood of `e`, rows = signals), `garbled` (the likelihood of `e′`) and `garbling`
(`G[z′][z] = P(z′ | z)`, rows = signals of `e′`, columns = signals of `e`), every
number a string `"n/d"` or `"n"` as in [`export_decision_certificate`](@ref).

Both likelihoods must be of `Rational` or integer type
([`InexactCertificateError`](@ref) otherwise). By default the programme is solved
exactly and no rounding is involved; `optimizer` and `rounding_tol` choose another
route (see [`solve_program`](@ref)). The solver is never trusted: whatever found the
witness, it is checked here in exact arithmetic before a byte is written: `G` is
nonnegative, every column of `G` sums to one, and `G * L_e` equals `L_e′` entry for
entry. [`WitnessError`](@ref) is thrown when `e′` is not a garbling of `e`, or if
that check fails; [`ExactVerificationError`](@ref) when a floating-point optimiser
reports a garbling that does not round to an exact one.

The path form returns the path; the `IO` form returns `nothing`.
"""
function export_garbling_witness(
        io::IO, e′::Experiment, e::Experiment; optimizer = nothing,
        rounding_tol = _ROUNDING_TOLS
    )
    _require_exact("likelihood", e.likelihood)
    _require_exact("likelihood of the garbled experiment", e′.likelihood)
    result = garbling_result(e′, e; atol = 0, optimizer, rounding_tol)
    G = result.witness
    G === nothing &&
        throw(
        WitnessError(
            "the first experiment is not a garbling of the second" *
                (
                result.exact ? "" :
                    ", to the tolerance of the floating-point optimiser"
            ) *
                ": there is no witness"
        )
    )
    (all(>=(0), G) && all(isone, sum(G; dims = 1)) && G * e.likelihood == e′.likelihood) ||
        throw(
        WitnessError(
            "the garbling matrix found did not pass the exact check " *
                "(nonnegative, columns summing to one, product equal to " *
                "the garbled likelihood)"
        )
    )
    _write_object(
        io,
        Pair{String, String}[
            "schema" => _json_string(GARBLING_WITNESS_SCHEMA),
            "experiment" => _json(e.likelihood),
            "garbled" => _json(e′.likelihood),
            "garbling" => _json(G),
        ], 0
    )
    println(io)
    return nothing
end

function export_garbling_witness(
        path::AbstractString, e′::Experiment, e::Experiment;
        kw...
    )
    return _to_path(io -> export_garbling_witness(io, e′, e; kw...), path)
end

"""
    export_eadmissible_witness(io::IO, problem::DecisionProblem, action;
                               optimizer=nothing, rounding_tol=(1e-8, 1e-10, 1e-12))
    export_eadmissible_witness(path::AbstractString, problem, action; optimizer=nothing,
                               rounding_tol=(1e-8, 1e-10, 1e-12))

Write the proof that `action` (a label) is E-admissible in `problem`: a prior in the
credal set under which it maximises expected utility, with the convex weights that
place that prior in the set, as JSON with schema `"e-admissible-witness/1"`
([`EADMISSIBLE_WITNESS_SCHEMA`](@ref)). The object holds `schema`, `payoff` (rows =
the feasible actions), `priors` (the generating points of the credal set, one per
row), `weights` (one per generating point), `prior` (the mixture
`Σ_k weights[k] · priors[k]`) and `action` (a JSON integer counted from zero among
the feasible actions); every other number is a string `"n/d"` or `"n"`.

The belief is a [`CredalSet`](@ref), or a single prior read as a one-point set. The
payoffs and priors must be of `Rational` or integer type
([`InexactCertificateError`](@ref) otherwise). By default the E-admissibility
programme is solved exactly and no rounding is involved; `optimizer` and
`rounding_tol` choose another route (see [`solve_program`](@ref)). The solver is
never trusted: whatever found the weights, the witness is checked here in exact
arithmetic before a byte is written: the weights are nonnegative and sum to one, the
prior is their mixture, and no action has a higher expected utility under it.
[`WitnessError`](@ref) is thrown when the action is not E-admissible, or if that
check fails; [`ExactVerificationError`](@ref) when a floating-point optimiser reports
it E-admissible with weights that do not round to a witness; an `ArgumentError` when
the action is not a feasible action.

The path form returns the path; the `IO` form returns `nothing`.
"""
function export_eadmissible_witness(
        io::IO, problem::DecisionProblem,
        action::Union{Symbol, AbstractString};
        optimizer = nothing, rounding_tol = _ROUNDING_TOLS
    )
    _no_sample(problem, :export_eadmissible_witness)
    label = Symbol(action)
    actions = feasible_actions(problem)
    a = findfirst(==(label), actions)
    a === nothing &&
        throw(ArgumentError("$label is not among the feasible actions $actions"))
    E, v = _expectation_matrix(problem, EAdmissible())
    v.form === :PointBelief &&
        (
        v = _View(
            _feasible_Q(problem), [_prior(problem, :export_eadmissible_witness)],
            v.form
        )
    )
    Q, priors = v.Q, v.priors
    _require_exact("payoff", Q)
    foreach(q -> _require_exact("credal set", q), priors)
    admitted, weights, exact, _ = _eadmissible_witness(
        _expectations(Q, priors), a;
        optimizer, rounding_tol
    )
    admitted ||
        throw(
        WitnessError(
            "$label is not E-admissible" *
                (
                exact ? "" :
                    ", to the tolerance of the floating-point optimiser"
            ) *
                ": under every prior in the credal set some other action " *
                "has a higher expected utility"
        )
    )
    prior = [
        sum(weights[k] * priors[k][j] for k in eachindex(weights))
            for j in axes(Q, 2)
    ]
    eu = Q * prior
    (all(>=(0), weights) && isone(sum(weights)) && eu[a] == maximum(eu)) ||
        throw(
        WitnessError(
            "the weights found for $label did not pass the exact check " *
                "(nonnegative, summing to one, the action optimal under " *
                "the mixture)"
        )
    )
    _write_object(
        io,
        Pair{String, String}[
            "schema" => _json_string(EADMISSIBLE_WITNESS_SCHEMA),
            "payoff" => _json(Q),
            "priors" => _json(permutedims(reduce(hcat, priors))),
            "weights" => _json(weights),
            "prior" => _json(prior), "action" => string(a - 1),
        ],
        0
    )
    println(io)
    return nothing
end

function export_eadmissible_witness(
        path::AbstractString, problem::DecisionProblem,
        action::Union{Symbol, AbstractString}; kw...
    )
    return _to_path(io -> export_eadmissible_witness(io, problem, action; kw...), path)
end

# Certified "no" answers
# ----------------------

"""
    NOT_EADMISSIBLE_WITNESS_SCHEMA

The schema identifier, `"not-e-admissible-witness/1"`, written by
[`export_not_eadmissible_witness`](@ref).
"""
const NOT_EADMISSIBLE_WITNESS_SCHEMA = "not-e-admissible-witness/1"

"""
    NOT_GARBLING_WITNESS_SCHEMA

The schema identifier, `"not-garbling-witness/1"`, written by
[`export_not_garbling_witness`](@ref).
"""
const NOT_GARBLING_WITNESS_SCHEMA = "not-garbling-witness/1"

# Whether the mixed action `μ` strictly beats action `a` at every generating point,
# exactly. `E[b, k]` is the expected utility of `b` at point `k`.
function _strictly_dominates(E::AbstractMatrix, μ::AbstractVector, a::Int)
    return all(>=(0), μ) && isone(sum(μ)) &&
        all(k -> sum(μ[b] * E[b, k] for b in axes(E, 1)) > E[a, k], axes(E, 2))
end

# A mixed action that strictly beats `a` at every generating point, verified exactly,
# or `nothing` when none was found (in particular when `a` is E-admissible).
function _mixed_dominator(
        E::AbstractMatrix, a::Int; optimizer = nothing,
        rounding_tol = _ROUNDING_TOLS
    )
    sol = solve_program(_mixed_dominance_program(E, a); optimizer, rounding_tol)
    sol.status === :optimal || throw(LinearProgramError(:mixed_dominance, sol.status))
    μ = sol.exact ? sol.values.μ : _clean_weights(sol.values.μ)
    μ === nothing && return nothing
    return _strictly_dominates(_BigRat.(E), μ, a) ? collect(_BigRat, μ) : nothing
end

# value(e) = Σ_z max_a Σ_θ p(θ) L[z, θ] Q[a, θ], the joint form.
function _joint_value(Q::AbstractMatrix, p::AbstractVector, L::AbstractMatrix)
    return sum(maximum(Q * (p .* view(L, z, :))) for z in axes(L, 1))
end

# A payoff table (one action per signal of e′) under which, with a uniform prior, e′
# is worth strictly more than e, verified exactly; or `nothing` when none was found
# (in particular when e′ is a garbling of e).
function _separating_payoff(
        e′::Experiment, e::Experiment; optimizer = nothing,
        rounding_tol = _ROUNDING_TOLS
    )
    sol = solve_program(separating_payoff_model(e′, e); optimizer, rounding_tol)
    sol.status === :optimal || throw(LinearProgramError(:separating_payoff, sol.status))
    V = Matrix{_BigRat}(_BigRat.(sol.values.V))
    S = size(V, 2)
    prior = fill(_BigRat(1, S), S)
    _joint_value(V, prior, _BigRat.(e′.likelihood)) >
        _joint_value(V, prior, _BigRat.(e.likelihood)) || return nothing
    return V, prior
end

"""
    export_not_eadmissible_witness(io::IO, problem::DecisionProblem, action;
                                   optimizer=nothing, rounding_tol=(1e-8, 1e-10, 1e-12))
    export_not_eadmissible_witness(path::AbstractString, problem, action; kw...)

Write the proof that `action` (a label) is **not** E-admissible in `problem`: a mixed
action that is strictly better than it at every generating point of the credal set,
and therefore under every prior of the set, as JSON with schema
`"not-e-admissible-witness/1"` ([`NOT_EADMISSIBLE_WITNESS_SCHEMA`](@ref)). The object
holds `schema`, `payoff` (rows = the feasible actions), `priors` (the generating
points, one per row), `action` (a zero-based index into the feasible actions),
`mixed_action` (a probability vector over the feasible actions) and the labels
`actions` and `states`.

The mixed action is found by the programme of [`mixed_dominance_model`](@ref), the
dual of the E-admissibility programme, by any route of [`solve_program`](@ref). The
solver is never trusted: the mixture is checked here in exact arithmetic before a
byte is written (nonnegative, summing to one, and strictly better than `action` at
every generating point), so a "no" found by a floating-point optimiser becomes an
exact statement once its rounded witness passes. Such a witness exists whenever the
action is not E-admissible.

The payoffs and the credal set must be exact ([`InexactCertificateError`](@ref)
otherwise). [`WitnessError`](@ref) is thrown when no witness passes the check, which
is the case when the action is E-admissible. The path form returns the path; the
`IO` form returns `nothing`.
"""
function export_not_eadmissible_witness(
        io::IO, problem::DecisionProblem,
        action::Union{Symbol, AbstractString};
        optimizer = nothing, rounding_tol = _ROUNDING_TOLS
    )
    _no_sample(problem, :export_not_eadmissible_witness)
    label = Symbol(action)
    actions = feasible_actions(problem)
    a = findfirst(==(label), actions)
    a === nothing &&
        throw(ArgumentError("$label is not among the feasible actions $actions"))
    _, v = _expectation_matrix(problem, EAdmissible())
    v.form === :PointBelief &&
        (
        v = _View(
            _feasible_Q(problem),
            [_prior(problem, :export_not_eadmissible_witness)], v.form
        )
    )
    Q, priors = v.Q, v.priors
    _require_exact("payoff", Q)
    foreach(q -> _require_exact("credal set", q), priors)
    E = _expectations(Q, priors)
    μ = _mixed_dominator(E, a; optimizer, rounding_tol)
    μ === nothing &&
        throw(
        WitnessError(
            "no mixed action strictly better than $label at every " *
                "generating point passed the exact check; the action is " *
                "E-admissible, or the optimiser's answer could not be " *
                "verified"
        )
    )
    _write_object(
        io,
        Pair{String, String}[
            "schema" => _json_string(NOT_EADMISSIBLE_WITNESS_SCHEMA),
            "actions" => _json(actions),
            "states" => _json(problem.payoff.states),
            "payoff" => _json(Q),
            "priors" => "[" * join(
                (_json(q) for q in priors),
                ", "
            ) * "]",
            "action" => string(a - 1),
            "mixed_action" => _json(μ),
        ], 0
    )
    println(io)
    return nothing
end

function export_not_eadmissible_witness(
        path::AbstractString, problem::DecisionProblem,
        action::Union{Symbol, AbstractString}; kw...
    )
    return _to_path(io -> export_not_eadmissible_witness(io, problem, action; kw...), path)
end

"""
    export_not_garbling_witness(io::IO, e′::Experiment, e::Experiment; optimizer=nothing,
                                rounding_tol=(1e-8, 1e-10, 1e-12))
    export_not_garbling_witness(path::AbstractString, e′, e; kw...)

Write the proof that `e′` is **not** a garbling of `e`: a decision problem in which
deciding after `e′` is worth strictly more than deciding after `e`, which a garbling
can never be. JSON with schema `"not-garbling-witness/1"`
([`NOT_GARBLING_WITNESS_SCHEMA`](@ref)): `schema`, `experiment` (the likelihood of
`e`, rows = signals), `garbled` (the likelihood of `e′`), `payoff` (the separating
payoff table, one action per signal of `e′`) and `prior` (uniform, so that every
state is visible).

The payoff table is found by the programme of [`separating_payoff_model`](@ref), by
any route of [`solve_program`](@ref). The solver is never trusted: before a byte is
written, both values are recomputed in exact arithmetic in the joint form of
[`value_with_information`](@ref) and the one of `e′` is checked to be strictly
larger. Any table that passes is a valid witness, whatever rounding it went through,
so a "no" found by a floating-point optimiser becomes an exact statement. Such a
witness exists whenever `e′` is not a garbling of `e`.

Both likelihoods must be exact ([`InexactCertificateError`](@ref) otherwise).
[`WitnessError`](@ref) is thrown when no table passes the check, which is the case
when `e′` is a garbling of `e`. The path form returns the path; the `IO` form
returns `nothing`.
"""
function export_not_garbling_witness(
        io::IO, e′::Experiment, e::Experiment;
        optimizer = nothing, rounding_tol = _ROUNDING_TOLS
    )
    _require_exact("likelihood", e.likelihood)
    _require_exact("likelihood of the garbled experiment", e′.likelihood)
    found = _separating_payoff(e′, e; optimizer, rounding_tol)
    found === nothing &&
        throw(
        WitnessError(
            "no payoff table under which the first experiment is worth " *
                "strictly more than the second passed the exact check; the " *
                "first is a garbling of the second, or the optimiser's " *
                "answer could not be verified"
        )
    )
    V, prior = found
    _write_object(
        io,
        Pair{String, String}[
            "schema" => _json_string(NOT_GARBLING_WITNESS_SCHEMA),
            "experiment" => _json(e.likelihood),
            "garbled" => _json(e′.likelihood),
            "payoff" => _json(V), "prior" => _json(prior),
        ], 0
    )
    println(io)
    return nothing
end

function export_not_garbling_witness(
        path::AbstractString, e′::Experiment, e::Experiment;
        kw...
    )
    return _to_path(io -> export_not_garbling_witness(io, e′, e; kw...), path)
end

# Track 3 exact certificates
# --------------------------

"""
    REDUNDANT_GENERATOR_WITNESS_SCHEMA

The schema identifier, `"redundant-generator-witness/1"`, written by
[`export_redundant_generator_witness`](@ref).
"""
const REDUNDANT_GENERATOR_WITNESS_SCHEMA = "redundant-generator-witness/1"

"""
    STOCHASTIC_DOMINANCE_SCHEMA

The schema identifier, `"stochastic-dominance-certificate/1"`, written by
[`export_stochastic_dominance_certificate`](@ref).
"""
const STOCHASTIC_DOMINANCE_SCHEMA = "stochastic-dominance-certificate/1"

"""
    INFO_GAP_CERTIFICATE_SCHEMA

The schema identifier, `"info-gap-certificate/1"`, written by
[`export_info_gap_certificate`](@ref).
"""
const INFO_GAP_CERTIFICATE_SCHEMA = "info-gap-certificate/1"

"""
    GUARDRAIL_CERTIFICATE_SCHEMA

The schema identifier, `"guardrail-certificate/1"`, written by
[`export_guardrail_certificate`](@ref).
"""
const GUARDRAIL_CERTIFICATE_SCHEMA = "guardrail-certificate/1"

"""
    VOI_CERTIFICATE_SCHEMA

The schema identifier, `"voi-certificate/1"`, written by
[`export_voi_certificate`](@ref).
"""
const VOI_CERTIFICATE_SCHEMA = "voi-certificate/1"

"""
    ROBUST_VOI_CERTIFICATE_SCHEMA

The schema identifier, `"robust-voi-certificate/1"`, written by
[`export_robust_voi_certificate`](@ref).
"""
const ROBUST_VOI_CERTIFICATE_SCHEMA = "robust-voi-certificate/1"

"""
    CONCEPTION_ROBUSTNESS_SCHEMA

The schema identifier, `"conception-robustness/1"`, written by
[`export_conception_robustness_certificate`](@ref).
"""
const CONCEPTION_ROBUSTNESS_SCHEMA = "conception-robustness/1"

"""
    export_redundant_generator_witness(io::IO, credal::CredalSet, index::Integer;
                                       optimizer=nothing,
                                       rounding_tol=(1e-8, 1e-10, 1e-12))
    export_redundant_generator_witness(path::AbstractString, credal::CredalSet,
                                       index::Integer; kw...)

Write the proof that generating point `index` (1-based) of `credal` lies in the convex
hull of the remaining generators, as JSON with schema `"redundant-generator-witness/1"`
([`REDUNDANT_GENERATOR_WITNESS_SCHEMA`](@ref)), backed by Lean's
`Certificate.RawRedundantGenerator.accepts_sound` and `prune_redundant_*`.

The credal set must have exact (`Rational` or integer) probabilities
([`InexactCertificateError`](@ref) otherwise). The witness weights are obtained from
[`generator_redundancy_model`](@ref) and verified in exact arithmetic before writing
(`weights[index] == 0`, `weights >= 0`, `sum(weights) == 1`, and the mixture equals
`credal.points[index]`). Throws [`WitnessError`](@ref) when generator `index` is not
redundant.
"""
function export_redundant_generator_witness(
        io::IO, credal::CredalSet, index::Integer;
        optimizer = nothing,
        rounding_tol = _ROUNDING_TOLS
    )
    K = length(credal.points)
    1 <= index <= K || throw(ArgumentError("index $index out of range 1:$K"))
    K >= 2 ||
        throw(ArgumentError("export_redundant_generator_witness needs at least 2 generators"))
    foreach(q -> _require_exact("credal set", q), credal.points)
    prog = generator_redundancy_model(credal, index; atol = 0)
    sol = solve_program(prog; optimizer, rounding_tol)
    sol.status === :optimal ||
        throw(
        WitnessError(
            "generator $index is not redundant: no convex combination of " *
                "the remaining generators reproduces it"
        )
    )
    λ_raw = sol.exact ? sol.values.λ : _clean_weights(sol.values.λ)
    λ_raw === nothing &&
        throw(
        ExactVerificationError(
            :generator_redundancy,
            "the rounded weights do not verify exactly"
        )
    )
    # Expand weights to full length K with zero at `index`.
    weights = Vector{_BigRat}(undef, K)
    j = 0
    for k in 1:K
        if k == index
            weights[k] = zero(_BigRat)
        else
            j += 1
            weights[k] = _BigRat(λ_raw[j])
        end
    end
    S = length(credal.states)
    ok = iszero(weights[index]) && all(>=(0), weights) && isone(sum(weights)) &&
        all(
        s -> sum(weights[k] * _BigRat(credal.points[k][s]) for k in 1:K) ==
            _BigRat(credal.points[index][s]), 1:S
    )
    ok ||
        throw(WitnessError("the weights for generator $index did not pass the exact check"))
    _write_object(
        io,
        Pair{String, String}[
            "schema" => _json_string(REDUNDANT_GENERATOR_WITNESS_SCHEMA),
            "priors" => "[" * join(
                (
                    _json(q)
                        for q in credal.points
                ),
                ", "
            ) * "]",
            "generator" => string(index - 1),
            "weights" => _json(weights),
        ], 0
    )
    println(io)
    return nothing
end

function export_redundant_generator_witness(
        path::AbstractString, credal::CredalSet,
        index::Integer; kw...
    )
    return _to_path(
        io -> export_redundant_generator_witness(io, credal, index; kw...),
        path
    )
end

"""
    export_stochastic_dominance_certificate(io::IO, problem::DecisionProblem; order=1)
    export_stochastic_dominance_certificate(path::AbstractString, problem::DecisionProblem;
                                            order=1)

Write an exact certificate for [`StochasticDominance`](@ref)`(; order)` (`order = 1` for
FSD or `order = 2` for SSD), as JSON with schema `"stochastic-dominance-certificate/1"`
([`STOCHASTIC_DOMINANCE_SCHEMA`](@ref)), backed by Lean's
`Certificate.RawStochasticDominance.accepts_sound`, `strictFSD_iff_on_support`, and
`strictSSD_iff_on_support`.

Requires exact (`Rational` or integer) payoffs and a single exact prior
([`InexactCertificateError`](@ref) otherwise). Records the exact zero-based `undominated`
action set and a `[dominated, dominator]` pair in `dominated_by` for every omitted action.
"""
function export_stochastic_dominance_certificate(
        io::IO, problem::DecisionProblem;
        order::Integer = 1
    )
    _no_sample(problem, :export_stochastic_dominance_certificate)
    prior = _prior(problem, :export_stochastic_dominance_certificate)
    Q = _feasible_Q(problem)
    _require_exact("payoff", Q)
    _require_exact("prior", prior)
    res = decide(problem, StochasticDominance(; order); atol = 0, rtol = 0)
    actions = feasible_actions(problem)
    idx_map = Dict(a => i for (i, a) in enumerate(actions))
    undom = [idx_map[a] for a in res.chosen]
    dom_pairs = String[]
    for (i, a) in enumerate(actions)
        if haskey(res.details.dominated_by, a)
            b = idx_map[res.details.dominated_by[a]]
            push!(dom_pairs, "[$(i - 1), $(b - 1)]")
        end
    end
    claims_io = IOBuffer()
    _write_object(
        claims_io,
        Pair{String, String}[
            "undominated" => _json_indices(undom),
            "dominated_by" => "[" * join(dom_pairs, ", ") * "]",
        ],
        2
    )
    _write_object(
        io,
        Pair{String, String}[
            "schema" => _json_string(STOCHASTIC_DOMINANCE_SCHEMA),
            "actions" => _json(actions),
            "states" => _json(problem.payoff.states),
            "payoff" => _json(Q),
            "prior" => _json(prior),
            "order" => string(Int(order)),
            "claims" => String(take!(claims_io)),
        ], 0
    )
    println(io)
    return nothing
end

function export_stochastic_dominance_certificate(
        path::AbstractString,
        problem::DecisionProblem; kw...
    )
    return _to_path(io -> export_stochastic_dominance_certificate(io, problem; kw...), path)
end

# Exact greedy shift witness `(α, threshold, shift)` matching `_tv_ball_robustness` and
# Lean's `guaranteedAt_of_greedy_drop`.
function _tv_ball_robustness_witness(
        q::AbstractVector, p0::AbstractVector,
        requirement::Real
    )
    qv = [_BigRat(x) for x in q]
    p0v = [_BigRat(x) for x in p0]
    req = _BigRat(requirement)
    nom = dot(qv, p0v)
    nom < req && return nothing
    n = length(qv)
    qmin = minimum(qv)
    if qmin >= req
        δ = [qv[j] > qmin ? p0v[j] : zero(_BigRat) for j in 1:n]
        return one(_BigRat), qmin, δ
    end
    order = sortperm(qv; rev = true)
    need = nom - req
    used = zero(_BigRat)
    δ = zeros(_BigRat, n)
    thresh = qmin
    for j in order
        drop = qv[j] - qmin
        drop > 0 || break
        mass = p0v[j]
        iszero(mass) && continue
        step = mass * drop
        if step >= need
            take = need // drop
            δ[j] = take
            used += take
            thresh = qv[j]
            return min(one(_BigRat), used), thresh, δ
        end
        δ[j] = mass
        used += mass
        need -= step
        thresh = qv[j]
    end
    return min(one(_BigRat), used), thresh, δ
end

"""
    export_info_gap_certificate(io::IO, problem::DecisionProblem, action, requirement)
    export_info_gap_certificate(path::AbstractString, problem::DecisionProblem, action,
                                requirement)

Write an exact total-variation info-gap robustness certificate for `action` meeting
`requirement`, as JSON with schema `"info-gap-certificate/1"`
([`INFO_GAP_CERTIFICATE_SCHEMA`](@ref)), backed by Lean's
`Certificate.RawInfoGap.accepts_sound` and `guaranteedAt_of_greedy_drop`.

Requires exact (`Rational` or integer) payoffs, prior, and `requirement`
([`InexactCertificateError`](@ref) otherwise). Records the exact robustness `horizon` `α`,
the threshold payoff `t`, and the greedy mass shift `δ*`, verified in exact arithmetic
before writing. Throws [`WitnessError`](@ref) when the nominal expected payoff is already
strictly below `requirement` (no positive or zero horizon guarantees `requirement`).
"""
function export_info_gap_certificate(
        io::IO, problem::DecisionProblem,
        action::Union{Symbol, AbstractString},
        requirement::Real
    )
    _no_sample(problem, :export_info_gap_certificate)
    prior = _prior(problem, :export_info_gap_certificate)
    Q = _feasible_Q(problem)
    _require_exact("payoff", Q)
    _require_exact("prior", prior)
    _is_exact(typeof(requirement)) ||
        throw(InexactCertificateError("requirement", typeof(requirement)))
    label = Symbol(action)
    actions = feasible_actions(problem)
    a = findfirst(==(label), actions)
    a === nothing &&
        throw(ArgumentError("$label is not among the feasible actions $actions"))
    row = collect(view(Q, a, :))
    found = _tv_ball_robustness_witness(row, prior, requirement)
    found === nothing &&
        throw(
        WitnessError(
            "nominal expected payoff of $label is already below " *
                "$requirement: the action does not guarantee the requirement " *
                "at any total-variation horizon"
        )
    )
    α, thresh, δ = found
    # Verify every condition of `RawInfoGap.Accepts` in exact arithmetic before writing.
    qv = [_BigRat(x) for x in row]
    p0v = [_BigRat(x) for x in prior]
    qmin = minimum(qv)
    req = _BigRat(requirement)
    ok = zero(_BigRat) <= α <= one(_BigRat) &&
        all(j -> zero(_BigRat) <= δ[j] <= p0v[j], eachindex(δ)) &&
        sum(δ) <= α &&
        qmin <= thresh &&
        all(j -> !(qv[j] > thresh) || δ[j] == p0v[j], eachindex(δ)) &&
        all(j -> !(qv[j] < thresh) || iszero(δ[j]), eachindex(δ)) &&
        iszero((thresh - qmin) * (α - sum(δ))) &&
        dot(p0v, qv) - sum(δ[j] * (qv[j] - qmin) for j in eachindex(δ)) >= req
    ok ||
        throw(WitnessError("the info-gap greedy shift witness did not pass the exact check"))
    _write_object(
        io,
        Pair{String, String}[
            "schema" => _json_string(INFO_GAP_CERTIFICATE_SCHEMA),
            "states" => _json(problem.payoff.states),
            "payoff_row" => _json(row),
            "prior" => _json(prior),
            "requirement" => _json(requirement),
            "horizon" => _json(α),
            "threshold" => _json(thresh),
            "shift" => _json(δ),
        ], 0
    )
    println(io)
    return nothing
end

function export_info_gap_certificate(
        path::AbstractString, problem::DecisionProblem,
        action::Union{Symbol, AbstractString},
        requirement::Real
    )
    return _to_path(
        io -> export_info_gap_certificate(io, problem, action, requirement),
        path
    )
end

"""
    export_guardrail_certificate(io::IO, problem::DecisionProblem,
                                 guardrails::AbstractVector{<:ChanceGuardrail};
                                 optimizer=nothing, rounding_tol=(1e-8, 1e-10, 1e-12))
    export_guardrail_certificate(path::AbstractString, problem::DecisionProblem,
                                 guardrails::AbstractVector{<:ChanceGuardrail}; kw...)

Write an exact chance-constrained Safe Minimum Standard guardrail certificate as JSON with
schema `"guardrail-certificate/1"` ([`GUARDRAIL_CERTIFICATE_SCHEMA`](@ref)), backed by
Lean's `Certificate.RawGuardrail.accepts_sound` and `guardrail_strong_duality_optimal`.

Requires exact (`Rational` or integer) primary payoffs, prior, guardrail payoffs,
thresholds, and confidence floors ([`InexactCertificateError`](@ref) otherwise), with
`min_expected === nothing` on every guardrail. Solves both the primal policy LP and the
exact dual shadow-price LP ([`guardrail_dual_model`](@ref)), verifies primal feasibility,
dual feasibility, zero duality gap, and `shadow_cost_mixed = naive_value - mixed_value` in
exact `Rational{BigInt}` arithmetic before writing, and throws [`WitnessError`](@ref) if
the guardrails are infeasible or exact certification fails.
"""
function export_guardrail_certificate(
        io::IO,
        problem::DecisionProblem,
        guardrails::AbstractVector{<:ChanceGuardrail};
        optimizer = nothing,
        rounding_tol = _ROUNDING_TOLS
    )
    prior = _validate_guardrails(problem, guardrails, :export_guardrail_certificate)
    Q = _feasible_Q(problem)
    _require_exact("payoff", Q)
    _require_exact("prior", prior)
    for g in guardrails
        g.min_expected === nothing ||
            throw(
            ArgumentError(
                "export_guardrail_certificate supports chance-only guardrails " *
                    "(got min_expected = $(g.min_expected) on :$(g.name))"
            )
        )
        _require_exact("guardrail payoff :$(g.name)", g.payoff.Q)
        _is_exact(typeof(g.threshold)) ||
            throw(InexactCertificateError("guardrail threshold :$(g.name)", typeof(g.threshold)))
        _is_exact(typeof(g.min_prob)) ||
            throw(InexactCertificateError("guardrail min_prob :$(g.name)", typeof(g.min_prob)))
    end

    aud = guardrail_audit(problem, guardrails; optimizer, rounding_tol)
    aud.feasible ||
        throw(WitnessError("the chance-constrained guardrail LP is infeasible"))
    aud.dual_y0 === nothing &&
        throw(WitnessError("exact dual shadow-price witness could not be obtained"))

    actions = aud.actions
    na = length(actions)
    m = length(guardrails)
    p_rat = [_BigRat(x) for x in prior]
    Q_rat = [_BigRat(Q[a, j]) for a in 1:na, j in axes(Q, 2)]
    eu_rat = [sum(Q_rat[a, j] * p_rat[j] for j in axes(Q_rat, 2)) for a in 1:na]
    naive_rat = maximum(eu_rat)

    g_mats = Matrix{_BigRat}[
        _BigRat.(_feasible_rows(problem, g.payoff.Q)) for g in guardrails
    ]
    thr_rat = _BigRat[_BigRat(g.threshold) for g in guardrails]
    conf_rat = _BigRat[_BigRat(g.min_prob) for g in guardrails]
    sat_rat = Matrix{_BigRat}(undef, m, na)
    for k in 1:m, a in 1:na
        acc = zero(_BigRat)
        M = g_mats[k]
        for j in axes(M, 2)
            if M[a, j] >= thr_rat[k]
                acc += p_rat[j]
            end
        end
        sat_rat[k, a] = acc
    end

    μ_rat = _BigRat[_BigRat(x) for x in aud.mixed_policy]
    y0_rat = _BigRat(aud.dual_y0)
    y_rat = _BigRat[_BigRat(x) for x in aud.dual_y]
    mv_rat = sum(μ_rat[a] * eu_rat[a] for a in 1:na)
    sc_rat = naive_rat - mv_rat
    dual_obj = y0_rat - sum(y_rat[k] * conf_rat[k] for k in 1:m)

    # Exact verification matching Lean's `RawGuardrail.Accepts`.
    primal_ok = length(μ_rat) == na &&
        all(x -> x >= zero(_BigRat), μ_rat) &&
        sum(μ_rat) == one(_BigRat) &&
        all(k -> sum(μ_rat[a] * sat_rat[k, a] for a in 1:na) >= conf_rat[k], 1:m)
    dual_ok = length(y_rat) == m &&
        all(v -> v >= zero(_BigRat), y_rat) &&
        all(a -> y0_rat - sum(y_rat[k] * sat_rat[k, a] for k in 1:m) >= eu_rat[a], 1:na)
    gap_ok = (mv_rat == dual_obj) && (sc_rat >= zero(_BigRat))
    (primal_ok && dual_ok && gap_ok) ||
        throw(
        WitnessError(
            "the guardrail primal-dual witness did not pass exact verification " *
                "(primal=$primal_ok, dual=$dual_ok, zero_gap=$gap_ok)"
        )
    )

    g_mats_json = "[" * join((_json(M) for M in g_mats), ", ") * "]"
    _write_object(
        io,
        Pair{String, String}[
            "schema" => _json_string(GUARDRAIL_CERTIFICATE_SCHEMA),
            "actions" => _json(actions),
            "states" => _json(problem.payoff.states),
            "payoff" => _json(Q_rat),
            "prior" => _json(p_rat),
            "guardrail_names" => _json(aud.guardrail_names),
            "guardrail_payoffs" => g_mats_json,
            "thresholds" => _json(thr_rat),
            "confidences" => _json(conf_rat),
            "naive_value" => _json(naive_rat),
            "mixed_policy" => _json(μ_rat),
            "mixed_value" => _json(mv_rat),
            "shadow_cost_mixed" => _json(sc_rat),
            "dual_y0" => _json(y0_rat),
            "dual_y" => _json(y_rat),
        ],
        0
    )
    println(io)
    return nothing
end

function export_guardrail_certificate(
        path::AbstractString,
        problem::DecisionProblem,
        guardrails::AbstractVector{<:ChanceGuardrail};
        kw...
    )
    return _to_path(
        io -> export_guardrail_certificate(io, problem, guardrails; kw...),
        path
    )
end

"""
    export_voi_certificate(io::IO, problem::DecisionProblem;
                           partition=nothing, experiment=nothing,
                           joint_experiments=nothing)
    export_voi_certificate(path::AbstractString, problem::DecisionProblem; kw...)

Write an exact value-of-information certificate as JSON with schema `"voi-certificate/1"`
([`VOI_CERTIFICATE_SCHEMA`](@ref)), backed by Lean's `Certificate.RawVOI.accepts_sound`
and `Finite/ConjunctiveVOI.lean`.

Requires exact (`Rational` or integer) payoffs, single prior, and (when provided)
experiment likelihoods and cost ([`InexactCertificateError`](@ref) otherwise). Records
exact `act_now_value` and `evpi`, and optionally:

- `partition`: state partition (encoded as zero-based cell indices) and exact `evppi`;
- `experiment`: `signals`, `likelihood`, `cost`, `value_with_information`, `evsi`, and
  `enbs`;
- `joint_experiments`: a pair `(e1, e2)` of [`Experiment`](@ref)s on the same states,
  recording both likelihoods, `joint_evsi_1`, `joint_evsi_2`, `joint_evsi`, exact
  `joint_synergy = joint_evsi − joint_evsi_1 − joint_evsi_2`, and boolean `superadditive`.

All bounds (`0 ≤ evpi`, `0 ≤ evppi ≤ evpi`, `0 ≤ evsi ≤ evpi`,
`max(evsi₁, evsi₂) ≤ joint_evsi ≤ evpi`) are checked in exact `Rational{BigInt}`
arithmetic before writing.
"""
function export_voi_certificate(
        io::IO,
        problem::DecisionProblem;
        partition::Union{Nothing, AbstractVector} = nothing,
        experiment::Union{Nothing, Experiment} = nothing,
        joint_experiments::Union{
            Nothing, Tuple{Experiment, Experiment}, AbstractVector{<:Experiment},
        } = nothing
    )
    _no_sample(problem, :export_voi_certificate)
    prior = _prior(problem, :export_voi_certificate)
    Q = _feasible_Q(problem)
    _require_exact("payoff", Q)
    _require_exact("prior", prior)
    actions = feasible_actions(problem)
    states = problem.payoff.states
    na, ns = size(Q)

    Q_rat = Matrix{_BigRat}(_BigRat.(Q))
    p_rat = _BigRat[_BigRat(x) for x in prior]
    v0_rat = maximum(Q_rat * p_rat)
    best_by_state = _BigRat[maximum(view(Q_rat, :, j)) for j in 1:ns]
    evpi_rat = dot(p_rat, best_by_state) - v0_rat
    evpi_rat >= zero(_BigRat) ||
        throw(WitnessError("exact EVPI check failed (negative EVPI)"))

    fields = Pair{String, String}[
        "schema" => _json_string(VOI_CERTIFICATE_SCHEMA),
        "actions" => _json(actions),
        "states" => _json(states),
        "payoff" => _json(Q_rat),
        "prior" => _json(p_rat),
        "act_now_value" => _json(v0_rat),
        "evpi" => _json(evpi_rat),
    ]

    if partition !== nothing
        length(partition) == ns ||
            throw(
            ArgumentError(
                "the partition has $(length(partition)) entries for the $ns " *
                    "states of the payoff table"
            )
        )
        cols_list = _cell_columns(partition)
        part_ids = Vector{Int}(undef, ns)
        for (ci, cols) in enumerate(cols_list)
            for j in cols
                part_ids[j] = ci - 1
            end
        end
        evppi_inf = sum(
            cols -> maximum(view(Q_rat, :, cols) * view(p_rat, cols)),
            cols_list
        )
        evppi_rat = evppi_inf - v0_rat
        (zero(_BigRat) <= evppi_rat <= evpi_rat) ||
            throw(WitnessError("exact EVPPI bounds check failed"))
        push!(
            fields,
            "partition" => "[" * join(part_ids, ", ") * "]",
            "evppi" => _json(evppi_rat)
        )
    end

    if experiment !== nothing
        _check_states(experiment, states, "payoff table")
        _require_exact("likelihood", experiment.likelihood)
        _is_exact(typeof(experiment.cost)) ||
            throw(InexactCertificateError("experiment cost", typeof(experiment.cost)))
        L_rat = Matrix{_BigRat}(_BigRat.(experiment.likelihood))
        cost_rat = _BigRat(experiment.cost)
        vwi_rat = _joint_value(Q_rat, p_rat, L_rat)
        evsi_rat = vwi_rat - v0_rat
        enbs_rat = evsi_rat - cost_rat
        (zero(_BigRat) <= evsi_rat <= evpi_rat) ||
            throw(WitnessError("exact EVSI bounds check failed"))
        push!(
            fields,
            "signals" => _json(experiment.signals),
            "likelihood" => _json(L_rat),
            "cost" => _json(cost_rat),
            "value_with_information" => _json(vwi_rat),
            "evsi" => _json(evsi_rat),
            "enbs" => _json(enbs_rat)
        )
    end

    if joint_experiments !== nothing
        e1, e2 = if joint_experiments isa Tuple{Experiment, Experiment}
            joint_experiments
        else
            length(joint_experiments) == 2 ||
                throw(
                ArgumentError(
                    "joint_experiments must contain exactly 2 experiments, got " *
                        "$(length(joint_experiments))"
                )
            )
            (joint_experiments[1], joint_experiments[2])
        end
        _check_states(e1, states, "payoff table")
        _check_states(e2, states, "payoff table")
        _require_exact("first joint experiment likelihood", e1.likelihood)
        _require_exact("second joint experiment likelihood", e2.likelihood)
        L1_rat = Matrix{_BigRat}(_BigRat.(e1.likelihood))
        L2_rat = Matrix{_BigRat}(_BigRat.(e2.likelihood))
        Lj_rat = _kron_likelihood_typed(L1_rat, L2_rat, _BigRat)
        evsi1_rat = _joint_value(Q_rat, p_rat, L1_rat) - v0_rat
        evsi2_rat = _joint_value(Q_rat, p_rat, L2_rat) - v0_rat
        evsi_j_rat = _joint_value(Q_rat, p_rat, Lj_rat) - v0_rat
        syn_rat = evsi_j_rat - evsi1_rat - evsi2_rat
        is_super = syn_rat > zero(_BigRat)
        ok_joint = zero(_BigRat) <= evsi1_rat <= evsi_j_rat &&
            zero(_BigRat) <= evsi2_rat <= evsi_j_rat &&
            evsi_j_rat <= evpi_rat
        ok_joint ||
            throw(WitnessError("exact conjunctive joint-experiment VOI bounds check failed"))
        push!(
            fields,
            "joint_signals_1" => _json(e1.signals),
            "joint_likelihood_1" => _json(L1_rat),
            "joint_signals_2" => _json(e2.signals),
            "joint_likelihood_2" => _json(L2_rat),
            "joint_evsi_1" => _json(evsi1_rat),
            "joint_evsi_2" => _json(evsi2_rat),
            "joint_evsi" => _json(evsi_j_rat),
            "joint_synergy" => _json(syn_rat),
            "superadditive" => is_super ? "true" : "false"
        )
    end

    _write_object(io, fields, 0)
    println(io)
    return nothing
end

function export_voi_certificate(
        path::AbstractString,
        problem::DecisionProblem;
        kw...
    )
    return _to_path(io -> export_voi_certificate(io, problem; kw...), path)
end

"""
    export_robust_voi_certificate(io::IO, problem::DecisionProblem;
                                  optimizer=nothing,
                                  rounding_tol=(1e-8, 1e-10, 1e-12))
    export_robust_voi_certificate(path::AbstractString, problem::DecisionProblem; kw...)

Write an exact credal EVPI envelope certificate as JSON with schema
`"robust-voi-certificate/1"` ([`ROBUST_VOI_CERTIFICATE_SCHEMA`](@ref)), backed by Lean's
`Certificate.RawRobustVOI.accepts_sound` and `Finite/Envelope.lean`.

Requires exact (`Rational` or integer) payoffs and credal generating priors (or a single
exact prior read as a one-point credal set; [`InexactCertificateError`](@ref) otherwise).
Certifies both endpoints of the single-prior EVPI envelope over the entire convex hull
`conv(P)`:

- **Lower bound**: exact generating-point index `lower_generator` attaining
  `lower = min_k EVPI(p_k) ≤ EVPI(p)` for every `p ∈ conv(P)` (concavity of EVPI).
- **Upper bound**: primal convex weights `upper_weights` (`λ* ∈ Δ(K)`) giving
  `upper_prior = Σ_k λ*_k p_k` with `EVPI(upper_prior) = upper`, paired with a minimax
  expected-regret dual mixed action `dual_action_weights` (`μ* ∈ Δ(A)`) from
  [`evpi_envelope_dual_model`](@ref) proving
  `perfectValue(p_k) − Σ_a μ*_a E[a, k] ≤ upper` at every generator `k`, hence
  `EVPI(p) ≤ upper` for every `p ∈ conv(P)`.

Every primal and dual inequality is verified in exact `Rational{BigInt}` arithmetic before
a byte is written.
"""
function export_robust_voi_certificate(
        io::IO,
        problem::DecisionProblem;
        optimizer = nothing,
        rounding_tol = _ROUNDING_TOLS
    )
    _no_sample(problem, :export_robust_voi_certificate)
    v = _credal_view(problem, :export_robust_voi_certificate)
    Q, priors = v.Q, v.priors
    _require_exact("payoff", Q)
    foreach(q -> _require_exact("credal set", q), priors)
    actions = feasible_actions(problem)
    states = problem.payoff.states
    na, ns = size(Q)
    K = length(priors)

    Q_rat = Matrix{_BigRat}(_BigRat.(Q))
    P_rat = [_BigRat[_BigRat(x) for x in q] for q in priors]
    E_rat = Matrix{_BigRat}(undef, na, K)
    best_by_state = _BigRat[maximum(view(Q_rat, :, j)) for j in 1:ns]
    perfect_rat = Vector{_BigRat}(undef, K)
    members_rat = Vector{_BigRat}(undef, K)
    for k in 1:K
        ek = Q_rat * P_rat[k]
        for a in 1:na
            E_rat[a, k] = ek[a]
        end
        pk = dot(P_rat[k], best_by_state)
        perfect_rat[k] = pk
        members_rat[k] = pk - maximum(ek)
    end

    lower_idx = argmin(members_rat)
    lower_rat = members_rat[lower_idx]

    # Solve primal upper-envelope LP and dual minimax-regret LP.
    psol = solve_program(_evpi_envelope_program(E_rat, perfect_rat); optimizer, rounding_tol)
    psol.status === :optimal || throw(LinearProgramError(:evpi_envelope, psol.status))
    dsol = solve_program(
        _evpi_envelope_dual_program(E_rat, perfect_rat); optimizer, rounding_tol
    )
    dsol.status === :optimal || throw(LinearProgramError(:evpi_envelope_dual, dsol.status))

    λ_clean = psol.exact ? psol.values.λ : _clean_weights(psol.values.λ)
    μ_clean = dsol.exact ? dsol.values.μ : _clean_weights(dsol.values.μ)
    (λ_clean === nothing || μ_clean === nothing) &&
        throw(
        ExactVerificationError(
            :robust_voi_certificate,
            "rounded primal or dual weights could not be verified exactly"
        )
    )
    λ_rat = _BigRat[_BigRat(x) for x in λ_clean]
    μ_rat = _BigRat[_BigRat(x) for x in μ_clean]

    upper_prior_rat = _BigRat[
        sum(λ_rat[k] * P_rat[k][j] for k in 1:K) for j in 1:ns
    ]
    upper_eu = Q_rat * upper_prior_rat
    upper_rat = dot(upper_prior_rat, best_by_state) - maximum(upper_eu)

    # Exact verification matching Lean's `RawRobustVOI.Accepts`.
    priors_ok = all(q -> all(>=(zero(_BigRat)), q) && isone(sum(q)), P_rat)
    lower_ok = members_rat[lower_idx] == lower_rat && all(m -> lower_rat <= m, members_rat)
    primal_ok = length(λ_rat) == K && all(>=(zero(_BigRat)), λ_rat) && isone(sum(λ_rat))
    dual_ok = length(μ_rat) == na && all(>=(zero(_BigRat)), μ_rat) && isone(sum(μ_rat)) &&
        all(
        k -> perfect_rat[k] - sum(μ_rat[a] * E_rat[a, k] for a in 1:na) <= upper_rat,
        1:K
    )
    (priors_ok && lower_ok && primal_ok && dual_ok) ||
        throw(
        WitnessError(
            "the robust EVPI primal-dual envelope witness did not pass exact " *
                "verification (priors=$priors_ok, lower=$lower_ok, primal=$primal_ok, " *
                "dual=$dual_ok)"
        )
    )

    priors_json = "[" * join((_json(q) for q in P_rat), ", ") * "]"
    _write_object(
        io,
        Pair{String, String}[
            "schema" => _json_string(ROBUST_VOI_CERTIFICATE_SCHEMA),
            "actions" => _json(actions),
            "states" => _json(states),
            "payoff" => _json(Q_rat),
            "priors" => priors_json,
            "members" => _json(members_rat),
            "lower" => _json(lower_rat),
            "lower_generator" => string(lower_idx - 1),
            "upper" => _json(upper_rat),
            "upper_weights" => _json(λ_rat),
            "upper_prior" => _json(upper_prior_rat),
            "dual_action_weights" => _json(μ_rat),
        ],
        0
    )
    println(io)
    return nothing
end

function export_robust_voi_certificate(
        path::AbstractString,
        problem::DecisionProblem;
        kw...
    )
    return _to_path(io -> export_robust_voi_certificate(io, problem; kw...), path)
end

struct _ContestedWitness
    state::Int
    c1::Int
    c2::Int
    a1::Int
    a2::Int
end

function _find_contested_witnesses(
        Q_rats::Vector{Matrix{_BigRat}}, p_rat::Vector{_BigRat}
    )
    K = length(Q_rats)
    na, ns = size(Q_rats[1])
    witnesses = _ContestedWitness[]
    for s in 1:ns
        p_rat[s] > zero(_BigRat) || continue
        opt_sets = Vector{Vector{Int}}(undef, K)
        for k in 1:K
            Q = Q_rats[k]
            m = maximum(view(Q, :, s))
            opt_sets[k] = Int[a for a in 1:na if Q[a, s] == m]
        end
        found = nothing
        for c1 in 1:(K - 1)
            for c2 in (c1 + 1):K
                disjoint = true
                for a in opt_sets[c1]
                    if a in opt_sets[c2]
                        disjoint = false
                        break
                    end
                end
                if disjoint
                    found = _ContestedWitness(
                        s, c1, c2, first(opt_sets[c1]), first(opt_sets[c2])
                    )
                    break
                end
            end
            found !== nothing && break
        end
        found !== nothing && push!(witnesses, found)
    end
    return witnesses
end

function _verify_contested_witness(
        Q_rats::Vector{Matrix{_BigRat}}, w::_ContestedWitness, na::Int
    )
    Q1 = Q_rats[w.c1]
    Q2 = Q_rats[w.c2]
    s = w.state
    Q1[w.a2, s] < Q1[w.a1, s] || return false
    Q2[w.a1, s] < Q2[w.a2, s] || return false
    for a in 1:na
        Q1[a, s] <= Q1[w.a1, s] || return false
        Q2[a, s] <= Q2[w.a2, s] || return false
        (Q1[a, s] < Q1[w.a1, s] || Q2[a, s] < Q2[w.a2, s]) || return false
    end
    return true
end

function _witness_json(w::_ContestedWitness)
    return "{\"state\": $(w.state - 1), \"c1\": $(w.c1 - 1), \"c2\": $(w.c2 - 1), " *
        "\"a1\": $(w.a1 - 1), \"a2\": $(w.a2 - 1)}"
end

"""
    export_conception_robustness_certificate(io::IO, cs::ConceptionSet, belief;
                                             mode=:auto, atol=nothing)
    export_conception_robustness_certificate(path::AbstractString, cs::ConceptionSet,
                                             belief; mode=:auto, atol=nothing)

Write an exact rational conception-robustness certificate for `cs` under single-prior
`belief` as JSON with schema `"conception-robustness/1"`
([`CONCEPTION_ROBUSTNESS_SCHEMA`](@ref)), backed by Lean's
`Certificate.RawConceptionRobustness.accepts_sound`, `unanimous_optimal_convex_hull`, and
`separating_pair_bounds_consensus`.

Supports two verified witness modes selected by `mode ∈ (:auto, :unanimous, :contested_post_info)`:

- `:unanimous`: witnesses a zero-based `unanimous_action` index whose expected utility
  beats or ties every rival action under every conception in `cs`, thereby proving
  optimality across the entire convex hull `conv(C)`.
- `:contested_post_info`: witnesses a list of distinct positive-probability states, each
  carrying a separating conception pair `(c1, c2)` and state-optimal actions `(a1, a2)`
  with disjoint optimal action sets (`Q[c1, a1, s] > Q[c1, a2, s]`,
  `Q[c2, a2, s] > Q[c2, a1, s]`, and no action simultaneously maximal in both `c1` and
  `c2`), thereby proving the exact upper bound
  `post_info_consensus_prob ≤ 1 − Σ_{s ∈ witnesses} p(s)` and strictly positive
  `residual_normative_conflict ≥ Σ_{s ∈ witnesses} p(s) > 0`.
- `:auto` (default): exports `:unanimous` when a unanimous prior-optimal action exists,
  otherwise `:contested_post_info` when a positive-probability pairwise-contested state
  exists.

Requires exact (`Rational` or integer) payoffs and prior ([`InexactCertificateError`](@ref)
otherwise) and exact zero tolerance (`atol = nothing` or `0`). Throws
[`WitnessError`](@ref) when no valid witness exists for the requested mode.
"""
function export_conception_robustness_certificate(
        io::IO,
        cs::ConceptionSet,
        belief::Union{AbstractBelief, AbstractVector{<:Real}};
        mode::Symbol = :auto,
        atol::Union{Nothing, Real} = nothing
    )
    mode in (:auto, :unanimous, :contested_post_info) ||
        throw(
        ArgumentError(
            "mode must be :auto, :unanimous, or :contested_post_info, got :$mode"
        )
    )
    if atol !== nothing && !(isfinite(atol) && iszero(atol))
        throw(
            ArgumentError(
                "export_conception_robustness_certificate certifies exact rational " *
                    "statements and requires atol = nothing or 0, got $atol"
            )
        )
    end
    bel = _conception_belief(cs, belief)
    if bel isa SampleBelief
        throw(
            BeliefFormError(
                :export_conception_robustness_certificate, :SampleBelief,
                "a certificate states exact numbers for a finite problem and a sample " *
                    "gives estimates; build the belief with FiniteBelief(sample)"
            )
        )
    end
    prior, _ = _conception_prior(cs, bel, :export_conception_robustness_certificate)
    _require_exact("prior", prior)
    K = length(cs)
    for k in 1:K
        _require_exact("payoff for conception :$(cs.names[k])", cs.payoffs[k].Q)
    end

    p_rat = _BigRat[_BigRat(x) for x in prior]
    Q_rats = Matrix{_BigRat}[Matrix{_BigRat}(_BigRat.(pt.Q)) for pt in cs.payoffs]
    na = length(cs.actions)
    (all(>=(zero(_BigRat)), p_rat) && isone(sum(p_rat))) ||
        throw(WitnessError("the prior did not pass exact simplex verification"))

    unanimous_idx = Int[]
    for a in 1:na
        is_opt_all = true
        for k in 1:K
            eu_k = Q_rats[k] * p_rat
            if eu_k[a] != maximum(eu_k)
                is_opt_all = false
                break
            end
        end
        is_opt_all && push!(unanimous_idx, a)
    end
    witnesses = _find_contested_witnesses(Q_rats, p_rat)

    chosen_mode = if mode === :auto
        if !isempty(unanimous_idx)
            :unanimous
        elseif !isempty(witnesses)
            :contested_post_info
        else
            throw(
                WitnessError(
                    "neither a unanimous prior-optimal action nor a positive-probability " *
                        "pairwise-contested state exists for this conception set"
                )
            )
        end
    else
        mode
    end

    payoffs_json = "[" * join((_json(Q) for Q in Q_rats), ", ") * "]"
    fields = Pair{String, String}[
        "schema" => _json_string(CONCEPTION_ROBUSTNESS_SCHEMA),
        "mode" => _json_string(String(chosen_mode)),
        "conceptions" => _json(cs.names),
        "actions" => _json(cs.actions),
        "states" => _json(cs.states),
        "prior" => _json(p_rat),
        "payoffs" => payoffs_json,
    ]

    if chosen_mode === :unanimous
        isempty(unanimous_idx) &&
            throw(
            WitnessError(
                "no action is simultaneously Bayes-optimal under every conception"
            )
        )
        a_star = first(unanimous_idx)
        verified = true
        for k in 1:K
            eu_k = Q_rats[k] * p_rat
            if eu_k[a_star] != maximum(eu_k)
                verified = false
                break
            end
        end
        verified ||
            throw(WitnessError("unanimous action witness failed exact verification"))
        push!(fields, "unanimous_action" => string(a_star - 1))
    else
        isempty(witnesses) &&
            throw(
            WitnessError(
                "no positive-probability state has a pairwise separating conception witness"
            )
        )
        res_lb = zero(_BigRat)
        seen_states = Set{Int}()
        for w in witnesses
            w.state in seen_states &&
                throw(WitnessError("duplicate state in contested witnesses"))
            push!(seen_states, w.state)
            _verify_contested_witness(Q_rats, w, na) ||
                throw(WitnessError("contested state witness failed exact verification"))
            res_lb += p_rat[w.state]
        end
        res_lb > zero(_BigRat) ||
            throw(WitnessError("contested witnesses carry zero prior probability mass"))
        cons_ub = one(_BigRat) - res_lb
        push!(
            fields,
            "contested_witnesses" => "[" * join((_witness_json(w) for w in witnesses), ", ") * "]",
            "consensus_upper_bound" => _json(cons_ub),
            "residual_conflict_lower_bound" => _json(res_lb)
        )
    end

    _write_object(io, fields, 0)
    println(io)
    return nothing
end

function export_conception_robustness_certificate(
        path::AbstractString,
        cs::ConceptionSet,
        belief::Union{AbstractBelief, AbstractVector{<:Real}};
        kw...
    )
    return _to_path(
        io -> export_conception_robustness_certificate(io, cs, belief; kw...),
        path
    )
end
