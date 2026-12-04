# Experiments: information sources as likelihood matrices, Bayesian inversion, garbling,
# the garbling test and deficiency.

# `nothing` if every column of `L` is a probability vector within `atol`.
function _stochastic_defect(L::AbstractMatrix, atol::Real)
    for j in axes(L, 2)
        defect = _probability_defect(view(L, :, j), atol)
        defect === nothing || return "column $j $defect"
    end
    return nothing
end

"""
    Experiment(likelihood; signals, states=nothing, cost=0, atol)
    Experiment(k::FiniteKernel; cost=0, atol)

An information source over a finite state space. `likelihood[z, θ] = P(z | θ)`: rows
are signals and columns are states, so every **column** sums to one (exactly for
`Rational` entries, within `atol` otherwise); a matrix that is not column-stochastic
throws [`InvalidExperimentError`](@ref). `signals` labels the rows (default
`:z1, :z2, ...`). `states`, when given, labels the columns and is checked against the
payoff table of any problem the experiment is used with; without it only the number
of states is checked. `cost` is the price of running the experiment, in payoff units;
it is used only by [`enbs`](@ref).

The second form is available when FiniteKernels is loaded (`using FiniteKernels`); it
takes a kernel of that package from states to signals; its
`kernel_matrix` is already laid out signals-by-states. Several-axis spaces are
labelled as in [`FiniteBelief`](@ref).

```jldoctest
julia> e = Experiment([4//5 1//5; 1//5 4//5]; signals=[:negative, :positive]);

julia> size(e.likelihood)
(2, 2)
```
"""
struct Experiment{T <: Real, C <: Real}
    signals::Vector{Symbol}
    states::Union{Nothing, Vector{Symbol}}
    likelihood::Matrix{T}
    cost::C
    function Experiment{T, C}(
            signals::Vector{Symbol},
            states::Union{Nothing, Vector{Symbol}}, likelihood::Matrix{T},
            cost::C; atol::Real = _default_atol(T)
        ) where {T <: Real, C <: Real}
        isempty(likelihood) &&
            throw(
            InvalidExperimentError(
                "an experiment needs at least one signal and " *
                    "one state"
            )
        )
        length(signals) == size(likelihood, 1) ||
            throw(
            InvalidExperimentError(
                "$(length(signals)) signal labels for " *
                    "$(size(likelihood, 1)) rows of the likelihood"
            )
        )
        allunique(signals) ||
            throw(InvalidExperimentError("signal labels must be distinct, got $signals"))
        if states !== nothing
            length(states) == size(likelihood, 2) ||
                throw(
                InvalidExperimentError(
                    "$(length(states)) state labels for " *
                        "$(size(likelihood, 2)) columns of the " *
                        "likelihood"
                )
            )
            allunique(states) ||
                throw(InvalidExperimentError("state labels must be distinct, got $states"))
        end
        defect = _stochastic_defect(likelihood, atol)
        defect === nothing ||
            throw(
            InvalidExperimentError(
                "the likelihood must have rows = signals and " *
                    "columns = states, each column a probability " *
                    "vector, but $defect"
            )
        )
        isfinite(cost) || throw(ArgumentError("the cost must be finite, got $cost"))
        return new{T, C}(signals, states, likelihood, cost)
    end
end

function Experiment(
        likelihood::AbstractMatrix{T};
        signals = _default_labels("z", size(likelihood, 1)), states = nothing,
        cost::Real = 0, kw...
    ) where {T <: Real}
    E = T === Bool ? Int : T
    C = cost isa Bool ? Int(cost) : cost
    labels = states === nothing ? nothing : _labels(states)
    return Experiment{E, typeof(C)}(
        _labels(signals), labels, Matrix{E}(likelihood),
        C; kw...
    )
end

# Exact probability mass of N(μ, sd²) over [a, b] without tail cancellation.
function _normal_bin_mass(a::Float64, b::Float64, μ::Float64, sd::Float64)
    inv_s = inv(sqrt(2.0) * sd)
    ua = (a - μ) * inv_s
    ub = (b - μ) * inv_s
    if ua >= 0
        return max(0.5 * (erfc(ua) - erfc(ub)), 0.0)
    elseif ub <= 0
        return max(0.5 * (erfc(-ub) - erfc(-ua)), 0.0)
    end
    return max(1.0 - 0.5 * (erfc(-ua) + erfc(ub)), 0.0)
end

"""
    gaussian_experiment(means::AbstractVector{<:Real}, sd::Real; states=nothing,
                        bins=400, width=8, cost=0)

A measurement with normally distributed error, as a finite [`Experiment`](@ref): under
state `θ` the observation is `Normal(means[θ], sd)`, and the signal is the bin of a
regular grid that the observation falls in. The grid has `bins` bins and runs from
`minimum(means) − width × sd` to `maximum(means) + width × sd`.

`likelihood[z, θ]` is the normal probability integrated over bin `z`, normalised so that
each column sums to one (the mass beyond `width` standard deviations is below `1e-14` at
the default). The experiment is therefore a discretised version of the continuous
measurement, and its [`evsi`](@ref) approaches that of the continuous measurement as
`bins` grows; check convergence by doubling `bins`. The entries are `Float64`, so the
result is not exact arithmetic. `sd` must be positive (a measurement without error
reveals the partition of the states by their means; use [`evppi`](@ref)).

This is the experiment behind "learning by doing" with measurement error: `means` is
the row of the payoff table of the action that is tried, and the observed outcome
updates the weights of the hypotheses (Runge, Converse and Lyons 2011).

```jldoctest
julia> e = gaussian_experiment([0.0, 1.0], 0.5; states=[:low, :high], bins=200);

julia> p = DecisionProblem(PayoffTable([:a, :b], [:low, :high], [1.0 0.0; 0.0 1.0]),
                           [0.5, 0.5]);

julia> round(evsi(p, e); digits=3), evpi(p)
(0.341, 0.5)
```
"""
function gaussian_experiment(
        means::AbstractVector{<:Real}, sd::Real; states = nothing,
        bins::Integer = 400, width::Real = 8, cost::Real = 0
    )
    isempty(means) && throw(ArgumentError("gaussian_experiment needs at least one mean"))
    all(isfinite, means) || throw(ArgumentError("the means must be finite, got $means"))
    (isfinite(sd) && sd > 0) ||
        throw(ArgumentError("the standard deviation must be positive and finite, got $sd"))
    bins >= 2 || throw(ArgumentError("bins must be at least 2, got $bins"))
    (isfinite(width) && width > 0) ||
        throw(ArgumentError("width must be positive and finite, got $width"))
    lo = Float64(minimum(means)) - width * sd
    hi = Float64(maximum(means)) + width * sd
    step = (hi - lo) / bins
    sdf = Float64(sd)
    nbins = Int(bins)
    L = Matrix{Float64}(undef, nbins, length(means))
    for (j, mu) in enumerate(means)
        μ = Float64(mu)
        col_sum = 0.0
        for z in 1:nbins
            a = lo + (z - 1) * step
            b = lo + z * step
            v = _normal_bin_mass(a, b, μ, sdf)
            L[z, j] = v
            col_sum += v
        end
        if col_sum > 0
            L[:, j] ./= col_sum
        else
            mids = [lo + (z - 0.5) * step for z in 1:nbins]
            logw = [-abs2((x - μ) / sdf) / 2 for x in mids]
            top = maximum(logw)
            w = exp.(logw .- top)
            L[:, j] .= w ./ sum(w)
        end
    end
    return Experiment(L; signals = _default_labels("bin", bins), states, cost)
end

Base.eltype(::Type{<:Experiment{T}}) where {T} = T
Base.eltype(::Experiment{T}) where {T} = T

function Base.:(==)(a::Experiment, b::Experiment)
    return a.signals == b.signals && a.states == b.states &&
        a.likelihood == b.likelihood && a.cost == b.cost
end
function Base.hash(e::Experiment, h::UInt)
    return hash(e.cost, hash(e.likelihood, hash(e.states, hash(e.signals, hash(:E, h)))))
end

state_labels(e::Experiment) = e.states

"""
    signal_labels(e::Experiment) -> Vector{Symbol}

The signal labels of an experiment, in row order of its likelihood.
"""
signal_labels(e::Experiment) = e.signals

# The experiment's states must be the given ones (by label if it has labels, by count
# otherwise).
function _check_states(e::Experiment, states::Vector{Symbol}, what::AbstractString)
    if e.states === nothing
        size(e.likelihood, 2) == length(states) ||
            throw(
            InvalidExperimentError(
                "the likelihood has $(size(e.likelihood, 2)) " *
                    "columns for the $(length(states)) states of " *
                    "the $what"
            )
        )
    else
        e.states == states ||
            throw(
            LabelMismatchError(
                "states of the experiment against the $what", states,
                e.states
            )
        )
    end
    return nothing
end

"""
    random_experiment(rng, nz, n; T=Float64, signals, states=nothing, cost=0) -> Experiment

A random experiment with `nz` signals over `n` states, for tests and examples; each
column of the likelihood is drawn as in [`random_belief`](@ref).
"""
function random_experiment(
        rng::AbstractRNG, nz::Integer, n::Integer;
        T::Type{<:Real} = Float64, signals = _default_labels("z", nz),
        states = nothing, cost::Real = 0
    )
    L = reduce(hcat, [_random_probabilities(rng, T, nz) for _ in 1:n])
    return Experiment(L; signals, states, cost)
end

# Bayesian inversion
# ------------------

"""
    BayesianInversion

What [`bayes_invert`](@ref) returns. Fields:

- `signals`, `states`: the labels.
- `joint`: the matrix `joint[z, θ] = p(θ) · L[z, θ]`.
- `marginal`: the signal marginal `P(z) = Σ_θ joint[z, θ]`.
- `posteriors`: one entry per signal, the [`FiniteBelief`](@ref) `P(θ | z)`, or
  `nothing` for a signal of probability zero, where the posterior is undefined.
"""
struct BayesianInversion{T <: Real}
    signals::Vector{Symbol}
    states::Vector{Symbol}
    joint::Matrix{T}
    marginal::Vector{T}
    posteriors::Vector{Union{Nothing, FiniteBelief{T}}}
end

"""
    bayes_invert(prior::FiniteBelief, experiment::Experiment) -> BayesianInversion
    bayes_invert(prior::AbstractVector, experiment::Experiment) -> BayesianInversion

Bayes' rule for a prior over states and an experiment: the signal marginal
`P(z) = Σ_θ p(θ) L[z, θ]` and, for every signal, the posterior
`P(θ | z) = p(θ) L[z, θ] / P(z)`.

A signal of probability zero has no posterior. Its entry in `posteriors` is
`nothing`; it is never `NaN` and never an arbitrary distribution. (The value of
information does not need the division at all; see [`value_with_information`](@ref).)

```jldoctest
julia> prior = FiniteBelief([:low, :high], [3 // 5, 2 // 5]);

julia> test = Experiment([4//5 1//5; 1//5 4//5]; signals=[:negative, :positive]);

julia> inv = bayes_invert(prior, test);

julia> inv.marginal
2-element Vector{Rational{Int64}}:
 14//25
 11//25

julia> probabilities(inv.posteriors[2])
2-element Vector{Rational{Int64}}:
 3//11
 8//11
```
"""
function bayes_invert(prior::SampleBelief, ::Experiment)
    return throw(
        BeliefFormError(
            :bayes_invert, :SampleBelief,
            "a sample is updated by reweighting its draws; see " *
                "ImportanceSampling for the value of a study"
        )
    )
end
function bayes_invert(prior::FiniteBelief, experiment::Experiment)
    _check_states(experiment, prior.states, "prior")
    raw_joint = experiment.likelihood .* permutedims(prior.probabilities)
    R = eltype(raw_joint)
    T = R <: Integer ? Rational{promote_type(Int, R)} : R
    joint = T === R ? raw_joint : T.(raw_joint)
    marginal = vec(sum(joint; dims = 2))
    posteriors = Union{Nothing, FiniteBelief{T}}[]
    for z in eachindex(marginal)
        if iszero(marginal[z])
            push!(posteriors, nothing)
        else
            # Normalise by the row's own sum so that rounding cannot fail the check.
            probs = _is_exact(T) ? [joint[z, j] // marginal[z] for j in axes(joint, 2)] :
                joint[z, :] ./ marginal[z]
            push!(posteriors, FiniteBelief(prior.states, probs))
        end
    end
    return BayesianInversion{T}(
        experiment.signals, prior.states, joint, marginal,
        posteriors
    )
end

function bayes_invert(prior::AbstractVector{<:Real}, experiment::Experiment)
    states = experiment.states === nothing ? _default_labels("s", length(prior)) :
        experiment.states
    return bayes_invert(FiniteBelief(states, prior), experiment)
end

# Garbling
# --------

"""
    garble(experiment::Experiment, G; signals, cost=experiment.cost, atol) -> Experiment

The experiment obtained by passing the signal of `experiment` through the noisy
channel `G`, where `G[z′, z] = P(z′ | z)`: rows are the new signals, columns the old
ones, and every column sums to one. The likelihood of the result is `G * L`. By
Blackwell's theorem a garbled experiment is worth no more than the original to any
decision-maker with a single prior; see [`evsi`](@ref).

`G` that is not column-stochastic, or has the wrong number of columns, throws
[`InvalidExperimentError`](@ref).
"""
function garble(
        experiment::Experiment, G::AbstractMatrix{<:Real};
        signals = _default_labels("z", size(G, 1)), cost::Real = experiment.cost,
        atol::Real = _default_atol(promote_type(eltype(G), eltype(experiment)))
    )
    size(G, 2) == length(experiment.signals) ||
        throw(
        InvalidExperimentError(
            "the garbling matrix has $(size(G, 2)) columns for " *
                "the $(length(experiment.signals)) signals of the " *
                "experiment"
        )
    )
    defect = isempty(G) ? "it is empty" : _stochastic_defect(G, atol)
    defect === nothing ||
        throw(
        InvalidExperimentError(
            "the garbling matrix must have rows = new " *
                "signals and columns = old signals, each column a " *
                "probability vector, but $defect"
        )
    )
    return Experiment(
        G * experiment.likelihood; signals, states = experiment.states, cost,
        atol
    )
end

function _check_same_states(e::Experiment, f::Experiment)
    size(e.likelihood, 2) == size(f.likelihood, 2) ||
        throw(
        InvalidExperimentError(
            "the experiments have $(size(e.likelihood, 2)) " *
                "and $(size(f.likelihood, 2)) states"
        )
    )
    if e.states !== nothing && f.states !== nothing && e.states != f.states
        throw(LabelMismatchError("states of two experiments", e.states, f.states))
    end
    return nothing
end

# Solve the deficiency programme: returns `d` (twice the deficiency), the minimising
# garbling matrix and the solution's `exact` flag and route.
function _deficiency_solution(
        source::Experiment, target::Experiment; optimizer = nothing,
        rounding_tol = _ROUNDING_TOLS
    )
    sol = solve_program(deficiency_model(source, target); optimizer, rounding_tol)
    sol.status === :optimal || throw(LinearProgramError(:deficiency, sol.status))
    return sol.objective, sol.values.G, sol.exact, sol.route
end

"""
    deficiency(e::Experiment, e′::Experiment; optimizer=nothing, rounding_tol=(1e-8, 1e-10, 1e-12))

Le Cam's deficiency of `e` with respect to `e′`: how far `e` is from being able to
simulate `e′`,

    δ(e, e′) = min_G max_θ TV(G · L_e[·, θ], L_e′[·, θ]),

the minimum over column-stochastic matrices `G` (garblings of `e`) of the largest
total-variation distance, over states, between the garbled likelihood and the
likelihood of `e′`. Total variation is half the ℓ¹ distance, as in
[`total_variation`](@ref).

`δ(e, e′) = 0` exactly when `e′` is a garbling of `e`. It is not symmetric, and most
pairs of experiments have both `δ(e, e′) > 0` and `δ(e′, e) > 0`: they are
incomparable in Blackwell's order. The deficiency still bounds the value gap: for a
payoff table with range `B` (largest minus smallest payoff), the value of acting on
`e′` exceeds that of acting on `e` by at most `B δ(e, e′)`, for every prior (simulate
`e′` from `e` through the minimising `G` and act as if the result were `e′`). The
bound also holds with the sharper constant `B` = the largest entry of the
[`regret_table`](@ref), which is never more than the range (proved in the Lean
development): see [`largest_regret`](@ref) and [`deficiency_value_bound`](@ref).

Computed by the linear programme of [`deficiency_model`](@ref), solved by
[`solve_program`](@ref) with the keywords `optimizer` and `rounding_tol`: by default
the built-in exact simplex. The result is a `Rational{BigInt}` for rational
likelihoods and a float for floating-point ones. With a floating-point optimiser on
rational likelihoods the rounded solution must be certified optimal exactly, and
[`ExactVerificationError`](@ref) is thrown when it is not: the value returned for a
rational pair is always the exact deficiency.

```jldoctest
julia> e = Experiment([4//5 1//5; 1//5 4//5]);

julia> noisy = garble(e, [3//4 1//4; 1//4 3//4]);

julia> deficiency(e, noisy), deficiency(noisy, e)
(0//1, 3//20)
```
"""
function deficiency(
        e::Experiment, e′::Experiment; optimizer = nothing,
        rounding_tol = _ROUNDING_TOLS
    )
    T = promote_type(eltype(e), eltype(e′))
    d, _, exact, _ = _deficiency_solution(e, e′; optimizer, rounding_tol)
    _is_exact(T) && !exact &&
        throw(
        ExactVerificationError(
            :deficiency,
            "the rounded solution of the floating-point " *
                "optimiser is not certified optimal"
        )
    )
    return _from_big(T, d / 2)
end

"""
    GarblingResult

What [`garbling_result`](@ref) returns. Fields:

- `is_garbling`: whether the first experiment is a garbling of the second.
- `witness`: when it is, a column-stochastic matrix `G` with `G[z′, z] = P(z′ | z)`
  and `G * L_e = L_e′`; otherwise `nothing`.
- `exact`: whether `is_garbling` is an exact statement. A `true` with `exact` set
  carries a witness that was checked in exact arithmetic (`G` nonnegative, columns
  summing to one, `G * L_e == L_e′` entry for entry). A `false` is exact by the
  default route or with an exact optimiser, and numerical (to the tolerance of the
  optimiser) with a floating-point optimiser. Every answer for floating-point
  likelihoods, or with a nonzero `atol`, is numerical.
- `route`: the route that solved the programme (see [`ProgramSolution`](@ref)).
- `separating`: when the answer is an exact "no", a **separating decision problem**:
  a [`DecisionProblem`](@ref) on the states of the experiments, with one action per
  signal of the first experiment and a uniform prior, in which the first experiment
  is worth strictly more than the second (`evsi(separating, e′) > evsi(separating,
  e)`, checked in exact arithmetic before it is returned). By Blackwell's theorem
  such a problem exists exactly when the first experiment is not a garbling of the
  second, so it is the reason for the "no" in a form that can be inspected: a
  decision-maker who would rather have the first experiment. It is the content of
  the file written by [`export_not_garbling_witness`](@ref). `nothing` when the
  answer is yes, when it is numerical, or when `separating = false` was passed.
"""
struct GarblingResult{M <: Union{Nothing, Matrix}, P <: Union{Nothing, DecisionProblem}}
    is_garbling::Bool
    witness::M
    exact::Bool
    route::Symbol
    separating::P
end
function GarblingResult(is_garbling::Bool, witness, exact::Bool, route::Symbol)
    return GarblingResult(is_garbling, witness, exact, route, nothing)
end

# The separating payoff table of `_separating_payoff` as a decision problem.
function _separating_problem(found, e′::Experiment, e::Experiment)
    found === nothing && return nothing
    V, prior = found
    states = e′.states !== nothing ? e′.states :
        e.states !== nothing ? e.states : _default_labels("s", size(V, 2))
    actions = [Symbol("act_on_", z) for z in e′.signals]
    allunique(actions) || (actions = _default_labels("a", size(V, 1)))
    return DecisionProblem(PayoffTable(actions, states, V), FiniteBelief(states, prior))
end

function _is_garbling_witness(G::AbstractMatrix, L::AbstractMatrix, Lt::AbstractMatrix)
    return all(>=(0), G) && all(isone, sum(G; dims = 1)) && G * L == Lt
end

"""
    garbling_result(e′::Experiment, e::Experiment; atol, optimizer=nothing,
                    rounding_tol=(1e-8, 1e-10, 1e-12), separating=true) -> GarblingResult

Decide whether `e′` is a garbling of `e` (whether `e′` is less informative than `e`
in Blackwell's order) and say how sure the answer is; [`is_garbling_of`](@ref)
returns only the witness.

For `Rational` or integer likelihoods and `atol = 0` (the default for them) the
feasibility programme of [`garbling_model`](@ref) is solved. A witness, whatever
found it, is returned only after it has passed the exact check; with a
floating-point `optimizer` it is first rounded and cleaned up (negative entries to
zero, columns renormalised), and [`ExactVerificationError`](@ref) is thrown if the
optimiser reports a garbling and the cleaned matrix is not exactly one. When the
answer is no, the programme of [`separating_payoff_model`](@ref) is solved as well
and the result carries the separating decision problem (see
[`GarblingResult`](@ref)); `separating = false` skips that second programme when only
the yes or no is wanted and the first programme was solved exactly. A "no" from a
floating-point optimiser is exact once a separating problem passes the exact check,
and numerical, and marked so, otherwise.

Otherwise (floating-point likelihoods, or `atol > 0`) the programme of
[`deficiency_model`](@ref) is solved and the pair counts as a garbling when the
deficiency is at most `atol` (default `1e-8` in floating point); the answer is
numerical.

`optimizer` and `rounding_tol` are those of [`solve_program`](@ref).
"""
function garbling_result(
        e′::Experiment, e::Experiment;
        atol::Real = _default_atol(promote_type(eltype(e), eltype(e′))),
        optimizer = nothing, rounding_tol = _ROUNDING_TOLS,
        separating::Bool = true
    )
    T = promote_type(eltype(e), eltype(e′))
    if !(_is_exact(T) && iszero(atol))
        d, G, _, route = _deficiency_solution(e, e′; optimizer, rounding_tol)
        d / 2 <= atol || return GarblingResult(false, nothing, false, route)
        return GarblingResult(true, Matrix(_from_big.(T, G)), false, route)
    end
    sol = solve_program(garbling_model(e′, e); optimizer, rounding_tol)
    if sol.status === :infeasible
        # A "no" from a floating-point optimiser is exact once a separating payoff
        # table passes the exact check.
        found = separating || !sol.exact ?
            _separating_problem(
                _separating_payoff(e′, e; optimizer, rounding_tol),
                e′, e
            ) : nothing
        return GarblingResult(
            false, nothing, sol.exact || found !== nothing, sol.route,
            found
        )
    end
    sol.status === :optimal || throw(LinearProgramError(:garbling, sol.status))
    G = sol.exact ? sol.values.G : _clean_columns(sol.values.G)
    (
        G !== nothing &&
            _is_garbling_witness(G, _BigRat.(e.likelihood), _BigRat.(e′.likelihood))
    ) ||
        throw(
        ExactVerificationError(
            :garbling,
            "the optimiser reports a garbling, but the " *
                "matrix found is not exactly one (nonnegative, " *
                "columns summing to one, product equal to the " *
                "garbled likelihood)"
        )
    )
    return GarblingResult(true, Matrix(G), true, sol.route)
end

"""
    is_garbling_of(e′::Experiment, e::Experiment; atol, optimizer=nothing,
                   rounding_tol=(1e-8, 1e-10, 1e-12)) -> Union{Matrix,Nothing}

Whether `e′` is a garbling of `e`, that is, whether `e′` is less informative than `e`
in Blackwell's order. Returns a witness: a column-stochastic matrix `G` with
`G[z′, z] = P(z′ | z)` and `G * L_e = L_e′`, or `nothing` when there is none.

For a `Bool` predicate see [`is_garbling`](@ref); [`garbling_witness`](@ref) is a
clearer alias for this function.

For `Rational` likelihoods the default `atol` is zero, the test is the feasibility
programme of [`garbling_model`](@ref), and the answer is exact, with a witness whose
product reproduces `L_e′` entry for entry. For floating-point likelihoods the test is
the programme of [`deficiency`](@ref): a witness is returned when
`deficiency(e, e′)` is at most `atol` (default `1e-8`).

This is `garbling_result(e′, e; ...).witness`. With a floating-point `optimizer` on
rational likelihoods a matrix that is returned has still been verified exactly, but a
`nothing` is then numerical; [`garbling_result`](@ref) says which.
"""
function is_garbling_of(
        e′::Experiment, e::Experiment;
        atol::Real = _default_atol(promote_type(eltype(e), eltype(e′))),
        optimizer = nothing, rounding_tol = _ROUNDING_TOLS
    )
    return garbling_result(e′, e; atol, optimizer, rounding_tol, separating = false).witness
end

"""
    garbling_witness(e′::Experiment, e::Experiment; atol, optimizer=nothing,
                     rounding_tol=(1e-8, 1e-10, 1e-12)) -> Union{Matrix,Nothing}

Return a column-stochastic garbling matrix `G` with `G[z′, z] = P(z′ | z)` and
`G * L_e = L_e′` when `e′` is a garbling of `e`, or `nothing` when there is none.

This is an alias for [`is_garbling_of`](@ref). For a `Bool` predicate see
[`is_garbling`](@ref); for exactness metadata and a separating decision problem when the
answer is negative, see [`garbling_result`](@ref).
"""
function garbling_witness(
        e′::Experiment, e::Experiment;
        atol::Real = _default_atol(promote_type(eltype(e), eltype(e′))),
        optimizer = nothing, rounding_tol = _ROUNDING_TOLS
    )
    return is_garbling_of(e′, e; atol, optimizer, rounding_tol)
end

"""
    is_garbling(e′::Experiment, e::Experiment; atol, optimizer=nothing,
                rounding_tol=(1e-8, 1e-10, 1e-12)) -> Bool

Whether `e′` is a garbling of `e` (that is, `e′ ⪯ e` in Blackwell's information
preorder: `e′` is `e` followed by a noisy channel, so `e′` tells no more than `e`).

This is `garbling_result(e′, e; ..., separating=false).is_garbling`. To obtain the
garbling matrix witness `G`, see [`garbling_witness`](@ref) (or
[`is_garbling_of`](@ref)); for exactness metadata and a separating decision problem when
the answer is `false`, see [`garbling_result`](@ref).
"""
function is_garbling(
        e′::Experiment, e::Experiment;
        atol::Real = _default_atol(promote_type(eltype(e), eltype(e′))),
        optimizer = nothing, rounding_tol = _ROUNDING_TOLS
    )::Bool
    return garbling_result(
        e′, e; atol, optimizer, rounding_tol,
        separating = false
    ).is_garbling
end

# Conjunctive (joint) experiments
# -------------------------------

function _kron_likelihood_typed(
        L1::AbstractMatrix, L2::AbstractMatrix, ::Type{T}
    ) where {T <: Real}
    nz1, nθ = size(L1)
    nz2 = size(L2, 1)
    L = Matrix{T}(undef, nz1 * nz2, nθ)
    @inbounds for j in 1:nθ
        row = 0
        for z1 in 1:nz1
            v1 = T(L1[z1, j])
            for z2 in 1:nz2
                row += 1
                L[row, j] = v1 * T(L2[z2, j])
            end
        end
    end
    return L
end

function _kron_likelihood(L1::AbstractMatrix, L2::AbstractMatrix)
    T = promote_type(eltype(L1), eltype(L2))
    if T <: Rational && !(T === Rational{BigInt})
        try
            return _kron_likelihood_typed(L1, L2, T)
        catch err
            err isa OverflowError || rethrow()
            return _kron_likelihood_typed(L1, L2, Rational{BigInt})
        end
    end
    return _kron_likelihood_typed(L1, L2, T)
end

"""
    joint_experiment(e1::Experiment, e2::Experiment; cost=e1.cost + e2.cost,
                     signal_sep="__") -> Experiment
    joint_experiment(exps::AbstractVector{<:Experiment}; cost=nothing,
                     signal_sep="__") -> Experiment

The **joint (conjunctive) experiment** observing conditionally independent signals from
`e1` and `e2` (or every experiment in `exps`) on the same state space. Its likelihood is
the column-wise Kronecker product

    L_joint[(z₁, z₂), θ] = L₁[z₁, θ] · L₂[z₂, θ],

with rows ordered lexicographically by `(z₁, z₂)` and signal labels formed by joining
component signal labels with `signal_sep`. Columns remain exact probability vectors
(Lean `jointExperiment_stochastic`), and by Blackwell's theorem the joint experiment
dominates each component (`jointExperiment_evsi_ge_left`, `jointExperiment_evsi_ge_right`,
`jointExperiment_evsi_le_evpi`) while allowing strict superadditivity when signals are
conjunctively informative (`conjunctive_superadditivity_exists`).

Both experiments must share the same state space ([`InvalidExperimentError`](@ref) or
[`LabelMismatchError`](@ref) otherwise). Exact rational arithmetic is preserved for
rational or integer likelihoods.

```jldoctest
julia> e1 = Experiment([1 1 0 0; 0 0 1 1]; signals=[:a0, :a1]);

julia> e2 = Experiment([1 0 1 0; 0 1 0 1]; signals=[:b0, :b1]);

julia> ej = joint_experiment(e1, e2);

julia> signal_labels(ej)
4-element Vector{Symbol}:
 :a0__b0
 :a0__b1
 :a1__b0
 :a1__b1
```
"""
function joint_experiment(
        e1::Experiment, e2::Experiment;
        cost::Real = e1.cost + e2.cost,
        signal_sep::AbstractString = "__"
    )
    _check_same_states(e1, e2)
    L = _kron_likelihood(e1.likelihood, e2.likelihood)
    signals = Symbol[
        Symbol(s1, signal_sep, s2)
            for s1 in e1.signals for s2 in e2.signals
    ]
    states = e1.states !== nothing ? copy(e1.states) :
        e2.states !== nothing ? copy(e2.states) : nothing
    return Experiment(L; signals, states, cost, atol = _default_atol(eltype(L)))
end

function joint_experiment(
        exps::AbstractVector{<:Experiment};
        cost::Union{Nothing, Real} = nothing,
        signal_sep::AbstractString = "__"
    )
    isempty(exps) && throw(ArgumentError("joint_experiment requires at least one experiment"))
    if length(exps) == 1
        e = first(exps)
        c = cost === nothing ? e.cost : cost
        return Experiment(
            copy(e.likelihood);
            signals = copy(e.signals),
            states = e.states === nothing ? nothing : copy(e.states),
            cost = c,
            atol = _default_atol(eltype(e))
        )
    end
    acc = joint_experiment(exps[1], exps[2]; signal_sep)
    for k in 3:length(exps)
        acc = joint_experiment(acc, exps[k]; signal_sep)
    end
    if cost === nothing
        return acc
    end
    return Experiment(
        copy(acc.likelihood);
        signals = copy(acc.signals),
        states = acc.states === nothing ? nothing : copy(acc.states),
        cost,
        atol = _default_atol(eltype(acc))
    )
end
