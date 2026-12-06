# Conception sets and dual epistemic–normative decision analysis
# (Newman & Peres-Neto 2026, Ecological Monographs, 10.1002/ecm.70098).
#
# Separates empirical state uncertainty (belief over θ) from conceptual/normative
# pluralism (set of rival substantive or representational conceptions C = {Q_c}),
# preserving exact rational arithmetic whenever payoffs, beliefs, and experiments
# are exact.

const _CONCEPTION_LAYERS = (:substantive, :representational)

function _check_layer(layer::Symbol)
    layer in _CONCEPTION_LAYERS ||
        throw(
        ArgumentError(
            "conception layer must be :substantive or :representational, got :$layer"
        )
    )
    return layer
end

function _parse_conception_layers(names::Vector{Symbol}, layers)
    K = length(names)
    layers === nothing && return fill(:substantive, K)
    if layers isa Union{Symbol, AbstractString}
        return fill(_check_layer(Symbol(layers)), K)
    elseif layers isa AbstractVector
        length(layers) == K ||
            throw(ArgumentError("$(length(layers)) layers for $K conceptions"))
        out = Vector{Symbol}(undef, K)
        for i in 1:K
            v = layers[i]
            v isa Union{Symbol, AbstractString} ||
                throw(
                ArgumentError(
                    "conception layer entries must be Symbol or AbstractString, " *
                        "got $(typeof(v))"
                )
            )
            out[i] = _check_layer(Symbol(v))
        end
        return out
    else
        named = _named_items(layers, Union{Symbol, AbstractString}, "conception layers")
        lookup = Dict{Symbol, Symbol}()
        for (nm, v) in named
            nm in names ||
                throw(ArgumentError("layer specified for unknown conception :$nm (known: $names)"))
            lookup[nm] = _check_layer(Symbol(v))
        end
        return Symbol[get(lookup, nm, :substantive) for nm in names]
    end
end

function _parse_conception_metadata(names::Vector{Symbol}, metadata)
    K = length(names)
    metadata === nothing && return NamedTuple[NamedTuple() for _ in 1:K]
    if metadata isa AbstractVector
        length(metadata) == K ||
            throw(ArgumentError("$(length(metadata)) metadata entries for $K conceptions"))
        out = Vector{NamedTuple}(undef, K)
        for i in 1:K
            v = metadata[i]
            v isa NamedTuple ||
                throw(
                ArgumentError(
                    "conception metadata entries must be NamedTuples, got $(typeof(v))"
                )
            )
            out[i] = v
        end
        return out
    else
        named = _named_items(metadata, NamedTuple, "conception metadata")
        lookup = Dict{Symbol, NamedTuple}()
        for (nm, v) in named
            nm in names ||
                throw(
                ArgumentError(
                    "metadata specified for unknown conception :$nm (known: $names)"
                )
            )
            lookup[nm] = v
        end
        return NamedTuple[get(lookup, nm, NamedTuple()) for nm in names]
    end
end

function _promote_payoff_table(::Type{T}, pt::PayoffTable) where {T <: Real}
    Q_new = Matrix{T}(pt.Q)
    se = pt.standard_errors === nothing ? nothing : copy(pt.standard_errors)
    reps = pt.replicates === nothing ? nothing : copy(pt.replicates)
    return PayoffTable(
        copy(pt.actions), copy(pt.states), Q_new;
        standard_errors = se, replicates = reps,
        noise_correlation = pt.noise_correlation
    )
end

"""
    ConceptionSet(conceptions; layers=nothing, metadata=nothing)
    ConceptionSet(names, payoffs; layers=nothing, metadata=nothing)

A finite collection of rival conceptualisations (value frames or representational
transforms) sharing the same actions and states, operationalising dual epistemic–normative
decision analysis (Newman & Peres-Neto 2026, *Ecological Monographs*).

`conceptions` is a `NamedTuple`, `AbstractDict`, or vector of `name => PayoffTable` pairs;
all tables must share identical [`action_labels`](@ref) and [`state_labels`](@ref)
([`LabelMismatchError`](@ref) otherwise), and their element types are promoted cleanly so
exact integer/rational conceptions stay exact.

Fields:
- `names::Vector{Symbol}` — distinct conception names, in order.
- `payoffs::Vector{PayoffTable{T}}` — promoted payoff tables, one per conception.
- `layers::Vector{Symbol}` — each `:substantive` (default) or `:representational`, marking
  whether a conception represents a distinct substantive value criterion or a monotone
  representational transform.
- `metadata::Vector{NamedTuple}` — arbitrary per-conception annotations (units, source,
  notes).
- `actions::Vector{Symbol}` — shared action labels.
- `states::Vector{Symbol}` — shared state labels.

Supports `length`, `keys`, `haskey`, integer and label indexing (`cs[1]`, `cs[:shannon]`),
[`action_labels`](@ref), and [`state_labels`](@ref).

```jldoctest
julia> q1 = PayoffTable([:protect, :harvest], [:dry, :wet], [5 8; 7 2]);

julia> q2 = PayoffTable([:protect, :harvest], [:dry, :wet], [9 9; 3 4]);

julia> cs = ConceptionSet((; yield = q1, diversity = q2));

julia> length(cs), keys(cs), action_labels(cs)
(2, [:yield, :diversity], [:protect, :harvest])
```
"""
struct ConceptionSet{T <: Real}
    names::Vector{Symbol}
    payoffs::Vector{PayoffTable{T}}
    layers::Vector{Symbol}
    metadata::Vector{NamedTuple}
    actions::Vector{Symbol}
    states::Vector{Symbol}

    function ConceptionSet{T}(
            names::Vector{Symbol},
            payoffs::Vector{PayoffTable{T}},
            layers::Vector{Symbol},
            metadata::Vector{NamedTuple},
            actions::Vector{Symbol},
            states::Vector{Symbol}
        ) where {T <: Real}
        isempty(names) &&
            throw(ArgumentError("ConceptionSet requires at least one conception"))
        K = length(names)
        length(payoffs) == K ||
            throw(ArgumentError("$K conception names for $(length(payoffs)) payoff tables"))
        length(layers) == K ||
            throw(ArgumentError("$K conception names for $(length(layers)) layers"))
        length(metadata) == K ||
            throw(ArgumentError("$K conception names for $(length(metadata)) metadata entries"))
        allunique(names) ||
            throw(ArgumentError("conception names must be distinct, got $names"))
        for l in layers
            _check_layer(l)
        end
        first_pt = payoffs[1]
        first_pt.actions == actions ||
            throw(LabelMismatchError("actions of ConceptionSet", actions, first_pt.actions))
        first_pt.states == states ||
            throw(LabelMismatchError("states of ConceptionSet", states, first_pt.states))
        for pt in payoffs
            _check_same_labels(first_pt, pt)
        end
        return new{T}(
            copy(names), copy(payoffs), copy(layers), copy(metadata),
            copy(actions), copy(states)
        )
    end
end

function ConceptionSet(
        names::AbstractVector,
        payoffs::AbstractVector{<:PayoffTable};
        layers = nothing,
        metadata = nothing
    )
    nms = _labels(names)
    isempty(nms) &&
        throw(ArgumentError("ConceptionSet requires at least one conception"))
    length(nms) == length(payoffs) ||
        throw(ArgumentError("$(length(nms)) names for $(length(payoffs)) payoff tables"))
    allunique(nms) ||
        throw(ArgumentError("conception names must be distinct, got $nms"))
    first_pt = first(payoffs)
    for pt in payoffs
        _check_same_labels(first_pt, pt)
    end
    T = mapreduce(eltype, promote_type, payoffs)
    pts = PayoffTable{T}[_promote_payoff_table(T, pt) for pt in payoffs]
    lay = _parse_conception_layers(nms, layers)
    meta = _parse_conception_metadata(nms, metadata)
    return ConceptionSet{T}(
        nms, pts, lay, meta, copy(first_pt.actions), copy(first_pt.states)
    )
end

function ConceptionSet(conceptions; layers = nothing, metadata = nothing)
    named = _named_items(conceptions, PayoffTable, "conceptions")
    isempty(named) &&
        throw(ArgumentError("ConceptionSet requires at least one conception"))
    nms = Symbol[first(p) for p in named]
    pts = PayoffTable[last(p) for p in named]
    return ConceptionSet(nms, pts; layers, metadata)
end

Base.length(cs::ConceptionSet) = length(cs.names)
Base.keys(cs::ConceptionSet) = copy(cs.names)
Base.eltype(::Type{ConceptionSet{T}}) where {T} = T
Base.eltype(::ConceptionSet{T}) where {T} = T
Base.getindex(cs::ConceptionSet, i::Integer) = cs.payoffs[i]
function Base.getindex(cs::ConceptionSet, name::Union{Symbol, AbstractString})
    sym = Symbol(name)
    idx = findfirst(==(sym), cs.names)
    idx === nothing && throw(KeyError(sym))
    return cs.payoffs[idx]
end
Base.haskey(cs::ConceptionSet, name::Union{Symbol, AbstractString}) = Symbol(name) in cs.names

action_labels(cs::ConceptionSet) = cs.actions
state_labels(cs::ConceptionSet) = cs.states

function Base.:(==)(a::ConceptionSet, b::ConceptionSet)
    return a.names == b.names && a.payoffs == b.payoffs && a.layers == b.layers &&
        a.metadata == b.metadata && a.actions == b.actions && a.states == b.states
end
function Base.hash(cs::ConceptionSet, h::UInt)
    return hash(
        cs.states,
        hash(
            cs.actions,
            hash(
                cs.metadata,
                hash(cs.layers, hash(cs.payoffs, hash(cs.names, hash(:CS, h))))
            )
        )
    )
end

# Shared helpers for ConceptionSet belief resolution and expected-utility matrices
# --------------------------------------------------------------------------------

function _conception_belief(
        cs::ConceptionSet, belief::Union{AbstractBelief, AbstractVector{<:Real}}
    )
    if belief isa AbstractVector{<:Real}
        length(belief) == length(cs.states) ||
            throw(
            InvalidBeliefError(
                "$(length(belief)) probabilities for the $(length(cs.states)) " *
                    "states of the conception set"
            )
        )
        return FiniteBelief(cs.states, belief)
    end
    return belief
end

function _conception_prior(
        cs::ConceptionSet, belief::Union{AbstractBelief, AbstractVector{<:Real}},
        op::Symbol
    )
    bel = _conception_belief(cs, belief)
    prob = DecisionProblem(cs.payoffs[1], bel)
    p = _prior(prob, op)
    return p, bel
end

function _conception_expectations(cs::ConceptionSet{T}, p::AbstractVector{P}) where {T, P}
    S = promote_type(T, P)
    na = length(cs.actions)
    K = length(cs)
    E = Matrix{S}(undef, na, K)
    for k in 1:K
        eu = cs.payoffs[k].Q * p
        for a in 1:na
            E[a, k] = S(eu[a])
        end
    end
    return E
end

function _normalize_expectations(E::Matrix{S}, normalize::Symbol) where {S <: Real}
    normalize === :none && return E
    normalize === :range ||
        throw(ArgumentError("normalize must be :none or :range, got :$normalize"))
    R = _div_type(S, S)
    na, K = size(E)
    En = Matrix{R}(undef, na, K)
    for k in 1:K
        col = view(E, :, k)
        lo = minimum(col)
        hi = maximum(col)
        span = hi - lo
        if iszero(span)
            for a in 1:na
                En[a, k] = zero(R)
            end
        else
            for a in 1:na
                En[a, k] = _div(E[a, k] - lo, span)
            end
        end
    end
    return En
end

function _check_atol(atol::Union{Nothing, Real})
    if atol !== nothing && !(isfinite(atol) && atol >= 0)
        throw(ArgumentError("atol must be finite and nonnegative, got $atol"))
    end
    return nothing
end

# Conception-admissibility linear programme and rule
# --------------------------------------------------

"""
    ConceptionAdmissible()

Set-valued rule over a [`ConceptionSet`](@ref) that is the exact normative dual of
[`EAdmissible`](@ref): an action `a` is conception-admissible when it maximises expected
utility under **some** convex combination of the conceptions in `conv(C)`:

    ∃ w ∈ Δ^|C| :  Σ_k w_k E[Q_k(a, θ)] ≥ Σ_k w_k E[Q_k(a′, θ)]   for every action a′.

An action can be conception-admissible only at an interior weight vector `w` (a compromise
action that wins under no single conception), so [`decide`](@ref) solves
[`conception_admissibility_model`](@ref) for every action not strictly dominated across all
conceptions. Exact `Rational{BigInt}` weights are returned and verified in exact arithmetic
when payoffs and beliefs are exact and `optimizer === nothing`.
"""
struct ConceptionAdmissible <: AbstractRule end

"""
    ConceptionMinimaxRegret(; normalize=:range)
    ConceptionMinimaxRegret(normalize)

Scalar rule over a [`ConceptionSet`](@ref) minimising worst-case normalised expected
regret across all conceptions `c ∈ C`:

    score(a) = max_{c ∈ C} R̃_c(a),

where `R_c(a) = max_{a′} E[Q_c(a′, θ)] − E[Q_c(a, θ)] ≥ 0` is the expected-utility
shortfall of action `a` in conception `c`, and `normalize` controls how incommensurable
conception units (bits, Hill numbers, Faith PD Myr, effective population size) are placed
on a common scale:

- `:range` (default): `R̃_c(a) = R_c(a) / (max_{a′} E[Q_c(a′)] − min_{a′} E[Q_c(a′)]) ∈ [0, 1]`
  (or `0` when all actions tie in conception `c`), invariant under arbitrary positive
  affine rescalings of each conception;
- `:relative`: `R̃_c(a) = R_c(a) / |max_{a′} E[Q_c(a′)]|` (throws `ArgumentError` if any
  conception has best expected utility zero);
- `:none`: unnormalised expected regret `R̃_c(a) = R_c(a)`.

Any unanimous optimal action achieves score `0`. As a regret-based rule, it depends on the
menu of actions (`details.menu_dependent == true`).
"""
struct ConceptionMinimaxRegret <: AbstractRule
    normalize::Symbol
    function ConceptionMinimaxRegret(normalize::Symbol)
        normalize in (:range, :relative, :none) ||
            throw(
            ArgumentError(
                "normalize must be :range, :relative, or :none, got :$normalize"
            )
        )
        return new(normalize)
    end
end
ConceptionMinimaxRegret(; normalize::Symbol = :range) = ConceptionMinimaxRegret(normalize)

function _conception_admissibility_program(E::AbstractMatrix, a::Integer)
    na, K = size(E)
    T = _program_type(eltype(E))
    D = T.(E[a:a, :]) .- T.(E)
    model = JuMP.GenericModel{T}()
    w = JuMP.@variable(model, [1:K], lower_bound = zero(T), base_name = "w")
    t = JuMP.@variable(model, base_name = "t")
    simplex = JuMP.@constraint(model, sum(w) == one(T))
    optimal = JuMP.@constraint(
        model, [b = 1:na],
        sum(D[b, k] * w[k] for k in 1:K) - t >= zero(T)
    )
    JuMP.@objective(model, Max, t)
    return DecisionProgram(:conception_admissibility, model, (; w, t), (; simplex, optimal))
end

"""
    conception_admissibility_model(cs::ConceptionSet, belief, action;
                                   normalize=:none, optimizer=nothing) -> DecisionProgram

The linear programme deciding whether `action` is [`ConceptionAdmissible`](@ref) over the
convex hull `conv(C)` of `cs` under single-prior `belief`:

    maximise    t
    subject to  Σ_k w_k = 1,                                              (simplex)
                Σ_k w_k (Ẽ[a, k] − Ẽ[b, k]) − t ≥ 0  for every action b,  (optimal[b])
                w_k ≥ 0,  t free,

where `E[b, k] = E_p[Q_k(b, θ)]` and `Ẽ` is `E` when `normalize = :none` (default) or
column-wise range-normalised to `[0, 1]` when `normalize = :range`.

The row `b = a` enforces `t ≤ 0`, so the optimum is `0` if and only if `action` maximises
expected utility for some convex combination `w ∈ Δ^|C|`. Solved by [`solve_program`](@ref)
(exact built-in simplex by default when `optimizer === nothing`). When an `optimizer`
compatible with the model's number type is supplied, it is attached to `program.model`.

Shape: `K + 1` variables (`variables.w`, `variables.t`) and `n_a + 1` constraints
(`constraints.simplex`, `constraints.optimal`), plus the `K` lower bounds on `w`.
"""
function conception_admissibility_model(
        cs::ConceptionSet,
        belief::Union{AbstractBelief, AbstractVector{<:Real}},
        action::Union{Symbol, AbstractString};
        normalize::Symbol = :none,
        optimizer = nothing
    )
    label = Symbol(action)
    a = findfirst(==(label), cs.actions)
    a === nothing &&
        throw(ArgumentError("$label is not among the actions $(cs.actions)"))
    p, _ = _conception_prior(cs, belief, :conception_admissibility_model)
    E = _conception_expectations(cs, p)
    E_use = _normalize_expectations(E, normalize)
    prog = _conception_admissibility_program(E_use, a)
    if optimizer !== nothing
        T = _program_type(eltype(E_use))
        if _supports_number_type(optimizer, T)
            JuMP.set_optimizer(prog.model, optimizer)
        end
    end
    return prog
end

function _conception_admissible_witness(
        E::AbstractMatrix, a::Int; tol::Real = 0, optimizer = nothing,
        rounding_tol = _ROUNDING_TOLS
    )
    sol = solve_program(_conception_admissibility_program(E, a); optimizer, rounding_tol)
    sol.status === :optimal ||
        throw(LinearProgramError(:conception_admissibility, sol.status))
    slack, w = sol.objective, sol.values.w
    strict = _is_exact(eltype(E)) && iszero(tol)
    if !strict
        return slack >= -tol, slack >= -tol ? w : nothing, false, sol.route
    end
    Eb = _BigRat.(E)
    if sol.exact
        slack >= 0 || return false, nothing, true, sol.route
        _optimal_under(Eb, w, a) ||
            throw(
            ExactVerificationError(
                :conception_admissibility,
                "the conception weights found for action $a do not make it " *
                    "optimal under their convex combination"
            )
        )
        return true, w, true, sol.route
    end
    wc = _clean_weights(w)
    wc !== nothing && _optimal_under(Eb, wc, a) && return true, wc, true, sol.route
    if slack < -1.0e-6 * max(1, maximum(abs, Eb))
        certified = _mixed_dominator(E, a; optimizer, rounding_tol) !== nothing
        return false, nothing, certified, sol.route
    end
    return throw(
        ExactVerificationError(
            :conception_admissibility,
            "the floating-point optimiser reports action $a conception-admissible " *
                "to its tolerance, but the rounded weights do not make it exactly optimal"
        )
    )
end

function decide(
        cs::ConceptionSet,
        belief::Union{AbstractBelief, AbstractVector{<:Real}},
        rule::ConceptionAdmissible;
        normalize::Symbol = :none,
        optimizer = nothing,
        atol::Union{Nothing, Real} = nothing,
        rtol::Union{Nothing, Real} = nothing,
        rounding_tol = _ROUNDING_TOLS
    )
    _check_atol(atol)
    atol_eff = atol === nothing ? 0 : atol
    p, _ = _conception_prior(cs, belief, :ConceptionAdmissible)
    E = _conception_expectations(cs, p)
    E_use = _normalize_expectations(E, normalize)
    T = eltype(E_use)
    rtol_eff = rtol === nothing ? _default_rtol(T) : rtol
    tol = _tolerance(E_use, atol_eff, rtol_eff)
    actions = copy(cs.actions)
    na = length(actions)
    idx = Int[]
    weights = Dict{Symbol, Vector}()
    exact = Dict{Symbol, Bool}()
    dominated_by = Dict{Symbol, Symbol}()
    route = :internal
    strict = _is_exact(T) && iszero(tol)
    for a in 1:na
        dom = 0
        for b in 1:na
            b == a && continue
            beats_all = true
            for k in axes(E_use, 2)
                if !(E_use[b, k] - E_use[a, k] > tol)
                    beats_all = false
                    break
                end
            end
            if beats_all
                dom = b
                break
            end
        end
        if dom != 0
            dominated_by[actions[a]] = actions[dom]
            exact[actions[a]] = strict
            continue
        end
        admitted, w, sure, route = _conception_admissible_witness(
            E_use, a; tol, optimizer, rounding_tol
        )
        exact[actions[a]] = sure
        admitted || continue
        push!(idx, a)
        weights[actions[a]] = _from_big.(T, w)
    end
    return DecisionResult(
        rule, actions, nothing, actions[idx], :max,
        (;
            weights, conceptions = copy(cs.names), normalize,
            expected_utilities = E_use, exact, route, dominated_by,
        )
    )
end

function decide(
        cs::ConceptionSet,
        belief::Union{AbstractBelief, AbstractVector{<:Real}},
        rule::ConceptionMinimaxRegret;
        atol::Union{Nothing, Real} = nothing,
        rtol::Union{Nothing, Real} = nothing
    )
    _check_atol(atol)
    atol_eff = atol === nothing ? 0 : atol
    p, _ = _conception_prior(cs, belief, :ConceptionMinimaxRegret)
    E = _conception_expectations(cs, p)
    S = eltype(E)
    na, K = size(E)
    R_type = rule.normalize === :none ? S : _div_type(S, S)
    R_norm = Matrix{R_type}(undef, na, K)
    for k in 1:K
        col = view(E, :, k)
        best = maximum(col)
        if rule.normalize === :none
            for a in 1:na
                R_norm[a, k] = R_type(best - E[a, k])
            end
        elseif rule.normalize === :range
            span = best - minimum(col)
            if iszero(span)
                for a in 1:na
                    R_norm[a, k] = zero(R_type)
                end
            else
                for a in 1:na
                    R_norm[a, k] = _div(best - E[a, k], span)
                end
            end
        else # :relative
            iszero(best) &&
                throw(
                ArgumentError(
                    "relative conception regret is undefined: the best expected " *
                        "utility under conception :$(cs.names[k]) is zero"
                )
            )
            denom = abs(best)
            for a in 1:na
                R_norm[a, k] = _div(best - E[a, k], denom)
            end
        end
    end
    scores = Vector{R_type}(undef, na)
    worst_conception = Vector{Symbol}(undef, na)
    for a in 1:na
        row = view(R_norm, a, :)
        best_k = 1
        max_r = row[1]
        for k in 2:K
            if row[k] > max_r
                max_r = row[k]
                best_k = k
            end
        end
        scores[a] = max_r
        worst_conception[a] = cs.names[best_k]
    end
    rtol_eff = rtol === nothing ? _default_rtol(R_type) : rtol
    tol = _tolerance(scores, atol_eff, rtol_eff)
    idx = _select(Optimize(), scores, :min, tol)
    actions = copy(cs.actions)
    return DecisionResult(
        rule, actions, scores, actions[idx], :min,
        (;
            normalize = rule.normalize, conceptions = copy(cs.names),
            expected_utilities = E, regret_matrix = R_norm, worst_conception,
            menu_dependent = true, note = _MENU_NOTE,
        )
    )
end

# Dual epistemic–normative audit (`ConceptionAudit`)
# --------------------------------------------------

"""
    ConceptionAudit{P, V, N}

Structured result of [`conception_audit`](@ref) separating empirical uncertainty (VOI
within each conception) from irreducible normative contestation (post-information
disagreement across conceptions).

Fields:
- `conception_names::Vector{Symbol}` — names of the audited conceptions, in order.
- `actions::Vector{Symbol}` — shared action labels.
- `optimal_by_conception::Vector{Vector{Symbol}}` — all prior Bayes-optimal actions in
  each conception.
- `unanimous_actions::Vector{Symbol}` — actions optimal under **every** conception
  (`⋂_c argmax_a E[Q_c(a, θ)]`).
- `admissible_actions::Vector{Symbol}` — [`ConceptionAdmissible`](@ref) actions over
  `conv(C)`.
- `minimax_regret_actions::Vector{Symbol}` — optimal actions under
  [`ConceptionMinimaxRegret`](@ref)`(; normalize=:range)`.
- `post_info_consensus_prob::P` — exact probability (when belief is exact) that learning
  `θ` perfectly yields at least one action simultaneously optimal in every conception:
  `P_consensus = Σ_θ p(θ) 1[⋂_c argmax_a Q_c(a, θ) ≠ ∅]`.
- `residual_normative_conflict::P` — `1 − post_info_consensus_prob`, the exact fraction of
  prior mass on states where conceptual disagreement persists even with perfect empirical
  information.
- `state_consensus::Vector{Bool}` — per-state indicator of whether all conceptions share a
  state-optimal action once `θ` is known.
- `contestation_regime::Symbol` — four-way diagnostic classification:
  - `:consensus_now`: unanimous prior-optimal action exists and every conception has zero
    EVPI;
  - `:empirically_resolvable`: `residual_normative_conflict == 0` (perfect empirical
    information guarantees consensus) yet prior disagreement or positive EVPI remains;
  - `:normatively_locked`: `residual_normative_conflict > 0` while every conception has
    zero EVPI (empirical research cannot move any conception's optimal choice);
  - `:coupled_epistemic_normative`: both positive EVPI in at least one conception and
    positive residual normative conflict.
- `pairwise_agreement::Matrix{Float64}` — symmetric `K × K` matrix of state-level
  probability-weighted post-information consensus fractions between conception pairs.
- `pairwise_prior_agreement::Matrix{Float64}` — symmetric `K × K` matrix of prior
  optimal-action Jaccard overlap across conception pairs.
- `frame_voi::ValueFrameVOIReport{V, N}` — per-conception [`value_frame_voi`](@ref) report.
"""
struct ConceptionAudit{P <: Real, V <: Real, N <: Real}
    conception_names::Vector{Symbol}
    actions::Vector{Symbol}
    optimal_by_conception::Vector{Vector{Symbol}}
    unanimous_actions::Vector{Symbol}
    admissible_actions::Vector{Symbol}
    minimax_regret_actions::Vector{Symbol}
    post_info_consensus_prob::P
    residual_normative_conflict::P
    state_consensus::Vector{Bool}
    contestation_regime::Symbol
    pairwise_agreement::Matrix{Float64}
    pairwise_prior_agreement::Matrix{Float64}
    frame_voi::ValueFrameVOIReport{V, N}
end

function _state_optimality_mask(cs::ConceptionSet{T}, atol::Union{Nothing, Real}) where {T}
    K = length(cs)
    na = length(cs.actions)
    ns = length(cs.states)
    exact_q = _is_exact(T)
    rtol_q = _default_rtol(T)
    mask = falses(K, na, ns)
    for k in 1:K
        Q = cs.payoffs[k].Q
        for j in 1:ns
            col = view(Q, :, j)
            m = maximum(col)
            tol_q = if atol !== nothing
                atol
            elseif exact_q
                zero(T)
            else
                _tolerance(col, 0, rtol_q)
            end
            for a in 1:na
                mask[k, a, j] = Q[a, j] >= m - tol_q
            end
        end
    end
    return mask
end

"""
    conception_audit(cs::ConceptionSet, belief; experiments=nothing, baseline=nothing,
                     normalize=:none, optimizer=nothing, atol=nothing,
                     rounding_tol=(1e-8, 1e-10, 1e-12)) -> ConceptionAudit

Perform a complete dual epistemic–normative decision audit of `cs` under single-prior
`belief`, computing unanimous actions, [`ConceptionAdmissible`](@ref) actions over
`conv(C)`, [`ConceptionMinimaxRegret`](@ref) actions, exact post-information consensus
probability `P_consensus`, residual normative conflict `1 − P_consensus`, pairwise
conception agreement matrices, the four-way contestation regime classification, and
per-conception [`value_frame_voi`](@ref).

Preserves exact rational arithmetic for `post_info_consensus_prob`,
`residual_normative_conflict`, and all `frame_voi` quantities whenever payoffs, belief,
and experiments are exact.
"""
function conception_audit(
        cs::ConceptionSet,
        belief::Union{AbstractBelief, AbstractVector{<:Real}};
        experiments = nothing,
        baseline::Union{Nothing, Symbol, AbstractString} = nothing,
        normalize::Symbol = :none,
        optimizer = nothing,
        atol::Union{Nothing, Real} = nothing,
        rounding_tol = _ROUNDING_TOLS
    )
    _check_atol(atol)
    p, bel = _conception_prior(cs, belief, :conception_audit)
    K = length(cs)
    na = length(cs.actions)
    ns = length(cs.states)

    pairs_vec = Pair{Symbol, PayoffTable}[cs.names[k] => cs.payoffs[k] for k in 1:K]
    fvoi = value_frame_voi(pairs_vec, bel; experiments, baseline, atol)

    opt_by_c = if atol === nothing
        Vector{Symbol}[copy(ch) for ch in fvoi.chosen_actions]
    else
        Vector{Symbol}[
            copy(
                decide(
                    DecisionProblem(cs.payoffs[k], bel; baseline),
                    MaxExpectedUtility(); atol
                ).chosen
            ) for k in 1:K
        ]
    end
    unanimous = Symbol[a for a in cs.actions if all(ch -> a in ch, opt_by_c)]

    adm_res = decide(
        cs, bel, ConceptionAdmissible(); normalize, optimizer, atol, rounding_tol
    )
    mmr_res = decide(cs, bel, ConceptionMinimaxRegret(; normalize = :range); atol)

    state_opt = _state_optimality_mask(cs, atol)
    state_cons = Vector{Bool}(undef, ns)
    for j in 1:ns
        found = false
        for a in 1:na
            all_ok = true
            for k in 1:K
                if !state_opt[k, a, j]
                    all_ok = false
                    break
                end
            end
            if all_ok
                found = true
                break
            end
        end
        state_cons[j] = found
    end

    P = eltype(p)
    p_cons = zero(P)
    for j in 1:ns
        if state_cons[j]
            p_cons += p[j]
        end
    end
    raw_res = one(P) - p_cons
    res_conflict = _is_exact(P) ? raw_res : _clamp_nonneg_float(raw_res, one(P))

    evpi_vec = fvoi.evpi
    V = eltype(evpi_vec)
    N = eltype(fvoi.enbs)
    tol_v = atol === nothing ? (_is_exact(V) ? zero(V) : float(V)(1.0e-12)) : atol
    tol_p = atol === nothing ? (_is_exact(P) ? zero(P) : float(P)(1.0e-12)) : atol

    no_evpi = all(v -> v <= tol_v, evpi_vec)
    no_residual = res_conflict <= tol_p
    regime = if !isempty(unanimous) && no_evpi
        :consensus_now
    elseif no_residual
        :empirically_resolvable
    elseif no_evpi
        :normatively_locked
    else
        :coupled_epistemic_normative
    end

    pair_state = Matrix{Float64}(undef, K, K)
    pair_prior = Matrix{Float64}(undef, K, K)
    for i in 1:K
        pair_state[i, i] = 1.0
        pair_prior[i, i] = 1.0
        for j in (i + 1):K
            acc = zero(P)
            for s in 1:ns
                shared = false
                for a in 1:na
                    if state_opt[i, a, s] && state_opt[j, a, s]
                        shared = true
                        break
                    end
                end
                if shared
                    acc += p[s]
                end
            end
            ps_val = clamp(Float64(acc), 0.0, 1.0)
            pair_state[i, j] = ps_val
            pair_state[j, i] = ps_val

            n_inter = 0
            for a in opt_by_c[i]
                if a in opt_by_c[j]
                    n_inter += 1
                end
            end
            n_union = length(opt_by_c[i]) + length(opt_by_c[j]) - n_inter
            pp_val = n_union == 0 ? 0.0 : Float64(n_inter) / Float64(n_union)
            pair_prior[i, j] = pp_val
            pair_prior[j, i] = pp_val
        end
    end

    return ConceptionAudit{P, V, N}(
        copy(cs.names), copy(cs.actions), opt_by_c, unanimous,
        adm_res.chosen, mmr_res.chosen, p_cons, res_conflict, state_cons,
        regime, pair_state, pair_prior, fvoi
    )
end

# Representational curvature audit
# --------------------------------

"""
    RepresentationalCurvatureReport{T, V, R, N}

Structured result of [`representational_curvature_audit`](@ref), testing whether strictly
monotone nonlinear re-expressions of a single underlying metric (for example Shannon
entropy `H` versus Hill effective species `exp(H)`, or Gini–Simpson `1 − λ` versus
inverse Simpson `1 / λ`) reverse expected-utility choices, alter scale-normalised EVPI, or
flip study ENBS signs under empirical uncertainty.

Fields:
- `representations::Vector{Symbol}` — names of the audited transforms, in order.
- `actions::Vector{Symbol}` — action labels of the base table.
- `conceptions::ConceptionSet{T}` — the resulting `:representational` [`ConceptionSet`](@ref).
- `optimal_actions::Vector{Symbol}` — [`first_choice`](@ref) Bayes-optimal action per
  representation.
- `chosen_actions::Vector{Vector{Symbol}}` — full set of tied Bayes-optimal actions per
  representation.
- `act_now_values::Vector{V}` — [`act_now_value`](@ref) per representation.
- `evpi::Vector{V}` — raw [`evpi`](@ref) per representation.
- `normalized_evpi::Vector{R}` — scale-normalised `evpi / payoff_range` per representation
  (`0` when the table is constant); invariant under all positive affine rescalings.
- `action_flipped::Bool` — `true` iff the optimal action disagrees across representations.
- `enbs_sign_flipped::Bool` — `true` iff at least one experiment has strictly positive
  ENBS in one representation and strictly negative ENBS in another.
- `evpi_changed::Bool` — `true` iff `normalized_evpi` differs across representations
  (detecting genuine nonlinear curvature rather than positive affine unit scaling).
- `frame_voi::ValueFrameVOIReport{V, N}` — full [`value_frame_voi`](@ref) across the
  transformed representations.
"""
struct RepresentationalCurvatureReport{T <: Real, V <: Real, R <: Real, N <: Real}
    representations::Vector{Symbol}
    actions::Vector{Symbol}
    conceptions::ConceptionSet{T}
    optimal_actions::Vector{Symbol}
    chosen_actions::Vector{Vector{Symbol}}
    act_now_values::Vector{V}
    evpi::Vector{V}
    normalized_evpi::Vector{R}
    action_flipped::Bool
    enbs_sign_flipped::Bool
    evpi_changed::Bool
    frame_voi::ValueFrameVOIReport{V, N}
end

function _named_transforms(transforms)
    out = Pair{Symbol, Any}[]
    for (name, item) in pairs(transforms)
        if item isa Pair
            name, item = item
        end
        push!(out, Symbol(name) => item)
    end
    isempty(out) &&
        throw(ArgumentError("representational_curvature_audit requires at least one transform"))
    allunique(first.(out)) ||
        throw(ArgumentError("transform names must be distinct, got $(first.(out))"))
    return out
end

function _apply_monotone_transform(
        payoff::PayoffTable, name::Symbol, fn, obs::AbstractVector
    )
    n_obs = length(obs)
    prev_val = nothing
    for i in 1:n_obs
        y = fn(obs[i])
        (y isa Real && isfinite(y)) ||
            throw(
            ArgumentError(
                "transform :$name produced non-finite or non-real value $y at $(obs[i])"
            )
        )
        if prev_val !== nothing && !(prev_val < y)
            throw(
                ArgumentError(
                    "transform :$name is not strictly increasing on observed payoff " *
                        "values: f($(obs[i - 1])) = $prev_val >= f($(obs[i])) = $y"
                )
            )
        end
        prev_val = y
    end
    na, ns = size(payoff.Q)
    first_y = fn(payoff.Q[1, 1])
    T_out = typeof(first_y)
    # Determine promoted concrete output element type over the full table.
    for a in 1:na, j in 1:ns
        T_out = promote_type(T_out, typeof(fn(payoff.Q[a, j])))
    end
    Qt = Matrix{T_out}(undef, na, ns)
    for a in 1:na, j in 1:ns
        Qt[a, j] = convert(T_out, fn(payoff.Q[a, j]))
    end
    return PayoffTable(copy(payoff.actions), copy(payoff.states), Qt)
end

"""
    representational_curvature_audit(payoff::PayoffTable, belief, transforms;
                                     experiments=nothing, baseline=nothing,
                                     atol=nothing) -> RepresentationalCurvatureReport

Audit representational normativity under uncertainty by applying a named collection of
strictly increasing scalar `transforms` (`NamedTuple`, `AbstractDict`, or vector of
`name => f` pairs, e.g. `(; raw = identity, hill_exp = exp)`) to `payoff`.

Verifies strict monotonicity of every transform on the sorted unique entries of `payoff.Q`
(`ArgumentError` otherwise), builds the transformed [`PayoffTable`](@ref)s as a
`:representational` [`ConceptionSet`](@ref), evaluates optimal actions, [`evpi`](@ref),
scale-normalised `evpi / payoff_range`, and optional [`evsi`](@ref)/[`enbs`](@ref) via
[`value_frame_voi`](@ref), and flags `action_flipped`, `enbs_sign_flipped`, and
`evpi_changed`.

Preserves exact rational arithmetic whenever `payoff`, `belief`, `experiments`, and the
supplied transforms preserve exact types (for example `x -> x^2` on rational payoffs).
"""
function representational_curvature_audit(
        payoff::PayoffTable,
        belief::Union{AbstractBelief, AbstractVector{<:Real}},
        transforms;
        experiments = nothing,
        baseline::Union{Nothing, Symbol, AbstractString} = nothing,
        atol::Union{Nothing, Real} = nothing
    )
    _check_atol(atol)
    named_fns = _named_transforms(transforms)
    obs = sort!(unique(vec(payoff.Q)))
    rep_pairs = Pair{Symbol, PayoffTable}[
        nm => _apply_monotone_transform(payoff, nm, fn, obs) for (nm, fn) in named_fns
    ]
    cs = ConceptionSet(rep_pairs; layers = :representational)
    fvoi = value_frame_voi(rep_pairs, belief; experiments, baseline, atol)

    nf = length(rep_pairs)
    V = eltype(fvoi.evpi)
    N = eltype(fvoi.enbs)
    raw_norm = Vector{Real}(undef, nf)
    for k in 1:nf
        rng_k = payoff_range(last(rep_pairs[k]))
        raw_norm[k] = iszero(rng_k) ? zero(V) : _div(fvoi.evpi[k], rng_k)
    end
    R = mapreduce(typeof, promote_type, raw_norm)
    norm_evpi = R[convert(R, x) for x in raw_norm]

    action_flipped = !fvoi.all_frames_agree || length(unique(fvoi.optimal_actions)) > 1

    tol_r = atol === nothing ? (_is_exact(R) ? zero(R) : float(R)(1.0e-12)) : atol
    evpi_changed = nf > 1 && (maximum(norm_evpi) - minimum(norm_evpi) > tol_r)

    tol_n = atol === nothing ? (_is_exact(N) ? zero(N) : float(N)(1.0e-12)) : atol
    ne = size(fvoi.enbs, 2)
    enbs_flipped = false
    for j in 1:ne
        has_pos = false
        has_neg = false
        for k in 1:nf
            v = fvoi.enbs[k, j]
            v > tol_n && (has_pos = true)
            v < -tol_n && (has_neg = true)
        end
        if has_pos && has_neg
            enbs_flipped = true
            break
        end
    end

    return RepresentationalCurvatureReport{eltype(cs), V, R, N}(
        copy(cs.names), copy(payoff.actions), cs,
        copy(fvoi.optimal_actions), [copy(c) for c in fvoi.chosen_actions],
        copy(fvoi.act_now_values), copy(fvoi.evpi), norm_evpi,
        action_flipped, enbs_flipped, evpi_changed, fvoi
    )
end

# Inter-conception Safe Minimum Standard guardrail audit
# ------------------------------------------------------

"""
    ConceptionGuardrailAudit{T, P, D, R, A, G}

Structured result of [`conception_guardrail_audit`](@ref), optimising one `primary`
conception subject to [`ChanceGuardrail`](@ref) Safe Minimum Standards on every secondary
conception in a [`ConceptionSet`](@ref), delegating directly to [`guardrail_audit`](@ref).

Fields:
- `primary::Symbol` — name of the optimised primary conception.
- `secondary_conceptions::Vector{Symbol}` — names of the guarded secondary conceptions.
- `min_retention::R` — default statewise retention fraction applied to secondary
  conceptions without an explicit scalar threshold.
- `alpha::A` — required chance-constraint confidence level `α ∈ [0, 1]`.
- `guardrails::Vector{ChanceGuardrail{G}}` — constructed [`ChanceGuardrail`](@ref)s passed
  to [`guardrail_audit`](@ref).
- `naive_action::Symbol` — unconstrained Bayes-optimal action under `primary`.
- `divergence_class::Symbol` — `:aligned`, `:guardrail_shortfall`, or `:active_erosion`.
- `feasible::Bool` — whether the chance-constrained mixed policy LP is feasible.
- `shadow_cost_mixed::Union{Nothing, D}` — exact mixed shadow cost in `primary` units.
- `shadow_cost_pure::Union{Nothing, T}` — exact pure shadow cost in `primary` units.
- `dual_y::Vector{D}` — exact dual shadow prices `y_k ≥ 0` per secondary conception.
- `audit::GuardrailAudit{T, P, D}` — full underlying [`GuardrailAudit`](@ref).
"""
struct ConceptionGuardrailAudit{
        T <: Real, P <: Real, D <: Real, R <: Real, A <: Real, G <: Real,
    }
    primary::Symbol
    secondary_conceptions::Vector{Symbol}
    min_retention::R
    alpha::A
    guardrails::Vector{ChanceGuardrail{G}}
    naive_action::Symbol
    divergence_class::Symbol
    feasible::Bool
    shadow_cost_mixed::Union{Nothing, D}
    shadow_cost_pure::Union{Nothing, T}
    dual_y::Vector{D}
    audit::GuardrailAudit{T, P, D}
end

"""
    conception_guardrail_audit(cs::ConceptionSet, belief; primary,
                               min_retention=9//10, alpha=4//5, thresholds=nothing,
                               baseline=nothing, optimizer=nothing,
                               rounding_tol=(1e-8, 1e-10, 1e-12), atol=nothing)
        -> ConceptionGuardrailAudit

Optimise the `primary` conception of `cs` subject to probabilistic Safe Minimum Standard
[`ChanceGuardrail`](@ref) constraints on every secondary conception `c ≠ primary`,
delegating directly to [`guardrail_audit`](@ref).

For each secondary conception `c`:
- If `thresholds` provides an explicit scalar threshold `τ_c` for `c` (as a `NamedTuple`,
  `AbstractDict`, or vector of `name => threshold` pairs), enforces
  `P_p(Q_c(a, θ) ≥ τ_c) ≥ alpha`.
- Otherwise, enforces statewise retention
  `P_p(Q_c(a, θ) ≥ min_retention ⋅ max_{a′} Q_c(a′, θ)) ≥ alpha` by constructing the exact
  retention-margin table `M_c[a, θ] = Q_c[a, θ] − min_retention ⋅ max_{a′} Q_c[a′, θ]` with
  threshold `0`. Because the column shift does not depend on `a`, baseline erosion
  classification (`:aligned`, `:guardrail_shortfall`, `:active_erosion`) is preserved
  identically.

Preserves exact rational arithmetic end to end when payoffs, belief, `min_retention`,
`alpha`, and `thresholds` are exact and `optimizer === nothing`.
"""
function conception_guardrail_audit(
        cs::ConceptionSet,
        belief::Union{AbstractBelief, AbstractVector{<:Real}};
        primary::Union{Symbol, AbstractString},
        min_retention::Real = 9 // 10,
        alpha::Real = 4 // 5,
        thresholds = nothing,
        baseline::Union{Nothing, Symbol, AbstractString} = nothing,
        optimizer = nothing,
        rounding_tol = _ROUNDING_TOLS,
        atol::Union{Nothing, Real} = nothing
    )
    _check_atol(atol)
    length(cs) >= 2 ||
        throw(
        ArgumentError(
            "conception_guardrail_audit requires at least 2 conceptions " *
                "(one primary and at least one secondary guardrail conception)"
        )
    )
    primary_sym = Symbol(primary)
    primary_sym in cs.names ||
        throw(ArgumentError("primary conception :$primary_sym is not in $(cs.names)"))
    (isfinite(min_retention) && 0 <= min_retention <= 1) ||
        throw(ArgumentError("min_retention must lie in [0, 1], got $min_retention"))
    (isfinite(alpha) && 0 <= alpha <= 1) ||
        throw(ArgumentError("alpha must lie in [0, 1], got $alpha"))

    secondary = Symbol[nm for nm in cs.names if nm !== primary_sym]
    thr_map = Dict{Symbol, Real}()
    if thresholds !== nothing
        named_t = _named_items(thresholds, Real, "conception thresholds")
        for (nm, val) in named_t
            nm in secondary ||
                throw(
                ArgumentError(
                    "threshold specified for :$nm, which is not a secondary " *
                        "conception ($secondary)"
                )
            )
            isfinite(val) ||
                throw(ArgumentError("threshold for :$nm must be finite, got $val"))
            thr_map[nm] = val
        end
    end

    bel = _conception_belief(cs, belief)
    primary_prob = DecisionProblem(cs[primary_sym], bel; baseline)

    raw_guardrails = ChanceGuardrail[]
    for nm in secondary
        pt = cs[nm]
        if haskey(thr_map, nm)
            push!(raw_guardrails, ChanceGuardrail(nm, pt, thr_map[nm], alpha))
        else
            Q = pt.Q
            na, ns = size(Q)
            M_type = promote_type(eltype(Q), typeof(min_retention))
            M = Matrix{M_type}(undef, na, ns)
            for j in 1:ns
                m_j = maximum(view(Q, :, j))
                req_j = min_retention * m_j
                for a in 1:na
                    M[a, j] = M_type(Q[a, j] - req_j)
                end
            end
            margin_pt = PayoffTable(copy(cs.actions), copy(cs.states), M)
            push!(raw_guardrails, ChanceGuardrail(nm, margin_pt, zero(M_type), alpha))
        end
    end

    G = mapreduce(
        g -> promote_type(eltype(g.payoff), typeof(g.threshold), typeof(g.min_prob)),
        promote_type, raw_guardrails
    )
    guardrails = ChanceGuardrail{G}[
        ChanceGuardrail(
            g.name, _promote_payoff_table(G, g.payoff),
            convert(G, g.threshold), convert(G, g.min_prob)
        ) for g in raw_guardrails
    ]

    aud = guardrail_audit(
        primary_prob, guardrails; baseline, optimizer, rounding_tol, atol
    )
    T = eltype(aud.expected_primary)
    P = eltype(aud.satisfaction)
    D_aud = eltype(aud.dual_y)
    return ConceptionGuardrailAudit{
        T, P, D_aud, typeof(min_retention), typeof(alpha), G,
    }(
        primary_sym, secondary, min_retention, alpha, guardrails,
        aud.naive_action, aud.divergence_class, aud.feasible,
        aud.shadow_cost_mixed, aud.shadow_cost_pure, copy(aud.dual_y), aud
    )
end
