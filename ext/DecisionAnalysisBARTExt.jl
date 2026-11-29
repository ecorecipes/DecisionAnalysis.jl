"""
    DecisionAnalysisBARTExt

The regression backend of `BARTRegression`: fitted conditional means from a Bayesian
additive regression trees model (`BayesianAdditiveRegressionTrees.bart`), one model per
action, plus `SampleBelief` constructors for `BARTFit` delegating to
`EcologicalInterfaces.parameter_draws`. Loaded when both `DecisionAnalysis` and
`BayesianAdditiveRegressionTrees` are loaded.
"""
module DecisionAnalysisBARTExt

using BayesianAdditiveRegressionTrees: BayesianAdditiveRegressionTrees
using DecisionAnalysis: DecisionAnalysis, BARTRegression, SampleBelief, _is_numeric
using LinearAlgebra: dot
using Statistics: mean

const BART = BayesianAdditiveRegressionTrees

function _bart_table(columns::NamedTuple, idx::AbstractVector{Int})
    names = keys(columns)
    vals = ntuple(length(names)) do j
        col = getfield(columns, j)
        return _is_numeric(col) ? Float64.(col[idx]) : string.(col[idx])
    end
    return NamedTuple{names}(vals)
end

function _fit_bart_row(method::BARTRegression, fit_tbl::NamedTuple,
                       held_tbl::Union{Nothing,NamedTuple},
                       weights_arg::Union{Nothing,Vector{Float64}},
                       sub_w_norm::Vector{Float64}, y::Vector{Float64}, usable::Vector{Int},
                       held::Vector{Int}, seed::UInt64)
    y_fit = isempty(held) ? y : y[usable]
    allequal(y_fit) && return fill(first(y_fit), length(y)), nothing
    m = BART.bart(fit_tbl, y_fit; weights=weights_arg, weight_convention=:precision,
                  ntrees=method.ntrees, nburn=method.nburn, nsave=method.nsave,
                  nthin=method.nthin, nchains=method.nchains, k=method.k, seed=seed,
                  retain=:trees, unseen_levels=:other)
    pred_usable = Float64.(BART.fitted(m))
    # Re-centre on training weight so weighted fitted means match payoff means exactly.
    shift = dot(sub_w_norm, y_fit) - dot(sub_w_norm, pred_usable)
    isempty(held) && return pred_usable .+ shift, m
    out = Vector{Float64}(undef, length(y))
    out[usable] .= pred_usable .+ shift
    out[held] .= Float64.(BART.predict(m, held_tbl)) .+ shift
    return out, m
end

function _bart_fit_all(method::BARTRegression, columns::NamedTuple, Q::AbstractMatrix,
                       w::AbstractVector)
    wf = Float64.(w)
    usable = findall(>(0), wf)
    held = findall(<=(0), wf)
    sub_w = wf[usable]
    sub_w_norm = sub_w ./ sum(sub_w)
    weights_arg = allequal(sub_w) ? nothing : (sub_w_norm .* length(usable))
    fit_tbl = _bart_table(columns, usable)
    held_tbl = isempty(held) ? nothing : _bart_table(columns, held)

    G = zeros(Float64, size(Q))
    models = Vector{Union{Nothing,BART.BARTFit}}(undef, size(Q, 1))
    first_row = Float64.(view(Q, 1, :))
    fit1, m1 = _fit_bart_row(method, fit_tbl, held_tbl, weights_arg, sub_w_norm, first_row,
                             usable, held, UInt64(method.seed))
    G[1, :] .= fit1
    models[1] = m1
    for a in 2:size(Q, 1)
        diff_row = Float64.(view(Q, a, :)) .- first_row
        fita, ma = _fit_bart_row(method, fit_tbl, held_tbl, weights_arg, sub_w_norm,
                                 diff_row, usable, held,
                                 UInt64(method.seed) + UInt64(a - 1))
        G[a, :] .= view(G, 1, :) .+ fita
        models[a] = ma
    end
    return G, models
end

function DecisionAnalysis.fitted_conditional_means(method::BARTRegression,
                                                   columns::NamedTuple, Q::AbstractMatrix,
                                                   w::AbstractVector)
    G, _ = _bart_fit_all(method, columns, Q, w)
    return G
end

function DecisionAnalysis._fit(method::BARTRegression, columns::NamedTuple,
                               Q::AbstractMatrix, w::AbstractVector)
    G, models = _bart_fit_all(method, columns, Q, w)
    residual = sum(Float64(w[i]) * (Float64(Q[a, i]) - G[a, i])^2
                   for a in axes(Q, 1), i in axes(Q, 2)) / size(Q, 1)
    mean_sigma = Float64[(m === nothing || isempty(m.sigma)) ? 0.0 : mean(Float64, m.sigma)
                         for m in models]
    mean_leaves = Float64[m === nothing ? 0.0 : mean(Float64, m.nleaves) for m in models]
    inclusions = [m === nothing ? nothing : BART.variable_inclusion(m) for m in models]
    return G,
           (; residual_variance=residual, ntrees=method.ntrees, nburn=method.nburn,
            nsave=method.nsave, nchains=method.nchains, mean_sigma=mean_sigma,
            mean_leaves=mean_leaves, variable_inclusion=inclusions)
end

function DecisionAnalysis.SampleBelief(fit::BART.BARTFit; kw...)
    return SampleBelief(DecisionAnalysis.parameter_draws(fit; kw...))
end

function DecisionAnalysis.SampleBelief(fit::BART.BARTFit, X; kw...)
    return SampleBelief(DecisionAnalysis.parameter_draws(fit, X; kw...))
end

end # module
