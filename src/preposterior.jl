# Exact preposterior marginalisation (Rao–Blackwellised EVSI) over a SampleBelief for
# built-in study designs with discrete sufficient statistics or 1D Gaussian observations.
#
# Given empirical draws X = {(θ^(j), w_j)}_{j=1}^J with Σ_j w_j = 1 and act-now action
# a* = argmax_a Σ_j w_j Q[a, j],
#
#   EVSI_RB(X) = Σ_{y ∈ Y} max_{a ∈ A_feas} Σ_j w_j p(y | θ^(j)) (Q[a, j] − Q[a*, j])
#
# evaluated stably in log-sum-exp form per outcome y (or by adaptive 15-point
# Gauss–Kronrod quadrature on the exact merged mixture support for 1D NormalStudy).
# Every conditional probability / density p(y | θ^(j)) includes its exact normalising
# constant so Σ_y p(y | θ^(j)) = 1 (up to certified tail truncation for CountStudy or
# quadrature tolerance for NormalStudy).

# 15-point Gauss–Kronrod rule (G7–K15) on [-1, 1]; even indices 2, 4, ..., 14 are the
# embedded 7-point Gauss–Legendre nodes.
const _GK15_X = (
    -0.991455371120812639206854697526329,
    -0.949107912342758524526189684047851,
    -0.864864423359769072789712788640926,
    -0.741531185599394439863864773280788,
    -0.58608723546769113029414483825873,
    -0.405845151377397166906606412076961,
    -0.207784955007898467600689403773245,
    0.0,
    0.207784955007898467600689403773245,
    0.405845151377397166906606412076961,
    0.58608723546769113029414483825873,
    0.741531185599394439863864773280788,
    0.864864423359769072789712788640926,
    0.949107912342758524526189684047851,
    0.991455371120812639206854697526329,
)
const _GK15_WK = (
    0.02293532201052922496373200805897,
    0.063092092629978553290700663189204,
    0.104790010322250183839876322541518,
    0.140653259715525918745189590510238,
    0.16900472663926790282658342659855,
    0.190350578064785409913256402421014,
    0.204432940075298892414161999234649,
    0.209482141084727828012999174891714,
    0.204432940075298892414161999234649,
    0.190350578064785409913256402421014,
    0.16900472663926790282658342659855,
    0.140653259715525918745189590510238,
    0.104790010322250183839876322541518,
    0.063092092629978553290700663189204,
    0.02293532201052922496373200805897,
)
const _GK15_WG = (
    0.129484966168869693270611432679082,
    0.27970539148927666790146777142378,
    0.381830050505118944950369775488975,
    0.417959183673469387755102040816327,
    0.381830050505118944950369775488975,
    0.27970539148927666790146777142378,
    0.129484966168869693270611432679082,
)
const _HALF_LOG_2PI = 0.5 * log(2.0 * Float64(pi))

@inline _mul_or_zero(k::Int, lv::Float64) = k == 0 ? 0.0 : k * lv

@inline function _log_prob_pair(p::Float64)
    lp = p == 0.0 ? -Inf : log(p)
    l1mp = p == 1.0 ? -Inf : log1p(-p)
    return lp, l1mp
end

# Stable log((1 - ψ) + ψ * (1 - p)^V) without underflow or cancellation.
@inline function _log_occ_p0(ψ::Float64, p::Float64, V::Int)
    (ψ == 0.0 || p == 0.0) && return 0.0
    if ψ == 1.0
        return p == 1.0 ? -Inf : V * log1p(-p)
    end
    p == 1.0 && return log1p(-ψ)
    a = log1p(-ψ)
    b = log(ψ) + V * log1p(-p)
    m = max(a, b)
    return m + log(exp(a - m) + exp(b - m))
end

# Reachable (s_det, d_tot) count for OccupancyStudy(sites=S, visits=V), or (u, c) count
# for CaptureRecaptureStudy(N_max, occasions=K): 1 + S + (V - 1) * S * (S + 1) / 2.
@inline function _zt_pair_support_size(S::Int, V::Int)
    S128 = Int128(S)
    return Int128(1) + S128 + Int128(V - 1) * ((S128 * (S128 + 1)) ÷ 2)
end

# Exact log C_V(s, d) where C_V(s, d) = [t^d] ((1 + t)^V - 1)^s is the sum of
# Π_{r=1}^s binomial(V, y_r) over all tuples y_1, ..., y_s ∈ {1, ..., V} summing to d.
# Computed by strictly positive log-sum-exp dynamic programming (zero cancellation, zero
# overflow). Returns a vector indexed by s + 1 (s = 0..max_s), where row s + 1 stores
# log C_V(s, d) at index (d - s + 1) for d = s..(s * V).
function _log_zt_binomial_sum_counts(max_s::Int, V::Int)
    table = Vector{Vector{Float64}}(undef, max_s + 1)
    table[1] = Float64[0.0]
    max_s == 0 && return table
    lgV1 = loggamma(Float64(V) + 1.0)
    log_choose_V = Vector{Float64}(undef, V)
    @inbounds for y in 1:V
        log_choose_V[y] = lgV1 - loggamma(Float64(y) + 1.0) - loggamma(Float64(V - y) + 1.0)
    end
    for s in 1:max_s
        prev = table[s]
        row = Vector{Float64}(undef, s * (V - 1) + 1)
        prev_max_d = (s - 1) * V
        @inbounds for d in s:(s * V)
            y_lo = max(1, d - prev_max_d)
            y_hi = min(V, d - (s - 1))
            if y_lo == y_hi
                row[d - s + 1] = log_choose_V[y_lo] + prev[(d - y_lo) - (s - 1) + 1]
            else
                top = -Inf
                for y in y_lo:y_hi
                    v = log_choose_V[y] + prev[(d - y) - (s - 1) + 1]
                    v > top && (top = v)
                end
                acc = 0.0
                for y in y_lo:y_hi
                    acc += exp(log_choose_V[y] + prev[(d - y) - (s - 1) + 1] - top)
                end
                row[d - s + 1] = top + log(acc)
            end
        end
        table[s + 1] = row
    end
    return table
end

# Exact upper-tail probability P(Y > y_max | λ) for CountStudy.
@inline function _count_tail_prob(y_max::Int, n::Int, λ::Float64, ::Nothing)
    λ <= 0.0 && return 0.0
    return first(gamma_inc(Float64(y_max + 1), n * λ))
end
@inline function _count_tail_prob(y_max::Int, n::Int, λ::Float64, k::Float64)
    λ <= 0.0 && return 0.0
    q = λ / (k + λ)
    q >= 1.0 && return 1.0
    return first(beta_inc(Float64(y_max + 1), n * k, q))
end

function _count_marginal_tail_mass(
        y_max::Int, n::Int, rates::Vector{Float64}, wf::Vector{Float64},
        dispersion::Union{Nothing, Float64}
    )
    acc = 0.0
    @inbounds for j in eachindex(wf)
        wj = wf[j]
        wj > 0.0 || continue
        acc += wj * _count_tail_prob(y_max, n, rates[j], dispersion)
    end
    return acc
end

function _find_count_ymax(
        n::Int, rates::Vector{Float64}, wf::Vector{Float64},
        dispersion::Union{Nothing, Float64}, max_outcomes::Int, tail_tol::Float64
    )
    limit = max_outcomes - 1
    _count_marginal_tail_mass(0, n, rates, wf, dispersion) <= tail_tol && return 0
    limit == 0 && return nothing
    hi = 1
    while hi < limit && _count_marginal_tail_mass(hi, n, rates, wf, dispersion) > tail_tol
        hi = min(limit, hi * 2)
    end
    _count_marginal_tail_mass(hi, n, rates, wf, dispersion) > tail_tol && return nothing
    lo = hi == 1 ? 0 : hi ÷ 2
    while lo + 1 < hi
        mid = (lo + hi) >>> 1
        if _count_marginal_tail_mass(mid, n, rates, wf, dispersion) <= tail_tol
            hi = mid
        else
            lo = mid
        end
    end
    return hi
end

function _finite_parameter(θ, name::Symbol)
    haskey(θ, name) || throw(ArgumentError("the draw has no parameter $name"))
    v = getproperty(θ, name)
    (v isa Real && isfinite(v)) ||
        throw(
        ArgumentError(
            "the parameter $name must be finite and real, got $(repr(v))"
        )
    )
    return Float64(v)
end

# Exact support / quadrature plan types
# -------------------------------------

abstract type _AbstractPreposteriorPlan end
abstract type _AbstractDiscretePlan <: _AbstractPreposteriorPlan end

struct _BinomialPlan <: _AbstractDiscretePlan
    n::Int
    log_p::Vector{Float64}
    log_1mp::Vector{Float64}
    log_binom::Vector{Float64}
end

struct _TwoArmBinomialPlan <: _AbstractDiscretePlan
    n::Int
    L1::Matrix{Float64}
    L2::Matrix{Float64}
end

struct _OccupancyPlan <: _AbstractDiscretePlan
    sites::Int
    visits::Int
    s_vals::Vector{Int}
    d_vals::Vector{Int}
    log_const::Vector{Float64}
    log_p0::Vector{Float64}
    log_ψ::Vector{Float64}
    log_p::Vector{Float64}
    log_1mp::Vector{Float64}
end

struct _CaptureRecapturePlan <: _AbstractDiscretePlan
    occasions::Int
    u_vals::Vector{Int}
    c_vals::Vector{Int}
    log_const::Vector{Float64}
    N_vals::Vector{Int}
    log_fact::Vector{Float64}
    log_p::Vector{Float64}
    log_1mp::Vector{Float64}
end

struct _CountPlan <: _AbstractDiscretePlan
    y_max::Int
    log_y_const::Vector{Float64}
    log_rate_coeff::Vector{Float64}
    base_term::Vector{Float64}
    tail_probs::Vector{Float64}
    tail_mass::Float64
end

struct _Normal1DPlan <: _AbstractPreposteriorPlan
    sigma::Float64
    means::Vector{Float64}
    intervals::Vector{Tuple{Float64, Float64}}
    initial_panels::Vector{Int}
    tail_radius::Float64
    tail_mass::Float64
    tail_tol::Float64
    max_panels::Int
end

# Support / quadrature dispatcher
# -------------------------------

function _exact_study_support(
        ::AbstractStudyDesign, ::SampleBelief;
        max_outcomes::Int = 4096, tail_tol::Float64 = 1.0e-14
    )
    return nothing
end

function _exact_study_support(
        s::BinomialStudy, belief::SampleBelief;
        max_outcomes::Int = 4096, tail_tol::Float64 = 1.0e-14
    )
    rows = Tables.rowtable(belief.draws)
    J = length(rows)
    log_p = Vector{Float64}(undef, J)
    log_1mp = Vector{Float64}(undef, J)
    @inbounds for j in 1:J
        p = _probability(rows[j], s.parameter)
        log_p[j], log_1mp[j] = _log_prob_pair(p)
    end
    Int128(s.n) + 1 <= max_outcomes || return nothing
    n = s.n
    lgn1 = loggamma(Float64(n) + 1.0)
    log_binom = Vector{Float64}(undef, n + 1)
    @inbounds for x in 0:n
        log_binom[x + 1] = lgn1 - loggamma(Float64(x) + 1.0) - loggamma(Float64(n - x) + 1.0)
    end
    return _BinomialPlan(n, log_p, log_1mp, log_binom)
end

function _exact_study_support(
        s::TwoArmBinomialStudy, belief::SampleBelief;
        max_outcomes::Int = 4096, tail_tol::Float64 = 1.0e-14
    )
    rows = Tables.rowtable(belief.draws)
    J = length(rows)
    p1 = Vector{Float64}(undef, J)
    p2 = Vector{Float64}(undef, J)
    @inbounds for j in 1:J
        p1[j] = _probability(rows[j], s.parameters[1])
        p2[j] = _probability(rows[j], s.parameters[2])
    end
    n = s.n
    (Int128(n) + 1)^2 <= max_outcomes || return nothing
    lgn1 = loggamma(Float64(n) + 1.0)
    log_binom = Vector{Float64}(undef, n + 1)
    @inbounds for x in 0:n
        log_binom[x + 1] = lgn1 - loggamma(Float64(x) + 1.0) - loggamma(Float64(n - x) + 1.0)
    end
    L1 = Matrix{Float64}(undef, n + 1, J)
    L2 = Matrix{Float64}(undef, n + 1, J)
    @inbounds for j in 1:J
        lp1, l1mp1 = _log_prob_pair(p1[j])
        lp2, l1mp2 = _log_prob_pair(p2[j])
        for x in 0:n
            lb = log_binom[x + 1]
            L1[x + 1, j] = lb + _mul_or_zero(x, lp1) + _mul_or_zero(n - x, l1mp1)
            L2[x + 1, j] = lb + _mul_or_zero(x, lp2) + _mul_or_zero(n - x, l1mp2)
        end
    end
    return _TwoArmBinomialPlan(n, L1, L2)
end

function _exact_study_support(
        s::OccupancyStudy, belief::SampleBelief;
        max_outcomes::Int = 4096, tail_tol::Float64 = 1.0e-14
    )
    rows = Tables.rowtable(belief.draws)
    J = length(rows)
    S = s.sites
    V = s.visits
    log_p0 = Vector{Float64}(undef, J)
    log_ψ = Vector{Float64}(undef, J)
    log_p = Vector{Float64}(undef, J)
    log_1mp = Vector{Float64}(undef, J)
    @inbounds for j in 1:J
        ψ = _probability(rows[j], s.occupancy)
        p = _probability(rows[j], s.detection)
        log_p0[j] = _log_occ_p0(ψ, p, V)
        log_ψ[j] = ψ == 0.0 ? -Inf : log(ψ)
        log_p[j], log_1mp[j] = _log_prob_pair(p)
    end
    total_size = _zt_pair_support_size(S, V)
    total_size <= max_outcomes || return nothing
    M = Int(total_size)
    c_table = _log_zt_binomial_sum_counts(S, V)
    lgS1 = loggamma(Float64(S) + 1.0)
    s_vals = Vector{Int}(undef, M)
    d_vals = Vector{Int}(undef, M)
    log_const = Vector{Float64}(undef, M)
    idx = 1
    @inbounds begin
        s_vals[1] = 0
        d_vals[1] = 0
        log_const[1] = 0.0
        for sd in 1:S
            log_choose_S = lgS1 - loggamma(Float64(sd) + 1.0) -
                loggamma(Float64(S - sd) + 1.0)
            row = c_table[sd + 1]
            for dt in sd:(sd * V)
                idx += 1
                s_vals[idx] = sd
                d_vals[idx] = dt
                log_const[idx] = log_choose_S + row[dt - sd + 1]
            end
        end
    end
    return _OccupancyPlan(S, V, s_vals, d_vals, log_const, log_p0, log_ψ, log_p, log_1mp)
end

function _exact_study_support(
        s::CaptureRecaptureStudy, belief::SampleBelief;
        max_outcomes::Int = 4096, tail_tol::Float64 = 1.0e-14
    )
    rows = Tables.rowtable(belief.draws)
    J = length(rows)
    wf = Float64.(belief.weights)
    K = s.occasions
    N_vals = Vector{Int}(undef, J)
    log_p = Vector{Float64}(undef, J)
    log_1mp = Vector{Float64}(undef, J)
    N_max = 0
    @inbounds for j in 1:J
        Nj = round(Int, _nonnegative_rate(rows[j], s.abundance))
        pj = s.detection isa Symbol ? _probability(rows[j], s.detection) : s.detection
        N_vals[j] = Nj
        log_p[j], log_1mp[j] = _log_prob_pair(pj)
        if wf[j] > 0.0 && Nj > N_max
            N_max = Nj
        end
    end
    total_size = _zt_pair_support_size(N_max, K)
    total_size <= max_outcomes || return nothing
    M = Int(total_size)
    c_table = _log_zt_binomial_sum_counts(N_max, K)
    log_fact = Vector{Float64}(undef, N_max + 1)
    @inbounds for k in 0:N_max
        log_fact[k + 1] = loggamma(Float64(k) + 1.0)
    end
    u_vals = Vector{Int}(undef, M)
    c_vals = Vector{Int}(undef, M)
    log_const = Vector{Float64}(undef, M)
    idx = 1
    @inbounds begin
        u_vals[1] = 0
        c_vals[1] = 0
        log_const[1] = 0.0
        for u in 1:N_max
            lfu = log_fact[u + 1]
            row = c_table[u + 1]
            for c in u:(u * K)
                idx += 1
                u_vals[idx] = u
                c_vals[idx] = c
                log_const[idx] = row[c - u + 1] - lfu
            end
        end
    end
    return _CaptureRecapturePlan(K, u_vals, c_vals, log_const, N_vals, log_fact, log_p, log_1mp)
end

function _exact_study_support(
        s::CountStudy, belief::SampleBelief;
        max_outcomes::Int = 4096, tail_tol::Float64 = 1.0e-14
    )
    rows = Tables.rowtable(belief.draws)
    J = length(rows)
    wf = Float64.(belief.weights)
    rates = Vector{Float64}(undef, J)
    @inbounds for j in 1:J
        rates[j] = _nonnegative_rate(rows[j], s.parameter)
    end
    y_max = _find_count_ymax(s.n, rates, wf, s.dispersion, max_outcomes, tail_tol)
    y_max === nothing && return nothing
    log_y_const = Vector{Float64}(undef, y_max + 1)
    log_rate_coeff = Vector{Float64}(undef, J)
    base_term = Vector{Float64}(undef, J)
    tail_probs = Vector{Float64}(undef, J)
    disp = s.dispersion
    if disp === nothing
        @inbounds for y in 0:y_max
            log_y_const[y + 1] = -loggamma(Float64(y) + 1.0)
        end
        @inbounds for j in 1:J
            μ = s.n * rates[j]
            log_rate_coeff[j] = μ == 0.0 ? -Inf : log(μ)
            base_term[j] = -μ
            tail_probs[j] = _count_tail_prob(y_max, s.n, rates[j], nothing)
        end
    else
        r = s.n * disp
        lgr = loggamma(r)
        @inbounds for y in 0:y_max
            log_y_const[y + 1] = loggamma(Float64(y) + r) - lgr -
                loggamma(Float64(y) + 1.0)
        end
        @inbounds for j in 1:J
            λ = rates[j]
            if λ == 0.0
                log_rate_coeff[j] = -Inf
                base_term[j] = 0.0
            else
                ratio = λ / disp
                l1p = log1p(ratio)
                log_rate_coeff[j] = log(ratio) - l1p
                base_term[j] = -r * l1p
            end
            tail_probs[j] = _count_tail_prob(y_max, s.n, λ, disp)
        end
    end
    tail_mass = 0.0
    @inbounds for j in 1:J
        tail_mass += wf[j] * tail_probs[j]
    end
    return _CountPlan(y_max, log_y_const, log_rate_coeff, base_term, tail_probs, tail_mass)
end

function _exact_study_support(
        s::NormalStudy, belief::SampleBelief;
        max_outcomes::Int = 4096, tail_tol::Float64 = 1.0e-14
    )
    rows = Tables.rowtable(belief.draws)
    J = length(rows)
    wf = Float64.(belief.weights)
    means = Vector{Float64}(undef, J)
    active_means = Float64[]
    sizehint!(active_means, J)
    @inbounds for j in 1:J
        mj = _finite_parameter(rows[j], s.parameter)
        means[j] = mj
        wf[j] > 0.0 && push!(active_means, mj)
    end
    max_panels = max_outcomes ÷ 15
    max_panels >= 1 || return nothing
    σ = s.sd / sqrt(Float64(s.n))
    tail_radius = max(6.0, sqrt(-2.0 * log(tail_tol)))
    tail_mass = erfc(tail_radius / sqrt(2.0))
    sort!(active_means)
    half_span = tail_radius * σ
    intervals = Tuple{Float64, Float64}[]
    cur_a = active_means[1] - half_span
    cur_b = active_means[1] + half_span
    @inbounds for i in 2:length(active_means)
        lo = active_means[i] - half_span
        hi = active_means[i] + half_span
        if lo <= cur_b
            hi > cur_b && (cur_b = hi)
        else
            push!(intervals, (cur_a, cur_b))
            cur_a = lo
            cur_b = hi
        end
    end
    push!(intervals, (cur_a, cur_b))
    # Initial panel width ≤ 4σ guarantees K15 integrates every Gaussian component to ~1e-14.
    panel_width = 4.0 * σ
    initial_panels = Vector{Int}(undef, length(intervals))
    total_init = 0
    @inbounds for m in eachindex(intervals)
        a, b = intervals[m]
        km = max(1, ceil(Int, (b - a) / panel_width))
        initial_panels[m] = km
        total_init += km
    end
    total_init <= max_panels || return nothing
    return _Normal1DPlan(
        σ, means, intervals, initial_panels, tail_radius, tail_mass, tail_tol, max_panels
    )
end

function _exact_study_support(
        s::MvNormalStudy, belief::SampleBelief;
        max_outcomes::Int = 4096, tail_tol::Float64 = 1.0e-14
    )
    length(s.parameters) == 1 || return nothing
    return _exact_study_support(
        NormalStudy(s.parameters[1]; n = s.n, sd = sqrt(s.covariance[1, 1])),
        belief; max_outcomes, tail_tol
    )
end

# Exact per-outcome log-probability evaluation for discrete plans
# ---------------------------------------------------------------

_plan_n_outcomes(p::_BinomialPlan) = p.n + 1
_plan_n_outcomes(p::_TwoArmBinomialPlan) = (p.n + 1) * (p.n + 1)
_plan_n_outcomes(p::_OccupancyPlan) = length(p.s_vals)
_plan_n_outcomes(p::_CaptureRecapturePlan) = length(p.u_vals)
_plan_n_outcomes(p::_CountPlan) = p.y_max + 1

_plan_eval_method(::_AbstractDiscretePlan) = :exact_discrete
_plan_eval_method(::_CountPlan) = :exact_truncated

function _plan_tail_info(::_AbstractDiscretePlan, ::Vector{Float64}, ::Vector{Float64})
    return 0.0, 0.0
end
function _plan_tail_info(p::_CountPlan, wf::Vector{Float64}, regret::Vector{Float64})
    bound = 0.0
    @inbounds for j in eachindex(wf)
        bound += wf[j] * p.tail_probs[j] * regret[j]
    end
    return p.tail_mass, bound
end

function _plan_logprob_row!(buf::Vector{Float64}, p::_BinomialPlan, m::Int)
    x = m - 1
    rem = p.n - x
    lb = p.log_binom[m]
    log_p = p.log_p
    log_1mp = p.log_1mp
    @inbounds for j in eachindex(buf)
        buf[j] = lb + _mul_or_zero(x, log_p[j]) + _mul_or_zero(rem, log_1mp[j])
    end
    return buf
end

function _plan_logprob_row!(buf::Vector{Float64}, p::_TwoArmBinomialPlan, m::Int)
    stride = p.n + 1
    x1_idx = (m - 1) ÷ stride + 1
    x2_idx = (m - 1) % stride + 1
    L1 = p.L1
    L2 = p.L2
    @inbounds for j in eachindex(buf)
        buf[j] = L1[x1_idx, j] + L2[x2_idx, j]
    end
    return buf
end

function _plan_logprob_row!(buf::Vector{Float64}, p::_OccupancyPlan, m::Int)
    sd = p.s_vals[m]
    dt = p.d_vals[m]
    s_zero = p.sites - sd
    misses = p.visits * sd - dt
    lc = p.log_const[m]
    log_p0 = p.log_p0
    log_ψ = p.log_ψ
    log_p = p.log_p
    log_1mp = p.log_1mp
    @inbounds for j in eachindex(buf)
        buf[j] = lc + _mul_or_zero(s_zero, log_p0[j]) + _mul_or_zero(sd, log_ψ[j]) +
            _mul_or_zero(dt, log_p[j]) + _mul_or_zero(misses, log_1mp[j])
    end
    return buf
end

function _plan_logprob_row!(buf::Vector{Float64}, p::_CaptureRecapturePlan, m::Int)
    u = p.u_vals[m]
    c = p.c_vals[m]
    lc = p.log_const[m]
    K = p.occasions
    N_vals = p.N_vals
    log_fact = p.log_fact
    log_p = p.log_p
    log_1mp = p.log_1mp
    @inbounds for j in eachindex(buf)
        Nj = N_vals[j]
        if Nj < u
            buf[j] = -Inf
        else
            misses = K * Nj - c
            if misses < 0
                buf[j] = -Inf
            else
                lg_ratio = Nj < length(log_fact) ?
                    (log_fact[Nj + 1] - log_fact[Nj - u + 1]) :
                    (loggamma(Float64(Nj) + 1.0) - loggamma(Float64(Nj - u) + 1.0))
                buf[j] = lc + lg_ratio +
                    _mul_or_zero(c, log_p[j]) + _mul_or_zero(misses, log_1mp[j])
            end
        end
    end
    return buf
end

function _plan_logprob_row!(buf::Vector{Float64}, p::_CountPlan, m::Int)
    y = m - 1
    lyc = p.log_y_const[m]
    lrc = p.log_rate_coeff
    bt = p.base_term
    @inbounds for j in eachindex(buf)
        buf[j] = lyc + bt[j] + _mul_or_zero(y, lrc[j])
    end
    return buf
end

# Shared sample-EVPI and payoff-contrast preparation
# --------------------------------------------------

function _prepare_preposterior_problem(Q::AbstractMatrix, w::AbstractVector)
    wf = Float64.(w)
    Qf = Float64.(Q)
    n_actions, n = size(Qf)
    v0, a_star = _act_now(Q, w)
    D = Matrix{Float64}(undef, n_actions, n)
    regret = Vector{Float64}(undef, n)
    @inbounds for j in 1:n
        qa = Qf[a_star, j]
        r_max = 0.0
        for a in 1:n_actions
            d = Qf[a, j] - qa
            D[a, j] = d
            d > r_max && (r_max = d)
        end
        D[a_star, j] = 0.0
        regret[j] = r_max
    end
    sample_informed = dot(w, [maximum(view(Q, :, j)) for j in axes(Q, 2)])
    raw_sample_evpi = sample_informed - v0
    sample_evpi = _is_exact(typeof(raw_sample_evpi)) ? raw_sample_evpi :
        _clamp_nonneg_float(
            raw_sample_evpi,
            max(abs(sample_informed), abs(v0), maximum(abs, Q))
        )
    log_w = Vector{Float64}(undef, n)
    @inbounds for j in 1:n
        log_w[j] = wf[j] > 0.0 ? log(wf[j]) : -Inf
    end
    return Qf, D, wf, log_w, v0, a_star, regret, sample_evpi
end

function _ess_summary(active_ess::Vector{Float64}, active_p::Vector{Float64}, prior_ess::Float64)
    isempty(active_ess) && return prior_ess, prior_ess, prior_ess
    min_ess = minimum(active_ess)
    p_sum = sum(active_p)
    if p_sum <= 0.0
        return min_ess, min_ess, min_ess
    end
    mean_ess = dot(active_p, active_ess) / p_sum
    med_ess = first(_weighted_quantiles(active_ess, active_p, (0.5,)))
    return min_ess, med_ess, mean_ess
end

# Exact discrete preposterior marginalisation engine
# --------------------------------------------------

function _eval_exact_preposterior(
        plan::_AbstractDiscretePlan, Q::AbstractMatrix, w::AbstractVector
    )
    Qf, D, wf, log_w, v0, a_star, regret, sample_evpi = _prepare_preposterior_problem(Q, w)
    n_actions, n = size(Qf)
    M = _plan_n_outcomes(plan)
    log_p = Vector{Float64}(undef, n)
    posterior = Vector{Float64}(undef, n)
    d_means = Vector{Float64}(undef, n_actions)
    influence = zeros(Float64, n)
    base_mass = zeros(Float64, n)
    active_ess = Float64[]
    active_p = Float64[]
    sizehint!(active_ess, M)
    sizehint!(active_p, M)
    value = 0.0
    for m in 1:M
        _plan_logprob_row!(log_p, plan, m)
        top = -Inf
        @inbounds for j in 1:n
            lj = log_w[j] + log_p[j]
            log_p[j] = lj
            lj > top && (top = lj)
        end
        isfinite(top) || continue
        Z = 0.0
        @inbounds for j in 1:n
            lj = log_p[j]
            u = isfinite(lj) ? exp(lj - top) : 0.0
            posterior[j] = u
            Z += u
        end
        Z > 0.0 || continue
        py = exp(top + log(Z))
        py > 0.0 || continue
        inv_Z = 1.0 / Z
        fill!(d_means, 0.0)
        sum_sq = 0.0
        @inbounds for j in 1:n
            pj = posterior[j] * inv_Z
            posterior[j] = pj
            sum_sq += pj * pj
            base_mass[j] += py * pj
            if pj > 0.0
                for a in 1:n_actions
                    d_means[a] += D[a, j] * pj
                end
            end
        end
        b = a_star
        best_d = 0.0
        @inbounds for a in 1:n_actions
            da = d_means[a]
            if da > best_d
                best_d = da
                b = a
            end
        end
        value += py * best_d
        if b != a_star
            @inbounds for j in 1:n
                influence[j] += py * posterior[j] * D[b, j]
            end
        end
        push!(active_ess, 1.0 / sum_sq)
        push!(active_p, py)
    end
    @inbounds for j in 1:n
        influence[j] -= wf[j] * value
    end
    draws_se = sqrt(sum(abs2, influence))
    direct_val = value + (dot(base_mass, view(Qf, a_star, :)) - Float64(v0))
    prior_ess = Float64(effective_sample_size(w))
    min_ess, med_ess, mean_ess = _ess_summary(active_ess, active_p, prior_ess)
    tail_mass, trunc_bound = _plan_tail_info(plan, wf, regret)
    details = (;
        act_now_value = v0,
        act_now_index = a_star,
        draws = n,
        evaluation_method = _plan_eval_method(plan),
        n_outcomes = M,
        active_outcomes = length(active_ess),
        datasets_standard_error = 0.0,
        draws_standard_error = draws_se,
        truncation_bound = trunc_bound,
        tail_mass = tail_mass,
        direct_value = direct_val,
        minimum_ess = min_ess,
        median_ess = med_ess,
        mean_ess = mean_ess,
        prior_ess = prior_ess,
        sample_evpi = sample_evpi,
    )
    bias = (; act_now = _act_now_bias(Q, w, Xoshiro(1)), cells = nothing)
    return VOIEstimate(:evsi, :ExactPreposterior, value, draws_se, bias, details)
end

# Adaptive 1D Gauss–Kronrod (G7–K15) quadrature engine for NormalStudy
# --------------------------------------------------------------------

struct _GK15Panel
    a::Float64
    b::Float64
    evsi_k::Float64
    evsi_err::Float64
    mass_k::Float64
    mass_err::Float64
end

function _eval_gk15_panel(
        a::Float64, b::Float64, means::Vector{Float64}, log_w::Vector{Float64},
        inv_sigma::Float64, log_norm::Float64, D::Matrix{Float64}, a_star::Int,
        lw_buf::Vector{Float64}, u_buf::Vector{Float64}, d_means::Vector{Float64}
    )
    n_actions, n = size(D)
    mid = 0.5 * (a + b)
    half = 0.5 * (b - a)
    evsi_k = 0.0
    evsi_g = 0.0
    mass_k = 0.0
    mass_g = 0.0
    for q in 1:15
        y = mid + half * _GK15_X[q]
        top = -Inf
        @inbounds for j in 1:n
            lwj = log_w[j]
            if isfinite(lwj)
                z = (y - means[j]) * inv_sigma
                v = lwj + log_norm - 0.5 * z * z
                lw_buf[j] = v
                v > top && (top = v)
            else
                lw_buf[j] = -Inf
            end
        end
        p_y = 0.0
        f_y = 0.0
        if isfinite(top)
            Z = 0.0
            @inbounds for j in 1:n
                lj = lw_buf[j]
                u = isfinite(lj) ? exp(lj - top) : 0.0
                u_buf[j] = u
                Z += u
            end
            if Z > 0.0
                p_y = exp(top + log(Z))
                if p_y > 0.0
                    fill!(d_means, 0.0)
                    @inbounds for j in 1:n
                        uj = u_buf[j]
                        if uj > 0.0
                            for act in 1:n_actions
                                d_means[act] += D[act, j] * uj
                            end
                        end
                    end
                    best_num = 0.0
                    @inbounds for act in 1:n_actions
                        da = d_means[act]
                        da > best_num && (best_num = da)
                    end
                    f_y = p_y * (best_num / Z)
                end
            end
        end
        wk = half * _GK15_WK[q]
        evsi_k += wk * f_y
        mass_k += wk * p_y
        if iseven(q)
            wg = half * _GK15_WG[q >> 1]
            evsi_g += wg * f_y
            mass_g += wg * p_y
        end
    end
    return _GK15Panel(a, b, evsi_k, abs(evsi_k - evsi_g), mass_k, abs(mass_k - mass_g))
end

function _build_normal_panels(
        plan::_Normal1DPlan, D::Matrix{Float64}, log_w::Vector{Float64},
        a_star::Int, sample_evpi_f::Float64
    )
    n_actions, n = size(D)
    inv_sigma = 1.0 / plan.sigma
    log_norm = -_HALF_LOG_2PI - log(plan.sigma)
    lw_buf = Vector{Float64}(undef, n)
    u_buf = Vector{Float64}(undef, n)
    d_means = Vector{Float64}(undef, n_actions)
    panels = _GK15Panel[]
    sizehint!(panels, min(plan.max_panels, sum(plan.initial_panels) + 32))
    for m in eachindex(plan.intervals)
        a0, b0 = plan.intervals[m]
        km = plan.initial_panels[m]
        h = (b0 - a0) / km
        for i in 1:km
            ai = a0 + (i - 1) * h
            bi = i == km ? b0 : a0 + i * h
            push!(
                panels,
                _eval_gk15_panel(
                    ai, bi, plan.means, log_w, inv_sigma, log_norm, D, a_star,
                    lw_buf, u_buf, d_means
                )
            )
        end
    end
    total_evsi = 0.0
    total_evsi_err = 0.0
    total_mass_err = 0.0
    for p in panels
        total_evsi += p.evsi_k
        total_evsi_err += p.evsi_err
        total_mass_err += p.mass_err
    end
    evsi_scale = max(1.0, abs(sample_evpi_f), abs(total_evsi))
    evsi_tol = max(plan.tail_tol, 1.0e-11) * evsi_scale
    mass_tol = max(plan.tail_tol, 1.0e-7)
    while length(panels) < plan.max_panels
        (total_evsi_err <= evsi_tol && total_mass_err <= mass_tol) && break
        best_idx = 0
        best_score = 0.0
        @inbounds for idx in eachindex(panels)
            p = panels[idx]
            min_w = 1.0e-12 * max(1.0, abs(p.a), abs(p.b), plan.sigma)
            (p.b - p.a) > min_w || continue
            sc = p.evsi_err / evsi_tol + p.mass_err / mass_tol
            if sc > best_score
                best_score = sc
                best_idx = idx
            end
        end
        best_idx == 0 && break
        p = panels[best_idx]
        mid = 0.5 * (p.a + p.b)
        left = _eval_gk15_panel(
            p.a, mid, plan.means, log_w, inv_sigma, log_norm, D, a_star,
            lw_buf, u_buf, d_means
        )
        right = _eval_gk15_panel(
            mid, p.b, plan.means, log_w, inv_sigma, log_norm, D, a_star,
            lw_buf, u_buf, d_means
        )
        total_evsi += (left.evsi_k + right.evsi_k) - p.evsi_k
        total_evsi_err += (left.evsi_err + right.evsi_err) - p.evsi_err
        total_mass_err += (left.mass_err + right.mass_err) - p.mass_err
        panels[best_idx] = left
        push!(panels, right)
    end
    return panels, total_evsi_err
end

function _eval_exact_preposterior(
        plan::_Normal1DPlan, Q::AbstractMatrix, w::AbstractVector
    )
    Qf, D, wf, log_w, v0, a_star, _, sample_evpi = _prepare_preposterior_problem(Q, w)
    n_actions, n = size(Qf)
    panels, quad_err = _build_normal_panels(plan, D, log_w, a_star, Float64(sample_evpi))
    n_nodes = 15 * length(panels)
    inv_sigma = 1.0 / plan.sigma
    log_norm = -_HALF_LOG_2PI - log(plan.sigma)
    means = plan.means
    lw_buf = Vector{Float64}(undef, n)
    posterior = Vector{Float64}(undef, n)
    d_means = Vector{Float64}(undef, n_actions)
    influence = zeros(Float64, n)
    base_mass = zeros(Float64, n)
    active_ess = Float64[]
    active_p = Float64[]
    sizehint!(active_ess, n_nodes)
    sizehint!(active_p, n_nodes)
    value = 0.0
    for panel in panels
        mid = 0.5 * (panel.a + panel.b)
        half = 0.5 * (panel.b - panel.a)
        for q in 1:15
            y = mid + half * _GK15_X[q]
            wq = half * _GK15_WK[q]
            top = -Inf
            @inbounds for j in 1:n
                lwj = log_w[j]
                if isfinite(lwj)
                    z = (y - means[j]) * inv_sigma
                    v = lwj + log_norm - 0.5 * z * z
                    lw_buf[j] = v
                    v > top && (top = v)
                else
                    lw_buf[j] = -Inf
                end
            end
            isfinite(top) || continue
            Z = 0.0
            @inbounds for j in 1:n
                lj = lw_buf[j]
                u = isfinite(lj) ? exp(lj - top) : 0.0
                posterior[j] = u
                Z += u
            end
            Z > 0.0 || continue
            py = wq * exp(top + log(Z))
            py > 0.0 || continue
            inv_Z = 1.0 / Z
            fill!(d_means, 0.0)
            sum_sq = 0.0
            @inbounds for j in 1:n
                pj = posterior[j] * inv_Z
                posterior[j] = pj
                sum_sq += pj * pj
                base_mass[j] += py * pj
                if pj > 0.0
                    for a in 1:n_actions
                        d_means[a] += D[a, j] * pj
                    end
                end
            end
            b = a_star
            best_d = 0.0
            @inbounds for a in 1:n_actions
                da = d_means[a]
                if da > best_d
                    best_d = da
                    b = a
                end
            end
            value += py * best_d
            if b != a_star
                @inbounds for j in 1:n
                    influence[j] += py * posterior[j] * D[b, j]
                end
            end
            push!(active_ess, 1.0 / sum_sq)
            push!(active_p, py)
        end
    end
    @inbounds for j in 1:n
        influence[j] -= wf[j] * value
    end
    draws_se = sqrt(sum(abs2, influence))
    direct_val = value + (dot(base_mass, view(Qf, a_star, :)) - Float64(v0))
    prior_ess = Float64(effective_sample_size(w))
    min_ess, med_ess, mean_ess = _ess_summary(active_ess, active_p, prior_ess)
    trunc_bound = quad_err + plan.tail_mass * Float64(sample_evpi)
    details = (;
        act_now_value = v0,
        act_now_index = a_star,
        draws = n,
        evaluation_method = :adaptive_quadrature,
        n_outcomes = n_nodes,
        active_outcomes = length(active_ess),
        datasets_standard_error = 0.0,
        draws_standard_error = draws_se,
        truncation_bound = trunc_bound,
        tail_mass = plan.tail_mass,
        direct_value = direct_val,
        minimum_ess = min_ess,
        median_ess = med_ess,
        mean_ess = mean_ess,
        prior_ess = prior_ess,
        sample_evpi = sample_evpi,
    )
    bias = (; act_now = _act_now_bias(Q, w, Xoshiro(1)), cells = nothing)
    return VOIEstimate(:evsi, :ExactPreposterior, value, draws_se, bias, details)
end

# Informative refusal messages for `method = :exact`
# --------------------------------------------------

function _exact_refusal_message(
        s::BinomialStudy, ::SampleBelief, max_outcomes::Int, ::Float64
    )
    return "BinomialStudy has $(Int128(s.n) + 1) outcomes, exceeding " *
        "max_outcomes = $max_outcomes; pass a larger max_outcomes or " *
        "method = :importance_sampling"
end
function _exact_refusal_message(
        s::TwoArmBinomialStudy, ::SampleBelief, max_outcomes::Int, ::Float64
    )
    return "TwoArmBinomialStudy has $((Int128(s.n) + 1)^2) outcomes, exceeding " *
        "max_outcomes = $max_outcomes; pass a larger max_outcomes or " *
        "method = :importance_sampling"
end
function _exact_refusal_message(
        s::OccupancyStudy, ::SampleBelief, max_outcomes::Int, ::Float64
    )
    n_out = _zt_pair_support_size(s.sites, s.visits)
    return "OccupancyStudy has $n_out reachable outcomes, exceeding " *
        "max_outcomes = $max_outcomes; pass a larger max_outcomes or " *
        "method = :importance_sampling"
end
function _exact_refusal_message(
        s::CaptureRecaptureStudy, belief::SampleBelief, max_outcomes::Int, ::Float64
    )
    rows = Tables.rowtable(belief.draws)
    wf = Float64.(belief.weights)
    N_max = 0
    for j in eachindex(rows)
        wf[j] > 0.0 || continue
        Nj = round(Int, _nonnegative_rate(rows[j], s.abundance))
        Nj > N_max && (N_max = Nj)
    end
    n_out = _zt_pair_support_size(N_max, s.occasions)
    return "CaptureRecaptureStudy has $n_out reachable outcomes for max abundance $N_max, " *
        "exceeding max_outcomes = $max_outcomes; pass a larger max_outcomes or " *
        "method = :importance_sampling"
end
function _exact_refusal_message(
        ::CountStudy, ::SampleBelief, max_outcomes::Int, tail_tol::Float64
    )
    return "CountStudy requires more than max_outcomes = $max_outcomes outcomes to " *
        "reach tail_tol = $tail_tol; pass a larger max_outcomes or " *
        "method = :importance_sampling"
end
function _exact_refusal_message(
        ::NormalStudy, ::SampleBelief, max_outcomes::Int, ::Float64
    )
    return "NormalStudy requires more than max_outcomes = $max_outcomes quadrature nodes " *
        "to resolve the belief support; pass a larger max_outcomes or " *
        "method = :importance_sampling"
end
function _exact_refusal_message(
        s::MvNormalStudy, ::SampleBelief, max_outcomes::Int, ::Float64
    )
    d = length(s.parameters)
    if d == 1
        return "1-dimensional MvNormalStudy requires more than max_outcomes = " *
            "$max_outcomes quadrature nodes to resolve the belief support; pass a " *
            "larger max_outcomes or method = :importance_sampling"
    end
    return "exact preposterior marginalisation does not support $d-dimensional " *
        "MvNormalStudy; use method = :importance_sampling or method = :auto"
end
function _exact_refusal_message(
        s::AbstractStudyDesign, ::SampleBelief, ::Int, ::Float64
    )
    return "exact preposterior marginalisation is not supported for " *
        "$(nameof(typeof(s))); use method = :importance_sampling or method = :auto"
end

"""
    evsi(problem::DecisionProblem, study::AbstractStudyDesign;
         method=:auto, max_outcomes=4096, tail_tol=1e-14,
         datasets=nothing, seed=1) -> VOIEstimate

The expected value of sample information of a built-in [`AbstractStudyDesign`](@ref) on a
[`SampleBelief`](@ref) problem, evaluated directly without simulating data sets whenever
exact preposterior marginalisation over the draws is feasible:

    EVSI_RB(X) = Σ_{y ∈ Y} max_{a ∈ A_feas} Σ_j w_j p(y | θ^(j)) (Q[a, j] − Q[a*, j]).

Supported designs under exact marginalisation:

- [`BinomialStudy`](@ref): exact enumeration over `0:n` when `n + 1 ≤ max_outcomes`.
- [`TwoArmBinomialStudy`](@ref): exact grid `(0:n) × (0:n)` when `(n + 1)² ≤ max_outcomes`.
- [`OccupancyStudy`](@ref): exact enumeration over reachable `(sites_detected,
  total_detections)` pairs when the support size is at most `max_outcomes`.
- [`CaptureRecaptureStudy`](@ref): exact enumeration over reachable `(unique_captured,
  total_captures)` pairs when the support size is at most `max_outcomes`.
- [`CountStudy`](@ref) (Poisson and Negative Binomial): exact summation over `0:y_max`
  chosen so that the marginal upper-tail probability satisfies `tail_mass ≤ tail_tol`
  and `y_max + 1 ≤ max_outcomes`, with a certified truncation bound recorded in
  `details.truncation_bound`.
- [`NormalStudy`](@ref) (and 1D [`MvNormalStudy`](@ref)): adaptive 15-point
  Gauss–Kronrod quadrature over the merged Gaussian mixture support covering every draw
  to within `tail_tol`, with quadrature discrepancy and tail bound recorded in
  `details.truncation_bound`.

The `method` keyword controls dispatch:

- `:auto` (default): uses exact preposterior marginalisation when supported within
  `max_outcomes` (`VOIEstimate` with `method === :ExactPreposterior`,
  `details.datasets_standard_error == 0.0`, and seed-independent values), and
  transparently falls back to [`ImportanceSampling`](@ref) otherwise (for example,
  multi-dimensional [`MvNormalStudy`](@ref), [`JointStudyDesign`](@ref), custom study
  subtypes, or designs exceeding `max_outcomes`).
- `:exact`: requires exact preposterior marginalisation and throws an `ArgumentError` if
  the design is unsupported or exceeds `max_outcomes`.
- `:importance_sampling`: runs the existing [`ImportanceSampling`](@ref) path unchanged
  using `seed` and `datasets`.
"""
function evsi(
        problem::DecisionProblem, study::AbstractStudyDesign;
        method::Symbol = :auto,
        max_outcomes::Integer = 4096,
        tail_tol::Real = 1.0e-14,
        datasets::Union{Nothing, Integer} = nothing,
        seed::Integer = 1
    )
    Q, w = _sample_problem(problem, :evsi)
    method in (:auto, :exact, :importance_sampling) ||
        throw(
        ArgumentError(
            "method must be :auto, :exact, or :importance_sampling, got :$method"
        )
    )
    max_outcomes >= 1 ||
        throw(ArgumentError("max_outcomes must be at least 1, got $max_outcomes"))
    (isfinite(tail_tol) && 0 < tail_tol < 1) ||
        throw(ArgumentError("tail_tol must lie strictly in (0, 1), got $tail_tol"))
    if method === :importance_sampling
        return evsi(problem, ImportanceSampling(problem, study; seed, datasets); seed)
    end
    mo = Int(max_outcomes)
    tt = Float64(tail_tol)
    plan = _exact_study_support(study, problem.belief; max_outcomes = mo, tail_tol = tt)
    if plan === nothing
        method === :exact &&
            throw(ArgumentError(_exact_refusal_message(study, problem.belief, mo, tt)))
        return evsi(problem, ImportanceSampling(problem, study; seed, datasets); seed)
    end
    return _eval_exact_preposterior(plan, Q, w)
end
