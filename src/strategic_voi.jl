# Multi-agent strategic decision analysis:
# - `StrategicPayoffTable`: N-agent state-contingent payoff tensors
# - `value_of_coordination`: expected welfare gain & worst-case regret reduction from
#   institutional coordination vs. unilateral Nash equilibrium play (under single priors,
#   credal sets, and deep-uncertainty scenario sets)
# - `strategic_evpi`: multi-agent Expected Value of Perfect Information distinguishing
#   coordinated EVPI, individual (private unilateral) EVPI, and public strategic EVPI,
#   explicitly flagging negative strategic VOI (the Hirshleifer / strategic-disclosure
#   paradox).

"""
    StrategicPayoffTable(payoffs; actions = nothing, states = nothing, agents = nothing)
    StrategicPayoffTable(state_games; actions = nothing, states = nothing, agents = nothing)

State-contingent multi-agent payoff table for `N ≥ 2` agents acting across `S ≥ 1` states
of nature.

May be constructed from either:
- **Agent-major arrays** `payoffs`: length-`N` vector of `(N + 1)`-dimensional real arrays
  of identical shape `(n_1, ..., n_N, S)`, where `payoffs[p][a_1, ..., a_N, s]` is agent
  `p`'s payoff under joint pure-action profile `(a_1, ..., a_N)` in state `s`.
- **State-major games** `state_games`: length-`S` vector of tuples or vectors of `N` real
  arrays of shape `(n_1, ..., n_N)`, where `state_games[s][p]` is agent `p`'s payoff array
  in state `s` (e.g., `[(A_1, B_1), (A_2, B_2), ...]`).

Throws [`InvalidPayoffError`](@ref) if arrays are empty, non-finite, or dimensionally
inconsistent.
"""
struct StrategicPayoffTable{T <: Real}
    payoffs::Vector{Array{T}}
    actions::Vector{Vector{Symbol}}
    states::Vector{Symbol}
    agents::Vector{Symbol}
    function StrategicPayoffTable{T}(
            payoffs::Vector{Array{T}},
            actions::Vector{Vector{Symbol}},
            states::Vector{Symbol},
            agents::Vector{Symbol}
        ) where {T <: Real}
        N = length(payoffs)
        N >= 2 ||
            throw(InvalidPayoffError("StrategicPayoffTable requires at least 2 agents, got $N"))
        dims = size(payoffs[1])
        length(dims) == N + 1 ||
            throw(
            InvalidPayoffError(
                "each payoff array must have $(N + 1) dimensions (N action axes + 1 state axis), got $(length(dims))"
            )
        )
        all(>=(1), dims) ||
            throw(InvalidPayoffError("payoff dimensions must be positive, got $dims"))
        S = dims[end]
        for p in 1:N
            size(payoffs[p]) == dims ||
                throw(
                InvalidPayoffError(
                    "payoff array for agent $p has size $(size(payoffs[p])), expected $dims"
                )
            )
            all(isfinite, payoffs[p]) ||
                throw(InvalidPayoffError("payoff array for agent $p contains non-finite values"))
        end
        length(agents) == N && allunique(agents) ||
            throw(InvalidPayoffError("agents must have $N unique labels, got $agents"))
        length(states) == S && allunique(states) ||
            throw(InvalidPayoffError("states must have $S unique labels, got $states"))
        length(actions) == N ||
            throw(InvalidPayoffError("actions must have length $N, got $(length(actions))"))
        for p in 1:N
            length(actions[p]) == dims[p] && allunique(actions[p]) ||
                throw(
                InvalidPayoffError(
                    "actions[$p] must have $(dims[p]) unique labels, got $(actions[p])"
                )
            )
        end
        return new{T}(payoffs, actions, states, agents)
    end
end

function _strategic_labels(
        N::Int, action_dims::Tuple{Vararg{Int}}, S::Int,
        actions, states, agents
    )
    ag_syms = agents === nothing ? _default_labels("agent", N) : _labels(agents)
    st_syms = states === nothing ? _default_labels("s", S) : _labels(states)
    act_syms = Vector{Vector{Symbol}}(undef, N)
    if actions === nothing
        for p in 1:N
            act_syms[p] = _default_labels("a$(p)_", action_dims[p])
        end
    else
        length(actions) == N ||
            throw(InvalidPayoffError("actions must have length $N, got $(length(actions))"))
        for p in 1:N
            act_syms[p] = _labels(actions[p])
        end
    end
    return (act_syms, st_syms, ag_syms)
end

function StrategicPayoffTable(
        payoffs::AbstractVector{<:AbstractArray{<:Real}};
        actions = nothing, states = nothing, agents = nothing
    )
    N = length(payoffs)
    N >= 2 ||
        throw(InvalidPayoffError("StrategicPayoffTable requires at least 2 agents, got $N"))
    T = Float64
    all_exact = true
    T_prom = eltype(payoffs[1])
    for p in 2:N
        T_prom = promote_type(T_prom, eltype(payoffs[p]))
    end
    T_eff = T_prom === Bool ? Int : T_prom
    arrs = Array{T_eff}[Array{T_eff}(P) for P in payoffs]
    dims = size(arrs[1])
    length(dims) == N + 1 ||
        throw(
        InvalidPayoffError(
            "each payoff array must have $(N + 1) dimensions (N action axes + 1 state axis), got $(length(dims))"
        )
    )
    action_dims = dims[1:N]
    S = dims[end]
    act_syms, st_syms, ag_syms = _strategic_labels(N, action_dims, S, actions, states, agents)
    return StrategicPayoffTable{T_eff}(arrs, act_syms, st_syms, ag_syms)
end

function StrategicPayoffTable(
        state_games::AbstractVector{<:Union{Tuple, AbstractVector}};
        actions = nothing, states = nothing, agents = nothing
    )
    S = length(state_games)
    S >= 1 ||
        throw(InvalidPayoffError("state_games must contain at least 1 state"))
    N = length(state_games[1])
    N >= 2 ||
        throw(InvalidPayoffError("each state game must have at least 2 agents, got $N"))
    action_dims = size(state_games[1][1])
    length(action_dims) == N ||
        throw(
        InvalidPayoffError(
            "each state payoff array must have $N dimensions, got $(length(action_dims))"
        )
    )
    T_prom = eltype(state_games[1][1])
    for s in 1:S
        length(state_games[s]) == N ||
            throw(
            InvalidPayoffError(
                "state game $s has $(length(state_games[s])) agents, expected $N"
            )
        )
        for p in 1:N
            size(state_games[s][p]) == action_dims ||
                throw(
                InvalidPayoffError(
                    "state $s agent $p has size $(size(state_games[s][p])), expected $action_dims"
                )
            )
            T_prom = promote_type(T_prom, eltype(state_games[s][p]))
        end
    end
    T_eff = T_prom === Bool ? Int : T_prom
    full_dims = (action_dims..., S)
    arrs = Array{T_eff}[Array{T_eff}(undef, full_dims...) for _ in 1:N]
    for s in 1:S
        for p in 1:N
            U_sp = state_games[s][p]
            for idx in CartesianIndices(action_dims)
                arrs[p][idx, s] = T_eff(U_sp[idx])
            end
        end
    end
    act_syms, st_syms, ag_syms = _strategic_labels(N, action_dims, S, actions, states, agents)
    return StrategicPayoffTable{T_eff}(arrs, act_syms, st_syms, ag_syms)
end

function _as_strategic_table(
        x::StrategicPayoffTable; actions = nothing, states = nothing, agents = nothing
    )
    return x
end

function _as_strategic_table(
        x::AbstractVector; actions = nothing, states = nothing, agents = nothing
    )
    isempty(x) && throw(InvalidPayoffError("payoff collection must be non-empty"))
    first_el = x[1]
    if first_el isa AbstractArray{<:Real}
        return StrategicPayoffTable(
            AbstractArray{<:Real}[el for el in x];
            actions, states, agents
        )
    elseif first_el isa Union{Tuple, AbstractVector}
        return StrategicPayoffTable(
            Union{Tuple, AbstractVector}[el for el in x];
            actions, states, agents
        )
    end
    throw(
        InvalidPayoffError(
            "expected a StrategicPayoffTable, a vector of N agent payoff arrays, or a vector of S state games"
        )
    )
end

# ------------------------------------------------------------------------------
# Internal self-contained Nash equilibrium & welfare solver
# ------------------------------------------------------------------------------

struct _StageNE
    strategies::Vector{Vector{Float64}}
    payoffs::Vector{Float64}
    welfare::Float64
    is_pure::Bool
end

function _stage_game_slice(table::StrategicPayoffTable, s::Int)
    N = length(table.payoffs)
    dims = size(table.payoffs[1])[1:N]
    out = Vector{Array{Float64}}(undef, N)
    for p in 1:N
        arr = Array{Float64}(undef, dims...)
        P = table.payoffs[p]
        for idx in CartesianIndices(dims)
            arr[idx] = Float64(P[idx, s])
        end
        out[p] = arr
    end
    return out
end

function _expected_stage_game(table::StrategicPayoffTable, probs::Vector{Float64})
    N = length(table.payoffs)
    S = length(table.states)
    dims = size(table.payoffs[1])[1:N]
    out = Vector{Array{Float64}}(undef, N)
    for p in 1:N
        arr = zeros(Float64, dims...)
        P = table.payoffs[p]
        for s in 1:S
            ps = probs[s]
            ps == 0.0 && continue
            for idx in CartesianIndices(dims)
                arr[idx] += ps * Float64(P[idx, s])
            end
        end
        out[p] = arr
    end
    return out
end

function _total_welfare_stage(U::Vector{Array{Float64}})
    tot = copy(U[1])
    for p in 2:length(U)
        tot .+= U[p]
    end
    return tot
end

function _eval_profile_payoffs(
        U::Vector{Array{Float64}}, strategies::Vector{Vector{Float64}}
    )
    N = length(U)
    dims = size(U[1])
    out = zeros(Float64, N)
    for idx in CartesianIndices(dims)
        prob = 1.0
        for p in 1:N
            prob *= strategies[p][idx[p]]
            prob == 0.0 && break
        end
        prob == 0.0 && continue
        for p in 1:N
            out[p] += prob * U[p][idx]
        end
    end
    return out
end

function _pure_stage_nash(U::Vector{Array{Float64}}, tol::Float64)
    N = length(U)
    dims = size(U[1])
    eqs = _StageNE[]
    coords = ones(Int, N)
    for idx in CartesianIndices(dims)
        is_eq = true
        for p in 1:N
            for q in 1:N
                coords[q] = idx[q]
            end
            u_cur = U[p][idx]
            for a_alt in 1:dims[p]
                a_alt == idx[p] && continue
                coords[p] = a_alt
                if U[p][coords...] > u_cur + tol
                    is_eq = false
                    break
                end
            end
            is_eq || break
        end
        if is_eq
            st = Vector{Vector{Float64}}(undef, N)
            pf = Vector{Float64}(undef, N)
            for p in 1:N
                v = zeros(Float64, dims[p])
                v[idx[p]] = 1.0
                st[p] = v
                pf[p] = U[p][idx]
            end
            push!(eqs, _StageNE(st, pf, sum(pf), true))
        end
    end
    return eqs
end

function _k_combinations(n::Int, k::Int)
    out = Vector{Vector{Int}}()
    (k < 0 || k > n) && return out
    k == 0 && return [Int[]]
    comb = collect(1:k)
    while true
        push!(out, copy(comb))
        i = k
        while i >= 1 && comb[i] == n - k + i
            i -= 1
        end
        i < 1 && break
        comb[i] += 1
        for j in (i + 1):k
            comb[j] = comb[j - 1] + 1
        end
    end
    return out
end

function _solve_indiff_2p(M::AbstractMatrix{Float64}, tol::Float64)
    k = size(M, 1)
    L = zeros(Float64, k + 1, k + 1)
    L[1:k, 1:k] .= M
    L[1:k, k + 1] .= -1.0
    L[k + 1, 1:k] .= 1.0
    rhs = zeros(Float64, k + 1)
    rhs[k + 1] = 1.0
    F = lu(L; check = false)
    issuccess(F) || return nothing
    mn = Inf
    for i in 1:(k + 1)
        v = abs(F.U[i, i])
        v < mn && (mn = v)
    end
    mn > 1.0e-13 || return nothing
    sol = F \ rhs
    all(isfinite, sol) || return nothing
    p = sol[1:k]
    all(v -> v >= -tol, p) || return nothing
    p = max.(0.0, p)
    s = sum(p)
    s > tol || return nothing
    p ./= s
    return p
end

function _append_mixed_2p!(eqs::Vector{_StageNE}, A::Matrix{Float64}, B::Matrix{Float64}, tol::Float64)
    m, n = size(A)
    k_max = min(m, n)
    dedup_tol = max(1.0e-6, 100.0 * tol)
    br_tol = max(tol, 1.0e-8)
    for k in 2:k_max
        for I_set in _k_combinations(m, k), J_set in _k_combinations(n, k)
            y_sub = _solve_indiff_2p(view(A, I_set, J_set), tol)
            y_sub === nothing && continue
            x_sub = _solve_indiff_2p(transpose(view(B, I_set, J_set)), tol)
            x_sub === nothing && continue
            x = zeros(Float64, m)
            y = zeros(Float64, n)
            for (idx, r) in enumerate(I_set)
                x[r] = x_sub[idx]
            end
            for (idx, c) in enumerate(J_set)
                y[c] = y_sub[idx]
            end
            u1_vec = A * y
            u2_vec = transpose(B) * x
            u1 = dot(x, u1_vec)
            u2 = dot(y, u2_vec)
            if maximum(u1_vec) <= u1 + br_tol && maximum(u2_vec) <= u2 + br_tol
                dup = false
                for e in eqs
                    if maximum(abs, e.strategies[1] .- x) + maximum(abs, e.strategies[2] .- y) <= dedup_tol
                        dup = true
                        break
                    end
                end
                if !dup
                    push!(eqs, _StageNE([x, y], [u1, u2], u1 + u2, false))
                end
            end
        end
    end
    return eqs
end

function _solve_stage_equilibria(
        U::Vector{Array{Float64}}, tol::Float64; include_mixed::Bool = false
    )
    eqs = _pure_stage_nash(U, tol)
    if length(U) == 2 && (include_mixed || isempty(eqs))
        A = Matrix{Float64}(U[1])
        B = Matrix{Float64}(U[2])
        _append_mixed_2p!(eqs, A, B, tol)
    end
    isempty(eqs) &&
        throw(
        ArgumentError(
            "no Nash equilibrium found for $(length(U))-agent stage game (pure equilibrium search found none)"
        )
    )
    return eqs
end

function _select_stage_equilibrium(eqs::Vector{_StageNE}, selection::Symbol)
    if selection === :worst
        k = argmin(Float64[e.welfare for e in eqs])
        e = eqs[k]
        return (welfare = e.welfare, payoffs = copy(e.payoffs), eqs_selected = _StageNE[e])
    elseif selection === :best
        k = argmax(Float64[e.welfare for e in eqs])
        e = eqs[k]
        return (welfare = e.welfare, payoffs = copy(e.payoffs), eqs_selected = _StageNE[e])
    elseif selection === :mean
        n_eq = length(eqs)
        N = length(eqs[1].payoffs)
        w_avg = sum(e.welfare for e in eqs) / n_eq
        p_avg = Float64[sum(e.payoffs[p] for e in eqs) / n_eq for p in 1:N]
        return (welfare = w_avg, payoffs = p_avg, eqs_selected = eqs)
    end
    throw(ArgumentError("selection must be :worst, :best, or :mean, got :$selection"))
end

function _check_strategic_belief_states(table::StrategicPayoffTable, belief::AbstractBelief)
    if belief isa PointBelief
        belief.state in table.states ||
            throw(LabelMismatchError("PointBelief state vs strategic payoff table states", table.states, [belief.state]))
    elseif belief isa ScenarioSet
        belief.states == table.states ||
            throw(LabelMismatchError("ScenarioSet states vs strategic payoff table states", table.states, belief.states))
    elseif belief isa FiniteBelief
        belief.states == table.states ||
            throw(LabelMismatchError("FiniteBelief states vs strategic payoff table states", table.states, belief.states))
    elseif belief isa CredalSet
        belief.states == table.states ||
            throw(LabelMismatchError("CredalSet states vs strategic payoff table states", table.states, belief.states))
    elseif belief isa SampleBelief
        length(belief.weights) == length(table.states) ||
            throw(
            InvalidBeliefError(
                "SampleBelief has $(length(belief.weights)) draws for $(length(table.states)) states"
            )
        )
    end
    return nothing
end

function _extract_single_prior(
        table::StrategicPayoffTable, belief, op::Symbol
    )
    S = length(table.states)
    if belief isa AbstractVector{<:Real}
        fb = FiniteBelief(table.states, belief)
        return Float64.(fb.probabilities)
    elseif belief isa FiniteBelief
        _check_strategic_belief_states(table, belief)
        return Float64.(belief.probabilities)
    elseif belief isa PointBelief
        _check_strategic_belief_states(table, belief)
        p = zeros(Float64, S)
        p[findfirst(==(belief.state), table.states)] = 1.0
        return p
    elseif belief isa SampleBelief
        _check_strategic_belief_states(table, belief)
        return Float64.(belief.weights)
    elseif belief isa CredalSet
        throw(BeliefFormError(op, :CredalSet, "requires a single prior belief (FiniteBelief, PointBelief, SampleBelief, or probability vector)"))
    elseif belief isa ScenarioSet
        throw(BeliefFormError(op, :ScenarioSet, "requires a single prior belief (FiniteBelief, PointBelief, SampleBelief, or probability vector)"))
    end
    throw(ArgumentError("unsupported belief of type $(typeof(belief))"))
end

function _coordinated_minimax_regret(
        state_W::Vector{Array{Float64}}, state_W_opt::Vector{Float64}
    )
    S = length(state_W)
    dims = size(state_W[1])
    best_max_regret = Inf
    for idx in CartesianIndices(dims)
        max_reg = -Inf
        for s in 1:S
            reg = state_W_opt[s] - state_W[s][idx]
            if reg > max_reg
                max_reg = reg
            end
        end
        if max_reg < best_max_regret
            best_max_regret = max_reg
        end
    end
    return max(0.0, best_max_regret)
end

function _strategies_worst_case_regret(
        state_U::Vector{Vector{Array{Float64}}}, state_W_opt::Vector{Float64},
        eqs_sel::Vector{_StageNE}
    )
    S = length(state_U)
    n_eq = length(eqs_sel)
    max_reg = -Inf
    for s in 1:S
        w_s = 0.0
        for e in eqs_sel
            w_s += sum(_eval_profile_payoffs(state_U[s], e.strategies))
        end
        w_s /= n_eq
        reg = state_W_opt[s] - w_s
        if reg > max_reg
            max_reg = reg
        end
    end
    return max(0.0, max_reg)
end

# ------------------------------------------------------------------------------
# Gap 1: Multi-Agent Value of Coordination
# ------------------------------------------------------------------------------

"""
    CoordinationValueResult

Immutable summary returned by [`value_of_coordination`](@ref). Fields:

- `voc_ex_ante`: expected welfare gain from institutional coordination before the state is
  revealed, `W_coord(prior) - W_nash(prior) ≥ 0` (`NaN` for [`ScenarioSet`](@ref); worst-case
  over extreme priors for [`CredalSet`](@ref)).
- `voc_ex_post`: expected state-contingent coordination gain
  `E_s[W_coord(s) - W_nash(s)] ≥ 0` (unweighted mean over scenarios for [`ScenarioSet`](@ref);
  minimum over extreme priors for [`CredalSet`](@ref)).
- `coordinated_welfare_ex_ante`: `max_a E_s[∑_p U_p(a, s)]` (`NaN` for `ScenarioSet`).
- `nash_welfare_ex_ante`: non-cooperative Nash equilibrium welfare of the ex-ante expected
  game (`NaN` for `ScenarioSet`).
- `coordinated_welfare_ex_post`: `E_s[max_a ∑_p U_p(a, s)]`.
- `nash_welfare_ex_post`: `E_s[W_nash(s)]`.
- `state_voc`: per-state coordination gain `W_coord(s) - W_nash(s)` for each `s ∈ states`.
- `state_coordinated_welfare`: per-state socially optimal welfare `W_coord(s)`.
- `state_nash_welfare`: per-state Nash equilibrium welfare `W_nash(s)`.
- `coordinated_minimax_regret`: coordinated minimax social regret
  `min_a max_s (W*_s - W_s(a))`.
- `nash_worst_case_regret`: worst-case social regret suffered by unilateral Nash play across
  states `s ∈ states`.
- `worst_case_regret_reduction`: `nash_worst_case_regret - coordinated_minimax_regret`,
  quantifying deep-uncertainty robustness gained through institutional coordination.
- `max_state_voc`, `min_state_voc`: maximum and minimum of `state_voc` across states.
- `voc_ex_ante_range`, `voc_ex_post_range`: `(min, max)` intervals across extreme priors
  for [`CredalSet`](@ref) (degenerate `(v, v)` for single priors).
- `states`: state labels `Vector{Symbol}`.
- `selection`: Nash equilibrium selection rule (`:worst`, `:best`, or `:mean`).
"""
struct CoordinationValueResult
    voc_ex_ante::Float64
    voc_ex_post::Float64
    coordinated_welfare_ex_ante::Float64
    nash_welfare_ex_ante::Float64
    coordinated_welfare_ex_post::Float64
    nash_welfare_ex_post::Float64
    state_voc::Vector{Float64}
    state_coordinated_welfare::Vector{Float64}
    state_nash_welfare::Vector{Float64}
    coordinated_minimax_regret::Float64
    nash_worst_case_regret::Float64
    worst_case_regret_reduction::Float64
    max_state_voc::Float64
    min_state_voc::Float64
    voc_ex_ante_range::Tuple{Float64, Float64}
    voc_ex_post_range::Tuple{Float64, Float64}
    states::Vector{Symbol}
    selection::Symbol
end

"""
    value_of_coordination(table::StrategicPayoffTable, belief;
                          selection = :worst, include_mixed = false,
                          tol = 1e-9) -> CoordinationValueResult
    value_of_coordination(payoffs_or_games, belief; actions = nothing, states = nothing,
                          agents = nothing, selection = :worst, include_mixed = false,
                          tol = 1e-9) -> CoordinationValueResult

Compute the multi-agent **Value of Coordination**: the expected welfare gain from
institutional joint optimization over unilateral Nash equilibrium play across uncertain
states of nature, together with the deep-uncertainty **worst-case social regret reduction**.

Accepts:
- Single priors (`FiniteBelief`, `PointBelief`, `SampleBelief`, or a plain probability
  vector): computes exact ex-ante `W_coord(prior) - W_nash(prior)`, expected ex-post
  `E_s[W_coord(s) - W_nash(s)]`, and worst-case regret reduction
  `max_s (W*_s - W_s(σ_NE)) - min_a max_s (W*_s - W_s(a))`.
- [`ScenarioSet`](@ref) (deep uncertainty with no probabilities): computes exact per-state
  coordination gaps, worst-case Nash regret `max_s (W*_s - W_nash(s))`, coordinated minimax
  regret, and worst-case regret reduction.
- [`CredalSet`](@ref): evaluates exact ranges `(min, max)` across all extreme priors in
  addition to deep-uncertainty worst-case regret reduction.

`selection ∈ (:worst, :best, :mean)` controls equilibrium selection when a stage game admits
multiple Nash equilibria (`:worst` matches conservative Price-of-Anarchy auditing).
"""
function value_of_coordination(
        table::StrategicPayoffTable, belief;
        selection::Symbol = :worst, include_mixed::Bool = false,
        tol::Real = 1.0e-9
    )
    tol >= 0 || throw(ArgumentError("tol must be nonnegative, got $tol"))
    selection in (:worst, :best, :mean) ||
        throw(ArgumentError("selection must be :worst, :best, or :mean, got :$selection"))
    tf = Float64(tol)
    S = length(table.states)

    # State-by-state coordinated welfare and Nash equilibrium welfare
    state_U = Vector{Vector{Array{Float64}}}(undef, S)
    state_W = Vector{Array{Float64}}(undef, S)
    state_W_opt = Vector{Float64}(undef, S)
    state_W_ne = Vector{Float64}(undef, S)
    state_voc = Vector{Float64}(undef, S)
    for s in 1:S
        Us = _stage_game_slice(table, s)
        Ws = _total_welfare_stage(Us)
        w_opt = maximum(Ws)
        eqs_s = _solve_stage_equilibria(Us, tf; include_mixed)
        sel_s = _select_stage_equilibrium(eqs_s, selection)
        state_U[s] = Us
        state_W[s] = Ws
        state_W_opt[s] = w_opt
        state_W_ne[s] = sel_s.welfare
        state_voc[s] = max(0.0, w_opt - sel_s.welfare)
    end

    coord_mmr = _coordinated_minimax_regret(state_W, state_W_opt)
    max_sv = maximum(state_voc)
    min_sv = minimum(state_voc)

    if belief isa ScenarioSet
        _check_strategic_belief_states(table, belief)
        w_coord_ep = mean(state_W_opt)
        w_ne_ep = mean(state_W_ne)
        voc_ep = mean(state_voc)
        nash_wcr = max_sv
        reg_red = nash_wcr - coord_mmr
        return CoordinationValueResult(
            NaN, voc_ep, NaN, NaN, w_coord_ep, w_ne_ep,
            state_voc, state_W_opt, state_W_ne,
            coord_mmr, nash_wcr, reg_red,
            max_sv, min_sv, (NaN, NaN), (min_sv, max_sv),
            copy(table.states), selection
        )
    elseif belief isa CredalSet
        _check_strategic_belief_states(table, belief)
        pts = extreme_points(belief)
        voc_ea_min = Inf
        voc_ea_max = -Inf
        voc_ep_min = Inf
        voc_ep_max = -Inf
        w_coord_ea_ref = NaN
        w_ne_ea_ref = NaN
        w_coord_ep_ref = NaN
        w_ne_ep_ref = NaN
        worst_nash_reg = -Inf
        for pt in pts
            pf = Float64.(pt)
            EU = _expected_stage_game(table, pf)
            w_c_ea = maximum(_total_welfare_stage(EU))
            eqs_ea = _solve_stage_equilibria(EU, tf; include_mixed)
            sel_ea = _select_stage_equilibrium(eqs_ea, selection)
            v_ea = max(0.0, w_c_ea - sel_ea.welfare)
            w_c_ep = dot(pf, state_W_opt)
            w_n_ep = dot(pf, state_W_ne)
            v_ep = max(0.0, w_c_ep - w_n_ep)
            if v_ea < voc_ea_min
                voc_ea_min = v_ea
                w_coord_ea_ref = w_c_ea
                w_ne_ea_ref = sel_ea.welfare
            end
            v_ea > voc_ea_max && (voc_ea_max = v_ea)
            if v_ep < voc_ep_min
                voc_ep_min = v_ep
                w_coord_ep_ref = w_c_ep
                w_ne_ep_ref = w_n_ep
            end
            v_ep > voc_ep_max && (voc_ep_max = v_ep)
            reg_pt = _strategies_worst_case_regret(state_U, state_W_opt, sel_ea.eqs_selected)
            reg_pt > worst_nash_reg && (worst_nash_reg = reg_pt)
        end
        return CoordinationValueResult(
            voc_ea_min, voc_ep_min,
            w_coord_ea_ref, w_ne_ea_ref, w_coord_ep_ref, w_ne_ep_ref,
            state_voc, state_W_opt, state_W_ne,
            coord_mmr, worst_nash_reg, worst_nash_reg - coord_mmr,
            max_sv, min_sv, (voc_ea_min, voc_ea_max), (voc_ep_min, voc_ep_max),
            copy(table.states), selection
        )
    end

    # Single prior (FiniteBelief, PointBelief, SampleBelief, or plain probability vector)
    p = _extract_single_prior(table, belief, :value_of_coordination)
    EU = _expected_stage_game(table, p)
    w_coord_ea = maximum(_total_welfare_stage(EU))
    eqs_ea = _solve_stage_equilibria(EU, tf; include_mixed)
    sel_ea = _select_stage_equilibrium(eqs_ea, selection)
    w_ne_ea = sel_ea.welfare
    voc_ea = max(0.0, w_coord_ea - w_ne_ea)

    w_coord_ep = dot(p, state_W_opt)
    w_ne_ep = dot(p, state_W_ne)
    voc_ep = max(0.0, w_coord_ep - w_ne_ep)

    nash_wcr = _strategies_worst_case_regret(state_U, state_W_opt, sel_ea.eqs_selected)
    reg_red = nash_wcr - coord_mmr

    return CoordinationValueResult(
        voc_ea, voc_ep, w_coord_ea, w_ne_ea, w_coord_ep, w_ne_ep,
        state_voc, state_W_opt, state_W_ne,
        coord_mmr, nash_wcr, reg_red,
        max_sv, min_sv, (voc_ea, voc_ea), (voc_ep, voc_ep),
        copy(table.states), selection
    )
end

function value_of_coordination(
        payoffs_or_games::AbstractVector, belief;
        actions = nothing, states = nothing, agents = nothing,
        selection::Symbol = :worst, include_mixed::Bool = false,
        tol::Real = 1.0e-9
    )
    tbl = _as_strategic_table(payoffs_or_games; actions, states, agents)
    return value_of_coordination(tbl, belief; selection, include_mixed, tol)
end

# ------------------------------------------------------------------------------
# Gap 2: Multi-Agent Strategic EVPI & Negative Strategic VOI Detection
# ------------------------------------------------------------------------------

"""
    StrategicEVPIResult

Immutable summary returned by [`strategic_evpi`](@ref). Fields:

- `strategic_evpi`: aggregate non-cooperative **public strategic EVPI**,
  `E_s[W_nash(s)] - W_nash(prior)`. Unlike single-agent EVPI, this **can be strictly
  negative** (the Hirshleifer / strategic-disclosure paradox where public information
  destabilises cooperation or induces a worse Nash equilibrium).
- `coordinated_evpi`: social-planner **coordinated EVPI**,
  `E_s[W_coord(s)] - W_coord(prior) ≥ 0` (always nonnegative by Blackwell's theorem).
- `individual_evpi`: per-agent **private unilateral EVPI** (always `≥ 0`), measuring each
  agent's gain from privately learning the state `s` while all other agents remain fixed at
  their uninformed Nash strategies.
- `public_player_evpi`: per-agent equilibrium payoff change under public disclosure,
  `E_s[u_p(NE_s)] - u_p(NE_prior)` (can be negative for one or all agents).
- `has_negative_strategic_voi`: `true` iff `strategic_evpi < -tol`, explicitly flagging
  the negative strategic VOI / Hirshleifer paradox.
- `any_player_negative_voi`: `true` iff at least one agent has `public_player_evpi[p] < -tol`.
- `negative_voi_agents`: `Vector{Symbol}` of agents harmed by public disclosure.
- `uninformed_nash_welfare`, `informed_nash_welfare`: ex-ante vs. expected ex-post Nash
  social welfare.
- `uninformed_coordinated_welfare`, `informed_coordinated_welfare`: ex-ante vs. expected
  ex-post coordinated social welfare.
- `uninformed_nash_payoffs`, `informed_nash_payoffs`: per-agent equilibrium payoffs before
  and after public disclosure.
- `agents`, `states`: agent and state labels `Vector{Symbol}`.
- `selection`: Nash equilibrium selection rule (`:worst`, `:best`, or `:mean`).
"""
struct StrategicEVPIResult
    strategic_evpi::Float64
    coordinated_evpi::Float64
    individual_evpi::Vector{Float64}
    public_player_evpi::Vector{Float64}
    has_negative_strategic_voi::Bool
    any_player_negative_voi::Bool
    negative_voi_agents::Vector{Symbol}
    uninformed_nash_welfare::Float64
    informed_nash_welfare::Float64
    uninformed_coordinated_welfare::Float64
    informed_coordinated_welfare::Float64
    uninformed_nash_payoffs::Vector{Float64}
    informed_nash_payoffs::Vector{Float64}
    agents::Vector{Symbol}
    states::Vector{Symbol}
    selection::Symbol
end

function _private_unilateral_best_payoff(
        U_sp::Array{Float64}, p::Int, strategies::Vector{Vector{Float64}}
    )
    N = length(strategies)
    dims = size(U_sp)
    k_p = dims[p]
    u_by_act = zeros(Float64, k_p)
    for idx in CartesianIndices(dims)
        prob = 1.0
        for q in 1:N
            q == p && continue
            prob *= strategies[q][idx[q]]
            prob == 0.0 && break
        end
        prob == 0.0 && continue
        u_by_act[idx[p]] += prob * U_sp[idx]
    end
    return maximum(u_by_act)
end

"""
    strategic_evpi(table::StrategicPayoffTable, belief;
                   selection = :worst, include_mixed = false,
                   tol = 1e-9) -> StrategicEVPIResult
    strategic_evpi(payoffs_or_games, belief; actions = nothing, states = nothing,
                   agents = nothing, selection = :worst, include_mixed = false,
                   tol = 1e-9) -> StrategicEVPIResult

Compute the **Expected Value of Perfect Information** in a multi-agent strategic setting
over a single prior (`FiniteBelief`, `PointBelief`, `SampleBelief`, or probability vector):

1. **Coordinated EVPI** (`coordinated_evpi`): `E_s[max_a W_s(a)] - max_a E_s[W_s(a)] ≥ 0`,
   the value of perfect information to a coordinated social planner.
2. **Individual (private unilateral) EVPI** (`individual_evpi[p] ≥ 0`): each agent `p`'s
   expected payoff gain from privately observing the state `s` and best-responding against
   opponents fixed at their uninformed Nash strategies.
3. **Public Strategic EVPI** (`strategic_evpi` and `public_player_evpi`): the equilibrium
   welfare and per-agent payoff change when all agents publicly observe `s` and play the
   state-contingent Nash equilibrium. Explicitly flags **negative strategic VOI**
   (`has_negative_strategic_voi`, `any_player_negative_voi`, `negative_voi_agents`) when
   better information worsens the non-cooperative Nash equilibrium (Hirshleifer 1971;
   Bassan et al. 2003).

Throws [`BeliefFormError`](@ref) if given a [`CredalSet`](@ref) or [`ScenarioSet`](@ref).
"""
function strategic_evpi(
        table::StrategicPayoffTable, belief;
        selection::Symbol = :worst, include_mixed::Bool = false,
        tol::Real = 1.0e-9
    )
    tol >= 0 || throw(ArgumentError("tol must be nonnegative, got $tol"))
    selection in (:worst, :best, :mean) ||
        throw(ArgumentError("selection must be :worst, :best, or :mean, got :$selection"))
    tf = Float64(tol)
    p = _extract_single_prior(table, belief, :strategic_evpi)
    N = length(table.payoffs)
    S = length(table.states)

    # Uninformed (prior) coordinated and Nash equilibria
    EU = _expected_stage_game(table, p)
    w_coord_uninf = maximum(_total_welfare_stage(EU))
    eqs_uninf = _solve_stage_equilibria(EU, tf; include_mixed)
    sel_uninf = _select_stage_equilibrium(eqs_uninf, selection)
    w_nash_uninf = sel_uninf.welfare
    u_nash_uninf = sel_uninf.payoffs

    # State-by-state informed coordinated, public Nash, and private unilateral best responses
    w_coord_inf = 0.0
    w_nash_inf = 0.0
    u_nash_inf = zeros(Float64, N)
    u_priv_inf = zeros(Float64, N)
    n_sel_uninf = length(sel_uninf.eqs_selected)

    for s in 1:S
        ps = p[s]
        Us = _stage_game_slice(table, s)
        w_coord_s = maximum(_total_welfare_stage(Us))
        eqs_s = _solve_stage_equilibria(Us, tf; include_mixed)
        sel_s = _select_stage_equilibrium(eqs_s, selection)
        w_coord_inf += ps * w_coord_s
        w_nash_inf += ps * sel_s.welfare
        for ag in 1:N
            u_nash_inf[ag] += ps * sel_s.payoffs[ag]
            # Private unilateral best response holding opponents at uninformed NE strategies
            best_priv_ag = 0.0
            for e in sel_uninf.eqs_selected
                best_priv_ag += _private_unilateral_best_payoff(Us[ag], ag, e.strategies)
            end
            u_priv_inf[ag] += ps * (best_priv_ag / n_sel_uninf)
        end
    end

    coord_evpi_raw = w_coord_inf - w_coord_uninf
    coord_evpi = _clamp_nonneg_float(
        coord_evpi_raw, max(abs(w_coord_inf), abs(w_coord_uninf), 1.0)
    )
    strat_evpi = w_nash_inf - w_nash_uninf
    pub_player_evpi = Float64[u_nash_inf[ag] - u_nash_uninf[ag] for ag in 1:N]
    indiv_evpi = Float64[
        _clamp_nonneg_float(
            u_priv_inf[ag] - u_nash_uninf[ag],
            max(abs(u_priv_inf[ag]), abs(u_nash_uninf[ag]), 1.0)
        ) for ag in 1:N
    ]

    neg_strat = strat_evpi < -tf
    neg_agents = Symbol[table.agents[ag] for ag in 1:N if pub_player_evpi[ag] < -tf]
    any_neg = !isempty(neg_agents)

    return StrategicEVPIResult(
        strat_evpi, coord_evpi, indiv_evpi, pub_player_evpi,
        neg_strat, any_neg, neg_agents,
        w_nash_uninf, w_nash_inf, w_coord_uninf, w_coord_inf,
        u_nash_uninf, u_nash_inf,
        copy(table.agents), copy(table.states), selection
    )
end

function strategic_evpi(
        payoffs_or_games::AbstractVector, belief;
        actions = nothing, states = nothing, agents = nothing,
        selection::Symbol = :worst, include_mixed::Bool = false,
        tol::Real = 1.0e-9
    )
    tbl = _as_strategic_table(payoffs_or_games; actions, states, agents)
    return strategic_evpi(tbl, belief; selection, include_mixed, tol)
end
