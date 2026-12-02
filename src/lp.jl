# A small dense two-phase simplex method in exact rational arithmetic. It is the
# fallback solver: every linear programme of the package is stated as a JuMP model
# (`src/programs.jl`), and when no `optimizer` is given `solve_program`
# (`src/solve.jl`) reads the model's matrix form and solves it here, so the package
# works with no solver installed. Nothing in this file is exported.
#
# It is meant for small problems (tens of variables and constraints): the tableau is
# dense and every pivot is in `Rational{BigInt}`, so the cost grows quickly with size.
# For larger problems pass an `optimizer`. Every number is converted to
# `Rational{BigInt}` (a `Float64` is a dyadic rational, so the conversion is exact) and
# Bland's rule guarantees termination.

const _BigRat = Rational{BigInt}

struct _LPSolution
    status::Symbol              # :optimal, :infeasible or :unbounded
    x::Vector{_BigRat}
    objective::_BigRat
end

# One pivot on row `r`, column `s` of the tableau `T` with reduced-cost row `z`.
# Iterates column-major and skips columns whose pivot-row entry is zero.
function _pivot!(
        T::Matrix{_BigRat}, z::Vector{_BigRat}, basis::Vector{Int}, r::Int,
        s::Int
    )
    nrow, ncol = size(T)
    piv = T[r, s]
    col_s = Vector{_BigRat}(undef, nrow)
    @inbounds for i in 1:nrow
        col_s[i] = T[i, s]
    end
    fs = z[s]
    @inbounds for j in 1:ncol
        j == s && continue
        trj = T[r, j]
        iszero(trj) && continue
        trj = trj / piv
        T[r, j] = trj
        for i in 1:nrow
            i == r && continue
            f = col_s[i]
            iszero(f) && continue
            T[i, j] -= f * trj
        end
        if !iszero(fs)
            z[j] -= fs * trj
        end
    end
    @inbounds for i in 1:nrow
        T[i, s] = i == r ? one(_BigRat) : zero(_BigRat)
    end
    z[s] = zero(_BigRat)
    basis[r] = s
    return nothing
end

# Simplex iterations restricted to entering columns `1:n`: Dantzig's most-negative rule
# normally, switching to Bland's anti-cycling rule after `2 * nrow` consecutive degenerate
# pivots until a strictly improving pivot is made.
function _iterate!(T::Matrix{_BigRat}, z::Vector{_BigRat}, basis::Vector{Int}, n::Int)
    nrow = size(T, 1)
    degenerate = 0
    bland_threshold = 2 * nrow
    while true
        s = 0
        if degenerate >= bland_threshold
            for j in 1:n
                if z[j] < 0
                    s = j
                    break
                end
            end
        else
            best_z = zero(_BigRat)
            for j in 1:n
                zj = z[j]
                if zj < best_z
                    best_z = zj
                    s = j
                end
            end
        end
        s == 0 && return :optimal
        r = 0
        best = zero(_BigRat)
        for i in 1:nrow
            tis = T[i, s]
            tis > 0 || continue
            ratio = T[i, end] / tis
            if r == 0 || ratio < best || (ratio == best && basis[i] < basis[r])
                r = i
                best = ratio
            end
        end
        r == 0 && return :unbounded
        degenerate = iszero(best) ? degenerate + 1 : 0
        _pivot!(T, z, basis, r, s)
    end
    return
end

# minimise c'x subject to A x = b, x >= 0.
function _simplex(c::Vector{_BigRat}, A::Matrix{_BigRat}, b::Vector{_BigRat})
    m, n = size(A)
    T = zeros(_BigRat, m, n + m + 1)
    for i in 1:m
        s = b[i] < 0 ? -1 : 1
        for j in 1:n
            T[i, j] = s * A[i, j]
        end
        T[i, n + i] = 1
        T[i, end] = s * b[i]
    end
    basis = collect((n + 1):(n + m))
    # Phase 1: minimise the sum of the artificial variables.
    z = zeros(_BigRat, n + m + 1)
    for j in 1:n
        z[j] = -sum(@view T[:, j]; init = zero(_BigRat))
    end
    z[end] = -sum(@view T[:, end]; init = zero(_BigRat))
    _iterate!(T, z, basis, n)
    iszero(z[end]) || return _LPSolution(:infeasible, _BigRat[], zero(_BigRat))
    # Drive the remaining (degenerate) artificial variables out of the basis; a row
    # with no structural entry is redundant and is dropped.
    keep = trues(m)
    for i in 1:m
        basis[i] > n || continue
        j = findfirst(j -> !iszero(T[i, j]), 1:n)
        if j === nothing
            keep[i] = false
        else
            _pivot!(T, z, basis, i, j)
        end
    end
    tableau = T[keep, vcat(1:n, n + m + 1)]
    basis = basis[keep]
    # Phase 2.
    z = zeros(_BigRat, n + 1)
    for j in 1:n
        z[j] = c[j]
    end
    for (i, bi) in enumerate(basis)
        cb = c[bi]
        iszero(cb) && continue
        for j in 1:(n + 1)
            z[j] -= cb * tableau[i, j]
        end
    end
    status = _iterate!(tableau, z, basis, n)
    status === :optimal || return _LPSolution(status, _BigRat[], zero(_BigRat))
    x = zeros(_BigRat, n)
    for (i, bi) in enumerate(basis)
        x[bi] = tableau[i, end]
    end
    return _LPSolution(:optimal, x, -z[end])
end

_bigrat(A::AbstractArray) = map(_BigRat, A)

# minimise c'x subject to Aeq x = beq, Aub x <= bub, and x[j] >= 0 for j not in `free`.
function _solve_lp(
        c::AbstractVector, Aeq::AbstractMatrix, beq::AbstractVector,
        Aub::AbstractMatrix, bub::AbstractVector; free::Vector{Int} = Int[]
    )
    n = length(c)
    me, mu = size(Aeq, 1), size(Aub, 1)
    nf = length(free)
    A = zeros(_BigRat, me + mu, n + nf + mu)
    A[1:me, 1:n] = _bigrat(Aeq)
    A[(me + 1):(me + mu), 1:n] = _bigrat(Aub)
    cc = zeros(_BigRat, n + nf + mu)
    cc[1:n] = _bigrat(c)
    for (k, j) in enumerate(free)
        A[:, n + k] = -A[:, j]
        cc[n + k] = -cc[j]
    end
    for i in 1:mu
        A[me + i, n + nf + i] = 1
    end
    b = vcat(_bigrat(beq), _bigrat(bub))
    sol = _simplex(cc, A, b)
    sol.status === :optimal || return sol
    x = sol.x[1:n]
    for (k, j) in enumerate(free)
        x[j] -= sol.x[n + k]
    end
    return _LPSolution(:optimal, x, sol.objective)
end

# Results go back to the caller's arithmetic: floating point stays floating point,
# anything exact is returned as `Rational{BigInt}`.
_from_big(::Type{T}, x) where {T <: AbstractFloat} = T(x)
_from_big(::Type, x) = x
