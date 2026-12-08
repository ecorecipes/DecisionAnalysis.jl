# Exact preposterior marginalisation (Rao–Blackwellised EVSI) for built-in study designs:
# probability normalisation, exact parity with FiniteBelief + Experiment, analytical
# Normal–Normal conjugate EVSI, certified CountStudy truncation bounds, exact invariants
# (seed invariance, 0 ≤ EVSI ≤ EVPPI ≤ EVPI, sample-size monotonicity), draw-level SE
# calibration, dispatch (:auto / :exact / :importance_sampling), and edge cases.

using LinearAlgebra: SymTridiagonal, eigen
using SpecialFunctions: erfc
using Statistics: std

struct _CustomDummyStudy <: AbstractStudyDesign
    parameter::Symbol
end
DecisionAnalysis.simulate_study(rng::AbstractRNG, s::_CustomDummyStudy, θ) =
    (; z = Float64(getproperty(θ, s.parameter)) + randn(rng))
DecisionAnalysis.study_loglikelihood(s::_CustomDummyStudy, data, θ) =
    -0.5 * (data.z - Float64(getproperty(θ, s.parameter)))^2

@testset "exact preposterior marginalisation" begin
    @testset "probability normalisation and exact FiniteBelief + Experiment parity" begin
        rng = Xoshiro(20260701)
        J = 35
        # Include boundary probabilities (0, 1), zero rate, zero abundance, and unequal weights.
        p1 = vcat([0.0, 1.0, 0.5], 0.05 .+ 0.9 .* rand(rng, J - 3))
        p2 = vcat([1.0, 0.0, 0.5], 0.05 .+ 0.9 .* rand(rng, J - 3))
        ψ = vcat([0.0, 1.0, 0.4], 0.1 .+ 0.8 .* rand(rng, J - 3))
        λ = vcat([0.0, 0.05], 0.3 .+ 3.5 .* rand(rng, J - 2))
        N = vcat([0, 1], rand(rng, 4:20, J - 2))
        w = rand(rng, 1:6, J)
        Q = randn(rng, 4, J)
        bel = SampleBelief((; p1, p2, ψ, λ, N); weights = w)
        prob = DecisionProblem(
            PayoffTable(Q; actions = [:a, :b, :c, :d]), bel;
            feasible = [true, true, false, true], baseline = :a
        )
        fb = FiniteBelief(bel.states, Float64.(bel.weights))
        fprob = DecisionProblem(prob.payoff, fb; feasible = prob.feasible, baseline = :a)

        discrete_designs = (
            BinomialStudy(:p1; n = 1),
            BinomialStudy(:p1; n = 25),
            TwoArmBinomialStudy(:p1, :p2; n = 12),
            OccupancyStudy(:ψ, :p1; sites = 1, visits = 1),
            OccupancyStudy(:ψ, :p1; sites = 6, visits = 1),
            OccupancyStudy(:ψ, :p1; sites = 9, visits = 4),
            CaptureRecaptureStudy(:N, :p1; occasions = 2),
            CaptureRecaptureStudy(:N, :p1; occasions = 3),
            CaptureRecaptureStudy(:N, 0.4; occasions = 3),
            CaptureRecaptureStudy(:N, 0.0; occasions = 2),
            CaptureRecaptureStudy(:N, 1.0; occasions = 2),
        )
        for study in discrete_designs
            plan = DecisionAnalysis._exact_study_support(study, bel)
            @test plan !== nothing
            M = DecisionAnalysis._plan_n_outcomes(plan)
            L = Matrix{Float64}(undef, M, J)
            buf = Vector{Float64}(undef, J)
            for m in 1:M
                DecisionAnalysis._plan_logprob_row!(buf, plan, m)
                for j in 1:J
                    L[m, j] = exp(buf[j])
                end
            end
            # Every column sums to 1 to < 1e-13.
            @test maximum(abs.(vec(sum(L; dims = 1)) .- 1.0)) < 1.0e-13
            exact = evsi(fprob, Experiment(L; states = bel.states))
            est = evsi(prob, study)
            @test est isa VOIEstimate
            @test est.quantity === :evsi && est.method === :ExactPreposterior
            @test abs(est.value - exact) < 1.0e-12
            @test abs(est.details.direct_value - exact) < 1.0e-12
            @test est.details.datasets_standard_error == 0.0
            @test est.standard_error == est.details.draws_standard_error
            @test est.details.evaluation_method === :exact_discrete
            @test est.details.n_outcomes == M
            @test est.details.truncation_bound == 0.0
            @test est.details.tail_mass == 0.0
            @test 1.0 <= est.details.minimum_ess <= est.details.median_ess <= J + 1.0e-9
            @test est.details.minimum_ess <= est.details.mean_ess <= J + 1.0e-9
            @test est.details.prior_ess ≈ Float64(effective_sample_size(bel.weights))
            # Exact agreement between :auto and :exact.
            est_ex = evsi(prob, study; method = :exact)
            @test est_ex.value === est.value && est_ex.standard_error === est.standard_error
        end

        # CountStudy (Poisson and Negative Binomial): exact normalisation with tail_probs
        # and exact match against FiniteBelief + Experiment truncated likelihood.
        for study in (CountStudy(:λ; n = 6), CountStudy(:λ; n = 6, dispersion = 2.0))
            plan = DecisionAnalysis._exact_study_support(study, bel; tail_tol = 1.0e-14)
            @test plan !== nothing
            M = DecisionAnalysis._plan_n_outcomes(plan)
            L = Matrix{Float64}(undef, M, J)
            buf = Vector{Float64}(undef, J)
            for m in 1:M
                DecisionAnalysis._plan_logprob_row!(buf, plan, m)
                for j in 1:J
                    L[m, j] = exp(buf[j])
                end
            end
            # Sum of 0:y_max PMF + exact tail probability equals 1 to < 1e-13 for every draw.
            @test maximum(abs.(vec(sum(L; dims = 1)) .+ plan.tail_probs .- 1.0)) < 1.0e-13
            # Compare against exact Experiment with one merged tail signal (which upper-bounds
            # the truncated sum by at most truncation_bound) and against exact truncated formula.
            L_lumped = vcat(L, permutedims(plan.tail_probs))
            exact_lumped = evsi(fprob, Experiment(L_lumped; states = bel.states))
            wf = Float64.(bel.weights)
            Qf = Float64.(DecisionAnalysis._feasible_Q(prob))
            a0 = argmax(Qf * wf)
            D = Qf .- Qf[a0:a0, :]
            exact_trunc = sum(maximum(D * (wf .* view(L, m, :))) for m in 1:M)
            est = evsi(prob, study; tail_tol = 1.0e-14)
            @test abs(est.value - exact_trunc) < 1.0e-12
            @test abs(est.value - exact_lumped) <= est.details.truncation_bound + 1.0e-12
            @test est.details.evaluation_method === :exact_truncated
            @test est.details.tail_mass <= 1.0e-14
            @test est.details.datasets_standard_error == 0.0
        end
    end

    @testset "CountStudy certified truncation bound (Poisson and Negative Binomial)" begin
        rng = Xoshiro(20260702)
        J = 120
        λ = 0.5 .+ 4.5 .* rand(rng, J)
        # Payoff strictly increasing in λ so large tail probabilities correlate positively
        # with large per-draw regret (stress-testing the certified per-draw regret bound).
        Q = permutedims(hcat(zeros(J), 10.0 .* (λ .- 3.2)))
        prob = DecisionProblem(PayoffTable(Q; actions = [:wait, :treat]), SampleBelief((; λ)))
        for study in (CountStudy(:λ; n = 4), CountStudy(:λ; n = 4, dispersion = 1.5))
            tight = evsi(prob, study; tail_tol = 1.0e-14)
            for tol in (1.0e-2, 1.0e-4, 1.0e-8)
                coarse = evsi(prob, study; tail_tol = tol)
                Δ = tight.value - coarse.value
                @test coarse.details.tail_mass <= tol
                @test coarse.details.truncation_bound >= 0.0
                @test -1.0e-13 <= Δ <= coarse.details.truncation_bound + 1.0e-12
                @test coarse.details.n_outcomes <= tight.details.n_outcomes
            end
        end
        # All-zero rates: support collapses cleanly to y = 0.
        zero_prob = DecisionProblem(
            PayoffTable([0.0 0.0; 1.0 -1.0]), SampleBelief((; λ = [0.0, 0.0]))
        )
        ez = evsi(zero_prob, CountStudy(:λ; n = 5))
        @test ez.value == 0.0 && ez.details.n_outcomes == 1 && ez.details.tail_mass == 0.0
    end

    @testset "1D NormalStudy: analytical conjugate EVSI, density integral, multi-modal & heavy tails" begin
        # Deterministic composite-GK15 representation of N(μ0, τ^2) so the SampleBelief
        # matches the exact continuous Gaussian prior to < 1e-14.
        μ0, τ = 1.0, 1.0
        n_panels = 60
        lo, hi = μ0 - 9.0 * τ, μ0 + 9.0 * τ
        h = (hi - lo) / n_panels
        xs = Float64[]
        ws = Float64[]
        for i in 1:n_panels
            ai = lo + (i - 1) * h
            bi = lo + i * h
            mid = 0.5 * (ai + bi)
            half = 0.5 * (bi - ai)
            for q in 1:15
                x = mid + half * DecisionAnalysis._GK15_X[q]
                w = half * DecisionAnalysis._GK15_WK[q] *
                    exp(-0.5 * ((x - μ0) / τ)^2) / (sqrt(2 * Float64(pi)) * τ)
                push!(xs, x)
                push!(ws, w)
            end
        end
        ws ./= sum(ws)
        Q = permutedims(hcat(zeros(length(xs)), xs))
        prob_conj = DecisionProblem(
            PayoffTable(Q; actions = [:reference, :new]),
            SampleBelief((; θ = xs); weights = ws)
        )
        for n in (1, 5, 10, 25, 100, 1000)
            est = evsi(prob_conj, NormalStudy(:θ; n = n, sd = 1.0))
            truth = voi_normal_value(sqrt(n / (n + 1)))
            @test est.method === :ExactPreposterior
            @test est.details.evaluation_method === :adaptive_quadrature
            @test est.details.datasets_standard_error == 0.0
            @test abs(est.value - truth) < 1.0e-9
            @test abs(est.details.direct_value - truth) < 1.0e-9
        end
        # 1D MvNormalStudy dispatches identically to NormalStudy.
        mvn1 = MvNormalStudy([:θ]; n = 25, covariance = [4.0;;])
        nrm1 = NormalStudy(:θ; n = 25, sd = 2.0)
        e_mvn1 = evsi(prob_conj, mvn1)
        e_nrm1 = evsi(prob_conj, nrm1)
        @test e_mvn1.method === :ExactPreposterior
        @test e_mvn1.value ≈ e_nrm1.value atol = 1.0e-12

        # Bimodal + heavy-tailed outlier SampleBelief: verify ∫ p(y | θ^(j)) dy = 1
        # for EVERY draw j, and check against a fine brute-force midpoint oracle.
        rng = Xoshiro(20260703)
        μ_bimodal = vcat([-18.0, -17.5, -17.0], randn(rng, 30), [22.0, 22.5, 45.0])
        Qb = permutedims(hcat(zeros(length(μ_bimodal)), μ_bimodal .- 0.3, -0.4 .* μ_bimodal .+ 1.2))
        prob_bi = DecisionProblem(PayoffTable(Qb; actions = [:a, :b, :c]), SampleBelief((; x = μ_bimodal)))
        study_bi = NormalStudy(:x; n = 16, sd = 1.0) # σ = 0.25
        e_bi = evsi(prob_bi, study_bi)
        plan_bi = DecisionAnalysis._exact_study_support(study_bi, prob_bi.belief)
        Qf, D, wf, log_w, _, a_star, _, sevpi =
            DecisionAnalysis._prepare_preposterior_problem(
            DecisionAnalysis._feasible_Q(prob_bi), prob_bi.belief.weights
        )
        panels, _ = DecisionAnalysis._build_normal_panels(plan_bi, D, log_w, a_star, Float64(sevpi))
        max_int_err = 0.0
        for j in eachindex(μ_bimodal)
            acc = 0.0
            for pnl in panels
                mid = 0.5 * (pnl.a + pnl.b)
                half = 0.5 * (pnl.b - pnl.a)
                for q in 1:15
                    y = mid + half * DecisionAnalysis._GK15_X[q]
                    acc += half * DecisionAnalysis._GK15_WK[q] *
                        exp(-0.5 * ((y - μ_bimodal[j]) / plan_bi.sigma)^2) /
                        (sqrt(2 * Float64(pi)) * plan_bi.sigma)
                end
            end
            max_int_err = max(max_int_err, abs(acc - 1.0))
        end
        @test max_int_err < 1.0e-12
        # Independent brute-force Riemann/midpoint check over the union of intervals.
        brute = 0.0
        for (a0, b0) in plan_bi.intervals
            ng = 4000
            dy = (b0 - a0) / ng
            for k in 1:ng
                y = a0 + (k - 0.5) * dy
                ps = [
                    wf[j] * exp(-0.5 * ((y - μ_bimodal[j]) / plan_bi.sigma)^2) /
                        (sqrt(2 * Float64(pi)) * plan_bi.sigma)
                        for j in eachindex(μ_bimodal)
                ]
                brute += dy * maximum(D * ps)
            end
        end
        @test abs(e_bi.value - brute) < 1.0e-6

        # Draw-level delta-method SE matches empirical SD over independent SampleBelief draws.
        vals = Float64[]
        ses = Float64[]
        for _ in 1:100
            pr = voi_normal_sample(rng, 400)
            e = evsi(pr, NormalStudy(:p1; n = 10, sd = 1.0))
            push!(vals, e.value)
            push!(ses, e.standard_error)
        end
        emp_sd = std(vals)
        mean_se = sum(ses) / length(ses)
        @test 0.75 < mean_se / emp_sd < 1.3
    end

    @testset "exact invariants: seed invariance, VOI bounds, and sample-size monotonicity" begin
        rng = Xoshiro(20260704)
        J = 300
        # Discrete focal parameter so Grouping() gives the exact EVPPI on the same SampleBelief.
        p_levels = [0.15, 0.35, 0.55, 0.8]
        p = [p_levels[rand(rng, 1:4)] for _ in 1:J]
        p2 = [p_levels[rand(rng, 1:4)] for _ in 1:J]
        ψ = [p_levels[rand(rng, 1:4)] for _ in 1:J]
        det = [0.25, 0.55, 0.85][rand(rng, 1:3, J)]
        λ = [0.4, 1.2, 2.5, 4.0][rand(rng, 1:4, J)]
        N = [5, 10, 18, 25][rand(rng, 1:4, J)]
        noise = 0.25 .* randn(rng, J)

        prob_bin = DecisionProblem(
            PayoffTable(permutedims(hcat(zeros(J), p .- 0.45 .+ noise)); actions = [:a, :b]),
            SampleBelief((; p, p2))
        )
        evpi_bin = Float64(evpi(prob_bin))
        evppi_bin = Float64(evppi(prob_bin, :p, Grouping()).value)
        vals_bin = Float64[]
        for n in (1, 5, 15, 40, 120)
            st = BinomialStudy(:p; n)
            e1 = evsi(prob_bin, st; seed = 1)
            e2 = evsi(prob_bin, st; seed = 999)
            @test e1.value === e2.value && e1.standard_error === e2.standard_error
            @test e1.bias == e2.bias && e1.details == e2.details
            @test e1.details.datasets_standard_error == 0.0
            @test 0.0 <= e1.value <= evppi_bin + 1.0e-12 <= evpi_bin + 1.0e-12
            push!(vals_bin, e1.value)
        end
        @test all(vals_bin[i] <= vals_bin[i + 1] + 1.0e-12 for i in 1:(length(vals_bin) - 1))

        # TwoArmBinomialStudy monotonicity & bounds.
        prob_two = DecisionProblem(
            PayoffTable(permutedims(hcat(zeros(J), p .- p2 .+ noise)); actions = [:a, :b]),
            SampleBelief((; p, p2))
        )
        evppi_two = Float64(evppi(prob_two, (:p, :p2), Grouping()).value)
        vals_two = [evsi(prob_two, TwoArmBinomialStudy(:p, :p2; n)).value for n in (1, 4, 10, 20)]
        @test all(v -> 0.0 <= v <= evppi_two + 1.0e-12, vals_two)
        @test all(vals_two[i] <= vals_two[i + 1] + 1.0e-12 for i in 1:(length(vals_two) - 1))

        # OccupancyStudy monotonicity in sites and in visits.
        prob_occ = DecisionProblem(
            PayoffTable(permutedims(hcat(zeros(J), ψ .- 0.48 .+ noise)); actions = [:a, :b]),
            SampleBelief((; ψ, det))
        )
        evppi_occ = Float64(evppi(prob_occ, (:ψ, :det), Grouping()).value)
        vals_occ_s = [
            evsi(prob_occ, OccupancyStudy(:ψ, :det; sites = S, visits = 3)).value
                for S in (2, 5, 10, 20)
        ]
        vals_occ_v = [
            evsi(prob_occ, OccupancyStudy(:ψ, :det; sites = 8, visits = V)).value
                for V in (1, 2, 4, 6)
        ]
        @test all(v -> 0.0 <= v <= evppi_occ + 1.0e-12, vals_occ_s)
        @test all(vals_occ_s[i] <= vals_occ_s[i + 1] + 1.0e-12 for i in 1:(length(vals_occ_s) - 1))
        @test all(vals_occ_v[i] <= vals_occ_v[i + 1] + 1.0e-12 for i in 1:(length(vals_occ_v) - 1))

        # CaptureRecaptureStudy monotonicity in occasions.
        prob_cr = DecisionProblem(
            PayoffTable(permutedims(hcat(zeros(J), Float64.(N) .- 14.0 .+ noise)); actions = [:a, :b]),
            SampleBelief((; N, det))
        )
        evppi_cr = Float64(evppi(prob_cr, (:N, :det), Grouping()).value)
        vals_cr = [
            evsi(prob_cr, CaptureRecaptureStudy(:N, :det; occasions = K)).value
                for K in (2, 3, 4, 5)
        ]
        @test all(v -> 0.0 <= v <= evppi_cr + 1.0e-12, vals_cr)
        @test all(vals_cr[i] <= vals_cr[i + 1] + 1.0e-12 for i in 1:(length(vals_cr) - 1))

        # CountStudy monotonicity (Poisson and Negative Binomial).
        prob_cnt = DecisionProblem(
            PayoffTable(permutedims(hcat(zeros(J), λ .- 1.9 .+ noise)); actions = [:a, :b]),
            SampleBelief((; λ))
        )
        evppi_cnt = Float64(evppi(prob_cnt, :λ, Grouping()).value)
        for disp in (nothing, 2.0)
            vc = [evsi(prob_cnt, CountStudy(:λ; n, dispersion = disp)).value for n in (1, 3, 8, 20)]
            @test all(v -> 0.0 <= v <= evppi_cnt + 1.0e-12, vc)
            @test all(vc[i] <= vc[i + 1] + 1.0e-11 for i in 1:(length(vc) - 1))
        end

        # NormalStudy seed invariance, VOI bounds, and strict sample-size monotonicity.
        prob_nrm = voi_normal_sample(Xoshiro(20260705), 500)
        evpi_nrm = Float64(evpi(prob_nrm))
        vals_nrm = Float64[]
        for n in (1, 5, 15, 50, 200)
            st = NormalStudy(:p1; n, sd = 1.0)
            e1 = evsi(prob_nrm, st; seed = 7)
            e2 = evsi(prob_nrm, st; seed = 42)
            @test e1.value === e2.value && e1.standard_error === e2.standard_error
            @test 0.0 <= e1.value <= evpi_nrm + 1.0e-12
            push!(vals_nrm, e1.value)
        end
        @test all(vals_nrm[i] <= vals_nrm[i + 1] + 1.0e-10 for i in 1:(length(vals_nrm) - 1))
    end

    @testset "dispatch (:auto, :exact, :importance_sampling), refusals, and integration" begin
        rng = Xoshiro(20260706)
        J = 100
        p1 = 0.1 .+ 0.8 .* rand(rng, J)
        p2 = 0.1 .+ 0.8 .* rand(rng, J)
        λ = 1.0 .+ 3.0 .* rand(rng, J)
        N = rand(rng, 50:120, J)
        Q = permutedims(hcat(zeros(J), p1 .- p2))
        prob = DecisionProblem(
            PayoffTable(Q; actions = [:wait, :act]),
            SampleBelief((; p1, p2, λ, N))
        )

        # :importance_sampling preserves exact bit-for-bit parity with existing IS path.
        st_bin = BinomialStudy(:p1; n = 20)
        e_is_kw = evsi(prob, st_bin; method = :importance_sampling, datasets = 60, seed = 17)
        e_is_ref = evsi(prob, ImportanceSampling(prob, st_bin; datasets = 60, seed = 17); seed = 17)
        @test e_is_kw.method === :ImportanceSampling
        @test e_is_kw.value === e_is_ref.value
        @test e_is_kw.standard_error === e_is_ref.standard_error
        @test e_is_kw.details.datasets_standard_error === e_is_ref.details.datasets_standard_error
        @test e_is_kw.details.draws_standard_error === e_is_ref.details.draws_standard_error

        # Unsupported studies and oversized studies: :exact throws ArgumentError, :auto falls back to IS.
        mvn2 = MvNormalStudy((:p1, :p2); n = 10, covariance = [1.0 0.2; 0.2 1.0])
        joint = JointStudyDesign(BinomialStudy(:p1; n = 5), BinomialStudy(:p2; n = 5))
        custom = _CustomDummyStudy(:p1)
        big_bin = BinomialStudy(:p1; n = 5000)
        big_two = TwoArmBinomialStudy(:p1, :p2; n = 100)
        big_occ = OccupancyStudy(:p1, :p2; sites = 60, visits = 4)
        big_cr = CaptureRecaptureStudy(:N, :p1; occasions = 3)
        big_cnt = CountStudy(:λ; n = 5000)
        small_cap_nrm = NormalStudy(:p1; n = 10, sd = 1.0)

        for study in (mvn2, joint, custom, big_bin, big_two, big_occ, big_cr, big_cnt)
            @test DecisionAnalysis._exact_study_support(study, prob.belief) === nothing
            @test_throws ArgumentError evsi(prob, study; method = :exact)
        end
        @test_throws ArgumentError evsi(prob, small_cap_nrm; method = :exact, max_outcomes = 10)
        @test_throws ArgumentError evsi(prob, st_bin; method = :exact, max_outcomes = 10)

        # Transparent fallback under :auto for unsupported & oversized designs.
        for study in (mvn2, joint, custom)
            e_auto = evsi(prob, study; method = :auto, datasets = 40, seed = 5)
            e_ref = evsi(prob, ImportanceSampling(prob, study; datasets = 40, seed = 5); seed = 5)
            @test e_auto.method === :ImportanceSampling
            @test e_auto.value === e_ref.value
        end
        e_fallback = evsi(prob, st_bin; method = :auto, max_outcomes = 10, datasets = 40, seed = 5)
        @test e_fallback.method === :ImportanceSampling

        # Keyword & belief validation.
        @test_throws ArgumentError evsi(prob, st_bin; method = :bogus)
        @test_throws ArgumentError evsi(prob, st_bin; max_outcomes = 0)
        @test_throws ArgumentError evsi(prob, st_bin; tail_tol = 0.0)
        @test_throws ArgumentError evsi(prob, st_bin; tail_tol = 1.0)
        @test_throws ArgumentError evsi(prob, st_bin; tail_tol = NaN)
        @test_throws BeliefFormError evsi(
            DecisionProblem(PayoffTable([0 1; 1 0]), [1 // 2, 1 // 2]), st_bin
        )
        @test_throws ArgumentError evsi(prob, BinomialStudy(:missing_col; n = 5))

        # Edge cases: single feasible action, constant payoffs, uninformative study, zero-weight draws.
        one_act = DecisionProblem(PayoffTable(zeros(1, J)), prob.belief)
        e_one = evsi(one_act, st_bin)
        @test e_one.value == 0.0 && e_one.standard_error == 0.0 && e_one.bias.act_now == 0.0

        const_p = DecisionProblem(
            PayoffTable(Q; actions = [:wait, :act]),
            SampleBelief((; p1 = fill(0.4, J), N = fill(10, J)))
        )
        e_uninf = evsi(const_p, BinomialStudy(:p1; n = 15))
        @test e_uninf.value == 0.0 && e_uninf.standard_error == 0.0
        e_uninf_nrm = evsi(const_p, NormalStudy(:p1; n = 15, sd = 1.0))
        @test e_uninf_nrm.value == 0.0 && e_uninf_nrm.standard_error == 0.0

        # Zero-weight draw with huge abundance N does not blow CaptureRecaptureStudy support or bounds.
        w_zero = vcat([0.0], fill(1.0, 9))
        bel_zw = SampleBelief(
            (; N = vcat([5000], fill(10, 9)), p = fill(0.4, 10)); weights = w_zero
        )
        prob_zw = DecisionProblem(PayoffTable(randn(rng, 2, 10)), bel_zw)
        e_zw = evsi(prob_zw, CaptureRecaptureStudy(:N, :p; occasions = 2); method = :exact)
        @test isfinite(e_zw.value) && e_zw.details.datasets_standard_error == 0.0

        # Downstream integration: enbs, population_value, optimal_design, value_of_waiting, show, Tables.
        e_ok = evsi(prob, st_bin)
        @test enbs(e_ok; cost = 0.01, population = 5).value ≈ 5 * e_ok.value - 0.01
        @test population_value(e_ok; population = 10).value ≈ 10 * e_ok.value
        @test occursin("ExactPreposterior", sprint(show, e_ok))
        @test occursin("posterior effective sample size", sprint(show, e_ok))
        @test length(Tables.rowtable(e_ok)) == 1
        od = optimal_design(
            prob, (; small = BinomialStudy(:p1; n = 5), large = BinomialStudy(:p1; n = 40))
        )
        @test od.best === :large
        late = PayoffTable(Q .- 0.05; actions = [:wait, :act], states = prob.payoff.states)
        vow = value_of_waiting(prob, late, st_bin)
        @test vow.evsi_now.method === :ExactPreposterior
        @test vow.evsi_delayed.method === :ExactPreposterior
    end
end
