# Tests for the SciMLBase weak-dependency extension (`ext/DecisionAnalysisSciMLBaseExt.jl`).
# Verified against closed-form logistic ODE solutions and a custom stochastic SciML problem.
using Test
using Random
using DecisionAnalysis
using SciMLBase
using OrdinaryDiffEqTsit5: Tsit5

struct _SeededGridProblem{U, P} <: SciMLBase.AbstractSciMLProblem
    u0::U
    tspan::Tuple{Float64, Float64}
    p::P
    seed::UInt64
end

struct _SeededGridSolution{U} <: SciMLBase.AbstractTimeseriesSolution{Float64, 2, Vector{U}}
    u::Vector{U}
    t::Vector{Float64}
    retcode::SciMLBase.ReturnCode.T
end

function SciMLBase.remake(
        pr::_SeededGridProblem; u0 = pr.u0, tspan = pr.tspan, p = pr.p,
        seed = pr.seed, kwargs...
    )
    return _SeededGridProblem(u0, tspan, p, UInt64(seed))
end

function SciMLBase.solve(pr::_SeededGridProblem; seed = pr.seed)
    rng = Xoshiro(UInt64(seed))
    noise = randn(rng, size(pr.u0)...)
    u_end = pr.u0 .* (1.0 + pr.p.rate - pr.p.cull) .+ 0.5 .* noise
    return _SeededGridSolution(
        [pr.u0, u_end], [pr.tspan[1], pr.tspan[2]],
        SciMLBase.ReturnCode.Success
    )
end

@testset "DecisionAnalysisSciMLBaseExt" begin
    @test Base.get_extension(DecisionAnalysis, :DecisionAnalysisSciMLBaseExt) !== nothing
    @test !any(id -> id.name == "Catlab", keys(Base.loaded_modules))

    # Harvested logistic ODE: du/dt = (r - h) * u - (r / K) * u^2, with closed-form solution.
    function logistic_rhs(u, p, t)
        return [(p.r - p.h) * u[1] - (p.r / p.K) * u[1]^2]
    end
    function exact_logistic(u0, r, K, h, T)
        a = r - h
        b = r / K
        if abs(a) < 1.0e-12
            return u0 / (1 + b * u0 * T)
        end
        return a * u0 * exp(a * T) / (a + b * u0 * (exp(a * T) - 1))
    end

    p0 = (r = 0.4, K = 100.0, h = 0.0)
    prob = ODEProblem(
        logistic_rhs, [25.0], (0.0, 6.0), p0; alg = Tsit5(), abstol = 1.0e-9,
        reltol = 1.0e-9
    )

    @testset "the four adapter verbs" begin
        p1 = with_parameters(prob, (; r = 0.5, K = 120.0))
        @test p1.p == (r = 0.5, K = 120.0, h = 0.0)
        @test prob.p == p0

        # Action as NamedTuple overriding parameters, as nothing/(;)/no_intervention, and as a function.
        a_none = apply_action(p1, nothing)
        @test a_none.p == p1.p
        @test apply_action(p1, (;)).p == p1.p
        @test apply_action(p1, no_intervention) === p1
        a_harv = apply_action(p1, (; p = (; h = 0.15)))
        @test a_harv.p == (r = 0.5, K = 120.0, h = 0.15)
        a_fn = apply_action(p1, pr -> SciMLBase.remake(pr; u0 = [40.0]))
        @test a_fn.u0 == [40.0]

        sol = simulate(a_harv; rng = Xoshiro(1))
        o = outcome(sol)
        @test keys(o) == (:u1, :total)
        @test o.u1 == o.total
        @test isapprox(o.u1, exact_logistic(25.0, 0.5, 120.0, 0.15, 6.0); rtol = 1.0e-6)

        # Validation errors on unmatched parameters or unknown action keys.
        @test_throws ArgumentError with_parameters(prob, (; nonexistent = 1.0))
        @test_throws ArgumentError apply_action(prob, (; bad_key = 1))
        @test_throws ArgumentError apply_action(prob, :not_an_action)
    end

    @testset "scalar and Dict-parameterised problems" begin
        dict_prob = ODEProblem(
            (u, p, t) -> (p[:r] - p[:h]) * u, 10.0, (0.0, 2.0),
            Dict(:r => 0.3, :h => 0.0); alg = Tsit5(), abstol = 1.0e-9,
            reltol = 1.0e-9
        )
        q = apply_action(with_parameters(dict_prob, (; r = 0.5)), (; p = (; h = 0.1)))
        o = outcome(simulate(q; rng = Xoshiro(2)))
        @test keys(o) == (:final,)
        @test isapprox(o.final, 10.0 * exp(0.8); rtol = 1.0e-6)
        # Original Dict is not mutated.
        @test dict_prob.p[:r] == 0.3 && dict_prob.p[:h] == 0.0
    end

    @testset "full outcomes -> DecisionProblem -> VOI pipeline" begin
        draws = (; r = [0.2, 0.35, 0.5, 0.65], K = [80.0, 100.0, 120.0, 90.0])
        actions = [:none => (;), :light => (; p = (; h = 0.05)), :heavy => (; p = (; h = 0.25))]
        tab = outcomes(prob, actions, draws; replicates = 1, seed = 7)
        @test run_counts(tab) == (runs = 12, ok = 12, failed = 0, absent = 0)
        @test action_labels(tab) == [:none, :light, :heavy]
        @test outcome_names(tab) == [:u1, :total]
        for (ai, h) in enumerate((0.0, 0.05, 0.25)), di in 1:4
            expected = exact_logistic(25.0, draws.r[di], draws.K[di], h, 6.0)
            @test isapprox(tab.values[ai, di, 1, 1], expected; rtol = 1.0e-6)
        end
        dp = DecisionProblem(tab, IndividualsUtility(:total); baseline = :none)
        res = decide(dp, MaxExpectedUtility())
        @test first_choice(res) === :none
        @test Float64(evpi(dp)) >= 0.0
    end

    @testset "callback actions and composition" begin
        # Pulse stocking of +15 individuals at t = 3.0 via DiscreteCallback.
        pulse = SciMLBase.DiscreteCallback(
            (u, t, integrator) -> t == 3.0,
            integrator -> (integrator.u[1] += 15.0);
            save_positions = (false, false)
        )
        p_cb = apply_action(prob, (; callback = pulse, kwargs = (; tstops = [3.0])))
        o_base = outcome(simulate(prob; rng = Xoshiro(3)))
        o_pulse = outcome(simulate(p_cb; rng = Xoshiro(3)))
        # Exact solution: run to t=3, add 15, then run another 3 units.
        u_mid = exact_logistic(25.0, 0.4, 100.0, 0.0, 3.0)
        expected_pulse = exact_logistic(u_mid + 15.0, 0.4, 100.0, 0.0, 3.0)
        @test o_pulse.u1 > o_base.u1
        @test isapprox(o_pulse.u1, expected_pulse; rtol = 1.0e-6)

        # Composing a problem-level callback with an action-level callback via CallbackSet.
        pulse2 = SciMLBase.DiscreteCallback(
            (u, t, integrator) -> t == 4.5,
            integrator -> (integrator.u[1] += 5.0);
            save_positions = (false, false)
        )
        prob_with_cb = ODEProblem(
            logistic_rhs, [25.0], (0.0, 6.0), p0; alg = Tsit5(),
            abstol = 1.0e-9, reltol = 1.0e-9, callback = pulse,
            tstops = [3.0, 4.5]
        )
        p_both = apply_action(prob_with_cb, (; callback = pulse2))
        o_both = outcome(simulate(p_both; rng = Xoshiro(3)))
        u_mid2 = exact_logistic(u_mid + 15.0, 0.4, 100.0, 0.0, 1.5)
        expected_both = exact_logistic(u_mid2 + 5.0, 0.4, 100.0, 0.0, 1.5)
        @test isapprox(o_both.u1, expected_both; rtol = 1.0e-6)
    end

    @testset "2D array final state outcomes" begin
        u0_grid = [1.0 2.0; 3.0 4.0]
        grid_prob = ODEProblem(
            (u, p, t) -> p.r .* u, u0_grid, (0.0, 1.0), (; r = 0.5);
            alg = Tsit5(), abstol = 1.0e-9, reltol = 1.0e-9
        )
        sol = simulate(grid_prob; rng = Xoshiro(4))
        o = outcome(sol)
        @test keys(o) == (:total, :mean, :min, :max)
        expected = u0_grid .* exp(0.5)
        @test isapprox(o.total, sum(expected); rtol = 1.0e-6)
        @test isapprox(o.mean, sum(expected) / length(expected); rtol = 1.0e-6)
        @test isapprox(o.min, minimum(expected); rtol = 1.0e-6)
        @test isapprox(o.max, maximum(expected); rtol = 1.0e-6)
    end

    @testset "stochastic SciMLProblem with :seed property (CRN reseeding)" begin
        sp = _SeededGridProblem(
            [10.0 12.0; 8.0 14.0], (0.0, 1.0), (; rate = 0.2, cull = 0.0),
            UInt64(0)
        )
        draws = (; rate = [0.1, 0.3])
        acts = [:none => no_intervention, :cull => (; p = (; cull = 0.1))]
        ot = outcomes(sp, acts, draws; replicates = 4, seed = 99)
        @test run_counts(ot) == (runs = 16, ok = 16, failed = 0, absent = 0)
        @test outcome_names(ot) == [:total, :mean, :min, :max]
        # Distinct replicates receive distinct seeds -> non-constant replicate totals.
        @test !allequal(ot.values[1, 1, :, 1])
        # Common random numbers: paired difference across actions at each replicate is
        # noise-free (exactly 0.1 * sum(u0) = 4.4).
        for d in 1:2, r in 1:4
            @test isapprox(ot.values[1, d, r, 1] - ot.values[2, d, r, 1], 4.4; atol = 1.0e-12)
        end
    end
end
