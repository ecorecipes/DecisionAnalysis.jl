using Test
using DecisionAnalysis
using JSON: JSON

@testset "Safe Minimum Standard guardrails, shadow costs & proxy bounds" begin
    actions = [:coerced_high_yield, :guardrailed_adapt, :status_quo]
    states = [:mild, :moderate, :severe]
    prior = FiniteBelief(states, [1 // 2, 1 // 4, 1 // 4])

    # Primary measurable outcome: coerced_high_yield dominates on headline expected utility
    pt_obs = PayoffTable(
        actions, states,
        [
            100 // 1 92 // 1 84 // 1;   # E = 94
            80 // 1 80 // 1 80 // 1;    # E = 80
            50 // 1 50 // 1 50 // 1     # E = 50
        ]
    )
    # Latent resilience axis 1: coerced action drops below threshold 10 under moderate/severe
    pt_basin = PayoffTable(
        actions, states,
        [
            12 // 1 4 // 1 2 // 1;      # P(>=10) = 1/2
            15 // 1 14 // 1 12 // 1;    # P(>=10) = 1
            11 // 1 11 // 1 9 // 1      # P(>=10) = 3/4
        ]
    )
    # Latent resilience axis 2: coerced action breaches under severe shock only
    pt_react = PayoffTable(
        actions, states,
        [
            5 // 1 2 // 1 -4 // 1;      # P(>=0) = 3/4
            4 // 1 4 // 1 3 // 1;       # P(>=0) = 1
            2 // 1 1 // 1 1 // 1        # P(>=0) = 1
        ]
    )

    dp = DecisionProblem(pt_obs, prior; baseline = :status_quo)
    g1 = ChanceGuardrail(:basin, pt_basin, 10 // 1, 4 // 5)
    g2 = ChanceGuardrail(:reactivity, pt_react, 0 // 1, 4 // 5)

    @testset "guardrail_satisfaction exact rational" begin
        s1 = guardrail_satisfaction(g1, prior)
        s2 = guardrail_satisfaction(pt_react, prior, 0 // 1)
        @test eltype(s1) <: Rational
        @test s1 == [1 // 2, 1 // 1, 3 // 4]
        @test s2 == [3 // 4, 1 // 1, 1 // 1]
        # Antitone in threshold
        s1_tight = guardrail_satisfaction(pt_basin, prior, 12 // 1)
        @test all(s1_tight .<= s1)
    end

    @testset "guardrail_audit exact primal-dual optimality & shadow cost" begin
        aud = guardrail_audit(dp, [g1, g2])
        @test aud isa GuardrailAudit
        @test aud.exact
        @test aud.naive_action === :coerced_high_yield
        @test aud.naive_value == 94 // 1
        @test aud.coerced_detected
        @test aud.guardrail_breach_detected
        @test aud.baseline_erosion_detected
        @test aud.divergence_class === :active_erosion
        @test aud.naive_violates == [:basin, :reactivity]
        @test aud.naive_degrades_baseline == [:basin]
        @test aud.feasible
        # At c = 4/5, basin constraint: (1/2) μ1 + 1 μ2 >= 4/5 => μ2 >= 3/5, μ1 = 2/5
        # Reactivity check at μ = [2/5, 3/5, 0]: (2/5)(3/4) + (3/5)(1) = 9/10 >= 4/5 (slack!)
        @test aud.mixed_policy == [2 // 5, 3 // 5, 0 // 1]
        @test aud.mixed_value == (2 // 5) * (94 // 1) + (3 // 5) * (80 // 1)
        @test aud.shadow_cost_mixed == (94 // 1) - aud.mixed_value
        @test aud.shadow_cost_mixed == 42 // 5
        @test aud.pure_action === :guardrailed_adapt
        @test aud.pure_value == 80 // 1
        @test aud.shadow_cost_pure == 14 // 1
        @test aud.shadow_cost_pure >= aud.shadow_cost_mixed >= 0

        # Exact LP strong duality: y0 - sum(y_k * c_k) == mixed_value
        @test aud.dual_y0 !== nothing
        @test all(v -> v >= 0, aud.dual_y)
        @test aud.dual_y0 - aud.dual_y[1] * (4 // 5) - aud.dual_y[2] * (4 // 5) ==
            aud.mixed_value
        # Dual feasibility: y0 - sum(y_k * s_{k,a}) >= E_a for every action a
        for a in eachindex(actions)
            lhs = aud.dual_y0 -
                aud.dual_y[1] * aud.satisfaction[1, a] -
                aud.dual_y[2] * aud.satisfaction[2, a]
            @test lhs >= aud.expected_primary[a]
        end
        # Exact marginal shadow price on binding basin constraint: d(shadow_cost)/dc1 = 14 / (1/2) = 28
        @test aud.dual_y == [28 // 1, 0 // 1]
    end

    @testset "Active baseline erosion vs. guardrail shortfall vs. aligned" begin
        # Guardrail shortfall: naive choice improves latent resilience over baseline
        # (E = 8 > E_base = 2), yet falls short of the threshold 10 (P = 1/2 < 4/5).
        pt_shortfall = PayoffTable(
            actions, states,
            [
                10 // 1 6 // 1 6 // 1;   # naive: E = 8 > 2, P(>=10) = 1/2 (shortfall, NOT erosion)
                12 // 1 12 // 1 12 // 1; # guardrailed: E = 12, P(>=10) = 1
                2 // 1 2 // 1 2 // 1     # baseline: E = 2
            ]
        )
        g_sf = ChanceGuardrail(:persistence, pt_shortfall, 10 // 1, 4 // 5)
        aud_sf = guardrail_audit(dp, [g_sf])
        @test aud_sf.guardrail_breach_detected
        @test !aud_sf.baseline_erosion_detected
        @test isempty(aud_sf.naive_degrades_baseline)
        @test aud_sf.naive_violates == [:persistence]
        @test aud_sf.divergence_class === :guardrail_shortfall
        @test aud_sf.coerced_detected
        @test aud_sf.shadow_cost_mixed == 42 // 5

        # Aligned: naive choice clears threshold AND improves over baseline.
        pt_aligned = PayoffTable(
            actions, states,
            [
                12 // 1 11 // 1 10 // 1; # naive: E = 45/4, P(>=10) = 1
                11 // 1 11 // 1 10 // 1;
                8 // 1 8 // 1 8 // 1
            ]
        )
        g_al = ChanceGuardrail(:persistence, pt_aligned, 10 // 1, 4 // 5)
        aud_al = guardrail_audit(dp, [g_al])
        @test !aud_al.guardrail_breach_detected
        @test !aud_al.baseline_erosion_detected
        @test isempty(aud_al.naive_violates)
        @test isempty(aud_al.naive_degrades_baseline)
        @test aud_al.divergence_class === :aligned
        @test !aud_al.coerced_detected
        @test aud_al.shadow_cost_mixed == 0 // 1
        @test aud_al.shadow_cost_pure == 0 // 1
    end

    @testset "shadow_cost_curve monotonicity & dual sensitivity lower bound" begin
        grid = Rational{Int}[1 // 2, 3 // 5, 7 // 10, 4 // 5, 9 // 10, 1 // 1]
        curve = shadow_cost_curve(dp, [g1, g2], grid)
        @test length(curve) == length(grid)
        @test all(pt -> pt.feasible, curve)
        # At c = 1/2, coerced_high_yield is feasible on both axes -> zero shadow cost!
        @test curve[1].shadow_cost_mixed == 0 // 1
        @test curve[1].shadow_cost_pure == 0 // 1
        # Exact monotonicity in confidence c
        for i in 1:(length(curve) - 1)
            @test curve[i].shadow_cost_mixed <= curve[i + 1].shadow_cost_mixed
            @test curve[i].shadow_cost_pure <= curve[i + 1].shadow_cost_pure
            @test curve[i].shadow_cost_mixed <= curve[i].shadow_cost_pure
            # Lean `dual_sensitivity_lower_bound`: sc(c2) >= sc(c1) + sum(y_k * (c2 - c1))
            dc = curve[i + 1].min_prob - curve[i].min_prob
            sens_lb = curve[i].shadow_cost_mixed + sum(curve[i].dual_y) * dc
            @test curve[i + 1].shadow_cost_mixed >= sens_lb
        end
        @test curve[end].shadow_cost_mixed == 14 // 1
        @test curve[end].shadow_cost_pure == 14 // 1
    end

    @testset "Expectation floor & infeasible guardrails" begin
        g_exp = ChanceGuardrail(:basin, pt_basin, 10 // 1, 1 // 2; min_expected = 13 // 1)
        aud_exp = guardrail_audit(dp, [g_exp])
        @test aud_exp.feasible
        @test aud_exp.exact
        @test aud_exp.dual_y0 !== nothing
        @test length(aud_exp.dual_w) == 1
        @test aud_exp.dual_w[1] >= 0
        # Strong duality with expectation multiplier w
        dual_obj = aud_exp.dual_y0 - aud_exp.dual_y[1] * (1 // 2) - aud_exp.dual_w[1] * (13 // 1)
        @test dual_obj == aud_exp.mixed_value

        # Infeasible guardrail (impossible threshold 99 with min_prob = 1/2)
        g_imp = ChanceGuardrail(:impossible, pt_basin, 99 // 1, 1 // 2)
        aud_imp = guardrail_audit(dp, [g_imp])
        @test !aud_imp.feasible
        @test isempty(aud_imp.mixed_policy)
        @test aud_imp.mixed_value === nothing
        @test aud_imp.pure_action === nothing
    end

    @testset "Float64 inputs & proxy_monitor_bound" begin
        dp_f = DecisionProblem(
            PayoffTable(actions, states, Float64.(pt_obs.Q)),
            FiniteBelief(states, [0.5, 0.25, 0.25]);
            baseline = :status_quo
        )
        gf = ChanceGuardrail(:basin, PayoffTable(actions, states, Float64.(pt_basin.Q)), 10.0, 0.8)
        aud_f = guardrail_audit(dp_f, [gf])
        @test aud_f.feasible
        @test aud_f.shadow_cost_mixed ≈ 8.4 atol = 1.0e-8
        @test aud_f.shadow_cost_pure ≈ 14.0 atol = 1.0e-8

        # Exact rational proxy_monitor_bound vs EVSI gap
        L_ref = [4 // 5 1 // 10 1 // 10; 1 // 10 4 // 5 1 // 10; 1 // 10 1 // 10 4 // 5]
        e_ref = Experiment(L_ref; signals = [:s1, :s2, :s3], states = states)
        G_noisy = [3 // 5 2 // 5 1 // 5; 2 // 5 3 // 5 4 // 5]
        e_proxy = garble(e_ref, G_noisy; signals = [:lo, :hi])
        pm = proxy_monitor_bound(e_proxy, e_ref, pt_basin)
        @test pm.is_garbling
        @test pm.deficiency > 0 // 1
        @test pm.within_state_range == largest_regret(pt_basin)
        @test pm.value_gap_bound == pm.within_state_range * pm.deficiency
        dp_basin = DecisionProblem(pt_basin, prior)
        evsi_gap = evsi(dp_basin, e_ref) - evsi(dp_basin, e_proxy)
        @test 0 // 1 <= evsi_gap <= pm.value_gap_bound
    end

    @testset "export_guardrail_certificate JSON & exact checks" begin
        txt = sprint(io -> export_guardrail_certificate(io, dp, [g1, g2]))
        cert = JSON.parse(txt)
        @test cert["schema"] == GUARDRAIL_CERTIFICATE_SCHEMA == "guardrail-certificate/1"
        @test cert["actions"] == ["coerced_high_yield", "guardrailed_adapt", "status_quo"]
        @test cert["guardrail_names"] == ["basin", "reactivity"]
        @test parse_rational(cert["naive_value"]) == 94 // 1
        @test rational_vector(cert["mixed_policy"]) == [2 // 5, 3 // 5, 0 // 1]
        @test parse_rational(cert["shadow_cost_mixed"]) == 42 // 5
        @test rational_vector(cert["dual_y"]) == [28 // 1, 0 // 1]

        # Error guards
        g_float = ChanceGuardrail(
            :basin, PayoffTable(actions, states, Float64.(pt_basin.Q)), 10.0, 0.8
        )
        @test_throws InexactCertificateError sprint(
            io -> export_guardrail_certificate(io, dp, [g_float])
        )
        g_exp = ChanceGuardrail(:basin, pt_basin, 10 // 1, 1 // 2; min_expected = 13 // 1)
        @test_throws ArgumentError sprint(
            io -> export_guardrail_certificate(io, dp, [g_exp])
        )
        g_imp = ChanceGuardrail(:impossible, pt_basin, 99 // 1, 1 // 2)
        @test_throws WitnessError sprint(
            io -> export_guardrail_certificate(io, dp, [g_imp])
        )

        # File export & optional live Lean round-trip
        mktempdir() do dir
            path = export_guardrail_certificate(joinpath(dir, "guardrail.json"), dp, [g1, g2])
            @test isfile(path)
            if get(ENV, "DECISIONANALYSIS_LEAN", "") == "1"
                proofs_dir = normpath(joinpath(@__DIR__, "..", "proofs"))
                cmd = Cmd(`lake exe check_certificate $path`; dir = proofs_dir)
                @test success(cmd)
            end
        end
    end

    @testset "Input validation errors" begin
        @test_throws ArgumentError ChanceGuardrail(:bad, pt_basin, NaN, 0.5)
        @test_throws ArgumentError ChanceGuardrail(:bad, pt_basin, 10, 1.5)
        @test_throws ArgumentError guardrail_audit(dp, ChanceGuardrail[])
        @test_throws ArgumentError guardrail_audit(dp, [g1, g1])
        @test_throws ArgumentError shadow_cost_curve(dp, [g1], Float64[])
        @test_throws ArgumentError shadow_cost_curve(dp, [g1], [1.2])
    end
end
