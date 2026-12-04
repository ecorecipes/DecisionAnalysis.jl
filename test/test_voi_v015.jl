using Test
using DecisionAnalysis
using JSON: JSON
using Random: Xoshiro
using HiGHS: HiGHS

@testset "v0.1.5: Conjunctive VOI, Guardrailed VOI, Multi-Frame VOI, JointStudyDesign & Certificates" begin
    @testset "joint_experiment exact Kronecker algebra" begin
        states = [:s00, :s01, :s10, :s11]
        e1 = Experiment([1 1 0 0; 0 0 1 1]; signals = [:x0, :x1], states, cost = 1 // 10)
        e2 = Experiment([1 0 1 0; 0 1 0 1]; signals = [:y0, :y1], states, cost = 1 // 5)
        ej = joint_experiment(e1, e2)
        @test eltype(ej) === Int
        @test signal_labels(ej) == [:x0__y0, :x0__y1, :x1__y0, :x1__y1]
        @test state_labels(ej) == states
        @test ej.cost == 3 // 10
        @test ej.likelihood == [1 0 0 0; 0 1 0 0; 0 0 1 0; 0 0 0 1]
        @test all(isone, sum(ej.likelihood; dims = 1))

        # Custom separator & cost override
        ej_sep = joint_experiment(e1, e2; cost = 1 // 4, signal_sep = ":")
        @test signal_labels(ej_sep) == [Symbol("x0:y0"), Symbol("x0:y1"), Symbol("x1:y0"), Symbol("x1:y1")]
        @test ej_sep.cost == 1 // 4

        # Vector form (1, 2, 3 experiments)
        e3 = Experiment(
            [4 // 5 1 // 5 3 // 5 2 // 5; 1 // 5 4 // 5 2 // 5 3 // 5];
            signals = [:lo, :hi], states, cost = 1 // 20
        )
        ej1 = joint_experiment([e3])
        @test ej1 == e3
        @test joint_experiment([e3]; cost = 1 // 2).cost == 1 // 2
        ej3 = joint_experiment([e1, e2, e3])
        @test eltype(ej3) <: Rational
        @test size(ej3.likelihood) == (8, 4)
        @test ej3.cost == 1 // 10 + 1 // 5 + 1 // 20
        @test all(isone, sum(ej3.likelihood; dims = 1))

        # Blackwell dominance: each component is a garbling of the joint experiment
        @test is_garbling(e1, ej)
        @test is_garbling(e2, ej)
        @test is_garbling(e3, ej3)

        # Unlabeled + labeled state inheritance and error guards
        e_unlab = Experiment([1 // 2 1 // 2 1 // 2 1 // 2; 1 // 2 1 // 2 1 // 2 1 // 2])
        @test state_labels(joint_experiment(e_unlab, e1)) == states
        @test state_labels(joint_experiment(e1, e_unlab)) == states
        e_bad_states = Experiment([1 0; 0 1]; states = [:a, :b])
        @test_throws InvalidExperimentError joint_experiment(e1, e_bad_states)
        e_perm = Experiment([1 1 0 0; 0 0 1 1]; states = reverse(states))
        @test_throws LabelMismatchError joint_experiment(e1, e_perm)
        @test_throws ArgumentError joint_experiment(Experiment[])

        # Overflow widening from Rational{Int} to Rational{BigInt}
        big_p = 999_999_937 # prime near 10^9
        eb1 = Experiment([1 // big_p (big_p - 1) // big_p; (big_p - 1) // big_p 1 // big_p])
        eb2 = Experiment([1 // (big_p - 2) (big_p - 3) // (big_p - 2); (big_p - 3) // (big_p - 2) 1 // (big_p - 2)])
        eb3 = joint_experiment([eb1, eb2, eb1])
        @test eltype(eb3) === Rational{BigInt}
        @test all(isone, sum(eb3.likelihood; dims = 1))
    end

    @testset "ConjunctiveVOIScreen and hidden conjunctive value (2-way and 3-way XOR)" begin
        # 2-way XOR: exact hidden conjunctive value
        states = [:s00, :s01, :s10, :s11]
        pt = PayoffTable([:even, :odd], states, [1 0 0 1; 0 1 1 0])
        p = DecisionProblem(pt, [1 // 4, 1 // 4, 1 // 4, 1 // 4])
        e1 = Experiment([1 1 0 0; 0 0 1 1]; signals = [:x0, :x1], states, cost = 1 // 10)
        e2 = Experiment([1 0 1 0; 0 1 0 1]; signals = [:y0, :y1], states, cost = 1 // 10)
        e_noise = Experiment(
            [1 // 2 1 // 2 1 // 2 1 // 2; 1 // 2 1 // 2 1 // 2 1 // 2];
            signals = [:n0, :n1], states, cost = 1 // 20
        )

        scr = conjunctive_voi_screen(p, [e1, e2, e_noise]; names = [:bit1, :bit2, :noise])
        @test scr isa ConjunctiveVOIScreen
        @test scr.names == [:bit1, :bit2, :noise]
        @test scr.evpi == 1 // 2
        @test scr.single_evsi == [0 // 1, 0 // 1, 0 // 1]
        @test scr.single_enbs == [-1 // 10, -1 // 10, -1 // 20]
        @test length(scr.pairs) == 3
        @test isempty(scr.triples)
        p12 = first(scr.pairs)
        @test p12.indices == (1, 2)
        @test p12.names == (:bit1, :bit2)
        @test p12.evsi == 1 // 2
        @test p12.enbs == 3 // 10
        @test p12.synergy == 1 // 2
        @test scr.superadditive_pairs == [(:bit1, :bit2)]
        @test scr.max_synergy == 1 // 2
        @test scr.hidden_conjunctive_value

        # 3-way XOR: singles and pairs all have EVSI = 0, triple has EVSI = 1/2
        states3 = [Symbol("s", b1, b2, b3) for b1 in 0:1 for b2 in 0:1 for b3 in 0:1]
        parity = [((b1 + b2 + b3) % 2) for b1 in 0:1 for b2 in 0:1 for b3 in 0:1]
        Q3 = [1 .- parity'; parity']
        p3 = DecisionProblem(PayoffTable([:even, :odd], states3, Q3), fill(1 // 8, 8))
        bits = [
            [b1 for b1 in 0:1 for b2 in 0:1 for b3 in 0:1],
            [b2 for b1 in 0:1 for b2 in 0:1 for b3 in 0:1],
            [b3 for b1 in 0:1 for b2 in 0:1 for b3 in 0:1],
        ]
        exps3 = [
            Experiment([Int(b == 0) for b in bv]' |> x -> vcat(x, 1 .- x); states = states3, cost = 1 // 16)
                for bv in bits
        ]
        scr2 = conjunctive_voi_screen(p3, exps3; max_order = 2)
        @test !scr2.hidden_conjunctive_value
        @test all(e -> iszero(e.evsi), scr2.pairs)
        scr3 = conjunctive_voi_screen(p3, exps3; names = [:b1, :b2, :b3], max_order = 3)
        @test scr3.hidden_conjunctive_value
        @test length(scr3.triples) == 1
        @test scr3.triples[1].evsi == 1 // 2
        @test scr3.triples[1].synergy == 1 // 2
        @test scr3.triples[1].enbs == 1 // 2 - 3 // 16

        # Subadditive (redundant) experiments
        p_red = DecisionProblem(PayoffTable([:a, :b], [:lo, :hi], [1 0; 0 1]), [1 // 2, 1 // 2])
        er1 = Experiment([1 0; 0 1]; states = [:lo, :hi], cost = 1 // 10)
        er2 = Experiment([1 0; 0 1]; states = [:lo, :hi], cost = 1 // 10)
        scr_red = conjunctive_voi_screen(p_red, [er1, er2])
        @test isempty(scr_red.superadditive_pairs)
        @test scr_red.pairs[1].synergy == -1 // 2
        @test !scr_red.hidden_conjunctive_value

        # Float64 path & error guards
        pf = DecisionProblem(PayoffTable([:even, :odd], states, Float64.(pt.Q)), fill(0.25, 4))
        e1f = Experiment(Float64.(e1.likelihood); states, cost = 0.1)
        e2f = Experiment(Float64.(e2.likelihood); states, cost = 0.1)
        scrf = conjunctive_voi_screen(pf, [e1f, e2f]; atol = 1.0e-12)
        @test scrf.hidden_conjunctive_value
        @test scrf.pairs[1].synergy ≈ 0.5 atol = 1.0e-12
        @test_throws ArgumentError conjunctive_voi_screen(p, Experiment[])
        @test_throws ArgumentError conjunctive_voi_screen(p, [e1]; max_order = 0)
        @test_throws ArgumentError conjunctive_voi_screen(p, [e1, e2]; names = [:a])
    end

    @testset "select_studies_under_budget exact branch-and-bound vs brute force" begin
        states = [:s00, :s01, :s10, :s11]
        pt = PayoffTable([:even, :odd], states, [1 0 0 1; 0 1 1 0])
        p = DecisionProblem(pt, [1 // 4, 1 // 4, 1 // 4, 1 // 4])
        e1 = Experiment([1 1 0 0; 0 0 1 1]; signals = [:x0, :x1], states, cost = 1 // 10)
        e2 = Experiment([1 0 1 0; 0 1 0 1]; signals = [:y0, :y1], states, cost = 1 // 10)
        e3 = Experiment(
            [4 // 5 1 // 5 1 // 5 4 // 5; 1 // 5 4 // 5 4 // 5 1 // 5];
            signals = [:p0, :p1], states, cost = 1 // 4
        )
        # On XOR: e1 and e2 individually have EVSI = 0, but together give EVSI = 1/2, ENBS = 3/10!
        # e3 alone gives EVSI = 3/10, ENBS = 1/20.
        res_exact = select_studies_under_budget(
            p, [e1, e2, e3], 1 // 4; names = [:bit1, :bit2, :direct], method = :exact
        )
        @test res_exact isa StudyPortfolioResult
        @test res_exact.selected_indices == [1, 2]
        @test res_exact.selected_names == [:bit1, :bit2]
        @test res_exact.joint_evsi == 1 // 2
        @test res_exact.total_cost == 1 // 5
        @test res_exact.joint_enbs == 3 // 10
        @test res_exact.additive_evsi_sum == 0 // 1
        @test res_exact.synergy == 1 // 2
        @test res_exact.joint_experiment !== nothing

        # Greedy misses {bit1, bit2} and picks only :direct (ENBS = 1/20 < 3/10)!
        res_greedy = select_studies_under_budget(
            p, [e1, e2, e3], 1 // 4; names = [:bit1, :bit2, :direct], method = :greedy
        )
        @test res_greedy.selected_names == [:direct]
        @test res_greedy.joint_enbs < res_exact.joint_enbs

        # Tight budget where nothing gives positive ENBS -> empty portfolio
        res_tight = select_studies_under_budget(p, [e1, e2, e3], 1 // 10)
        @test isempty(res_tight.selected_indices)
        @test res_tight.joint_experiment === nothing
        @test res_tight.joint_enbs == 0 // 1
        @test res_tight.total_cost == 0 // 1

        # Brute-force 2^5 exact oracle comparison on random rational & Float64 problems
        rng = Xoshiro(2026)
        p_rand = DecisionProblem(
            PayoffTable([:a1, :a2, :a3], [:s1, :s2, :s3], [10 // 1 0 4; 3 8 2; 0 5 11]),
            [1 // 2, 1 // 4, 1 // 4]
        )
        exps_rat = [
            Experiment(
                random_experiment(rng, 2, 3; T = Rational{Int}).likelihood;
                states = [:s1, :s2, :s3], cost = (k // 4)
            ) for k in 1:5
        ]
        for B in (0 // 1, 1 // 2, 1 // 1, 2 // 1, 5 // 1)
            sol = select_studies_under_budget(p_rand, exps_rat, B; method = :exact)
            # Exhaustive oracle over all 2^5 subsets
            best_enbs = 0 // 1
            for mask in 1:((1 << 5) - 1)
                idx = [i for i in 1:5 if ((mask >> (i - 1)) & 1) == 1]
                c = sum(exps_rat[i].cost for i in idx)
                c <= B || continue
                en = evsi(p_rand, joint_experiment(exps_rat[idx])) - c
                en > best_enbs && (best_enbs = en)
            end
            @test sol.joint_enbs == best_enbs
            @test sol.total_cost <= B
        end

        # Float64 portfolio check
        p_rf = DecisionProblem(
            PayoffTable([:a1, :a2, :a3], [:s1, :s2, :s3], Float64.(p_rand.payoff.Q)),
            [0.5, 0.25, 0.25]
        )
        exps_f = [
            Experiment(Float64.(e.likelihood); states = [:s1, :s2, :s3], cost = Float64(e.cost))
                for e in exps_rat
        ]
        sol_f = select_studies_under_budget(p_rf, exps_f, 2.0)
        sol_r = select_studies_under_budget(p_rand, exps_rat, 2 // 1)
        @test sol_f.joint_enbs ≈ Float64(sol_r.joint_enbs) atol = 1.0e-10

        # Error checks
        e_neg = Experiment([1 0; 0 1]; states = [:lo, :hi], cost = -1)
        @test_throws ArgumentError select_studies_under_budget(
            DecisionProblem(PayoffTable([:a, :b], [:lo, :hi], [1 0; 0 1]), [1 // 2, 1 // 2]),
            [e_neg], 1
        )
        @test_throws ArgumentError select_studies_under_budget(p, [e1], -1)
        @test_throws ArgumentError select_studies_under_budget(p, [e1], 1; method = :invalid)
    end

    @testset "Guardrailed VOI (exact rational, hard vs interior chance, pooling-loss witness)" begin
        actions = [:coerced_high_yield, :guardrailed_adapt, :status_quo]
        states = [:mild, :moderate, :severe]
        prior = FiniteBelief(states, [1 // 2, 1 // 4, 1 // 4])
        pt_obs = PayoffTable(
            actions, states,
            [
                100 // 1 92 // 1 84 // 1;
                80 // 1 80 // 1 80 // 1;
                50 // 1 50 // 1 50 // 1
            ]
        )
        pt_basin = PayoffTable(
            actions, states,
            [
                12 // 1 4 // 1 2 // 1;
                15 // 1 14 // 1 12 // 1;
                11 // 1 11 // 1 9 // 1
            ]
        )
        dp = DecisionProblem(pt_obs, prior; baseline = :status_quo)

        # Interior chance guardrail c = 4/5: hand-verified exact rationals
        g_int = ChanceGuardrail(:basin, pt_basin, 10 // 1, 4 // 5)
        @test guardrailed_value(dp, [g_int]; mixed = true) == 428 // 5
        @test guardrailed_value(dp, [g_int]; mixed = false) == 80 // 1
        @test guardrailed_evpi(dp, [g_int]; mixed = true) == 26 // 5
        @test guardrailed_evpi(dp, [g_int]; mixed = false) == 10 // 1

        # Sure (c = 1) guardrail: 0 <= guardrailed_evsi <= guardrailed_evppi <= guardrailed_evpi
        g_sure = ChanceGuardrail(:basin, pt_basin, 10 // 1, 1 // 1)
        @test guardrailed_value(dp, [g_sure]; mixed = true) == 80 // 1
        @test guardrailed_value(dp, [g_sure]; mixed = false) == 80 // 1
        gevpi_m = guardrailed_evpi(dp, [g_sure]; mixed = true)
        gevpi_p = guardrailed_evpi(dp, [g_sure]; mixed = false)
        @test gevpi_m == 10 // 1
        @test gevpi_p == 10 // 1
        @test gevpi_m isa Rational{BigInt}

        # Partition EVPPI properties
        @test guardrailed_evppi(dp, [:all, :all, :all], [g_sure]) == 0 // 1
        @test guardrailed_evppi(dp, [:s1, :s2, :s3], [g_sure]) == gevpi_m
        gevppi_mild = guardrailed_evppi(dp, [:mild, :not_mild, :not_mild], [g_sure])
        @test gevppi_mild == 10 // 1 # learning mild vs non-mild unlocks all guardrailed VOI
        gevppi_sev = guardrailed_evppi(dp, [:not_sev, :not_sev, :sev], [g_sure])
        @test 0 // 1 <= gevppi_sev <= gevpi_m

        # Experiment EVSI & ENBS properties
        e_id = Experiment([1 0 0; 0 1 0; 0 0 1]; states, cost = 2 // 1)
        e_const = Experiment([1 1 1]; states, cost = 1 // 1)
        e_noisy = Experiment(
            [4 // 5 1 // 5 0; 1 // 5 3 // 5 1 // 5; 0 1 // 5 4 // 5];
            signals = [:low_risk, :mid_risk, :high_risk], states, cost = 3 // 2
        )
        @test guardrailed_evsi(dp, e_id, [g_sure]) == gevpi_m
        @test guardrailed_evsi(dp, e_const, [g_sure]) == 0 // 1
        gevsi_noisy = guardrailed_evsi(dp, e_noisy, [g_sure])
        @test 0 // 1 <= gevsi_noisy <= gevpi_m
        @test guardrailed_enbs(dp, e_noisy, [g_sure]) == gevsi_noisy - 3 // 2
        @test guardrailed_enbs(dp, e_noisy, [g_sure]; population = 10) ==
            10 * gevsi_noisy - 3 // 2

        # Sharpness witness matching Lean `expost_guardrailed_evpi_neg_witness`:
        # c = 1/2 posterior-wise guardrailed_evpi = -5/2 < 0 (never clamped!)
        pt_pool_u = PayoffTable([:risky, :safe], [:s0, :s1], [10 // 1 10 // 1; 0 // 1 0 // 1])
        pt_pool_r = PayoffTable([:risky, :safe], [:s0, :s1], [1 // 1 0 // 1; 1 // 1 1 // 1])
        dp_pool = DecisionProblem(pt_pool_u, [1 // 2, 1 // 2])
        g_pool = ChanceGuardrail(:resil, pt_pool_r, 1 // 1, 1 // 2)
        @test guardrailed_value(dp_pool, [g_pool]; mixed = true) == 10 // 1
        @test guardrailed_evpi(dp_pool, [g_pool]; mixed = true) == -5 // 2
        @test guardrailed_evpi(dp_pool, [g_pool]; mixed = false) == -5 // 1

        # Zero-probability state is skipped even if infeasible
        pt_z_r = PayoffTable([:risky, :safe], [:s0, :s1], [1 // 1 0 // 1; 1 // 1 0 // 1])
        dp_zero = DecisionProblem(pt_pool_u, [1 // 1, 0 // 1])
        g_zero = ChanceGuardrail(:resil, pt_z_r, 1 // 1, 1 // 1)
        @test guardrailed_evpi(dp_zero, [g_zero]) == 0 // 1

        # Infeasible prior or infeasible positive-probability state throws NoFeasibleActionError
        dp_both = DecisionProblem(pt_pool_u, [1 // 2, 1 // 2])
        @test_throws NoFeasibleActionError guardrailed_value(dp_both, [g_zero])
        g_state_imp = ChanceGuardrail(:resil, pt_z_r, 1 // 1, 1 // 2)
        @test guardrailed_value(dp_both, [g_state_imp]) == 10 // 1
        @test_throws NoFeasibleActionError guardrailed_evpi(dp_both, [g_state_imp])

        # HiGHS floating-point optimizer agrees with exact simplex on Float64 inputs
        dp_f = DecisionProblem(
            PayoffTable(actions, states, Float64.(pt_obs.Q)),
            FiniteBelief(states, [0.5, 0.25, 0.25]); baseline = :status_quo
        )
        g_int_f = ChanceGuardrail(
            :basin, PayoffTable(actions, states, Float64.(pt_basin.Q)), 10.0, 0.8
        )
        @test guardrailed_value(dp_f, [g_int_f]; optimizer = HiGHS.Optimizer) ≈
            Float64(428 // 5) atol = 1.0e-8
        @test guardrailed_evpi(dp_f, [g_int_f]; optimizer = HiGHS.Optimizer) ≈
            Float64(26 // 5) atol = 1.0e-8
    end

    @testset "ValueFrameVOIReport and value_frame_voi" begin
        actions = [:wait, :treat]
        states = [:low, :high]
        bel = FiniteBelief(states, [3 // 5, 2 // 5])
        pt_health = PayoffTable(actions, states, [0 -100; -30 -30])
        pt_budget = PayoffTable(actions, states, [0 -60; -25 -25])
        pt_alt = PayoffTable(actions, states, [10 -10; -30 -30])

        e_good = Experiment([9 // 10 1 // 10; 1 // 10 9 // 10]; states, cost = 2 // 1)
        e_pricey = Experiment([4 // 5 1 // 5; 1 // 5 4 // 5]; states, cost = 10 // 1)

        # Two frames that agree on :treat and where e_good has positive ENBS in both
        rep = value_frame_voi(
            (; health = pt_health, budget = pt_budget), bel;
            experiments = (; good = e_good, pricey = e_pricey),
            baseline = :wait
        )
        @test rep isa ValueFrameVOIReport
        @test rep.frames == [:health, :budget]
        @test rep.optimal_actions == [:treat, :wait]
        @test !rep.all_frames_agree
        @test isempty(rep.frame_robust_actions)
        @test rep.evpi == [18 // 1, 14 // 1]
        @test eltype(rep.evpi) <: Rational
        @test rep.experiments == [:good, :pricey]
        @test :good in rep.always_positive_evsi
        @test :good in rep.always_positive_enbs
        @test !(:pricey in rep.always_positive_enbs)

        # Dict input with frame agreement & no experiments
        rep_agree = value_frame_voi(
            Dict(:f1 => pt_budget, :f2 => pt_alt), [3 // 5, 2 // 5]
        )
        @test rep_agree.all_frames_agree
        @test rep_agree.frame_robust_actions == [:wait]
        @test isempty(rep_agree.experiments)
        @test size(rep_agree.evsi) == (2, 0)

        # Vector of experiments input
        rep_vec = value_frame_voi((; health = pt_health), bel; experiments = [e_good])
        @test rep_vec.experiments == [:e1]
        @test rep_vec.always_positive_enbs == [:e1]
    end

    @testset "Multi-parameter continuous EVPPI & JointStudyDesign conjunctive EVSI" begin
        rng = Xoshiro(42)
        n = 600
        p1 = randn(rng, n)
        p2 = randn(rng, n)
        p3 = randn(rng, n)
        # Pure multiplicative interaction payoff: E[p1*p2 | p1] = 0, E[p1*p2 | p2] = 0!
        Q = zeros(Float64, 2, n)
        for i in 1:n
            Q[1, i] = 0.0
            Q[2, i] = p1[i] * p2[i] + 0.1 * p3[i]
        end
        belief = SampleBelief((; p1, p2, p3))
        prob = DecisionProblem(PayoffTable([:hold, :act], belief.states, Q), belief)

        # Multi-parameter EVPPI with vector [:p1, :p2] across all 3 requested regressors
        e_sp_add = evppi(prob, [:p1, :p2], SplineRegression())
        e_sp_int = evppi(prob, [:p1, :p2], SplineRegression(; interactions = true))
        e_gp = evppi(prob, [:p1, :p2], GaussianProcessRegression(; max_points = 250, hyper_points = 150, seed = 1))
        e_mars2 = evppi(prob, [:p1, :p2], MARSRegression(; degree = 2))
        e_p1 = evppi(prob, :p1, SplineRegression())
        e_p2 = evppi(prob, :p2, SplineRegression())

        @test e_sp_add isa VOIEstimate
        @test e_sp_int.details.focal == [:p1, :p2]
        @test e_gp.details.focal == [:p1, :p2]
        @test e_mars2.details.focal == [:p1, :p2]
        # True EVPPI of (p1, p2) is E[max(0, p1*p2)] = (1/2) * E[|N1*N2|] = (1/2) * (2/π) = 1/π ≈ 0.3183
        @test e_p1.value < 0.05
        @test e_p2.value < 0.05
        @test e_sp_int.value > 0.22
        @test e_gp.value > 0.22
        @test e_mars2.value > 0.22

        # JointStudyDesign: simulate_study, study_loglikelihood, study_posterior, IS & SummaryStatistics
        d1 = NormalStudy(:p1; n = 25, sd = 1.0)
        d2 = NormalStudy(:p2; n = 25, sd = 1.0)
        dj = JointStudyDesign(d1, d2; cost = 0.05)
        @test dj.d1 === d1 && dj.d2 === d2 && dj.cost == 0.05
        @test JointStudyDesign(d1, d2).cost == 0
        @test JointStudyDesign(dj, NormalStudy(:p3; n = 10, sd = 1.0)).cost == 0.05

        θ0 = (; p1 = 0.7, p2 = -0.4, p3 = 0.2)
        dat = simulate_study(Xoshiro(7), dj, θ0)
        @test haskey(dat, :s1_xbar) && haskey(dat, :s2_xbar)
        @test study_loglikelihood(dj, dat, θ0) ≈
            study_loglikelihood(d1, (; xbar = dat.s1_xbar), θ0) +
            study_loglikelihood(d2, (; xbar = dat.s2_xbar), θ0) atol = 1.0e-12

        post = study_posterior(
            Xoshiro(9), dj, dat,
            (; d1 = (; mean = 0.0, sd = 1.0), d2 = (; mean = 0.0, sd = 1.0));
            draws = 100
        )
        @test haskey(post, :p1) && haskey(post, :p2) && length(post.p1) == 100

        # Conjunctive EVSI via ImportanceSampling: single assays ≈ 0, joint assay >> 0
        is_1 = ImportanceSampling(prob, d1; seed = 11, datasets = 200)
        is_2 = ImportanceSampling(prob, d2; seed = 12, datasets = 200)
        is_j = ImportanceSampling(prob, dj; seed = 13, datasets = 200)
        evsi_is_1 = evsi(prob, is_1; seed = 11)
        evsi_is_2 = evsi(prob, is_2; seed = 12)
        evsi_is_j = evsi(prob, is_j; seed = 13)
        @test evsi_is_1.value < 0.08
        @test evsi_is_2.value < 0.08
        @test evsi_is_j.value > 0.2

        # Conjunctive EVSI via SummaryStatistics with interaction spline
        ss_j = SummaryStatistics(
            prob, dj; seed = 14, regression = SplineRegression(; interactions = true)
        )
        evsi_ss_j = evsi(prob, ss_j; seed = 14)
        @test evsi_ss_j.value > 0.2
    end

    @testset "voi-certificate/1 and robust-voi-certificate/1 exact export & Lean round-trip" begin
        # 1. Full voi-certificate/1 with EVPPI, EVSI/ENBS, and XOR superadditivity witness
        states = [:s00, :s01, :s10, :s11]
        pt = PayoffTable([:even, :odd], states, [1 0 0 1; 0 1 1 0])
        p_xor = DecisionProblem(pt, [1 // 4, 1 // 4, 1 // 4, 1 // 4])
        e1 = Experiment([1 1 0 0; 0 0 1 1]; signals = [:x0, :x1], states, cost = 1 // 10)
        e2 = Experiment([1 0 1 0; 0 1 0 1]; signals = [:y0, :y1], states, cost = 1 // 10)
        e_diag = Experiment(
            [4 // 5 1 // 5 1 // 5 4 // 5; 1 // 5 4 // 5 4 // 5 1 // 5];
            signals = [:even_sig, :odd_sig], states, cost = 1 // 10
        )

        txt_voi = sprint(
            io -> export_voi_certificate(
                io, p_xor;
                partition = [:g0, :g0, :g1, :g1],
                experiment = e_diag,
                joint_experiments = (e1, e2)
            )
        )
        cvoi = JSON.parse(txt_voi)
        @test cvoi["schema"] == VOI_CERTIFICATE_SCHEMA == "voi-certificate/1"
        @test parse_rational(cvoi["act_now_value"]) == 1 // 2
        @test parse_rational(cvoi["evpi"]) == 1 // 2
        @test cvoi["partition"] == [0, 0, 1, 1]
        @test parse_rational(cvoi["evppi"]) == 0 // 1
        @test parse_rational(cvoi["evsi"]) == 3 // 10
        @test parse_rational(cvoi["enbs"]) == 1 // 5
        @test parse_rational(cvoi["joint_evsi_1"]) == 0 // 1
        @test parse_rational(cvoi["joint_evsi_2"]) == 0 // 1
        @test parse_rational(cvoi["joint_evsi"]) == 1 // 2
        @test parse_rational(cvoi["joint_synergy"]) == 1 // 2
        @test cvoi["superadditive"] == true

        # Minimal EVPI-only voi-certificate/1
        txt_min = sprint(export_voi_certificate, p_xor)
        cmin = JSON.parse(txt_min)
        @test cmin["schema"] == "voi-certificate/1"
        @test !haskey(cmin, "partition") && !haskey(cmin, "likelihood") &&
            !haskey(cmin, "joint_likelihood_1")

        # 2. robust-voi-certificate/1 on interior-optimum credal set
        pt_guess = PayoffTable([:guess0, :guess1], [:s0, :s1], [1 // 1 0 // 1; 0 // 1 1 // 1])
        cred = CredalSet([:s0, :s1], [[1 // 1, 0 // 1], [0 // 1, 1 // 1]])
        p_cred = DecisionProblem(pt_guess, cred)
        txt_rob = sprint(export_robust_voi_certificate, p_cred)
        crob = JSON.parse(txt_rob)
        @test crob["schema"] == ROBUST_VOI_CERTIFICATE_SCHEMA == "robust-voi-certificate/1"
        @test rational_vector(crob["members"]) == [0 // 1, 0 // 1]
        @test parse_rational(crob["lower"]) == 0 // 1
        @test crob["lower_generator"] in (0, 1)
        @test parse_rational(crob["upper"]) == 1 // 2
        @test rational_vector(crob["upper_weights"]) == [1 // 2, 1 // 2]
        @test rational_vector(crob["upper_prior"]) == [1 // 2, 1 // 2]
        @test rational_vector(crob["dual_action_weights"]) == [1 // 2, 1 // 2]

        # 3-generator credal set
        pt3 = PayoffTable(
            [:wait, :act, :hedge], [:lo, :mid, :hi],
            [0 // 1 -20 // 1 -100 // 1; -30 // 1 -30 // 1 -30 // 1; -10 // 1 -15 // 1 -60 // 1]
        )
        cred3 = CredalSet(
            [:lo, :mid, :hi],
            [[3 // 5, 1 // 5, 1 // 5], [1 // 5, 1 // 5, 3 // 5], [1 // 5, 3 // 5, 1 // 5]]
        )
        p_cred3 = DecisionProblem(pt3, cred3)
        rv3 = robust_evpi(p_cred3)
        txt_rob3 = sprint(export_robust_voi_certificate, p_cred3)
        crob3 = JSON.parse(txt_rob3)
        @test parse_rational(crob3["lower"]) == rv3.lower
        @test parse_rational(crob3["upper"]) == rv3.upper
        @test rational_vector(crob3["upper_prior"]) == rv3.upper_prior

        # Error checks
        p_float = DecisionProblem(PayoffTable([1.0 0.0; 0.0 1.0]), [0.5, 0.5])
        @test_throws InexactCertificateError sprint(export_voi_certificate, p_float)
        @test_throws InexactCertificateError sprint(
            export_robust_voi_certificate,
            DecisionProblem(PayoffTable([1.0 0.0; 0.0 1.0]), CredalSet([:s1, :s2], [[1.0, 0.0], [0.0, 1.0]]))
        )

        # Live Lean round-trip when DECISIONANALYSIS_LEAN=1
        mktempdir() do dir
            f_voi = export_voi_certificate(
                joinpath(dir, "voi.json"), p_xor;
                partition = [:g0, :g0, :g1, :g1],
                experiment = e_diag,
                joint_experiments = (e1, e2)
            )
            f_rob = export_robust_voi_certificate(joinpath(dir, "rob.json"), p_cred)
            f_rob3 = export_robust_voi_certificate(joinpath(dir, "rob3.json"), p_cred3)
            @test isfile(f_voi) && isfile(f_rob) && isfile(f_rob3)
            if get(ENV, "DECISIONANALYSIS_LEAN", "") == "1"
                proofs_dir = normpath(joinpath(@__DIR__, "..", "proofs"))
                check(path) = success(Cmd(`lake exe check_certificate $path`; dir = proofs_dir))
                @test check(f_voi)
                @test check(f_rob)
                @test check(f_rob3)
                # Tampered negative controls must be rejected
                bad_voi = joinpath(dir, "bad_voi.json")
                write(bad_voi, replace(read(f_voi, String), "\"joint_synergy\": \"1/2\"" => "\"joint_synergy\": \"1/3\""))
                @test !check(bad_voi)
                bad_rob = joinpath(dir, "bad_rob.json")
                write(bad_rob, replace(read(f_rob, String), "\"upper\": \"1/2\"" => "\"upper\": \"1/3\""))
                @test !check(bad_rob)
            end
        end
    end
end
