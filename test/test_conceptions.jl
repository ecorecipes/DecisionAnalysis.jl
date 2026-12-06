using Test
using DecisionAnalysis
using JSON: JSON
using HiGHS: HiGHS
using CDDLib: CDDLib

@testset "v0.1.6: Conception Sets & Dual Epistemic–Normative Decision Analysis" begin
    @testset "ConceptionSet constructors, indexing, promotion, and validation" begin
        actions = [:protect, :restore, :intensify]
        states = [:dry, :wet]
        q_int = PayoffTable(actions, states, [5 8; 6 6; 9 1])
        q_rat = PayoffTable(actions, states, [10 // 1 9 // 1; 7 // 1 8 // 1; 2 // 1 3 // 1])
        q_flt = PayoffTable(actions, states, [1.5 2.0; 1.8 1.7; 0.5 0.9])

        # NamedTuple constructor with exact promotion Int + Rational -> Rational{Int}
        cs = ConceptionSet(
            (; yield = q_int, diversity = q_rat);
            layers = (; yield = :substantive, diversity = :representational),
            metadata = (; yield = (; unit = "t/ha"), diversity = (; unit = "Hill_q1"))
        )
        @test cs isa ConceptionSet{Rational{Int}}
        @test eltype(cs) === Rational{Int}
        @test length(cs) == 2
        @test keys(cs) == [:yield, :diversity]
        @test haskey(cs, :yield) && haskey(cs, "diversity") && !haskey(cs, :missing)
        @test action_labels(cs) == actions
        @test state_labels(cs) == states
        @test cs.layers == [:substantive, :representational]
        @test cs.metadata == [(; unit = "t/ha"), (; unit = "Hill_q1")]
        @test cs[1].Q == Rational{Int}.(q_int.Q)
        @test cs[:diversity] == q_rat
        @test cs["yield"] == cs[1]
        @test_throws KeyError cs[:unknown]

        # Vector of Pairs and Dict constructors, float promotion
        cs_pairs = ConceptionSet([:yield => q_int, :shannon => q_flt]; layers = :representational)
        @test cs_pairs isa ConceptionSet{Float64}
        @test cs_pairs.layers == [:representational, :representational]
        @test cs_pairs.metadata == [NamedTuple(), NamedTuple()]

        cs_dict = ConceptionSet(Dict(:a => q_int, :b => q_rat))
        @test length(cs_dict) == 2
        @test cs_dict isa ConceptionSet{Rational{Int}}
        @test cs_dict.layers == [:substantive, :substantive]

        # Equality and hash
        cs_copy = ConceptionSet(
            [:yield, :diversity], [q_int, q_rat];
            layers = [:substantive, :representational],
            metadata = [(; unit = "t/ha"), (; unit = "Hill_q1")]
        )
        @test cs == cs_copy
        @test hash(cs) == hash(cs_copy)

        # Validation errors
        @test_throws ArgumentError ConceptionSet(Pair{Symbol, PayoffTable}[])
        @test_throws ArgumentError ConceptionSet([:a => q_int, :a => q_rat])
        @test_throws ArgumentError ConceptionSet((; a = q_int); layers = :invalid)
        @test_throws ArgumentError ConceptionSet((; a = q_int); layers = (; b = :substantive))
        @test_throws ArgumentError ConceptionSet((; a = q_int); metadata = (; b = (; x = 1)))
        q_bad_actions = PayoffTable([:x, :y, :z], states, [1 2; 3 4; 5 6])
        @test_throws LabelMismatchError ConceptionSet((; a = q_int, b = q_bad_actions))
        q_bad_states = PayoffTable(actions, [:s1, :s2], [1 2; 3 4; 5 6])
        @test_throws LabelMismatchError ConceptionSet((; a = q_int, b = q_bad_states))
    end

    @testset "ConceptionAdmissible and conception_admissibility_model (dual of EAdmissible)" begin
        actions = [:a1, :a2, :compromise, :mixed_dom, :strictly_dom]
        states = [:s1, :s2]
        bel = FiniteBelief(states, [1 // 2, 1 // 2])
        # Expected utilities under uniform prior:
        # c1: [10, 0, 6, 4, -1]
        # c2: [0, 10, 6, 4, -1]
        # - :a1 wins c1; :a2 wins c2
        # - :compromise wins neither generator, yet is optimal at w = [1//2, 1//2] (EU = 6 >= 5)!
        # - :mixed_dom is maximal (not beaten by any single pure action in both c1 and c2),
        #   yet is strictly beaten by 1/2 :a1 + 1/2 :a2 (EU = 5 > 4 in every w)!
        # - :strictly_dom is strictly beaten by :compromise in both c1 and c2.
        q1 = PayoffTable(actions, states, [12 // 1 8 // 1; 0 0; 6 6; 4 4; -1 -1])
        q2 = PayoffTable(actions, states, [0 // 1 0 // 1; 14 6; 6 6; 4 4; -1 -1])
        cs = ConceptionSet((; richness = q1, faith_pd = q2))

        res = decide(cs, bel, ConceptionAdmissible())
        @test res isa DecisionResult
        @test res.chosen == [:a1, :a2, :compromise]
        @test res.scores === nothing
        @test res.details.exact[:compromise]
        @test res.details.exact[:mixed_dom]
        @test haskey(res.details.dominated_by, :strictly_dom)
        @test haskey(res.details.dominated_by, :mixed_dom)
        w_comp = res.details.weights[:compromise]
        @test eltype(w_comp) === Rational{BigInt}
        @test all(>=(0), w_comp) && sum(w_comp) == 1
        E = res.details.expected_utilities
        eu_comp = E * w_comp
        @test eu_comp[3] == maximum(eu_comp)

        # Pure-maximal yet NOT conception-admissible: `:hedge` ([4, 4]) is beaten by no single
        # action across both conceptions, yet is strictly dominated by 1/2 :a1 + 1/2 :a2 ([5, 5])
        cs_hedge = ConceptionSet(
            (;
                c1 = PayoffTable([:a1, :a2, :hedge], states, [12 // 1 8 // 1; 0 0; 4 4]),
                c2 = PayoffTable([:a1, :a2, :hedge], states, [0 // 1 0 // 1; 14 6; 4 4]),
            )
        )
        res_hedge = decide(cs_hedge, bel, ConceptionAdmissible())
        @test res_hedge.chosen == [:a1, :a2]
        @test !haskey(res_hedge.details.dominated_by, :hedge)
        @test res_hedge.details.exact[:hedge]
        res_hedge_hi = decide(
            cs_hedge, bel, ConceptionAdmissible(); optimizer = HiGHS.Optimizer
        )
        @test res_hedge_hi.chosen == [:a1, :a2]
        @test res_hedge_hi.details.exact[:hedge]

        # Model inspection and 3 solver routes (exact simplex, CDDLib, HiGHS)
        prog = conception_admissibility_model(cs, bel, :compromise)
        @test prog isa DecisionProgram
        @test prog.name === :conception_admissibility
        @test prog.model isa DecisionAnalysis.JuMP.GenericModel{Rational{BigInt}}
        @test length(prog.variables.w) == 2
        @test length(prog.constraints.optimal) == 5

        sol_int = solve_program(prog)
        sol_cdd = solve_program(prog; optimizer = CDDLib.Optimizer{Rational{BigInt}})
        sol_hi = solve_program(prog; optimizer = HiGHS.Optimizer)
        @test sol_int.status === :optimal && sol_int.objective == 0 // 1 && sol_int.exact
        @test sol_cdd.status === :optimal && sol_cdd.objective == 0 // 1 && sol_cdd.exact
        @test sol_hi.status === :optimal && sol_hi.objective == 0 // 1 && sol_hi.exact

        res_hi = decide(cs, bel, ConceptionAdmissible(); optimizer = HiGHS.Optimizer)
        res_cdd = decide(
            cs, bel, ConceptionAdmissible(); optimizer = CDDLib.Optimizer{Rational{BigInt}}
        )
        @test res_hi.chosen == [:a1, :a2, :compromise]
        @test res_cdd.chosen == [:a1, :a2, :compromise]
        @test res_hi.details.exact[:compromise]
        @test res_hi.details.exact[:mixed_dom]

        # Scale invariance across :none vs :range (e.g. Faith PD scaled by 1000)
        cs_scaled = ConceptionSet((; richness = q1, faith_pd = 1000 * q2))
        res_none = decide(cs_scaled, bel, ConceptionAdmissible(); normalize = :none)
        res_range = decide(cs_scaled, bel, ConceptionAdmissible(); normalize = :range)
        @test res_none.chosen == [:a1, :a2, :compromise]
        @test res_range.chosen == [:a1, :a2, :compromise]
        w_r = res_range.details.weights[:compromise]
        E_r = res_range.details.expected_utilities
        @test all(>=(0), w_r) && sum(w_r) == 1 && (E_r * w_r)[3] == maximum(E_r * w_r)

        # Unique interior-tie weight vector: under :range, 1000x unit change still gives [1//2, 1//2]
        q_t1 = PayoffTable([:a1, :a2, :mid], states, [10 // 1 10 // 1; 0 0; 5 5])
        q_t2 = PayoffTable([:a1, :a2, :mid], states, [0 // 1 0 // 1; 10000 10000; 5000 5000])
        res_tie_r = decide(
            ConceptionSet((; c1 = q_t1, c2 = q_t2)), bel,
            ConceptionAdmissible(); normalize = :range
        )
        @test res_tie_r.details.weights[:mid] == [1 // 2, 1 // 2]

        # Optimizer keyword passed to conception_admissibility_model
        prog_cdd = conception_admissibility_model(
            cs, bel, :compromise; optimizer = CDDLib.Optimizer{Rational{BigInt}}
        )
        @test solve_program(prog_cdd).objective == 0 // 1

        # Error guards
        @test_throws ArgumentError conception_admissibility_model(cs, bel, :nope)
        @test_throws ArgumentError conception_admissibility_model(cs, bel, :a1; normalize = :bad)
        @test_throws BeliefFormError decide(
            cs, CredalSet(states, [[1 // 2, 1 // 2], [1 // 4, 3 // 4]]),
            ConceptionAdmissible()
        )
        @test_throws BeliefFormError decide(cs, ScenarioSet(states), ConceptionAdmissible())
    end

    @testset "ConceptionMinimaxRegret across incommensurable units" begin
        actions = [:a1, :a2, :balanced]
        states = [:low, :high]
        bel = [1 // 2, 1 // 2]
        # Incommensurable units:
        # shannon_bits: EU = [3, 1, 5//2] -> range = 2; range-norm regret = [0, 1, 1//4]
        # ne_effective: EU = [100, 5100, 3100] -> range = 5000; range-norm regret = [1, 0, 2//5]
        q_bits = PayoffTable(actions, states, [3 // 1 3 // 1; 1 // 1 1 // 1; 5 // 2 5 // 2])
        q_ne = PayoffTable(actions, states, [100 // 1 100 // 1; 5100 // 1 5100 // 1; 3100 // 1 3100 // 1])
        cs = ConceptionSet((; shannon_bits = q_bits, ne_effective = q_ne))

        # Unnormalised (:none): huge N_e scale swamps bits -> chooses :a2 (regret 2 vs 2000 vs 5000)
        r_none = decide(cs, bel, ConceptionMinimaxRegret(; normalize = :none))
        @test r_none.chosen == [:a2]
        @test r_none.scores == [5000 // 1, 2 // 1, 2000 // 1]
        @test r_none.sense === :min
        @test r_none.details.menu_dependent

        # Range-normalised (:range, default): balanced wins with exact 2//5 vs 1, 1
        r_range = decide(cs, bel, ConceptionMinimaxRegret())
        @test r_range.chosen == [:balanced]
        @test r_range.scores == [1 // 1, 1 // 1, 2 // 5]
        @test eltype(r_range.scores) <: Rational
        @test r_range.details.worst_conception == [:ne_effective, :shannon_bits, :ne_effective]

        # Positive affine rescaling invariance of :range
        q_bits_rescaled = PayoffTable(actions, states, 17 .* q_bits.Q .+ 42)
        cs_rescaled = ConceptionSet((; shannon_bits = q_bits_rescaled, ne_effective = q_ne))
        r_range2 = decide(cs_rescaled, bel, ConceptionMinimaxRegret(:range))
        @test r_range2.scores == r_range.scores
        @test r_range2.chosen == r_range.chosen

        # Relative normalisation (:relative)
        r_rel = decide(cs, bel, ConceptionMinimaxRegret(; normalize = :relative))
        # bits best = 3: rel regrets [0, 2//3, 1//6]
        # ne best = 5100: rel regrets [5000//5100, 0, 2000//5100] = [50//51, 0, 20//51]
        @test r_rel.scores == [50 // 51, 2 // 3, 20 // 51]
        @test r_rel.chosen == [:balanced]

        # Zero-best error on :relative
        q_zero = PayoffTable([:a1, :a2], [:s1], [0 // 1; -5 // 1;;])
        @test_throws ArgumentError decide(
            ConceptionSet((; z = q_zero)), [1 // 1],
            ConceptionMinimaxRegret(; normalize = :relative)
        )
        @test_throws ArgumentError ConceptionMinimaxRegret(:invalid)
    end

    @testset "ConceptionAudit and all four contestation regimes" begin
        actions = [:protect, :harvest]
        states = [:dry, :wet]
        bel = FiniteBelief(states, [3 // 5, 2 // 5])
        e_perf = Experiment([1 0; 0 1]; signals = [:obs_dry, :obs_wet], states, cost = 1 // 2)

        # 1. :consensus_now (statewise dominance across every conception)
        cs_now = ConceptionSet(
            (;
                c1 = PayoffTable(actions, states, [10 10; 2 2]),
                c2 = PayoffTable(actions, states, [8 9; 4 5]),
            )
        )
        a_now = conception_audit(cs_now, bel; experiments = (; perf = e_perf))
        @test a_now isa ConceptionAudit
        @test a_now.contestation_regime === :consensus_now
        @test a_now.unanimous_actions == [:protect]
        @test a_now.admissible_actions == [:protect]
        @test a_now.minimax_regret_actions == [:protect]
        @test a_now.post_info_consensus_prob == 1 // 1
        @test a_now.residual_normative_conflict == 0 // 1
        @test a_now.state_consensus == [true, true]
        @test a_now.pairwise_agreement == [1.0 1.0; 1.0 1.0]
        @test a_now.pairwise_prior_agreement == [1.0 1.0; 1.0 1.0]

        # 2. :empirically_resolvable (different prior winners, yet full post-info state consensus!)
        # In :dry both prefer :protect; in :wet both prefer :harvest; different stakes split prior!
        cs_emp = ConceptionSet(
            (;
                c1 = PayoffTable(actions, states, [10 0; 0 2]),
                c2 = PayoffTable(actions, states, [2 0; 0 10]),
            )
        )
        a_emp = conception_audit(cs_emp, bel; experiments = (; perf = e_perf))
        @test a_emp.contestation_regime === :empirically_resolvable
        @test isempty(a_emp.unanimous_actions)
        @test a_emp.admissible_actions == [:protect, :harvest]
        @test a_emp.post_info_consensus_prob == 1 // 1
        @test a_emp.residual_normative_conflict == 0 // 1
        @test a_emp.state_consensus == [true, true]
        @test a_emp.pairwise_agreement == [1.0 1.0; 1.0 1.0]
        @test a_emp.pairwise_prior_agreement == [1.0 0.0; 0.0 1.0]
        @test :perf in a_emp.frame_voi.always_positive_evsi

        # 2b. :empirically_resolvable when unanimous now yet EVPI > 0 and residual == 0
        cs_emp2 = ConceptionSet(
            (;
                c1 = PayoffTable(actions, states, [10 0; 0 10]),
                c2 = PayoffTable(actions, states, [8 0; 0 8]),
            )
        )
        a_emp2 = conception_audit(cs_emp2, bel)
        @test a_emp2.unanimous_actions == [:protect]
        @test a_emp2.contestation_regime === :empirically_resolvable

        # 3. :normatively_locked (EVPI = 0 in every conception, yet opposing winners in every state)
        cs_lock = ConceptionSet(
            (;
                c1 = PayoffTable(actions, states, [10 10; 2 2]),
                c2 = PayoffTable(actions, states, [2 2; 10 10]),
            )
        )
        a_lock = conception_audit(cs_lock, bel)
        @test a_lock.contestation_regime === :normatively_locked
        @test isempty(a_lock.unanimous_actions)
        @test a_lock.post_info_consensus_prob == 0 // 1
        @test a_lock.residual_normative_conflict == 1 // 1
        @test a_lock.state_consensus == [false, false]
        @test a_lock.pairwise_agreement == [1.0 0.0; 0.0 1.0]
        @test all(iszero, a_lock.frame_voi.evpi)

        # 4. :coupled_epistemic_normative (agree in :dry, disagree in :wet, positive EVPI)
        cs_coup = ConceptionSet(
            (;
                c1 = PayoffTable(actions, states, [10 0; 0 10]),
                c2 = PayoffTable(actions, states, [10 10; 0 2]),
            )
        )
        a_coup = conception_audit(cs_coup, bel; experiments = (; perf = e_perf))
        @test a_coup.contestation_regime === :coupled_epistemic_normative
        @test a_coup.state_consensus == [true, false]
        @test a_coup.post_info_consensus_prob == 3 // 5
        @test a_coup.residual_normative_conflict == 2 // 5
        @test a_coup.post_info_consensus_prob isa Rational{Int}
        @test a_coup.pairwise_agreement ≈ [1.0 0.6; 0.6 1.0] atol = 1.0e-12
        @test a_coup.frame_voi.evpi == [4 // 1, 0 // 1]

        # PointBelief works cleanly too
        a_pt = conception_audit(cs_coup, PointBelief(:dry))
        @test a_pt.post_info_consensus_prob == 1
        @test a_pt.residual_normative_conflict == 0
        @test a_pt.contestation_regime === :consensus_now
    end

    @testset "RepresentationalCurvatureReport and representational_curvature_audit" begin
        # Exact rational reversal matching Lean `strictly_convex_reverses_eu_and_evpi`:
        # Q = [0 3; 2 2], p = [1/2, 1/2], phi(x) = x^2
        pt = PayoffTable([:risky, :safe], [:s1, :s2], [0 // 1 3 // 1; 2 // 1 2 // 1])
        bel = FiniteBelief([:s1, :s2], [1 // 2, 1 // 2])
        e_perf = Experiment([1 0; 0 1]; signals = [:z1, :z2], states = [:s1, :s2], cost = 1 // 1)

        rep = representational_curvature_audit(
            pt, bel, (; raw = identity, squared = x -> x^2);
            experiments = (; perf = e_perf)
        )
        @test rep isa RepresentationalCurvatureReport
        @test rep.representations == [:raw, :squared]
        @test rep.conceptions.layers == [:representational, :representational]
        @test rep.optimal_actions == [:safe, :risky]
        @test rep.evpi == [1 // 2, 2 // 1]
        @test rep.normalized_evpi == [1 // 6, 2 // 9]
        @test eltype(rep.evpi) <: Rational
        @test eltype(rep.normalized_evpi) <: Rational
        @test rep.action_flipped
        @test rep.evpi_changed
        @test rep.enbs_sign_flipped  # ENBS: -1//2 vs +1//1

        # Positive affine rescaling has ZERO curvature: no action flip, no normalised EVPI change
        rep_aff = representational_curvature_audit(
            pt, bel, (; raw = identity, affine = x -> 3 * x + 7)
        )
        @test !rep_aff.action_flipped
        @test !rep_aff.evpi_changed
        @test !rep_aff.enbs_sign_flipped
        @test rep_aff.evpi == [1 // 2, 3 // 2]
        @test rep_aff.normalized_evpi == [1 // 6, 1 // 6]

        # Ecological Shannon H vs Hill exp(H) reversal
        pt_H = PayoffTable([:risky_mix, :safe_mono], [:crash, :boom], [0.0 2.5; 1.6 1.6])
        bel_f = FiniteBelief([:crash, :boom], [0.5, 0.5])
        # Under raw H: E[risky] = 1.25 < 1.6 = E[safe] -> :safe_mono
        # Under Hill exp(H): E[risky] = (1 + exp(2.5))/2 ≈ 6.591 > exp(1.6) ≈ 4.953 -> :risky_mix!
        e_bio = Experiment([1.0 0.0; 0.0 1.0]; states = [:crash, :boom], cost = 1.0)
        rep_bio = representational_curvature_audit(
            pt_H, bel_f, (; shannon_H = identity, hill_exp = exp);
            experiments = (; survey = e_bio)
        )
        @test rep_bio.optimal_actions == [:safe_mono, :risky_mix]
        @test rep_bio.action_flipped
        @test rep_bio.evpi_changed
        @test rep_bio.enbs_sign_flipped

        # Monotonicity validation errors
        @test_throws ArgumentError representational_curvature_audit(pt, bel, (; neg = x -> -x))
        @test_throws ArgumentError representational_curvature_audit(pt, bel, (; flat = _ -> 1))
        @test_throws ArgumentError representational_curvature_audit(
            pt, bel, (; clip = x -> min(x, 2))
        )
        @test_throws ArgumentError representational_curvature_audit(
            pt, bel, Pair{Symbol, Function}[]
        )
    end

    @testset "ConceptionGuardrailAudit and conception_guardrail_audit" begin
        actions = [:intensify, :balanced, :status_quo]
        states = [:mild, :moderate, :severe]
        bel = FiniteBelief(states, [1 // 2, 1 // 4, 1 // 4])
        # Primary: yield (naive winner is :intensify with EU = 94)
        q_yield = PayoffTable(
            actions, states,
            [100 // 1 92 // 1 84 // 1; 80 // 1 80 // 1 80 // 1; 50 // 1 50 // 1 50 // 1]
        )
        # Secondary: phylogenetic diversity (PD)
        # Col maxima: [100, 100, 100]; 90% retention threshold = 90 in each state.
        # :intensify satisfies in :mild only (sat = 1//2 < 4//5) and erodes below :status_quo!
        # :balanced satisfies in all states (sat = 1 >= 4//5).
        q_pd = PayoffTable(
            actions, states,
            [95 // 1 40 // 1 20 // 1; 100 // 1 100 // 1 100 // 1; 85 // 1 85 // 1 85 // 1]
        )
        cs = ConceptionSet((; yield = q_yield, faith_pd = q_pd))

        cg = conception_guardrail_audit(
            cs, bel; primary = :yield, min_retention = 9 // 10, alpha = 4 // 5,
            baseline = :status_quo
        )
        @test cg isa ConceptionGuardrailAudit
        @test cg.primary === :yield
        @test cg.secondary_conceptions == [:faith_pd]
        @test cg.naive_action === :intensify
        @test cg.divergence_class === :active_erosion
        @test cg.feasible
        # Exact optimal mixed policy: μ = [2//5, 3//5, 0], mixed_value = (2/5)*94 + (3/5)*80 = 428//5
        # shadow_cost_mixed = 94 - 428//5 = 42//5; dual shadow price y = (94 - 80) / (1 - 1/2) = 28!
        @test cg.shadow_cost_mixed == 42 // 5
        @test cg.shadow_cost_pure == 14 // 1
        @test cg.dual_y == [28 // 1]
        @test cg.shadow_cost_mixed isa Rational{BigInt}
        @test cg.audit.exact

        # HiGHS agrees with exact simplex
        cg_hi = conception_guardrail_audit(
            cs, bel; primary = :yield, min_retention = 9 // 10, alpha = 4 // 5,
            baseline = :status_quo, optimizer = HiGHS.Optimizer
        )
        @test cg_hi.shadow_cost_mixed == 42 // 5
        @test cg_hi.dual_y == [28 // 1]

        # Explicit scalar threshold mode: :guardrail_shortfall (improves over baseline yet misses threshold)
        q_pd_short = PayoffTable(
            actions, states,
            [95 // 1 85 // 1 85 // 1; 100 // 1 100 // 1 100 // 1; 70 // 1 70 // 1 70 // 1]
        )
        cs_short = ConceptionSet((; yield = q_yield, faith_pd = q_pd_short))
        cg_short = conception_guardrail_audit(
            cs_short, bel; primary = :yield, thresholds = (; faith_pd = 90 // 1),
            alpha = 4 // 5, baseline = :status_quo
        )
        @test cg_short.divergence_class === :guardrail_shortfall
        @test cg_short.shadow_cost_mixed == 42 // 5

        # :aligned case when naive winner meets all guardrails
        cg_aligned = conception_guardrail_audit(
            cs_short, bel; primary = :yield, thresholds = (; faith_pd = 80 // 1),
            alpha = 4 // 5, baseline = :status_quo
        )
        @test cg_aligned.divergence_class === :aligned
        @test cg_aligned.shadow_cost_mixed == 0 // 1

        # Error checks
        @test_throws ArgumentError conception_guardrail_audit(
            ConceptionSet((; yield = q_yield)), bel; primary = :yield
        )
        @test_throws ArgumentError conception_guardrail_audit(cs, bel; primary = :missing)
        @test_throws ArgumentError conception_guardrail_audit(
            cs, bel; primary = :yield, min_retention = 3 // 2
        )
        @test_throws ArgumentError conception_guardrail_audit(
            cs, bel; primary = :yield, alpha = -1 // 10
        )
        @test_throws ArgumentError conception_guardrail_audit(
            cs, bel; primary = :yield, thresholds = (; yield = 50 // 1)
        )
    end

    @testset "conception-robustness/1 exact certificate export & Lean round-trip" begin
        actions = [:protect, :restore, :intensify]
        states = [:dry, :wet]
        bel = FiniteBelief(states, [3 // 5, 2 // 5])

        # 1. Unanimous mode
        cs_unan = ConceptionSet(
            (;
                richness = PayoffTable(actions, states, [10 // 1 8 // 1; 6 7; 4 5]),
                faith_pd = PayoffTable(actions, states, [100 // 1 90 // 1; 80 85; 50 60]),
            )
        )
        txt_u = sprint(export_conception_robustness_certificate, cs_unan, bel)
        cu = JSON.parse(txt_u)
        @test cu["schema"] == CONCEPTION_ROBUSTNESS_SCHEMA == "conception-robustness/1"
        @test cu["mode"] == "unanimous"
        @test cu["unanimous_action"] == 0
        @test cu["conceptions"] == ["richness", "faith_pd"]
        @test rational_vector(cu["prior"]) == [3 // 5, 2 // 5]
        @test !haskey(cu, "contested_witnesses")

        # 2. Contested post-info mode (3 actions, state :wet has disjoint optima: c1->{:protect}, c2->{:intensify})
        cs_cont = ConceptionSet(
            (;
                richness = PayoffTable(actions, states, [10 // 1 10 // 1; 5 7; 2 3]),
                yield = PayoffTable(actions, states, [10 // 1 2 // 1; 5 6; 4 12]),
            )
        )
        # Note: under bel=[3//5, 2//5], richness EU = [10, 29//5, 12//5] (winner :protect),
        # yield EU = [34//5, 27//5, 36//5] (winner :intensify) -> no unanimous action!
        # State :dry has consensus (:protect); state :wet is separated by (:richness, :yield) with (:protect, :intensify).
        txt_c = sprint(export_conception_robustness_certificate, cs_cont, bel)
        cc = JSON.parse(txt_c)
        @test cc["schema"] == "conception-robustness/1"
        @test cc["mode"] == "contested_post_info"
        @test length(cc["contested_witnesses"]) == 1
        w0 = cc["contested_witnesses"][1]
        @test w0["state"] == 1 && w0["c1"] == 0 && w0["c2"] == 1 && w0["a1"] == 0 && w0["a2"] == 2
        @test parse_rational(cc["consensus_upper_bound"]) == 3 // 5
        @test parse_rational(cc["residual_conflict_lower_bound"]) == 2 // 5
        @test !haskey(cc, "unanimous_action")

        # 3-action tie guard: when action 3 ties both maxima in state s, state s is NOT contested!
        cs_tie = ConceptionSet(
            (;
                c1 = PayoffTable([:a1, :a2, :a3], [:s1], [10 // 1; 5 // 1; 10 // 1;;]),
                c2 = PayoffTable([:a1, :a2, :a3], [:s1], [5 // 1; 10 // 1; 10 // 1;;]),
            )
        )
        @test_throws WitnessError sprint(
            io -> export_conception_robustness_certificate(
                io, cs_tie, [1 // 1]; mode = :contested_post_info
            )
        )
        # Meanwhile :a3 IS unanimous!
        txt_tie = sprint(export_conception_robustness_certificate, cs_tie, [1 // 1])
        @test JSON.parse(txt_tie)["unanimous_action"] == 2

        # Error guards
        cs_float = ConceptionSet(
            (;
                c1 = PayoffTable([:a1, :a2], [:s1, :s2], [1.0 0.0; 0.0 1.0]),
                c2 = PayoffTable([:a1, :a2], [:s1, :s2], [1.0 0.0; 0.0 1.0]),
            )
        )
        @test_throws InexactCertificateError sprint(
            export_conception_robustness_certificate, cs_float, [0.5, 0.5]
        )
        @test_throws WitnessError sprint(
            io -> export_conception_robustness_certificate(
                io, cs_cont, bel; mode = :unanimous
            )
        )
        @test_throws WitnessError sprint(
            io -> export_conception_robustness_certificate(
                io, cs_unan, bel; mode = :contested_post_info
            )
        )
        @test_throws ArgumentError sprint(
            io -> export_conception_robustness_certificate(io, cs_unan, bel; mode = :bad)
        )
        @test_throws ArgumentError sprint(
            io -> export_conception_robustness_certificate(io, cs_unan, bel; atol = 1.0e-6)
        )

        # Live Lean round-trip when DECISIONANALYSIS_LEAN=1
        mktempdir() do dir
            f_unan = export_conception_robustness_certificate(
                joinpath(dir, "unan.json"), cs_unan, bel; mode = :unanimous
            )
            f_cont = export_conception_robustness_certificate(
                joinpath(dir, "cont.json"), cs_cont, bel; mode = :contested_post_info
            )
            @test isfile(f_unan) && isfile(f_cont)
            if get(ENV, "DECISIONANALYSIS_LEAN", "") == "1"
                proofs_dir = normpath(joinpath(@__DIR__, "..", "proofs"))
                check(path) = success(Cmd(`lake exe check_certificate $path`; dir = proofs_dir))
                @test check(f_unan)
                @test check(f_cont)
                # Tampered negative controls must be rejected
                bad_u = joinpath(dir, "bad_unan.json")
                write(bad_u, replace(read(f_unan, String), "\"unanimous_action\": 0" => "\"unanimous_action\": 1"))
                @test !check(bad_u)
                bad_c = joinpath(dir, "bad_cont.json")
                write(
                    bad_c,
                    replace(
                        read(f_cont, String),
                        "\"consensus_upper_bound\": \"3/5\"" => "\"consensus_upper_bound\": \"1/5\""
                    )
                )
                @test !check(bad_c)
                bad_sep = joinpath(dir, "bad_sep.json")
                write(
                    bad_sep,
                    replace(
                        read(f_cont, String),
                        "\"state\": 1" => "\"state\": 0"
                    )
                )
                @test !check(bad_sep)
            end
        end
    end
end
