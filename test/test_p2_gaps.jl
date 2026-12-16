@testset "Priority 2 feature gaps: value_of_coordination & strategic_evpi" begin
    # --------------------------------------------------------------------------
    # 1. StrategicPayoffTable constructors & validation
    # --------------------------------------------------------------------------
    @testset "StrategicPayoffTable" begin
        A1 = [3.0 0.0; 5.0 1.0]
        B1 = [3.0 5.0; 0.0 1.0]
        A2 = [4.0 1.0; 2.0 0.0]
        B2 = [4.0 2.0; 1.0 0.0]

        tbl_state = StrategicPayoffTable(
            [(A1, B1), (A2, B2)];
            actions = [[:C, :D], [:C, :D]],
            states = [:coupled, :uncoupled],
            agents = [:patch_A, :patch_B]
        )
        P1 = cat(A1, A2; dims = 3)
        P2 = cat(B1, B2; dims = 3)
        tbl_agent = StrategicPayoffTable(
            [P1, P2];
            actions = [[:C, :D], [:C, :D]],
            states = [:coupled, :uncoupled],
            agents = [:patch_A, :patch_B]
        )
        @test tbl_state.payoffs == tbl_agent.payoffs
        @test tbl_state.states == [:coupled, :uncoupled]
        @test tbl_state.agents == [:patch_A, :patch_B]
        @test tbl_state.actions == [[:C, :D], [:C, :D]]

        @test_throws InvalidPayoffError StrategicPayoffTable([P1])
        @test_throws InvalidPayoffError StrategicPayoffTable([(A1, [1.0 2.0])])
        @test_throws InvalidPayoffError StrategicPayoffTable([([NaN 0.0; 0.0 0.0], B1)])
        @test_throws InvalidPayoffError StrategicPayoffTable(
            [(A1, B1), (A2, B2)]; states = [:dup, :dup]
        )
    end

    # --------------------------------------------------------------------------
    # 2. value_of_coordination (single prior, ScenarioSet, CredalSet, N >= 3)
    # --------------------------------------------------------------------------
    @testset "value_of_coordination" begin
        # Paper-24-inspired transboundary conservation game across 2 states:
        # :uncoupled -> (:habitat, :habitat) is unique NE & social optimum (W = 0.6072, VoC = 0)
        # :coupled   -> (:focal, :focal) is unique NE (W = 0.3528) vs (:habitat, :habitat) opt (W = 0.6072, VoC = 0.2544)
        A_unc = [0.3036 0.2000; 0.2200 0.1764]
        B_unc = [0.3036 0.2200; 0.2000 0.1764]
        A_cpl = [0.3036 0.0500; 0.4120 0.1764]
        B_cpl = [0.3036 0.4120; 0.0500 0.1764]

        tbl = StrategicPayoffTable(
            [(A_unc, B_unc), (A_cpl, B_cpl)];
            actions = [[:habitat, :focal], [:habitat, :focal]],
            states = [:uncoupled, :coupled],
            agents = [:patch_A, :patch_B]
        )
        prior = FiniteBelief([:uncoupled, :coupled], [0.5, 0.5])
        voc = value_of_coordination(tbl, prior)
        @test voc isa CoordinationValueResult
        @test voc.state_voc[1] ≈ 0.0 atol = 1.0e-12
        @test voc.state_voc[2] ≈ 0.6072 - 0.3528 atol = 1.0e-12
        @test voc.voc_ex_post ≈ 0.5 * (0.6072 - 0.3528) atol = 1.0e-12
        @test voc.max_state_voc ≈ 0.2544 atol = 1.0e-12
        @test voc.min_state_voc ≈ 0.0 atol = 1.0e-12
        # Ex-ante expected payoffs: E[A][1,1]=0.3036, E[A][2,1]=0.3160 > 0.3036 -> focal dominates!
        # So ex-ante NE is (:focal, :focal) with W = 0.3528 vs coordinated (:habitat, :habitat) W = 0.6072
        @test voc.voc_ex_ante ≈ 0.6072 - 0.3528 atol = 1.0e-12
        # Worst-case regret: coordinated (:habitat, :habitat) has 0 regret in BOTH states!
        # Ex-ante Nash (:focal, :focal) suffers regret 0.2544 in BOTH states!
        @test voc.coordinated_minimax_regret ≈ 0.0 atol = 1.0e-12
        @test voc.nash_worst_case_regret ≈ 0.2544 atol = 1.0e-12
        @test voc.worst_case_regret_reduction ≈ 0.2544 atol = 1.0e-12

        # Direct vector-of-state-games call with plain probability vector matches identically
        voc_direct = value_of_coordination([(A_unc, B_unc), (A_cpl, B_cpl)], [0.5, 0.5])
        @test voc_direct.voc_ex_ante ≈ voc.voc_ex_ante
        @test voc_direct.voc_ex_post ≈ voc.voc_ex_post
        @test voc_direct.worst_case_regret_reduction ≈ voc.worst_case_regret_reduction

        # ScenarioSet (deep uncertainty with no probabilities)
        voc_sc = value_of_coordination(tbl, ScenarioSet([:uncoupled, :coupled]))
        @test isnan(voc_sc.voc_ex_ante)
        @test voc_sc.voc_ex_post ≈ 0.1272 atol = 1.0e-12
        @test voc_sc.coordinated_minimax_regret ≈ 0.0 atol = 1.0e-12
        @test voc_sc.nash_worst_case_regret ≈ 0.2544 atol = 1.0e-12
        @test voc_sc.worst_case_regret_reduction ≈ 0.2544 atol = 1.0e-12
        @test voc_sc.voc_ex_post_range[1] ≈ 0.0 atol = 1.0e-12
        @test voc_sc.voc_ex_post_range[2] ≈ 0.2544 atol = 1.0e-12

        # CredalSet (imprecise prior probability on :coupled in [0.1, 0.9])
        cred = CredalSet([:uncoupled, :coupled], [[0.9, 0.1], [0.1, 0.9]])
        voc_cr = value_of_coordination(tbl, cred)
        @test voc_cr.voc_ex_post_range[1] ≈ 0.1 * 0.2544 atol = 1.0e-12
        @test voc_cr.voc_ex_post_range[2] ≈ 0.9 * 0.2544 atol = 1.0e-12
        # At p_coupled=0.1: E[A][2,1] = 0.9*0.22 + 0.1*0.412 = 0.2392 < 0.3036 -> (:habitat,:habitat) IS NE (voc_ea=0)
        # At p_coupled=0.9: E[A][2,1] = 0.1*0.22 + 0.9*0.412 = 0.3928 > 0.3036 -> (:focal,:focal) IS NE (voc_ea=0.2544)
        @test voc_cr.voc_ex_ante_range[1] ≈ 0.0 atol = 1.0e-12
        @test voc_cr.voc_ex_ante_range[2] ≈ 0.2544 atol = 1.0e-12
        @test voc_cr.worst_case_regret_reduction ≈ 0.2544 atol = 1.0e-12

        # PointBelief
        voc_pt = value_of_coordination(tbl, PointBelief(:uncoupled))
        @test voc_pt.voc_ex_ante ≈ 0.0 atol = 1.0e-12
        @test voc_pt.voc_ex_post ≈ 0.0 atol = 1.0e-12

        # Multi-equilibrium selection (:worst vs :best vs :mean) on Stag Hunt
        A_sh = [4.0 0.0; 3.0 2.0]
        B_sh = [4.0 3.0; 0.0 2.0]
        voc_worst = value_of_coordination([(A_sh, B_sh)], [1.0]; selection = :worst)
        voc_best = value_of_coordination([(A_sh, B_sh)], [1.0]; selection = :best)
        voc_mean = value_of_coordination([(A_sh, B_sh)], [1.0]; selection = :mean)
        @test voc_worst.voc_ex_ante ≈ 4.0  # 8 - 4
        @test voc_best.voc_ex_ante ≈ 0.0   # 8 - 8
        @test voc_mean.voc_ex_ante ≈ 2.0   # 8 - 6

        # 2-player game with NO pure NE (uses exact mixed-NE fallback!)
        A_mp = [1.0 -1.0; -1.0 1.0]
        B_mp = [-1.0 1.0; 1.0 -1.0]
        voc_mp = value_of_coordination([(A_mp, B_mp)], [1.0])
        # Zero-sum game: every outcome has welfare 0, mixed NE has welfare 0
        @test voc_mp.voc_ex_ante ≈ 0.0 atol = 1.0e-12

        # 3-agent public-good game across 2 states (mild vs severe stress)
        U1_s1, U2_s1, U3_s1 = zeros(2, 2, 2), zeros(2, 2, 2), zeros(2, 2, 2)
        U1_s2, U2_s2, U3_s2 = zeros(2, 2, 2), zeros(2, 2, 2), zeros(2, 2, 2)
        for a1 in 1:2, a2 in 1:2, a3 in 1:2
            nc = (a1 == 1) + (a2 == 1) + (a3 == 1)
            # s1: mild (benefit 1.5*nc, cost 2 -> dilemma)
            U1_s1[a1, a2, a3] = 1.0 + 1.5 * nc - (a1 == 1 ? 2.0 : 0.0)
            U2_s1[a1, a2, a3] = 1.0 + 1.5 * nc - (a2 == 1 ? 2.0 : 0.0)
            U3_s1[a1, a2, a3] = 1.0 + 1.5 * nc - (a3 == 1 ? 2.0 : 0.0)
            # s2: severe (benefit 2.5*nc, cost 2 -> cooperate dominant, VoC = 0)
            U1_s2[a1, a2, a3] = 1.0 + 2.5 * nc - (a1 == 1 ? 2.0 : 0.0)
            U2_s2[a1, a2, a3] = 1.0 + 2.5 * nc - (a2 == 1 ? 2.0 : 0.0)
            U3_s2[a1, a2, a3] = 1.0 + 2.5 * nc - (a3 == 1 ? 2.0 : 0.0)
        end
        voc3 = value_of_coordination(
            [(U1_s1, U2_s1, U3_s1), (U1_s2, U2_s2, U3_s2)],
            FiniteBelief([:mild, :severe], [0.5, 0.5]);
            states = [:mild, :severe]
        )
        # s1: opt = 10.5, NE = 3.0 -> VoC = 7.5; s2: opt = 19.5, NE = 19.5 -> VoC = 0.0
        @test voc3.state_voc ≈ [7.5, 0.0] atol = 1.0e-12
        @test voc3.voc_ex_post ≈ 3.75 atol = 1.0e-12

        # State label mismatch error
        @test_throws LabelMismatchError value_of_coordination(
            tbl, FiniteBelief([:wrong1, :wrong2], [0.5, 0.5])
        )
    end

    # --------------------------------------------------------------------------
    # 3. strategic_evpi & Negative Strategic VOI (Hirshleifer / disclosure paradox)
    # --------------------------------------------------------------------------
    @testset "strategic_evpi & negative strategic VOI paradox" begin
        # Exact 2-player, 2-state dominant-strategy Hirshleifer / Bassan-Scarsini-Zamir paradox:
        # s1: A1 = [10 0; 11 2], B1 = [10 0; 0 2]  -> unique strict NE (2,2), payoffs (2,2), W=4
        # s2: A2 = [10 5; 0 2],  B2 = [0 2; 0 2]   -> unique strict NE (1,2), payoffs (5,2), W=7
        # Prior [0.5, 0.5]:
        # E[A] = [10 2.5; 5.5 2], E[B] = [5 1; 0 2] -> unique strict NE (1,1), payoffs (10,5), W=15
        A1 = [10.0 0.0; 11.0 2.0]
        B1 = [10.0 0.0; 0.0 2.0]
        A2 = [10.0 5.0; 0.0 2.0]
        B2 = [0.0 2.0; 0.0 2.0]

        paradox_tbl = StrategicPayoffTable(
            [(A1, B1), (A2, B2)];
            actions = [[:cooperate, :defect], [:trust, :protect]],
            states = [:low_risk, :high_risk],
            agents = [:upstream, :downstream]
        )
        prior = FiniteBelief([:low_risk, :high_risk], [0.5, 0.5])
        res = strategic_evpi(paradox_tbl, prior)
        @test res isa StrategicEVPIResult
        @test res.uninformed_nash_welfare ≈ 15.0
        @test res.informed_nash_welfare ≈ 5.5
        @test res.strategic_evpi ≈ -9.5
        @test res.has_negative_strategic_voi
        @test res.any_player_negative_voi
        @test res.public_player_evpi ≈ [-6.5, -3.0]
        @test res.negative_voi_agents == [:upstream, :downstream]
        # Coordinated EVPI is always >= 0 (here (1,1) is socially optimal in both states -> 0.0)
        @test res.coordinated_evpi ≈ 0.0 atol = 1.0e-12
        # Private unilateral EVPI is ALWAYS >= 0 (Blackwell):
        # Agent 1 holding agent 2 at col 1 gains 0.5*(11 - 10) = 0.5
        # Agent 2 holding agent 1 at row 1 gains 0.5*(2 - 0) = 1.0
        @test res.individual_evpi ≈ [0.5, 1.0] atol = 1.0e-12
        @test all(>=(0.0), res.individual_evpi)

        # Variant where coordinated EVPI is STRICTLY POSITIVE while strategic EVPI is STRICTLY NEGATIVE!
        # Raise B2[1, 2] from 2.0 to 6.0:
        # s2: NE (1,2) gives payoffs (5, 6), W = 11 > W(1,1) = 10 -> coordinated opt switches to (1,2) in s2!
        # E[B] = [5 3; 0 4] -> given row 1, col 1 still beats col 2 (5 > 3), so uninformed NE is still (1,1), W = 15!
        B2_pos = [0.0 6.0; 0.0 2.0]
        res_both = strategic_evpi([(A1, B1), (A2, B2_pos)], [0.5, 0.5])
        @test res_both.coordinated_evpi ≈ 0.5 atol = 1.0e-12     # 0.5*(20 + 11) - 15 = +0.5 > 0
        @test res_both.strategic_evpi ≈ -7.5 atol = 1.0e-12      # 0.5*(4 + 11) - 15 = -7.5 < 0
        @test res_both.has_negative_strategic_voi
        @test res_both.public_player_evpi ≈ [-6.5, -1.0]
        @test all(>=(0.0), res_both.individual_evpi)

        # Aligned common-interest game: positive strategic EVPI == coordinated EVPI!
        # s1: (1,1) strictly dominant (payoffs 5,5); s2: (2,2) strictly dominant (payoffs 5,5)
        # Off-diagonal & wrong state give 0 -> uninformed plays either (1,1) or (2,2) for E[W]=5, informed gets W=10
        C1 = [5.0 1.0; 0.0 0.0]
        D1 = [5.0 0.0; 1.0 0.0]
        C2 = [0.0 0.0; 1.0 5.0]
        D2 = [0.0 1.0; 0.0 5.0]
        res_pos = strategic_evpi([(C1, D1), (C2, D2)], [0.5, 0.5]; selection = :best)
        @test res_pos.coordinated_evpi ≈ 5.0 atol = 1.0e-12
        @test res_pos.strategic_evpi ≈ 5.0 atol = 1.0e-12
        @test !res_pos.has_negative_strategic_voi
        @test !res_pos.any_player_negative_voi
        @test isempty(res_pos.negative_voi_agents)

        # PointBelief -> zero EVPI (both strategic, coordinated, and individual)
        res_pt = strategic_evpi(paradox_tbl, PointBelief(:low_risk))
        @test res_pt.strategic_evpi ≈ 0.0 atol = 1.0e-12
        @test res_pt.coordinated_evpi ≈ 0.0 atol = 1.0e-12
        @test res_pt.individual_evpi ≈ [0.0, 0.0] atol = 1.0e-12
        @test !res_pt.has_negative_strategic_voi

        # 3-agent strategic EVPI
        U1_a = fill(0.0, 2, 2, 2)
        U2_a = fill(0.0, 2, 2, 2)
        U3_a = fill(0.0, 2, 2, 2)
        U1_a[1, :, :] .= 4.0; U2_a[:, 1, :] .= 4.0; U3_a[:, :, 1] .= 4.0
        U1_b = fill(0.0, 2, 2, 2)
        U2_b = fill(0.0, 2, 2, 2)
        U3_b = fill(0.0, 2, 2, 2)
        U1_b[2, :, :] .= 6.0; U2_b[:, 2, :] .= 6.0; U3_b[:, :, 2] .= 6.0
        res3 = strategic_evpi(
            [(U1_a, U2_a, U3_a), (U1_b, U2_b, U3_b)], [0.5, 0.5]
        )
        # Uninformed: action 2 dominates (3 > 2 per agent), W = 9.0
        # Informed: s1 -> action 1 (W = 12), s2 -> action 2 (W = 18), E[W] = 15.0 -> EVPI = 6.0
        @test res3.strategic_evpi ≈ 6.0 atol = 1.0e-12
        @test res3.coordinated_evpi ≈ 6.0 atol = 1.0e-12
        @test res3.individual_evpi ≈ [2.0, 2.0, 2.0] atol = 1.0e-12
        @test !res3.has_negative_strategic_voi

        # BeliefFormError for CredalSet & ScenarioSet
        @test_throws BeliefFormError strategic_evpi(
            paradox_tbl, ScenarioSet([:low_risk, :high_risk])
        )
        @test_throws BeliefFormError strategic_evpi(
            paradox_tbl, CredalSet([:low_risk, :high_risk], [[0.2, 0.8], [0.8, 0.2]])
        )
    end
end
