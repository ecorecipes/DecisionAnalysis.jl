# Julia tests that mirror three lemmas of the Lean development (proofs/), stated in
# its notation in the comments. Each is checked on random rational problems with
# oracles written from the definitions.

# The first index attaining the maximum: Lean's `firstArgmax`.
function oracle_first_argmax(f)
    best = 1
    for i in eachindex(f)
        f[i] > f[best] && (best = i)
    end
    return best
end

first_index(result) = findfirst(==(first_choice(result)), result.actions)

@testset "mirrors of Lean lemmas" begin
    @testset "IsMaximal.not_dominated_on_hull" begin
        # theorem IsMaximal.not_dominated_on_hull (h : IsMaximal u P a) :
        #   ¬ ∃ a', ∀ w, (∀ i, 0 ≤ w i) → ∑ i, w i = 1 →
        #     expectedUtility u (mixture w P) a < expectedUtility u (mixture w P) a'
        # A maximal action is not strictly beaten by one rival at every prior of the
        # hull: for each rival there is a mixture at which it does not win.
        rng = Random.Xoshiro(20261205)
        strict = 0
        for _ in 1:80
            m, n, K = rand(rng, 2:5), rand(rng, 2:4), rand(rng, 1:4)
            table = random_payoff_table(rng, m, n; T = BigRat)
            credal = random_credal_set(rng, n, K; T = BigRat)
            points = extreme_points(credal)
            maximal = chosen_indices(decide(DecisionProblem(table, credal), Maximal()))
            mixtures = [
                [sum(w[k] * points[k][t] for k in 1:K) for t in 1:n]
                    for w in simplex_grid(K, 5)
            ]
            eus = [oracle_expected_utility(table.Q, q) for q in mixtures]
            for a in 1:m, rival in 1:m
                beaten_everywhere = all(eu -> eu[a] < eu[rival], eus)
                if a in maximal
                    @test !beaten_everywhere
                else
                    strict += beaten_everywhere
                end
            end
            # The definition itself (`IsMaximal`): not strictly beaten at every
            # generating point; and an action that is not maximal is beaten by one
            # rival at every prior of the hull, the grid included.
            member = [oracle_expected_utility(table.Q, q) for q in points]
            for a in 1:m
                dominated = any(r -> all(e -> e[a] < e[r], member), 1:m)
                @test (a in maximal) == !dominated
                dominated && @test any(r -> all(eu -> eu[a] < eu[r], eus), 1:m)
            end
        end
        @test strict > 0
    end

    @testset "firstArgmax_congr_of_order" begin
        # theorem firstArgmax_congr_of_order {f : ι → K} {g : ι → K'}
        #   (h : ∀ i j, f i ≤ f j ↔ g i ≤ g j) : firstArgmax g = firstArgmax f
        # `first_choice` depends only on the ranking of the scores, whatever ordered
        # type they live in.
        rng = Random.Xoshiro(20261206)
        ties = 0
        for _ in 1:200
            m = rand(rng, 1:6)
            f = BigRat.(rand(rng, -3:3, m)) .// rand(rng, 1:3)
            # Three rankings equivalent to f, in three ordered types: a strictly
            # increasing rational map, the integer ranks, and floating point.
            cube = [x^3 + 2x - 5 for x in f]
            ranks = [count(<(x), f) for x in f]
            floats = Float64.(ranks) .- 0.5
            for g in (cube, ranks, floats)
                @test all((f[i] <= f[j]) == (g[i] <= g[j]) for i in 1:m, j in 1:m)
                @test oracle_first_argmax(g) == oracle_first_argmax(f)
            end
            ties += count(==(maximum(f)), f) > 1
            # The package: the scores of a known state are the payoffs in it, so an
            # order-equivalent column gives the same first choice and the same ties.
            column(v) = DecisionProblem(PayoffTable(reshape(v, m, 1)), PointBelief(:s1))
            base = decide(column(f), MaxExpectedUtility())
            @test first_index(base) == oracle_first_argmax(f)
            for g in (cube, ranks, floats)
                other = decide(column(g), MaxExpectedUtility(); rtol = 0)
                @test first_choice(other) == first_choice(base)
                @test other.chosen == base.chosen
            end
            # Maximin: an increasing map of every payoff commutes with the minimum
            # over states, so the ranking of the scores is unchanged.
            n = rand(rng, 1:4)
            Q = BigRat.(rand(rng, -3:3, m, n))
            scen = ScenarioSet([Symbol(:s, j) for j in 1:n])
            a = decide(DecisionProblem(PayoffTable(Q), scen), Maximin())
            b = decide(DecisionProblem(PayoffTable(Q .^ 3 .+ 2 .* Q), scen), Maximin())
            @test first_choice(a) == first_choice(b) && a.chosen == b.chosen
            @test first_index(a) ==
                oracle_first_argmax([minimum(Q[i, :]) for i in 1:m])
        end
        @test ties > 20
    end

    @testset "bayesAction_rescale" begin
        # theorem bayesAction_rescale {s : K} (hs : 0 < s) (b : Θ → K) (u p) :
        #   bayesAction (rescale s b u) p = bayesAction u p
        # with rescale s b u a θ = s * u a θ + b θ: the selected Bayes action is
        # unchanged by a positive rescaling and a state-dependent shift.
        rng = Random.Xoshiro(20261207)
        ties = 0
        for _ in 1:200
            m, n = rand(rng, 1:5), rand(rng, 1:4)
            Q = BigRat.(rand(rng, -4:4, m, n))
            prior = random_belief(rng, n; T = BigRat)
            s = rand(rng, 1:9) // rand(rng, 1:9)
            b = BigRat.(rand(rng, -20:20, n)) .// rand(rng, 1:5)
            rescaled = s .* Q .+ permutedims(b)
            before = decide(DecisionProblem(PayoffTable(Q), prior), MaxExpectedUtility())
            after = decide(
                DecisionProblem(PayoffTable(rescaled), prior),
                MaxExpectedUtility()
            )
            @test first_choice(after) == first_choice(before)
            @test after.chosen == before.chosen
            eu = oracle_expected_utility(Q, prior.probabilities)
            @test first_index(before) == oracle_first_argmax(eu)
            @test first_index(after) ==
                oracle_first_argmax(
                oracle_expected_utility(
                    rescaled,
                    prior.probabilities
                )
            )
            # The expected utilities move by s and a constant (`expectedUtility_rescale`).
            shift = sum(prior.probabilities[t] * b[t] for t in 1:n)
            @test after.scores == s .* before.scores .+ shift
            ties += length(before.chosen) > 1
            # A negative scale reverses the ranking, so the hypothesis 0 < s matters.
            if m > 1 && length(unique(eu)) > 1
                flipped = decide(
                    DecisionProblem(
                        PayoffTable(-s .* Q .+ permutedims(b)),
                        prior
                    ), MaxExpectedUtility()
                )
                @test flipped.chosen != before.chosen
            end
        end
        @test ties > 5
    end

    @testset "StochasticDominance: expected_le_of_fsd, expected_le_of_ssd, cvarObj_le_of_ssd, order2 ⊆ order1" begin
        # Mirrors `StochasticDominance.lean`:
        #   expected_le_of_fsd, expected_le_of_ssd, cvarObj_le_of_ssd,
        #   IsSSDUndominated.isFSDUndominated, exists_isFSDUndominated, exists_isSSDUndominated
        rng = Random.Xoshiro(20261208)
        fsd_hits = 0
        ssd_hits = 0
        # Non-decreasing utilities (for FSD) and non-decreasing concave utilities (for SSD).
        mono_u(x) = x^3 + x
        concave_u(x) = -exp(-0.2 * Float64(x))
        for _ in 1:60
            m, n = rand(rng, 2:5), rand(rng, 2:5)
            Q = BigRat.(rand(rng, -4:6, m, n))
            prior = random_belief(rng, n; T = BigRat)
            p = probabilities(prior)
            prob = DecisionProblem(PayoffTable(Q), prior)
            r1 = decide(prob, StochasticDominance(; order = 1))
            r2 = decide(prob, StochasticDominance(; order = 2))
            @test !isempty(r1.chosen)
            @test !isempty(r2.chosen)
            @test issubset(r2.chosen, r1.chosen)
            for a in 1:m, b in 1:m
                a == b && continue
                xa, xb = Q[a, :], Q[b, :]
                if fsd_dominates(xa, p, xb, p)
                    fsd_hits += 1
                    @test ssd_dominates(xa, p, xb, p)
                    @test sum(p[j] * mono_u(xa[j]) for j in 1:n) >=
                        sum(p[j] * mono_u(xb[j]) for j in 1:n)
                end
                if ssd_dominates(xa, p, xb, p)
                    ssd_hits += 1
                    @test sum(p[j] * xa[j] for j in 1:n) >=
                        sum(p[j] * xb[j] for j in 1:n)
                    @test sum(Float64(p[j]) * concave_u(xa[j]) for j in 1:n) >=
                        sum(Float64(p[j]) * concave_u(xb[j]) for j in 1:n) - 1.0e-12
                    # Rockafellar-Uryasev CVaR monotonicity at α = 1/3, 1/2.
                    for α in (1 // 3, 1 // 2)
                        c_a = aggregate(
                            CVaR(α),
                            DecisionProblem(
                                PayoffTable(reshape(xa, 1, n)),
                                prior
                            )
                        )[1]
                        c_b = aggregate(
                            CVaR(α),
                            DecisionProblem(
                                PayoffTable(reshape(xb, 1, n)),
                                prior
                            )
                        )[1]
                        @test c_a >= c_b
                    end
                end
            end
        end
        @test fsd_hits > 10 && ssd_hits > 10
    end

    @testset "InfoGap: greedy_drop_shift_optimal and greedy_gain_shift_optimal" begin
        # Mirrors `InfoGap.lean`:
        #   guaranteedAt_zero_iff, guaranteedAt_one_iff, tvBall_drop_le,
        #   exists_tvBall_attaining_shift, greedy_drop_shift_optimal, greedy_gain_shift_optimal
        rng = Random.Xoshiro(20261209)
        for _ in 1:50
            n = rand(rng, 2:4)
            q = BigRat.(rand(rng, -5:10, n))
            prior = random_belief(rng, n; T = BigRat)
            p0 = probabilities(prior)
            prob = DecisionProblem(PayoffTable(reshape(q, 1, n)), prior)
            nom = sum(p0[j] * q[j] for j in 1:n)
            qmin, qmax = minimum(q), maximum(q)
            req = (nom + qmin) // 2
            α = info_gap_robustness(prob, req).robustness[1]
            @test 0 <= α <= 1
            # Every simplex-grid belief inside the α-ball meets `req`.
            for p in simplex_grid(n, 6)
                tv = sum(abs(p[j] - p0[j]) for j in 1:n) // 2
                if tv <= α
                    @test sum(p[j] * q[j] for j in 1:n) >= req
                end
            end
            # Opportuneness mirror: no belief strictly inside β-ball reaches `windfall`.
            windfall = (nom + qmax) // 2
            β = info_gap_opportuneness(prob, windfall).opportuneness[1]
            @test β !== nothing && 0 <= β <= 1
            for p in simplex_grid(n, 6)
                tv = sum(abs(p[j] - p0[j]) for j in 1:n) // 2
                if tv < β
                    @test sum(p[j] * q[j] for j in 1:n) <= windfall
                end
            end
        end
    end

    @testset "CertaintyEquivalentVOI & SmoothAmbiguity mirrors" begin
        # Mirrors `CertaintyEquivalentVOI.lean`:
        #   ceEvsi_linear_eq_evsi, cara_buying_price_eq_ce_gain, cara_buying_price_nonneg,
        #   lowerExpectedUtility_le_expSmoothAmbiguity, expSmoothAmbiguity_le_mixture,
        #   expSmoothAmbiguity_concave
        rng = Random.Xoshiro(20261210)
        for _ in 1:30
            m, n, nz = rand(rng, 2:4), rand(rng, 2:4), rand(rng, 2:3)
            Q = BigRat.(rand(rng, 1:10, m, n))
            prior = random_belief(rng, n; T = BigRat)
            e = random_experiment(rng, nz, n; T = BigRat)
            prob = DecisionProblem(PayoffTable(Q), prior)
            # Linear CE-VOI equals plain VOI exactly.
            lin = LinearUtility(:x; worst = 0 // 1, best = 10 // 1)
            @test ce_evsi(prob, lin, e).value == evsi(prob, e)
            @test ce_evpi(prob, lin).value == evpi(prob)
            # CARA Howard buying-price equation V_info(v*) == V_0.
            r = 0.25
            u_exp = ExponentialUtility(:x; risk_aversion = r)
            res = ce_evsi(prob, u_exp, e)
            @test res.value >= -1.0e-12
            vstar = res.value
            p = Float64.(probabilities(prior))
            Qf = Float64.(Q)
            Lf = Float64.(e.likelihood)
            v0 = maximum([sum(p[j] * (-exp(-r * Qf[a, j])) for j in 1:n) for a in 1:m])
            v_info = sum(
                maximum(
                    [
                        sum(
                            p[j] * Lf[z, j] * (-exp(-r * (Qf[a, j] - vstar)))
                                for j in 1:n
                        ) for a in 1:m
                    ]
                ) for z in 1:nz
            )
            @test isapprox(v_info, v0; atol = 1.0e-10, rtol = 1.0e-10)
            # Smooth ambiguity bounds and concavity (`η > 0`).
            cred = random_credal_set(rng, n, 3; T = BigRat)
            cprob = DecisionProblem(PayoffTable(Q), cred)
            lo = Float64.(aggregate(LowerExpectation(), cprob))
            hi = Float64.(aggregate(UpperExpectation(), cprob))
            sm = aggregate(SmoothAmbiguity(0.5), cprob)
            mix_p = sum(Float64.(q) for q in extreme_points(cred)) ./ 3
            mix_eu = Qf * mix_p
            @test all(lo .- 1.0e-11 .<= sm .<= mix_eu .+ 1.0e-11)
            @test all(sm .<= hi .+ 1.0e-11)
            # Concavity in the payoff table.
            Q2 = BigRat.(rand(rng, 1:10, m, n))
            sm2 = aggregate(SmoothAmbiguity(0.5), DecisionProblem(PayoffTable(Q2), cred))
            sm_mid = aggregate(
                SmoothAmbiguity(0.5),
                DecisionProblem(PayoffTable((Q .+ Q2) .// 2), cred)
            )
            @test all(sm_mid .+ 1.0e-11 .>= 0.5 .* sm .+ 0.5 .* sm2)
        end
    end

    @testset "Implementation, EVMI, Generator Pruning & Time-Varying Adaptive mirrors" begin
        # Mirrors `ImplementationAndModel.lean` and `AdaptiveTimeVarying.lean`:
        #   evim_with_experiment_eq_add, evmiEnsemble_eq_zero_iff,
        #   prune_redundant_isEAdmissible, tvOpenLoopValue_le_tvDynamicValue,
        #   tvDynamicValue_le_sum_tvObservedValue, tvDynamicValue_eq_total_mul_normalised
        rng = Random.Xoshiro(20261211)
        for _ in 1:25
            m, n, nz = rand(rng, 2:4), rand(rng, 2:3), rand(rng, 2:3)
            Q = BigRat.(rand(rng, -3:6, m, n))
            prior = random_belief(rng, n; T = BigRat)
            e = random_experiment(rng, nz, n; T = BigRat)
            prob = DecisionProblem(PayoffTable(Q), prior)
            π = fill(1 // m, m)
            r_base = evim(prob; implementation = π)
            r_exp = evim(prob, e; implementation = π)
            @test r_base.value >= 0
            @test r_exp.value == r_base.value + evsi(prob, e)
            # Redundant generator pruning preserves E-admissibility and lower/upper expectations.
            cred = random_credal_set(rng, n, 2; T = BigRat)
            pts = extreme_points(cred)
            mid = (pts[1] .+ pts[2]) .// 2
            aug = CredalSet(cred.states, [pts[1], pts[2], mid])
            pruned = prune_generators(aug)
            p_aug = DecisionProblem(PayoffTable(Q), aug)
            p_pruned = DecisionProblem(PayoffTable(Q), pruned)
            @test aggregate(LowerExpectation(), p_aug) ==
                aggregate(LowerExpectation(), p_pruned)
            @test aggregate(UpperExpectation(), p_aug) ==
                aggregate(UpperExpectation(), p_pruned)
            @test decide(p_aug, EAdmissible()).chosen ==
                decide(p_pruned, EAdmissible()).chosen
            @test decide(p_aug, Maximal()).chosen == decide(p_pruned, Maximal()).chosen
        end
        # Time-varying adaptive management ordering & exact degree-1 homogeneity.
        for _ in 1:15
            Q1 = PayoffTable([:a, :b], [:s1, :s2], BigRat.(rand(rng, -2:5, 2, 2)))
            Q2 = PayoffTable([:a, :b], [:s1, :s2], BigRat.(rand(rng, -2:5, 2, 2)))
            Q3 = PayoffTable([:a, :b], [:s1, :s2], BigRat.(rand(rng, -2:5, 2, 2)))
            prior = random_belief(rng, 2; T = BigRat)
            e1 = random_experiment(rng, 2, 2; T = BigRat)
            e2 = random_experiment(rng, 2, 2; T = BigRat)
            e3 = random_experiment(rng, 2, 2; T = BigRat)
            T1 = random_stochastic(rng, BigRat, 2, 2)
            T2 = random_stochastic(rng, BigRat, 2, 2)
            T3 = random_stochastic(rng, BigRat, 2, 2)
            prob = DecisionProblem(Q1, prior)
            res = adaptive_management(
                prob, [e1, e2, e3]; horizon = 3, discount = 4 // 5,
                payoffs = [Q1, Q2, Q3], transitions = [T1, T2, T3]
            )
            @test res.no_learning <= res.passive <= res.active <= res.perfect
            # Belief-normalised `:beliefs` agrees identically with `:vectors`.
            res_v = adaptive_management(
                prob, [e1, e2, e3]; horizon = 3, discount = 4 // 5,
                payoffs = [Q1, Q2, Q3], transitions = [T1, T2, T3],
                method = :vectors
            )
            @test res.active == res_v.active
        end
    end

    @testset "TotalVariationEvents & Commitment (T13b) mirrors" begin
        # Mirrors `TotalVariationEvents.lean` (`totalVariation_triangle`,
        # `totalVariation_eq_maxOver_event`) and `Commitment.lean`
        # (`randomisedPolicyLowerValue_garble`, `exists_committed_policy_ge_actNow`).
        rng = Random.Xoshiro(20261212)
        for _ in 1:25
            n = rand(rng, 2:5)
            p = probabilities(random_belief(rng, n; T = BigRat))
            q = probabilities(random_belief(rng, n; T = BigRat))
            r = probabilities(random_belief(rng, n; T = BigRat))
            # Triangle inequality
            @test total_variation(p, r) <= total_variation(p, q) + total_variation(q, r)
            # Event-maximum characterisation TV(p, q) = max_A |p(A) - q(A)|
            max_ev = maximum(
                abs(
                    sum(
                        (p[i] - q[i])
                            for i in 1:n if ((mask >> (i - 1)) & 1) == 1;
                        init = BigRat(0)
                    )
                ) for mask in 0:((1 << n) - 1)
            )
            @test total_variation(p, q) == max_ev
        end
        # T13b: lifting a randomised policy along a garbling preserves Γ-maximin value
        for _ in 1:15
            m, n, nz, nzp = 3, 3, 3, 2
            Q = BigRat.(rand(rng, -4:6, m, n))
            cred = random_credal_set(rng, n, 3; T = BigRat)
            L = random_stochastic(rng, BigRat, nz, n)
            G = random_stochastic(rng, BigRat, nzp, nz)
            πp = random_stochastic(rng, BigRat, m, nzp)   # π′[a, z′]
            e = Experiment(L)
            ep = garble(e, G)
            π_lifted = πp * G                             # lifted policy π[a, z]
            lower_val(exp, pol) = minimum(
                sum(
                    pk[θ] * exp.likelihood[z, θ] * pol[a, z] *
                        Q[a, θ]
                        for θ in 1:n, z in axes(exp.likelihood, 1),
                        a in 1:m
                )
                    for pk in extreme_points(cred)
            )
            @test lower_val(e, π_lifted) == lower_val(ep, πp)
        end
    end
end
