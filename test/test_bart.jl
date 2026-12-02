# Tests for the BART weak-dependency extension (`ext/DecisionAnalysisBARTExt.jl`):
# `BARTRegression` EVPPI / EVPI / EVSI / CV against analytic benchmarks, plus
# `parameter_draws` and `SampleBelief` adapters for `BARTFit`.

@testset "BART regression needs BayesianAdditiveRegressionTrees.jl" begin
    @test Base.get_extension(DecisionAnalysis, :DecisionAnalysisBARTExt) === nothing
    p = voi_normal_sample(Xoshiro(1), 50)
    @test_throws MissingExtensionError evppi(p, :p1, BARTRegression())
    err = try
        evpi(p, BARTRegression())
    catch e
        e
    end
    @test err isa MissingExtensionError &&
        occursin("using BayesianAdditiveRegressionTrees", sprint(showerror, err))

    # Constructor validation.
    @test_throws ArgumentError BARTRegression(; ntrees = 0)
    @test_throws ArgumentError BARTRegression(; nburn = -1)
    @test_throws ArgumentError BARTRegression(; nsave = 0)
    @test_throws ArgumentError BARTRegression(; nthin = 0)
    @test_throws ArgumentError BARTRegression(; nchains = 0)
    @test_throws ArgumentError BARTRegression(; k = 0.0)
    @test_throws ArgumentError BARTRegression(; k = Inf)
    @test_throws ArgumentError BARTRegression(; seed = -1)
end

using BayesianAdditiveRegressionTrees: BayesianAdditiveRegressionTrees
const BART = BayesianAdditiveRegressionTrees

@testset "DecisionAnalysisBARTExt" begin
    @test Base.get_extension(DecisionAnalysis, :DecisionAnalysisBARTExt) !== nothing
    @test !any(id -> id.name == "Catlab", keys(Base.loaded_modules))

    @testset "EVPPI and EVPI against analytic normal benchmark" begin
        rng = Xoshiro(202651)
        prob = voi_normal_sample(rng, 800)
        method = BARTRegression(; ntrees = 30, nburn = 120, nsave = 120, seed = 7)

        e1 = evppi(prob, :p1, method)
        e2 = evppi(prob, :p2, method)
        e12 = evppi(prob, (:p1, :p2), method)
        epi = evpi(prob, method)

        truth1 = voi_normal_value(1.0)
        truth2 = voi_normal_value(2.0)
        truth12 = voi_normal_value(sqrt(5.0))

        @test e1.method === :BARTRegression
        @test isapprox(e1.value, truth1; atol = 0.06)
        @test isapprox(e2.value, truth2; atol = 0.1)
        @test isapprox(e12.value, truth12; atol = 0.12)
        @test isapprox(epi.value, e12.value; atol = 1.0e-12)
        @test e1.value <= e12.value + 0.05
        @test e2.value <= e12.value + 0.05

        # Diagnostics surfaced in details.
        @test e1.details.ntrees == 30
        @test e1.details.nburn == 120
        @test e1.details.nsave == 120
        @test e1.details.nchains == 1
        @test length(e1.details.mean_sigma) == 2
        @test e1.details.mean_sigma[1] == 0.0   # reference action is constant 0
        @test e1.details.mean_sigma[2] > 0.0
        @test length(e1.details.mean_leaves) == 2
        @test e1.details.variable_inclusion[1] === nothing
        @test e1.details.variable_inclusion[2].names == ["p1"]

        # Deterministic reproducibility with fixed seed.
        @test evppi(prob, :p1, method).value == e1.value

        # Weighted mean preservation for equal and unequal weights.
        w_eq = prob.belief.weights
        G_eq = fitted_conditional_means(
            method, (; p1 = prob.belief.draws.p1), prob.payoff.Q,
            w_eq
        )
        @test G_eq * w_eq ≈ prob.payoff.Q * w_eq atol = 1.0e-10

        raw_w = rand(Xoshiro(99), 800) .+ 0.2
        w_un = raw_w ./ sum(raw_w)
        G_un = fitted_conditional_means(
            method, (; p1 = prob.belief.draws.p1), prob.payoff.Q,
            w_un
        )
        @test G_un * w_un ≈ prob.payoff.Q * w_un atol = 1.0e-10
    end

    @testset "EVSI, categorical covariates, CV and regression_check" begin
        rng = Xoshiro(202652)
        n = 500
        p1 = 1.0 .+ randn(rng, n)
        p2 = 2.0 .* randn(rng, n)
        site = [i <= n ÷ 2 ? :north : :south for i in 1:n]
        effect = [s === :north ? 0.5 : -0.5 for s in site]
        Q = permutedims(hcat(zeros(n), p1 .- p2 .+ effect))
        prob = DecisionProblem(
            PayoffTable(Q; actions = [:ref, :act]),
            SampleBelief((; p1, p2, site)); baseline = :ref
        )
        method = BARTRegression(; ntrees = 25, nburn = 80, nsave = 80, seed = 11)

        # Mixed numeric + categorical EVPPI.
        emix = evppi(prob, (:p1, :site), method)
        @test emix.value > 0.0
        @test !emix.details.above_sample_evpi

        # EVSI by SummaryStatistics (high-noise vs low-noise study on p2).
        s_noisy = p2 .+ 3.0 .* randn(rng, n)
        s_clean = p2 .+ 0.3 .* randn(rng, n)
        evsi_noisy = evsi(prob, SummaryStatistics((; s = s_noisy); regression = method))
        evsi_clean = evsi(prob, SummaryStatistics((; s = s_clean); regression = method))
        @test evsi_noisy.value >= 0.0
        @test evsi_clean.value > evsi_noisy.value

        # EVSI by GaussianApproximation with BARTRegression.
        ga = evsi(prob, GaussianApproximation(:p2; n0 = 10, n = [5, 50], regression = method))
        @test length(ga) == 2
        @test ga[1].value <= ga[2].value + 1.0e-12
        @test ga[1].details.fit === :BARTRegression

        # Cross-validation with zero-weight held-out folds + regression_check + EVR.
        cmp = compare_regressions(
            prob, :p2, (; bart = method, spline = SplineRegression());
            folds = 3, seed = 5
        )
        @test length(cmp.methods) == 2
        @test all(isfinite(r.cv_error) for r in cmp.methods)
        @test cmp.methods[1].cv_r_squared > 0.5

        rc = regression_check(prob, :p2, method; bins = 5)
        @test rc.method === :BARTRegression
        @test isfinite(rc.r_squared) && rc.r_squared > 0.5

        evr = expected_variance_reduction(
            prob.belief, :p2; quantity = vec(Q[2, :]),
            method = method
        )
        @test 0.0 < evr.share <= 1.0
    end

    @testset "parameter_draws and SampleBelief from BARTFit" begin
        rng = Xoshiro(202653)
        n = 80
        X = hcat(randn(rng, n), randn(rng, n))
        y = 2.0 .* X[:, 1] .- X[:, 2] .+ 0.25 .* randn(rng, n)
        fit = BART.bart(X, y; ntrees = 15, nburn = 50, nsave = 40, nchains = 2, seed = 13)

        # Default single-argument SampleBelief(::BARTFit) and parameter_draws(::BARTFit).
        d = parameter_draws(fit)
        @test d isa NamedTuple
        @test haskey(d, :mean_fitted)
        @test haskey(d, :sigma)
        @test haskey(d, :nleaves)
        @test length(d.sigma) == 80
        @test all(>(0), d.sigma)
        @test isapprox(
            sum(d.mean_fitted) / length(d.mean_fitted),
            sum(BART.fitted(fit)) / n; atol = 1.0e-10
        )
        @test d == parameter_draws(fit)

        sb = SampleBelief(fit)
        @test sb isa SampleBelief
        @test length(sb.weights) == 80
        @test sum(sb.weights) == 1

        # Subsampling.
        sb_sub = SampleBelief(fit; n = 30, seed = 4)
        @test length(sb_sub.weights) == 30
        @test sb_sub == SampleBelief(fit; n = 30, seed = 4)
        @test_throws ArgumentError parameter_draws(fit; n = 0)

        # Prediction draws at explicit points Xnew (both mean function & posterior predictive).
        Xnew = [-1.0 0.0; 1.0 0.0]
        sb_x = SampleBelief(fit, Xnew; names = [:low, :high])
        @test keys(sb_x.draws) == (:low, :high, :sigma)
        preds = BART.predict(fit, Xnew)
        @test isapprox(sum(sb_x.draws.low) / 80, preds[1]; atol = 1.0e-10)
        @test isapprox(sum(sb_x.draws.high) / 80, preds[2]; atol = 1.0e-10)
        @test sb_x.draws.high[1] != sb_x.draws.low[1]

        d_pred = parameter_draws(fit, Xnew; predictive = true, seed = 17, include_sigma = false)
        @test keys(d_pred) == (:y_1, :y_2)
        @test d_pred ==
            parameter_draws(fit, Xnew; predictive = true, seed = 17, include_sigma = false)
        @test d_pred.y_1 != sb_x.draws.low

        # Probes retention directly feeds SampleBelief(fit_probes).
        fit_probes = BART.bart(
            X, y; ntrees = 15, nburn = 30, nsave = 25, seed = 19,
            retain = (:trees, :probes), probes = Xnew
        )
        sb_p = SampleBelief(fit_probes)
        @test keys(sb_p.draws) == (:probe_1, :probe_2, :sigma)
        @test length(sb_p.weights) == 25

        # End-to-end decision problem driven by SampleBelief(fit, Xnew).
        Q_surr = vcat(zeros(1, 80), permutedims(sb_x.draws.high .- sb_x.draws.low))
        dp = DecisionProblem(
            PayoffTable(Q_surr; actions = [:low_site, :high_site]), sb_x;
            baseline = :low_site
        )
        @test first_choice(decide(dp, MaxExpectedUtility())) === :high_site
    end
end
