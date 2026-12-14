# Emergency vaccination and two-patch wastewater surveillance: sample-based EVSI and optimal design
Simon Frost

- [Motivation](#motivation)
- [Part 1: Emergency FMD vaccination capacity (`CountStudy`,
  `MvNormalStudy`, and three EVSI
  methods)](#part-1-emergency-fmd-vaccination-capacity-countstudy-mvnormalstudy-and-three-evsi-methods)
  - [Comparing `SummaryStatistics`, `ImportanceSampling`, and conjugate
    `MomentMatching`](#comparing-summarystatistics-importancesampling-and-conjugate-momentmatching)
  - [Optimal surveillance sample size (`enbs_curve` &
    `optimal_sample_size(; smooth = true)`)](#optimal-surveillance-sample-size-enbs_curve--optimal_sample_size-smooth--true)
- [Part 2: Two-patch coupled wastewater surveillance (Impalli et
  al. 2025)](#part-2-two-patch-coupled-wastewater-surveillance-impalli-et-al-2025)
  - [1. Switching from two-patch to single-patch WES and non-monotonic
    ENGS](#1-switching-from-two-patch-to-single-patch-wes-and-non-monotonic-engs)
  - [2. False positives and the interior optimal shutdown
    threshold](#2-false-positives-and-the-interior-optimal-shutdown-threshold)
- [What to take away](#what-to-take-away)

## Motivation

When an exotic livestock or human pathogen threatens a connected
landscape, surveillance decisions arise at two distinct stages:

1.  **Pre-intervention parameter learning (sample-based EVSI):** during
    an emerging foot-and-mouth disease (FMD) outbreak, veterinary
    authorities must choose emergency ring-vaccination radii and
    deployment capacity before knowing the exact farm-to-farm
    transmission rate, vaccine efficacy, or operational deployment speed
    (Bradbury et al. 2017, *PLOS Computational Biology* 13:e1005318).
    Built-in study designs (`CountStudy`, `MvNormalStudy`) let us
    compare all three sample-based EVSI estimators — `SummaryStatistics`
    (Strong et al. 2015), `ImportanceSampling` with Pareto-smoothed
    $\hat{k}$ and ESS diagnostics (Menzies 2016; Vehtari et al. 2024),
    and conjugate `MomentMatching` (Heath et al. 2018) — and pick an
    optimal surveillance sample size via `enbs_curve` and
    `optimal_sample_size(; smooth = true)`.
2.  **Spatial wastewater and environmental surveillance (WES) design:**
    before an outbreak is even recognised, how should limited sampling
    effort be allocated across two coupled patches with asymmetric
    growth rates, setup costs, and false-positive shutdown risks?
    Impalli et al. (2025, *PLOS Computational Biology* 21:e1012858)
    analysed this two-patch coupled outbreak model and uncovered three
    striking properties: switching from two-patch to single-patch
    surveillance as patch coupling $\eta$ rises, non-monotonic expected
    net gain of sampling (ENGS) with respect to $\eta$, and an interior
    optimal shutdown-trigger threshold under false-positive risk.

**Provenance:** Part 1 is an **illustrative** FMD ring-vaccination
capacity model motivated by Bradbury et al. (2017), expressed in
**uninfected farms per 1,000-farm livestock district** against an
explicit `:cull_only` baseline (no monetary prices). Part 2 reconstructs
the two-patch WES differential equation, cost weights, and parameter
sets of Impalli et al. (2025, Figs. 2, 4 & 5) inside
`DecisionAnalysis.jl` against an explicit `:no_wes` baseline
(qualitative comparison against figures only; no published numerical
table is replicated — see `validation/README.md`).

## Part 1: Emergency FMD vaccination capacity (`CountStudy`, `MvNormalStudy`, and three EVSI methods)

Consider a 1,000-farm livestock district facing an exotic FMD incursion.
Five control portfolios compete:

- `:cull_only` (baseline): stamping-out of detected infected premises
  (IPs) only;
- `:ring_5km`: IP culling plus 5 km emergency ring vaccination;
- `:ring_10km`: IP culling plus 10 km emergency ring vaccination;
- `:suppressive_wide`: district-wide preemptive vaccination (high
  vaccination overhead, strong protection against fast transmission);
- `:targeted_high_risk`: priority vaccination of large hub farms and
  livestock markets.

Three uncertain parameters drive the outbreak:

- `beta_rate` $\sim \text{Gamma}(\text{shape} = 6, \text{rate} = 2)$
  (mean 3.0 secondary farm exposures per index farm-week);
- `(vaccine_eff, deploy_speed)` $\sim \mathcal{N}(\mu_0, \Sigma_0)$,
  correlated operational and immunological parameters measuring
  real-world field vaccine effectiveness and daily vaccination team
  throughput (normalised scale).

``` julia
using DecisionAnalysis
using Random: Xoshiro, randn
include(joinpath("..", "_common.jl"))

sample_mean(x) = sum(x) / length(x)

function chol2x2(S::Matrix{Float64})
    l11 = sqrt(S[1, 1])
    l21 = S[2, 1] / l11
    l22 = sqrt(S[2, 2] - l21^2)
    return [l11 0.0; l21 l22]
end

# Exact 2×2 matrix exponential of symmetric [r1 η; η r2] * dt
function exp_sym2x2(r1::Float64, r2::Float64, η::Float64, dt::Float64)
    μ = 0.5 * (r1 + r2)
    δ = 0.5 * (r1 - r2)
    ω = hypot(δ, η)
    eμ = exp(μ * dt)
    c = cosh(ω * dt)
    s = ω > 0 ? sinh(ω * dt) / ω : dt
    return eμ .* [c + s * δ  s * η;
                  s * η      c - s * δ]
end

const FMD_ACTIONS = [:cull_only, :ring_5km, :ring_10km,
                     :suppressive_wide, :targeted_high_risk]

# Uninfected farms remaining (out of 1,000) minus vaccination-diversion farm-equivalents
function fmd_uninfected(action::Symbol, beta_rate::Float64,
                        vaccine_eff::Float64, deploy_speed::Float64)
    ve = clamp(vaccine_eff, 0.25, 0.98)
    ds = clamp(deploy_speed, 0.20, 1.80)
    # Effective epidemic spread index and control suppression by action (illustrative)
    eff_beta, overhead = if action === :cull_only
        (beta_rate, 0.0)
    elseif action === :ring_5km
        (beta_rate * (1.0 - 0.34 * ve * min(1.2, ds)), 22.0)
    elseif action === :ring_10km
        (beta_rate * (1.0 - 0.56 * ve * min(1.15, 0.90 * ds)), 80.0)
    elseif action === :suppressive_wide
        (beta_rate * (1.0 - 0.78 * ve * min(1.05, 0.78 * ds)), 155.0)
    else # :targeted_high_risk
        (beta_rate * (1.0 - 0.48 * ve * min(1.25, 1.10 * ds)), 62.0)
    end
    # Final attack size rises nonlinearly once effective transmission crosses threshold ~1.65
    attack_frac = 1.0 / (1.0 + exp(-1.8 * (eff_beta - 1.65)))
    return 1000.0 * (1.0 - 0.78 * attack_frac) - overhead
end

# Exact conjugate prior sampling without external distribution packages:
# Gamma(6, rate=2) = Erlang(6, rate=2); MvNormal(μ0, Σ0) via Cholesky factor.
const PRIOR_GAMMA = (; shape = 6.0, rate = 2.0)
const PRIOR_MVN = (; mean = [0.70, 0.90],
                     covariance = [0.0196 0.0100;
                                   0.0100 0.0625])

rng = Xoshiro(42)
S = 1500
beta_draws = [sum(-log(rand(rng)) for _ in 1:6) / PRIOR_GAMMA.rate for _ in 1:S]
L0 = chol2x2(PRIOR_MVN.covariance)
Z = randn(rng, 2, S)
mvn_draws = PRIOR_MVN.mean .+ L0 * Z
draws_fmd = (; beta_rate = beta_draws,
               vaccine_eff = vec(mvn_draws[1, :]),
               deploy_speed = vec(mvn_draws[2, :]))

Q_fmd = [fmd_uninfected(a, draws_fmd.beta_rate[i], draws_fmd.vaccine_eff[i],
                        draws_fmd.deploy_speed[i])
         for a in FMD_ACTIONS, i in 1:S]
belief_fmd = SampleBelief(draws_fmd)
prob_fmd = DecisionProblem(PayoffTable(FMD_ACTIONS, state_labels(belief_fmd), Q_fmd),
                           belief_fmd; baseline = :cull_only)

gains_fmd = expected_gain_estimates(prob_fmd)
md_table(["strategy", "expected uninfected farms", "gain over :cull_only", "SE (gain)"],
         [[g.action, sample_mean(Q_fmd[i, :]), g.value, g.standard_error]
          for (i, g) in enumerate(gains_fmd)]; digits = 2)
```

| strategy | expected uninfected farms | gain over :cull_only | SE (gain) |
|:---|---:|---:|---:|
| `cull_only` | 370.51 | 0 | 0 |
| `ring_5km` | 444.88 | 74.36 | 1.66 |
| `ring_10km` | 455.84 | 85.33 | 2.69 |
| `suppressive_wide` | 430.95 | 60.44 | 3.39 |
| `targeted_high_risk` | 478.94 | 108.43 | 2.66 |

First we compute overall EVPI and per-parameter EVPPI so we know the
theoretical ceiling for any epidemiological or operational field study:

``` julia
evpi_fmd = evpi(prob_fmd, SampleAverage())
evppi_beta = evppi(prob_fmd, :beta_rate, SplineRegression())
evppi_ops = evppi(prob_fmd, (:vaccine_eff, :deploy_speed), SplineRegression())

voi_table(["EVPI (all three parameters)" => evpi_fmd,
           "EVPPI (`beta_rate`)" => evppi_beta,
           "EVPPI (`vaccine_eff`, `deploy_speed`)" => evppi_ops]; digits = 2)
```

| estimate | value | standard error | act-now bias | cell-noise bias |
|:---|---:|---:|---:|---:|
| EVPI (all three parameters) | 11.72 | 0.66 | 0 | 0 |
| EVPPI (`beta_rate`) | 2.73 | 0.36 | 0 | \- |
| EVPPI (`vaccine_eff`, `deploy_speed`) | 6.04 | 0.67 | 0 | \- |

### Comparing `SummaryStatistics`, `ImportanceSampling`, and conjugate `MomentMatching`

Now we compare all three EVSI estimators on two concrete field studies:

1.  **Epidemiological contact-tracing count study
    (`CountStudy(:beta_rate; n = 20)`):** observing secondary farm
    exposures across $n = 20$ index farms, with conjugate
    `Gamma(shape = 6, rate = 2)` posterior;
2.  **Joint field-efficacy and deployment-speed trial
    (`MvNormalStudy([:vaccine_eff, :deploy_speed]; n = 15, covariance = Σ_obs)`):**
    observing paired vaccination-team performance and seroconversion
    across $n = 15$ pilot herds, with conjugate bivariate normal
    posterior.

``` julia
# Payoff callback for MomentMatching: takes one parameter draw θ (with all model parameters)
# and returns a vector of payoffs, one per action.
fmd_payoffs(θ) = [fmd_uninfected(a, θ.beta_rate, θ.vaccine_eff, θ.deploy_speed)
                  for a in FMD_ACTIONS]

study_count = CountStudy(:beta_rate; n = 20)
es_cnt_ss = evsi(prob_fmd, SummaryStatistics(prob_fmd, study_count; seed = 421))
es_cnt_is = evsi(prob_fmd, ImportanceSampling(prob_fmd, study_count; seed = 422))
es_cnt_mm = evsi(prob_fmd, MomentMatching(study_count; payoffs = fmd_payoffs,
                                          prior = PRIOR_GAMMA, nested = 40,
                                          posterior_draws = 600); seed = 423)

Σ_obs = [0.0625 0.0150;
         0.0150 0.1600]
study_mvn = MvNormalStudy([:vaccine_eff, :deploy_speed]; n = 15, covariance = Σ_obs)
es_mvn_ss = evsi(prob_fmd, SummaryStatistics(prob_fmd, study_mvn; seed = 424))
es_mvn_is = evsi(prob_fmd, ImportanceSampling(prob_fmd, study_mvn; seed = 425))
es_mvn_mm = evsi(prob_fmd, MomentMatching(study_mvn; payoffs = fmd_payoffs,
                                          prior = PRIOR_MVN, nested = 40,
                                          posterior_draws = 600); seed = 426)

md_table(["study & method", "EVSI (farms)", "SE", "extra diagnostic"],
         [["CountStudy (n=20) — SummaryStatistics", es_cnt_ss.value, es_cnt_ss.standard_error,
           "degree=$(es_cnt_ss.details.degree), knots=$(es_cnt_ss.details.knots)"],
          ["CountStudy (n=20) — ImportanceSampling", es_cnt_is.value, es_cnt_is.standard_error,
           "med ESS=$(round(es_cnt_is.details.median_ess; digits=0)), med k̂=$(round(es_cnt_is.details.median_pareto_k; digits=2))"],
          ["CountStudy (n=20) — MomentMatching", es_cnt_mm.value, es_cnt_mm.standard_error,
           "var ratio=$(round(es_cnt_mm.details.variance_ratio; digits=2))"],
          ["MvNormalStudy (n=15) — SummaryStatistics", es_mvn_ss.value, es_mvn_ss.standard_error,
           "degree=$(es_mvn_ss.details.degree), knots=$(es_mvn_ss.details.knots)"],
          ["MvNormalStudy (n=15) — ImportanceSampling", es_mvn_is.value, es_mvn_is.standard_error,
           "med ESS=$(round(es_mvn_is.details.median_ess; digits=0)), med k̂=$(round(es_mvn_is.details.median_pareto_k; digits=2))"],
          ["MvNormalStudy (n=15) — MomentMatching", es_mvn_mm.value, es_mvn_mm.standard_error,
           "var ratio=$(round(es_mvn_mm.details.variance_ratio; digits=2))"]]; digits = 2)
```

| study & method | EVSI (farms) | SE | extra diagnostic |
|:---|---:|---:|---:|
| CountStudy (n=20) — SummaryStatistics | 1.87 | 0.29 | degree=3, knots=2 |
| CountStudy (n=20) — ImportanceSampling | 2.12 | 0.28 | med ESS=525.0, med k̂=-1.54 |
| CountStudy (n=20) — MomentMatching | 1.97 | 0.84 | var ratio=0.9 |
| MvNormalStudy (n=15) — SummaryStatistics | 4.3 | 0.64 | degree=3, knots=2 |
| MvNormalStudy (n=15) — ImportanceSampling | 4.08 | 0.54 | med ESS=232.0, med k̂=-0.62 |
| MvNormalStudy (n=15) — MomentMatching | 2.48 | 1.81 | var ratio=0.85 |

On the scalar `CountStudy (n = 20)`, all three estimators sit close
together (`SummaryStatistics` 1.87, `ImportanceSampling` 2.12, and
`MomentMatching` 1.97 farms). On the bivariate `MvNormalStudy (n = 15)`,
`SummaryStatistics` (4.3) and `ImportanceSampling` (4.08) agree closely,
whereas `MomentMatching` yields a lower and more uncertain point
estimate (2.48, SE 1.81) with `nested = 40` outer evaluations. The
Pareto-smoothed importance-sampling diagnostics (`median_pareto_k` well
below `0.5` and high `median_ess`) confirm that importance weights are
well behaved.

### Optimal surveillance sample size (`enbs_curve` & `optimal_sample_size(; smooth = true)`)

Next we sweep the epidemiological contact-tracing study over ten sample
sizes $n \in \{2, 4, 8, 12, 18, 25, 35, 50, 75, 100\}$ index farms,
compute `enbs_curve` across a regional outbreak spanning
`population = 10` livestock districts with illustrative surveillance
diversion cost `setup_cost = 4.0` and `per_sample_cost = 0.25`
farm-equivalents per traced farm, and apply
`optimal_sample_size(; smooth = true)` to remove Monte Carlo jitter
along the flat top of the ENBS curve.

``` julia
n_grid = [2, 4, 8, 12, 18, 25, 35, 50, 75, 100]
evsi_grid = [evsi(prob_fmd, SummaryStatistics(prob_fmd, CountStudy(:beta_rate; n = n);
                                              seed = 500 + n))
             for n in n_grid]
curve = enbs_curve(evsi_grid; n = n_grid, setup_cost = 4.0, per_sample_cost = 0.25,
                   population = 10)
opt_raw = optimal_sample_size(curve; near = 0.05, smooth = false)
opt_smooth = optimal_sample_size(curve; near = 0.05, smooth = true)

md_table(["selector", "optimal n*", "ENBS (farm-equiv.)", "5% near-optimal range"],
         [["Discrete grid (`smooth = false`)", opt_raw.n, opt_raw.enbs,
           "[$(opt_raw.lower), $(opt_raw.upper)]"],
          ["Smoothed spline (`smooth = true`)", opt_smooth.n, opt_smooth.enbs,
           "[$(opt_smooth.lower), $(opt_smooth.upper)]"]]; digits = 2)
```

| selector | optimal n\* | ENBS (farm-equiv.) | 5% near-optimal range |
|:---|---:|---:|---:|
| Discrete grid (`smooth = false`) | 18 | 11.36 | \[18, 25\] |
| Smoothed spline (`smooth = true`) | 25 | 11.57 | \[19, 33\] |

``` julia
p1 = Plots.plot(n_grid, [e.value for e in evsi_grid]; lw = 2.5, marker = :circle,
                label = "CountStudy EVSI (per district)",
                xlabel = "Traced index farms (n)",
                ylabel = "EVSI (uninfected farms / district)",
                title = "EVSI vs. sample size", legend = :bottomright)
Plots.hline!(p1, [evppi_beta.value]; ls = :dash, color = :grey,
             label = "EVPPI(beta_rate) ceiling")

p2 = Plots.plot(n_grid, [r.enbs for r in curve]; lw = 2.5, marker = :square,
                color = :forestgreen, label = "Regional ENBS (10 districts)",
                xlabel = "Traced index farms (n)",
                ylabel = "ENBS (farm-equivalents)",
                title = "Expected net benefit of sampling", legend = :topright)
Plots.vline!(p2, [opt_smooth.n]; ls = :dot, color = :crimson,
             label = "Smoothed n* = $(opt_smooth.n)")
Plots.hline!(p2, [0.0]; ls = :dash, color = :grey, label = "")
png_figure(Plots.plot(p1, p2; layout = (1, 2), size = (860, 360),
                      bottom_margin = 6Plots.mm, left_margin = 5Plots.mm))
```

![](42_ecology_bradbury_fmd_vaccination_files/figure-commonmark/cell-6-output-1.png)

Notice the wide 5% near-optimal plateau around $n^*$: tracing roughly
15–30 index farms captures over 95% of the maximum achievable net
benefit, whereas pushing to 100 farms drives ENBS negative as
diminishing marginal precision fails to cover tracing overhead.

------------------------------------------------------------------------

## Part 2: Two-patch coupled wastewater surveillance (Impalli et al. 2025)

Before an outbreak is clinically detected, public-health agencies must
decide **where** and **how often** to run wastewater and environmental
surveillance (WES). Impalli et al. (2025, *PLOS Comput. Biol.*
21:e1012858) formulated a two-patch transient epidemic model with
exponentially distributed pathogen arrival ($\lambda_1, \lambda_2$),
linearised coupled spread:

$$\frac{d}{dt}\begin{pmatrix}I_1\\I_2\end{pmatrix} = \begin{pmatrix}r_1 & \eta \\ \eta & r_2\end{pmatrix}\begin{pmatrix}I_1\\I_2\end{pmatrix},$$

and ten independent environmental samples per testing day in each
monitored patch, each detecting the pathogen with probability equal to
the local infected fraction $I_i(t)/N_i$ (or false-positive probability
$p_{\text{fp}}$ prior to arrival). Once at least $m$ of the 10 samples
test positive on a scheduled testing day, both patches shut down
immediately; otherwise the outbreak runs to day 100 and infects the full
population $N_1 + N_2$.

Using the exact published asymmetric-dynamics parameters of Impalli et
al. (2025, Figs. 2, 4 & 5: $N_1 = N_2 = 5{,}000$,
$\lambda_1 = \lambda_2 = 0.15\text{ day}^{-1}$, $r_1 = 0.4$,
$r_2 = 0.2\text{ day}^{-1}$, $k_1 = k_2 = 50$, $a_1 = a_2 = 50$,
$C_{I,1} = C_{I,2} = 10$, $C_{S,1} = C_{S,2} = 5$), we frame candidate
WES protocols as actions in a `DecisionAnalysis.jl` problem with
`:no_wes` as the baseline. Because expected total cost is negated as
payoff, `expected_gain_over_baseline` is **identically the global
expected net gain of sampling ($\text{ENGS}$)** of each WES design!

``` julia
# Precompute deterministic coupled-patch epidemic trajectories (quarter-day steps, 100 days)
function patch_trajectories(r1::Float64, r2::Float64, η::Float64;
                            N::Float64 = 5000.0, Tmax::Float64 = 100.0, dt::Float64 = 0.25)
    steps = Int(round(Tmax / dt))
    E = exp_sym2x2(r1, r2, η, dt)
    # Origin in patch 1 vs origin in patch 2 (1 initial infection)
    traj1 = Matrix{Float64}(undef, 2, steps + 1)
    traj2 = Matrix{Float64}(undef, 2, steps + 1)
    traj1[:, 1] = [1.0, 0.0]
    traj2[:, 1] = [0.0, 1.0]
    for s in 1:steps
        v1 = E * view(traj1, :, s)
        v2 = E * view(traj2, :, s)
        traj1[1, s + 1] = min(N, v1[1]); traj1[2, s + 1] = min(N, v1[2])
        traj2[1, s + 1] = min(N, v2[1]); traj2[2, s + 1] = min(N, v2[2])
    end
    return traj1, traj2
end

# Exact binomial tail P(Bin(10, p) >= m) for 10 independent WES samples per test day
function binom_tail10(p::Float64, m::Int)
    p <= 0.0 && return 0.0
    p >= 1.0 && return 1.0
    prob = 0.0
    for k in m:10
        prob += binomial(10, k) * p^k * (1.0 - p)^(10 - k)
    end
    return prob
end

# Expected total cost (negative payoff) of a two-patch WES protocol with testing periods
# (τ1, τ2) in days (Inf = no WES in that patch), evaluated via exact integration over
# Monte Carlo arrival times (common random numbers across protocols!).
function wes_expected_cost(τ1::Float64, τ2::Float64, traj1, traj2,
                           arrivals::Vector{Float64}, origins::Vector{Int};
                           N::Float64 = 5000.0, k1::Float64 = 50.0, k2::Float64 = 50.0,
                           a1::Float64 = 50.0, a2::Float64 = 50.0,
                           CI::Float64 = 10.0, CS::Float64 = 5.0,
                           fp::Float64 = 0.0, threshold::Int = 1,
                           dt::Float64 = 0.25, Tmax::Float64 = 100.0)
    steps = size(traj1, 2) - 1
    f1 = isfinite(τ1) ? 1.0 / τ1 : 0.0
    f2 = isfinite(τ2) ? 1.0 / τ2 : 0.0
    setup = (f1 > 0 ? k1 : 0.0) + (f2 > 0 ? k2 : 0.0)
    if f1 == 0.0 && f2 == 0.0
        # No surveillance: epidemic eventually saturates both patches (Impalli et al. 2025)
        return 2.0 * N * CI
    end
    step1 = isfinite(τ1) ? max(1, Int(round(τ1 / dt))) : 0
    step2 = isfinite(τ2) ? max(1, Int(round(τ2 / dt))) : 0
    p_fp_day = binom_tail10(fp, threshold)
    total_cost = 0.0
    nsim = length(arrivals)
    @inbounds for sim in 1:nsim
        t_arr = arrivals[sim]
        arr_idx = floor(Int, t_arr / dt)
        traj = origins[sim] == 1 ? traj1 : traj2
        surv = 1.0          # probability no shutdown has occurred yet
        e_cost = setup
        for s in 1:steps
            test1 = step1 > 0 && (s % step1 == 0)
            test2 = step2 > 0 && (s % step2 == 0)
            (test1 || test2) || continue
            t_now = s * dt
            # Testing expenditure incurred conditional on still operating
            test_fee = (test1 ? a1 : 0.0) + (test2 ? a2 : 0.0)
            e_cost += surv * test_fee
            if s <= arr_idx
                # Before arrival: only false positive can trigger premature shutdown
                q_no = (test1 ? (1.0 - p_fp_day) : 1.0) * (test2 ? (1.0 - p_fp_day) : 1.0)
                p_trig = 1.0 - q_no
                if p_trig > 0.0
                    e_cost += surv * p_trig * (2.0 * N * CS)
                    surv *= q_no
                end
            else
                age = min(steps, s - arr_idx)
                i1 = traj[1, age + 1]
                i2 = traj[2, age + 1]
                p1 = test1 ? binom_tail10(i1 / N, threshold) : 0.0
                p2 = test2 ? binom_tail10(i2 / N, threshold) : 0.0
                q_no = (1.0 - p1) * (1.0 - p2)
                p_trig = 1.0 - q_no
                if p_trig > 0.0
                    e_cost += surv * p_trig * (CI * (i1 + i2))
                    surv *= q_no
                end
            end
            surv < 1e-9 && break
        end
        if surv > 1e-9
            e_cost += surv * (2.0 * N * CI)
        end
        total_cost += e_cost
    end
    return total_cost / nsim
end
```

    wes_expected_cost (generic function with 1 method)

Notice the exactness gain of integrating detection probabilities
analytically along each arrival-time draw (Rao–Blackwellisation): 400
arrival draws match tens of thousands of raw Bernoulli simulations with
near-zero Monte Carlo noise.

### 1. Switching from two-patch to single-patch WES and non-monotonic ENGS

We sweep patch coupling
$\eta \in \{0.0005, 0.001, 0.003, 0.005, 0.01, 0.03, 0.08, 0.20\}$
across a grid of candidate two-patch and one-patch WES protocols
(testing periods in days: `0.5, 1, 2, 3, 4, 6, Inf`) with zero false
positives, wrapping each coupling regime in a `DecisionProblem` with
baseline `:no_wes` so `expected_gain_over_baseline` gives the exact
global ENGS!

``` julia
rng_w = Xoshiro(2025)
N_ARR = 400
# Arrival rate λ_tot = λ1 + λ2 = 0.30 / day; symmetric arrival probability 0.5 per patch
arrivals = [-log(rand(rng_w)) / 0.30 for _ in 1:N_ARR]
origins = [rand(rng_w) < 0.5 ? 1 : 2 for _ in 1:N_ARR]

periods = [0.5, 1.0, 2.0, 3.0, 4.0, 6.0, Inf]
wes_protocols = Pair{Symbol, Tuple{Float64, Float64}}[:no_wes => (Inf, Inf)]
for τ1 in periods, τ2 in periods
    (isinf(τ1) && isinf(τ2)) && continue
    lbl = Symbol("p1_", isinf(τ1) ? "none" : string(τ1),
                 "_p2_", isinf(τ2) ? "none" : string(τ2))
    push!(wes_protocols, lbl => (τ1, τ2))
end

etas = [0.0005, 0.001, 0.003, 0.005, 0.01, 0.03, 0.08, 0.20]
eta_rows = map(etas) do η
    t1, t2 = patch_trajectories(0.4, 0.2, η)
    costs = [wes_expected_cost(τ[1], τ[2], t1, t2, arrivals, origins)
             for (_, τ) in wes_protocols]
    # Payoff = -cost so DecisionAnalysis maximises net value; gain over :no_wes = ENGS!
    pt = PayoffTable(first.(wes_protocols), [:expected], reshape(-costs, :, 1))
    prob = DecisionProblem(pt, PointBelief(:expected); baseline = :no_wes)
    best = first_choice(decide(prob, MaxExpectedUtility()))
    gains = Dict(first.(wes_protocols) .=> expected_gain_over_baseline(prob))
    τ_best = Dict(wes_protocols)[best]
    n_patches = (isfinite(τ_best[1]) ? 1 : 0) + (isfinite(τ_best[2]) ? 1 : 0)
    (η = η, best = best, τ1 = τ_best[1], τ2 = τ_best[2],
     patches = n_patches, min_cost = minimum(costs), max_engs = gains[best])
end

md_table(["coupling η", "optimal protocol", "patches monitored",
          "min total cost", "max global ENGS"],
         [[string(r.η), r.best, r.patches, r.min_cost, r.max_engs] for r in eta_rows]; digits = 1)
```

| coupling η | optimal protocol | patches monitored | min total cost | max global ENGS |
|:-----------|-----------------:|------------------:|---------------:|----------------:|
| 0.0005     |  `p1_1.0_p2_1.0` |                 2 |           3570 |           96430 |
| 0.001      |  `p1_0.5_p2_3.0` |                 2 |           3547 |           96453 |
| 0.003      | `p1_0.5_p2_none` |                 1 |         3207.8 |         96792.2 |
| 0.005      | `p1_0.5_p2_none` |                 1 |         3085.5 |         96914.5 |
| 0.01       | `p1_0.5_p2_none` |                 1 |         2957.7 |         97042.3 |
| 0.03       | `p1_0.5_p2_none` |                 1 |         2858.4 |         97141.6 |
| 0.08       | `p1_0.5_p2_none` |                 1 |         2956.2 |         97043.8 |
| 0.2        | `p1_0.5_p2_none` |                 1 |         3403.5 |         96596.5 |

Look closely at the two qualitative discoveries of Impalli et al. (2025)
reconstructed from their model equations (compared qualitatively against
Figs. 2, 4, and 5; no published numbers are replicated — see
`validation/README.md`):

1.  **Two-patch to one-patch switch:** at weak coupling
    ($\eta \le 0.001$), both patches must be monitored (`patches = 2`),
    because an outbreak originating in the slower patch 2 would grow too
    large before spilling into patch 1. Once coupling reaches
    $\eta \ge 0.003$, it becomes optimal to **drop patch 2 completely**
    and sample fast-growing patch 1 twice as frequently (`τ₁ = 0.5` day
    vs. `1.0` day at $\eta = 0.0005$)!
2.  **Non-monotonic global ENGS:** as $\eta$ rises from $0.0005$ to
    $0.20$, maximum ENGS first *rises* (stronger mixing delivers quicker
    spillover into monitored patch 1 and saves patch 2’s surveillance
    cost, peaking near $\eta = 0.03$) and then *falls* at high coupling
    ($\eta \ge 0.08$) as rapid cross-patch transmission amplifies total
    infections before shutdown!

### 2. False positives and the interior optimal shutdown threshold

Finally, we explore the qualitative pattern of Fig. 4 of Impalli et
al. (2025) at $\eta = 0.01$ with false-positive risk
$p_{\text{fp}} = 0.02$ per sample and premature shutdown cost $C_S = 5$
per capita ($50{,}000$ per false alarm across both patches), sweeping
the shutdown trigger threshold $m \in \{1, 2, 3, 4\}$ positive samples
out of 10:

``` julia
t1_01, t2_01 = patch_trajectories(0.4, 0.2, 0.01)
thresh_grid = [1, 2, 3, 4]
fp_rows = map(thresh_grid) do m
    costs = [wes_expected_cost(τ[1], τ[2], t1_01, t2_01, arrivals, origins;
                               fp = 0.02, threshold = m)
             for (_, τ) in wes_protocols]
    pt = PayoffTable(first.(wes_protocols), [:expected], reshape(-costs, :, 1))
    prob = DecisionProblem(pt, PointBelief(:expected); baseline = :no_wes)
    best = first_choice(decide(prob, MaxExpectedUtility()))
    gains = Dict(first.(wes_protocols) .=> expected_gain_over_baseline(prob))
    τ_best = Dict(wes_protocols)[best]
    n_patches = (isfinite(τ_best[1]) ? 1 : 0) + (isfinite(τ_best[2]) ? 1 : 0)
    (m = m, best = best, patches = n_patches, min_cost = minimum(costs),
     max_engs = gains[best])
end

md_table(["positive-sample threshold m (of 10)", "optimal protocol (fp = 2%)",
          "patches", "min total cost", "max global ENGS"],
         [[r.m, r.best, r.patches, r.min_cost, r.max_engs] for r in fp_rows]; digits = 1)
```

| positive-sample threshold m (of 10) | optimal protocol (fp = 2%) | patches | min total cost | max global ENGS |
|:---|---:|---:|---:|---:|
| 1 | `p1_3.0_p2_none` | 1 | 11888.9 | 88111.1 |
| 2 | `p1_1.0_p2_none` | 1 | 11151.4 | 88848.6 |
| 3 | `p1_0.5_p2_none` | 1 | 13580.8 | 86419.2 |
| 4 | `p1_0.5_p2_none` | 1 | 19340.1 | 80659.9 |

``` julia
p_eta = Plots.plot(etas, [r.max_engs / 1000 for r in eta_rows];
                   xscale = :log10, lw = 2.5, marker = :circle, color = :steelblue,
                   label = "Max global ENGS (fp = 0)",
                   xlabel = "Patch coupling η (log scale)",
                   ylabel = "Max global ENGS (thousands)",
                   title = "Non-monotonic ENGS vs. patch coupling", legend = :bottomleft)
p_fp = Plots.plot(thresh_grid, [r.min_cost / 1000 for r in fp_rows];
                  lw = 2.5, marker = :diamond, color = :darkorange,
                  label = "Minimum total cost (fp = 2%)",
                  xlabel = "Shutdown threshold m (positive samples of 10)",
                  ylabel = "Minimum total cost (thousands)",
                  title = "False-positive vs. false-negative threshold", legend = :topright)
png_figure(Plots.plot(p_eta, p_fp; layout = (1, 2), size = (860, 360),
                      bottom_margin = 6Plots.mm, left_margin = 5Plots.mm))
```

![](42_ecology_bradbury_fmd_vaccination_files/figure-commonmark/cell-10-output-1.png)

At $m = 1$ positive sample, a 2% per-sample false-positive rate yields a
~18% false-alarm probability per testing day (`1 - 0.98^10`), driving
substantial premature-shutdown losses and pushing the optimal policy to
sparse testing (`p1_3.0_p2_none`, ENGS 88111.1). Raising the trigger to
$m = 2$ cuts false alarms to ~1.6% per testing day and recovers 88848.6
of the 97042.3 clean-test ENGS (about 91.6%), while pushing further to
$m = 3$ or $m = 4$ delays true-outbreak detection (de facto false
negatives) so total cost climbs back up.

## What to take away

- **Three EVSI engines on one study design:** `CountStudy` and
  `MvNormalStudy` work uniformly across `SummaryStatistics`,
  `ImportanceSampling` (with PSIS $\hat{k}$ and ESS), and conjugate
  `MomentMatching`, letting analysts cross-check sample-based EVSI
  directly.
- **Smoothed optimal sample sizing:** `enbs_curve` +
  `optimal_sample_size(; smooth = true)` stabilises the optimal sample
  size and exposes the wide near-optimal design plateau.
- **Spatial surveillance coupling is non-monotonic:** in Impalli et
  al.’s (2025) two-patch WES model, higher patch mixing eventually
  justifies concentrating higher-frequency surveillance in a single
  fast-growing patch, produces a non-monotonic global ENGS curve, and
  reveals a sharp interior optimum in the positive-sample shutdown
  threshold under false-positive risk.
