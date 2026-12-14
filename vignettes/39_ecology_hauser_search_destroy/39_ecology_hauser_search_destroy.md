# Spatial search and destroy for an invasive plant under imperfect detection
Simon Frost

- [Motivation](#motivation)
- [1. Patch-level `survey_or_act` across 14 heterogeneous alpine
  bogs](#1-patch-level-survey_or_act-across-14-heterogeneous-alpine-bogs)
- [2. Exact vs. greedy budgeting and the Moore–Runge EVPI
  curve](#2-exact-vs-greedy-budgeting-and-the-moorerunge-evpi-curve)
- [3. Constrained landscape allocation
  (`constrained_policy_model`)](#3-constrained-landscape-allocation-constrained_policy_model)
- [4. Designing a pilot occupancy survey: `OccupancyStudy`, PSIS
  $\hat{k}$ and
  `MultilevelMC`](#4-designing-a-pilot-occupancy-survey-occupancystudy-psis-hatk-and-multilevelmc)
- [Summary of assumptions and
  provenance](#summary-of-assumptions-and-provenance)
- [References](#references)

## Motivation

Invasive plants colonising fragmented native habitat pose a classic
spatial allocation problem: with a fixed seasonal field-crew budget,
should managers **search** candidate patches first (paying survey effort
so eradication effort is spent only where the invader is found), **treat
immediately** without surveying, or **leave a patch alone**? Hauser and
McCarthy (2009, *Ecology Letters* 12:683–692) framed this as spatial
“search and destroy” under imperfect detection, and Moore and Runge
(2012, *Conservation Biology* 26:810–820, managing grey sallow willow
*Salix cinerea* in alpine peatland bogs) showed that the value of
spatial information depends sharply on the total management budget —
collapsing to zero at very small or very large budgets and peaking at
intermediate budgets.

**What is from the literature and what is illustrative.** The two-state
patch problem, imperfect-detection trade-off, and budget-dependence of
value of information follow Hauser and McCarthy (2009), Moore and Runge
(2012) and Raymond et al. (2020). All 14 patch parameters, effort costs,
plateau-wide strategies and pilot survey priors below are
**illustrative**. **No monetary valuation is used**: ecological outcomes
are measured in **native tussock-sedge bog hectares protected**, and
management effort is measured in **field-crew person-days**. Every
problem includes `:do_nothing` as an explicit baseline.

## 1. Patch-level `survey_or_act` across 14 heterogeneous alpine bogs

Fourteen alpine peatland patches differ in their prior probability of
willow invasion $p_i$, native bog area at risk $V_i$ (hectares protected
if eradicated when invaded; baseline `:do_nothing` loses $V_i$ when
invaded), visual survey sensitivity $d_i$ (higher in open fen than dense
shrubland, with zero false positives upon expert stem verification),
survey effort $M_i$ (crew-days) and hand-removal control effort $C_i$
(crew-days).

For a single patch, `survey_or_act` compares **act now** (`:eradicate`
without surveying, expected gain $p_i V_i$ at effort $C_i$) against
**survey first** (expected gain $p_i d_i V_i$ at expected effort
$M_i + p_i d_i C_i$). As proved in Lean (`survey_first_iff`), surveying
strictly increases hectares protected per crew-day if and only if
$d_i C_i (1 - p_i) > M_i$.

``` julia
using DecisionAnalysis
using HiGHS: HiGHS
using Random: Xoshiro
include(joinpath("..", "_common.jl"))

# Illustrative 14-patch alpine bog landscape:
# (patch, prior p_i, detection d_i, protected hectares V_i, survey days M_i, control days C_i)
patches = [
    (name=:bog_01, p=0.88, d=0.80, V=14.0, M=2.0, C=11.0),
    (name=:bog_02, p=0.76, d=0.85, V=18.0, M=2.5, C=14.0),
    (name=:bog_03, p=0.62, d=0.85, V=16.0, M=2.0, C=13.0),
    (name=:bog_04, p=0.52, d=0.90, V=22.0, M=2.5, C=18.0),
    (name=:bog_05, p=0.45, d=0.85, V=15.0, M=2.0, C=14.0),
    (name=:bog_06, p=0.38, d=0.80, V=19.0, M=2.5, C=16.0),
    (name=:bog_07, p=0.32, d=0.90, V=17.0, M=2.0, C=15.0),
    (name=:bog_08, p=0.28, d=0.75, V=20.0, M=2.5, C=17.0),
    (name=:bog_09, p=0.22, d=0.85, V=16.0, M=2.0, C=15.0),
    (name=:bog_10, p=0.18, d=0.80, V=18.0, M=2.0, C=16.0),
    (name=:bog_11, p=0.14, d=0.70, V=12.0, M=2.5, C=14.0),
    (name=:bog_12, p=0.11, d=0.85, V=15.0, M=2.0, C=14.0),
    (name=:bog_13, p=0.08, d=0.65, V=10.0, M=3.0, C=12.0),
    (name=:bog_14, p=0.82, d=0.60, V=13.0, M=3.0, C=10.0),
]

units = map(patches) do b
    Q = PayoffTable([:do_nothing, :eradicate], [:uninvaded, :invaded],
                    [b.V  0.0;
                     b.V  b.V])
    pr = DecisionProblem(Q, [1.0 - b.p, b.p]; baseline=:do_nothing)
    ex = Experiment([1.0  1.0 - b.d;
                     0.0  b.d]; signals=[:not_found, :found],
                    states=[:uninvaded, :invaded])
    survey_or_act(pr, ex; action_costs=[:do_nothing => 0.0, :eradicate => b.C],
                  survey_cost=b.M)
end

# Verify the exact closed-form threshold d * C * (1 - p) > M on every patch.
threshold_matches = all(zip(patches, units)) do (b, u)
    u.survey_first == (b.d * b.C * (1.0 - b.p) > b.M)
end

md_table(["patch", "prior p", "det d", "V (ha)", "M / C (days)", "choice",
          "exp days", "ha / day"],
         [[b.name, b.p, b.d, b.V, "$(b.M) / $(b.C)", u.choice, u.cost,
           u.cost_effectiveness] for (b, u) in zip(patches, units)]; digits=2)
```

| patch    | prior p | det d | V (ha) | M / C (days) |    choice | exp days | ha / day |
|:---------|--------:|------:|-------:|-------------:|----------:|---------:|---------:|
| `bog_01` |    0.88 |   0.8 |     14 |   2.0 / 11.0 | `act_now` |       11 |     1.12 |
| `bog_02` |    0.76 |  0.85 |     18 |   2.5 / 14.0 |  `survey` |    11.54 |     1.01 |
| `bog_03` |    0.62 |  0.85 |     16 |   2.0 / 13.0 |  `survey` |     8.85 |     0.95 |
| `bog_04` |    0.52 |   0.9 |     22 |   2.5 / 18.0 |  `survey` |    10.92 |     0.94 |
| `bog_05` |    0.45 |  0.85 |     15 |   2.0 / 14.0 |  `survey` |     7.36 |     0.78 |
| `bog_06` |    0.38 |   0.8 |     19 |   2.5 / 16.0 |  `survey` |     7.36 |     0.78 |
| `bog_07` |    0.32 |   0.9 |     17 |   2.0 / 15.0 |  `survey` |     6.32 |     0.77 |
| `bog_08` |    0.28 |  0.75 |     20 |   2.5 / 17.0 |  `survey` |     6.07 |     0.69 |
| `bog_09` |    0.22 |  0.85 |     16 |   2.0 / 15.0 |  `survey` |      4.8 |     0.62 |
| `bog_10` |    0.18 |   0.8 |     18 |   2.0 / 16.0 |  `survey` |      4.3 |      0.6 |
| `bog_11` |    0.14 |   0.7 |     12 |   2.5 / 14.0 |  `survey` |     3.87 |      0.3 |
| `bog_12` |    0.11 |  0.85 |     15 |   2.0 / 14.0 |  `survey` |     3.31 |     0.42 |
| `bog_13` |    0.08 |  0.65 |     10 |   3.0 / 12.0 |  `survey` |     3.62 |     0.14 |
| `bog_14` |    0.82 |   0.6 |     13 |   3.0 / 10.0 | `act_now` |       10 |     1.07 |

Every patch obeys the closed-form rule (`threshold_matches == true`):
high-risk patches (`:bog_01`, `:bog_14`) are treated immediately because
a survey rarely avoids control, whereas moderate- and low-risk patches
are surveyed first so crew-days are not wasted on uninvaded bogs.

## 2. Exact vs. greedy budgeting and the Moore–Runge EVPI curve

Under a seasonal crew-day budget $B$, `select_under_budget` chooses
which patches to work on. Its default `:greedy` heuristic ranks patches
by hectares per crew-day (Raymond et al. 2020), whereas
`method = :exact` solves the 0–1 knapsack problem exactly by
branch-and-bound — matching the binary MILP of
`budget_selection_model(...; integer=true)`.

``` julia
# Compare greedy vs. exact knapsack at a tight budget B = 52 crew-days, plus the LP
# relaxation and HiGHS MILP from `budget_selection_model`.
B_tight = 52.0
g_52 = select_under_budget(units, B_tight; option=:chosen, method=:greedy)
e_52 = select_under_budget(units, B_tight; option=:chosen, method=:exact)
n_52 = select_under_budget(units, B_tight; option=:act_now, method=:exact)

lp_52 = solve_program(budget_selection_model(units, B_tight; option=:chosen, integer=false))
mip_52 = solve_program(budget_selection_model(units, B_tight; option=:chosen, integer=true);
                       optimizer=HiGHS.Optimizer)

md_table(["allocation rule at B = 52 crew-days", "protected ha", "crew-days used",
          "patches selected"],
         [["Never survey (exact knapsack)", n_52.value, n_52.cost, length(n_52.selected)],
          ["Survey-or-act (greedy heuristic)", g_52.value, g_52.cost, length(g_52.selected)],
          ["Survey-or-act (exact branch-and-bound)", e_52.value, e_52.cost, length(e_52.selected)],
          ["`budget_selection_model` (HiGHS MILP)", mip_52.objective,
           sum(units[i].cost * round(Int, mip_52.values.x[i]) for i in eachindex(units)),
           count(>(0.5), mip_52.values.x)],
          ["`budget_selection_model` (LP relaxation)", lp_52.objective, B_tight, "-"]];
         digits=2)
```

| allocation rule at B = 52 crew-days | protected ha | crew-days used | patches selected |
|:---|---:|---:|---:|
| Never survey (exact knapsack) | 46.58 | 48 | 4 |
| Survey-or-act (greedy heuristic) | 48.82 | 48.76 | 5 |
| Survey-or-act (exact branch-and-bound) | 50.68 | 50.83 | 5 |
| `budget_selection_model` (HiGHS MILP) | 50.68 | 50.83 | 5 |
| `budget_selection_model` (LP relaxation) | 53.04 | 52 | \- |

Sweeping the seasonal budget $B$ from 0 to 210 crew-days shows the same
qualitative budget-dependent value of spatial information as Moore and
Runge (2012): at very low budgets almost nothing can be treated, and at
very high budgets every patch can be treated outright, so the advantage
of surveying first over treating blindly peaks at intermediate budgets:

``` julia
budgets = collect(0.0:6.0:210.0)
val_chosen = [select_under_budget(units, B; option=:chosen, method=:exact).value for B in budgets]
val_never  = [select_under_budget(units, B; option=:act_now, method=:exact).value for B in budgets]
val_always = [select_under_budget(units, B; option=:survey, method=:exact).value for B in budgets]
voi_survey = val_chosen .- val_never

p1 = Plots.plot(budgets, val_chosen; label="survey-or-act (exact)",
                xlabel="Seasonal crew-day budget B", ylabel="Expected protected bog (ha)",
                title="Landscape habitat protected vs. budget")
Plots.plot!(p1, budgets, val_never; label="never survey (act now)", ls=:dash)
Plots.plot!(p1, budgets, val_always; label="always survey", ls=:dot)

p2 = Plots.plot(budgets, voi_survey; label="gain from surveying", color=:teal,
                xlabel="Seasonal crew-day budget B", ylabel="Extra bog protected (ha)",
                title="Value of spatial surveillance peaks at intermediate B")
png_figure(Plots.plot(p1, p2; layout=(1, 2), size=(880, 360)))
```

![](39_ecology_hauser_search_destroy_files/figure-commonmark/cell-4-output-1.png)

## 3. Constrained landscape allocation (`constrained_policy_model`)

At the plateau scale, managers choose among five seasonal work
programmes across four regional willow-severity states (`:trace`,
`:localized`, `:widespread`, `:severe`). Using
`constrained_policy_model`, we maximise expected protected bog area
subject to an expected crew-day cap of **65 days** AND a **chance
constraint** requiring at least an **85% probability** of protecting at
least **80 hectares** of native alpine bog:

``` julia
plat_states = [:trace, :localized, :widespread, :severe]
plat_prior = FiniteBelief(plat_states, [0.25, 0.35, 0.25, 0.15])
plat_actions = [:do_nothing, :targeted_high_risk, :survey_guided,
                :intensive_sweep, :full_eradication]

# Expected protected hectares (illustrative).
Q_hab = PayoffTable(plat_actions, plat_states,
                    [110.0  82.0  52.0  24.0;   # do_nothing (baseline)
                     112.0  96.0  74.0  46.0;   # targeted_high_risk
                     114.0 105.0  90.0  68.0;   # survey_guided
                     114.0 108.0 100.0  84.0;   # intensive_sweep
                     115.0 110.0 106.0  96.0])  # full_eradication

# Crew-days required in each severity state (illustrative).
Q_days = PayoffTable(plat_actions, plat_states,
                     [ 0.0   0.0   0.0   0.0;
                      22.0  34.0  46.0  58.0;
                      26.0  46.0  68.0  86.0;
                      50.0  72.0  90.0 105.0;
                      85.0  98.0 112.0 120.0])

prob_plat = DecisionProblem(Q_hab, plat_prior; baseline=:do_nothing)
prog_con = constrained_policy_model(prob_plat;
                                    constraints=[(Q_days, :<=, 65.0)],
                                    chance=[(Q_hab, 80.0, 0.85)])
sol_con = solve_program(prog_con)

uncon_best = decide(prob_plat, MaxExpectedUtility())
md_table(["programme", "unconstrained EU (ha)", "expected days",
          "P(ha ≥ 80)", "constrained mix μ"],
         [[a, aggregate(Expectation(), prob_plat)[i],
           sum(plat_prior.probabilities[j] * Q_days.Q[i, j] for j in 1:4),
           sum(plat_prior.probabilities[j] for j in 1:4 if Q_hab.Q[i, j] >= 80.0),
           Float64(sol_con.values.μ[i])]
          for (i, a) in enumerate(plat_actions)]; digits=3)
```

| programme | unconstrained EU (ha) | expected days | P(ha ≥ 80) | constrained mix μ |
|:---|---:|---:|---:|---:|
| `do_nothing` | 72.8 | 0 | 0.6 | 0 |
| `targeted_high_risk` | 87 | 37.6 | 0.6 | 0 |
| `survey_guided` | 97.95 | 52.5 | 0.85 | 0.467 |
| `intensive_sweep` | 103.9 | 75.95 | 1 | 0.533 |
| `full_eradication` | 108.15 | 101.55 | 1 | 0 |

Without resource limits `:full_eradication` maximises expected protected
bog area (requiring 101.55 expected crew-days); imposing the 65-day
effort cap and 85% protection floor yields a clean optimal mixture
combining `:survey_guided` (46.7%) with `:intensive_sweep` (53.3%),
achieving 101.12 protected hectares right on the 65-day constraint
boundary.

## 4. Designing a pilot occupancy survey: `OccupancyStudy`, PSIS $\hat{k}$ and `MultilevelMC`

Before deploying crews across the entire plateau, managers can run a
pilot occupancy survey with fixed effort of **40 site-visits** split
between `sites` patches and `visits` repeat searches per patch
(`40 × 1`, `20 × 2`, `10 × 4`, `8 × 5`, `5 × 8`). Because single-visit
designs (`40 × 1`) confound regional willow occupancy $\psi$ with
per-visit detection $p_{\det}$,
`OccupancyStudy(:psi, :p_det; sites, visits)` captures the exact
two-dimensional sufficient statistic
`(; sites_detected, total_detections)`.

We draw `1,200` prior samples from $\psi \sim \text{Beta}(3, 7)$ and
$p_{\det} \sim \text{Beta}(4, 6)$ and evaluate each design with
`ImportanceSampling`, checking both effective sample size and
Pareto-smoothed importance sampling diagnostics (`details.pareto_k`,
where $\hat{k} > 0.7$ warns of heavy-tailed importance weights):

``` julia
# Minimal Marsaglia–Tsang Gamma/Beta sampler (no external Distributions dependency).
function sample_gamma(rng, shape::Float64)
    shape < 1.0 && return sample_gamma(rng, shape + 1.0) * rand(rng)^(1.0 / shape)
    d = shape - 1.0 / 3.0
    c = 1.0 / sqrt(9.0 * d)
    while true
        z = randn(rng)
        v = (1.0 + c * z)^3
        v > 0.0 || continue
        u = rand(rng)
        log(u) < 0.5 * z^2 + d - d * v + d * log(v) && return d * v
    end
end
sample_beta(rng, a::Float64, b::Float64) = (x = sample_gamma(rng, a); x / (x + sample_gamma(rng, b)))

rng = Xoshiro(202639)
n_draws = 1200
psi = [sample_beta(rng, 3.0, 7.0) for _ in 1:n_draws]
p_det = [sample_beta(rng, 4.0, 6.0) for _ in 1:n_draws]

# Expected protected native hectares across 100 plateau hectares for 4 regional strategies
# (illustrative): targeted_search needs good detectability; blanket_control pays off when
# occupancy is high or detection is too poor for search-and-destroy.
function regional_payoffs(ψ::Real, d::Real)
    p_detect_2 = 1.0 - (1.0 - d)^2
    return [
        100.0 * (1.0 - ψ),                                          # do_nothing (baseline)
        100.0 * (1.0 - ψ * (1.0 - 0.85 * p_detect_2)) - 4.0,        # targeted_search
        100.0 * (1.0 - ψ * (1.0 - 0.94 * (1.0 - (1.0 - d)^3))) - 9.0, # intensive_search
        100.0 * (1.0 - 0.12 * ψ) - 18.0,                            # blanket_control
    ]
end

reg_actions = [:do_nothing, :targeted_search, :intensive_search, :blanket_control]
Q_reg = reduce(hcat, [regional_payoffs(psi[j], p_det[j]) for j in 1:n_draws])
sb_occ = SampleBelief((; psi, p_det))
prob_occ = DecisionProblem(PayoffTable(Q_reg; actions=reg_actions), sb_occ;
                           baseline=:do_nothing)

evpi_occ = evpi(prob_occ, SampleAverage())
designs = [(40, 1), (20, 2), (10, 4), (8, 5), (5, 8)]

occ_rows = map(designs) do (S, K)
    des = OccupancyStudy(:psi, :p_det; sites=S, visits=K)
    is_study = ImportanceSampling(prob_occ, des; datasets=400, seed=39)
    est = evsi(prob_occ, is_study)
    khat = est.details.pareto_k
    frac_hi = count(>(0.7), khat) / length(khat)
    return ["$(S) sites × $(K) visits", Float64(est.value), est.standard_error,
            est.details.median_ess, maximum(khat), frac_hi]
end

md_table(["pilot design (40 site-visits)", "EVSI (ha)", "SE",
          "median ESS", "max PSIS k̂", "share k̂ > 0.7"], occ_rows; digits=3)
```

| pilot design (40 site-visits) | EVSI (ha) | SE | median ESS | max PSIS k̂ | share k̂ \> 0.7 |
|:---|---:|---:|---:|---:|---:|
| 40 sites × 1 visits | 0.495 | 0.043 | 730.069 | 1.959 | 0.002 |
| 20 sites × 2 visits | 0.586 | 0.046 | 656.944 | 0.957 | 0.005 |
| 10 sites × 4 visits | 0.71 | 0.061 | 650.211 | 0.91 | 0.002 |
| 8 sites × 5 visits | 0.794 | 0.07 | 577.967 | 0.424 | 0 |
| 5 sites × 8 visits | 0.806 | 0.078 | 761.652 | 0.403 | 0 |

Notice the occupancy-design trade-off (MacKenzie and Royle 2005) and the
importance of monitoring PSIS diagnostics alongside EVSI: surveying
`40 × 1` learns only the confounded product $\psi p_{\det}$ (EVSI 0.495
ha), whereas reallocating the 40 site-visits into deeper repeat visits
raises EVSI monotonically all the way to `5 × 8` (0.806 ha, with `8 × 5`
close behind at 0.794 ha). Equally important, `40 × 1`, `20 × 2`, and
`10 × 4` all show maximum PSIS $\hat{k}$ values above the `0.7`
reliability threshold (1.959, 0.957, and 0.91), flagging occasional
heavy-tailed importance weights, whereas `8 × 5` (`max k̂` = 0.424) and
`5 × 8` (`max k̂` = 0.403) keep every dataset below `0.7`.

Finally, when detection is calibrated from a separate marked-plant trial
and managers run a conjugate presence–absence survey of `n = 25` bogs
(`BinomialStudy(:psi; n=25)`), we compare `ImportanceSampling` against
**antithetic multilevel Monte Carlo** (`MultilevelMC`, Giles and Goda
2019), which controls nested-simulation bias adaptively without forming
a likelihood matrix:

``` julia
des_bin = BinomialStudy(:psi; n=25)
est_is_bin = evsi(prob_occ, ImportanceSampling(prob_occ, des_bin; datasets=500, seed=39))

mlmc_payoffs(θ) = regional_payoffs(θ.psi, θ.p_det)
est_mlmc = evsi(prob_occ, des_bin,
                MultilevelMC(; tol=0.08, base_inner=4, pilot=200, max_level=6);
                payoffs=mlmc_payoffs, prior=(; a=3.0, b=7.0), seed=39)

md_table(["method (BinomialStudy n = 25)", "EVSI (ha)", "SE", "notes"],
         [["ImportanceSampling (500 datasets)", Float64(est_is_bin.value),
           est_is_bin.standard_error,
           "median ESS = $(fmt(est_is_bin.details.median_ess; digits=1))"],
          ["MultilevelMC (tol = 0.08)", Float64(est_mlmc.value),
           est_mlmc.standard_error,
           "$(est_mlmc.details.levels) levels, $(est_mlmc.details.model_evaluations) evals, converged = $(est_mlmc.details.converged)"],
          ["EVPI (upper bound)", Float64(evpi_occ.value), evpi_occ.standard_error,
           "perfect knowledge of (ψ, p_det)"]]; digits=3)
```

| method (BinomialStudy n = 25) | EVSI (ha) | SE | notes |
|:---|---:|---:|---:|
| ImportanceSampling (500 datasets) | 0.829 | 0.076 | median ESS = 672.8 |
| MultilevelMC (tol = 0.08) | 0.802 | 0.051 | 4 levels, 17296 evals, converged = true |
| EVPI (upper bound) | 1.918 | 0.091 | perfect knowledge of (ψ, p_det) |

## Summary of assumptions and provenance

| Component | Status | Source / unit |
|:---|:---|:---|
| Search-and-destroy structure & budget-dependent VOI | Published framework | Hauser & McCarthy (2009); Moore & Runge (2012); Raymond et al. (2020) |
| 14 alpine bog patches, plateau severity table & pilot priors | Illustrative | Protected tussock-sedge bog (ha) and field-crew person-days (no money) |
| Exact threshold `d C (1 - p) > M` & exact 0–1 knapsack | Exact / Lean-backed | `survey_first_iff` in `DecisionAnalysis.jl/proofs` |

## References

Giles, M. B. & Goda, T. (2019). Decision-making under uncertainty: using
MLMC for efficient estimation of EVPPI. *Statistics and Computing* 29,
739–751.

Hauser, C. E. & McCarthy, M. A. (2009). Streamlining “search and
destroy”: cost-effective surveillance for invasive species management.
*Ecology Letters* 12, 683–692.

MacKenzie, D. I. & Royle, J. A. (2005). Designing occupancy studies:
general advice and allocating survey effort. *Journal of Applied
Ecology* 42, 1105–1114.

Moore, J. L. & Runge, M. C. (2012). Combining structured decision making
and value-of- information analyses to identify robust management
strategies. *Conservation Biology* 26, 810–820.

Raymond, C. V. et al. (2020). Combining species distribution models and
value of information analysis for spatial allocation of conservation
resources. *Journal of Applied Ecology* 57, 819–830.
