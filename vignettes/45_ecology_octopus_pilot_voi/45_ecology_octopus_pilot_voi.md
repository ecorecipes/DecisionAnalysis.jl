# Designing the Emilia-Romagna Octo-Blu pilot: value of information, study design, and adaptive management
Simon Frost

- [Motivation](#motivation)
  - [What this is and is not](#what-this-is-and-is-not)
- [Shared dynamical ensemble from vignette
  44](#shared-dynamical-ensemble-from-vignette-44)
- [Ranking the five review knowledge gaps via
  EVPPI](#ranking-the-five-review-knowledge-gaps-via-evppi)
- [Concrete ecological study designs and PSIS $\hat{k}$
  diagnostics](#concrete-ecological-study-designs-and-psis-hatk-diagnostics)
- [Optimal pilot sample size (ENBS)](#optimal-pilot-sample-size-enbs)
- [Scale up now or wait for a two-season BACI
  pilot?](#scale-up-now-or-wait-for-a-two-season-baci-pilot)
- [Risk-averse value of information
  (CARA)](#risk-averse-value-of-information-cara)
- [Four-season adaptive management](#four-season-adaptive-management)
- [Takeaways for Emilia-Romagna /
  Octo-Blu](#takeaways-for-emilia-romagna--octo-blu)

## Motivation

In [vignette
44](../44_ecology_octopus_crab_ode/44_ecology_octopus_crab_ode.md), we
evaluated six management strategies for invasive Atlantic blue crab
(*Callinectes sapidus*) on Emilia-Romagna’s coast using the seasonal
$(J, A, O, B)$ differential-equation framework from the 2026
octopus–invasive-crab review. Across 500 draws of biological
uncertainty, no single option dominated: `:integrated_mpa_trapping`,
`:targeted_trapping`, `:native_mpa_protection`, `:octo_blu_stocking`,
and `:no_intervention` each won in 15–21% of draws, while adult-biased
trapping carried severe Seadrift-style **Hydra rebound** tail risk
(Grosholz et al. 2021).

That uncertainty raises the practical question facing Emilia-Romagna’s
2026 **Octo-Blu** pilot (~150,000 paralarvae released near Riccione and
Cesenatico without a published survival curve or treatment–control crab
decline): **before scaling up stocking or trapping coastwide, what
should the pilot actually measure, how large a study is worth running,
and is it worth waiting two seasons to learn?**

This vignette uses `DecisionAnalysis.jl` (with `GAM.jl` for generalised
additive regression) to answer those four questions via:

1.  **EVPI and EVPPI** across all five knowledge gaps flagged by the
    review (open larval immigration, adult cannibalism,
    paralarval-to-settled survival, field crab diet share, and offshore
    habitat overlap), cross-checked across `SplineRegression`,
    `GAMRegression`, and `GaussianProcessRegression`;
2.  **Concrete ecological study designs (`evsi`)** — juvenile
    recruitment quadrats (`CountStudy`, after Marchessaux et al. 2023),
    PIT-tag capture–recapture (`CaptureRecaptureStudy`, after
    Arechavala-Lopez et al. 2019), BACI corridor occupancy
    (`OccupancyStudy`), and bias-corrected vs. Prado et al. (2024)
    $-1.1‰$-biased $\delta^{15}\text{N}$ stable-isotope diet assays
    (`NormalStudy`) — audited with Pareto-smoothed importance sampling
    ($\hat{k}$) diagnostics;
3.  **Sample-size optimisation** (`enbs_curve`, `optimal_sample_size`)
    and **delay trade-offs** (`value_of_waiting`) for scaling up now
    versus running a two-season pilot;
4.  **Risk-averse VOI** (`ce_evpi`, `ce_evsi` under CARA
    `ExponentialUtility`) and **four-season adaptive management**
    (`adaptive_management`).

### What this is and is not

- **Empirical anchors:** Falco et al. (2025) captive soft-tissue intake
  (415 g/day adult, 272 g/day subadult, 53.9% soft tissue), Fernández et
  al. (2025) wild adult-female encounters, Prado et al. (2024)
  experimental $\delta^{15}\text{N}$ fractionation of **$-1.1‰$**
  (opposite to standard $+3.4‰$ enrichment), Arechavala-Lopez et
  al. (2019) Mallorca PIT-tag SCR (72 tagged, 19 recaptured, 121.8 m
  activity radius), Marchessaux et al. (2023) Trapani juvenile quadrats
  ($15 \pm 8\text{ m}^{-2}$) and Sept–Oct ovigerous migrations, Grosholz
  et al. (2021) Seadrift Lagoon Hydra rebound, and Powell et al.
  2022) aquaculture welfare constraints.
- **Illustrative quantities:** The coupled ODE rates, parameter priors,
  study sampling variances, and survey ecological disturbance burdens
  (expressed in the payoff’s own unit, **native-bivalve-equivalent
  kg/ha**, never fabricated euros) are illustrative. **Nothing here is a
  calibrated Emilia-Romagna monitoring budget or release prescription.**

## Shared dynamical ensemble from vignette 44

We reproduce the exact 500-draw $(J, A, O, B)$ seasonal ODE ensemble
from [vignette
44](../44_ecology_octopus_crab_ode/44_ecology_octopus_crab_ode.md),
adding three observation-level columns needed by the ecological study
designs: PIT-tag per-occasion capture probability `pit_detection`
(~0.16–0.38, bracketing Arechavala-Lopez et al.’s 19/72 ≈ 0.26 recapture
rate), settled octopus abundance `settled_N` in a 100-ha Octo-Blu pilot
sector, and mean juvenile crab quadrat count `juv_count_rate`.

``` julia
using DecisionAnalysis
using GAM
using Random: Xoshiro
using Statistics: mean, std, quantile
include(joinpath("..", "_common.jl"))

const ACTIONS = [:no_intervention, :native_mpa_protection, :artificial_dens,
                 :octo_blu_stocking, :targeted_trapping, :integrated_mpa_trapping]
const MAX_CRABS_PER_OCT_DAY = 2.6

function simulate_jao(action::Symbol, paralarval_survival::Float64,
                      larval_immigration::Float64, crab_diet_share::Float64,
                      cannibalism::Float64, offshore_overlap::Float64,
                      octopus_loss::Float64, functional_form::Symbol;
                      T::Int=1095, dt::Float64=1.0)
    b0, A_half, g, μJ, μA = 0.095, 32.0, 0.0075, 0.014, 0.0045
    F_J, F_A, S_O_nat, d_O = 0.0, 0.0, 0.017, octopus_loss
    stocking_pulse_ha, overlap_boost, effort_burden = 0.0, 1.0, 0.0

    if action === :native_mpa_protection
        d_O, S_O_nat, effort_burden = octopus_loss * 0.44, 0.032, 14.0
    elseif action === :artificial_dens
        d_O, S_O_nat, overlap_boost, effort_burden = octopus_loss * 0.60, 0.026, 1.30, 16.0
    elseif action === :octo_blu_stocking
        d_O, S_O_nat, stocking_pulse_ha, overlap_boost, effort_burden =
            octopus_loss * 0.60, 0.026, 3000.0, 1.35, 38.0
    elseif action === :targeted_trapping
        F_A, F_J, effort_burden = 0.024, 0.0004, 38.0
    elseif action === :integrated_mpa_trapping
        d_O, S_O_nat, overlap_boost, F_A, F_J, effort_burden =
            octopus_loss * 0.54, 0.029, 1.18, 0.013, 0.011, 70.0
    end

    eff_overlap = clamp(offshore_overlap * overlap_boost, 0.08, 0.98)
    q_J = 0.0085 * eff_overlap * crab_diet_share
    q_A = 0.0068 * eff_overlap * crab_diet_share
    h_J = 1.0 / (MAX_CRABS_PER_OCT_DAY * 1.5 * crab_diet_share)
    h_A = 1.0 / (MAX_CRABS_PER_OCT_DAY * crab_diet_share)

    y = (55.0, 65.0, 2.4, 220.0)
    r_B, K_B = 0.0055, 500.0
    bivalve_sum = 0.0
    nsteps = round(Int, T / dt)

    function rhs(t, st)
        Jv, Av, Ov, Bv = max(st[1], 0.0), max(st[2], 0.0), max(st[3], 0.0), max(st[4], 0.0)
        doy = mod(t, 365.0)
        season = max(0.0, sin(2π * (doy - 105.0) / 365.0))
        b_t = b0 * (0.20 + 1.80 * season)
        settlers_local = b_t * Av / (1.0 + Av / A_half)
        I_J = larval_immigration * (0.25 + 1.95 * max(0.0, sin(2π * (doy - 135.0) / 365.0)))
        I_A = 0.04 * larval_immigration

        recruit_eff = (settlers_local + 2.8 * I_J) * exp(-cannibalism * Av)
        C_AJ = (0.012 * cannibalism) * Av * Jv
        self_J = 0.000012 * Jv * Jv

        if functional_form === :holling2
            denom = 1.0 + q_J * h_J * Jv + q_A * h_A * Av
            fJ, fA = (q_J * Jv) / denom, (q_A * Av) / denom
        else
            sJ, sA = Jv / (Jv + 40.0), Av / (Av + 40.0)
            denom = 1.0 + q_J * sJ * h_J * Jv + q_A * sA * h_A * Av
            fJ, fA = (q_J * sJ * Jv) / denom, (q_A * sA * Av) / denom
        end

        S_stock = 0.0
        if stocking_pulse_ha > 0.0
            for t_settle in (195.0, 260.0)
                abs(doy - t_settle) <= 10.0 && (S_stock += (0.5 * stocking_pulse_ha * paralarval_survival) / 20.0)
            end
        end
        dO_eff = d_O + 0.00035 * Ov

        dJ = recruit_eff - (g + μJ + F_J) * Jv - C_AJ - self_J - Ov * fJ
        dA = g * Jv + I_A - (μA + F_A) * Av - Ov * fA
        dO = S_O_nat + S_stock - dO_eff * Ov
        dB = r_B * Bv * (1.0 - Bv / K_B) - (0.000032 * Jv + 0.000052 * Av) * Bv -
             0.00008 * (1.0 - crab_diet_share) * Ov * Bv
        return (dJ, dA, dO, dB)
    end

    for step in 1:nsteps
        t = (step - 1) * dt
        k1 = rhs(t, y)
        k2 = rhs(t + 0.5 * dt, y .+ 0.5 .* dt .* k1)
        k3 = rhs(t + 0.5 * dt, y .+ 0.5 .* dt .* k2)
        k4 = rhs(t + dt, y .+ dt .* k3)
        y = max.(0.0, y .+ (dt / 6.0) .* (k1 .+ 2.0 .* k2 .+ 2.0 .* k3 .+ k4))
        step > nsteps - 365 && (bivalve_sum += y[4])
    end
    return bivalve_sum / 365.0 - effort_burden
end

rng = Xoshiro(20261128)
rng_obs = Xoshiro(20261129)   # separate stream for observation-only columns so ODE draws match vignette 44 exactly
N = 500
log_sp = -4.0 .+ 2.30 .* rand(rng, N)
draws = map(1:N) do i
    sp = 10.0^log_sp[i]
    imm = 0.05 + 2.45 * rand(rng)^1.3
    diet = 0.20 + 0.65 * rand(rng)
    cann = 0.004 + 0.042 * rand(rng)
    ov = 0.18 + 0.68 * rand(rng)
    dO = 0.0045 + 0.0065 * rand(rng)
    is_t3 = rand(rng) < 0.5 ? 0.0 : 1.0
    det = 0.16 + 0.22 * rand(rng_obs)
    settled_N = Float64(round(Int, 100.0 * (0.026 + 3000.0 * sp / 365.0) / (dO * 0.60)))
    juv_rate = 1.2 + 8.0 * imm
    return (; draw=i, paralarval_survival=sp, log10_sp=log_sp[i],
            larval_immigration=imm, crab_diet_share=diet, cannibalism=cann,
            offshore_overlap=ov, octopus_loss=dO, is_type3=is_t3,
            pit_detection=det, settled_N, juv_count_rate=juv_rate)
end

runs = [(; draw=d.draw, action=a, replicate=1,
         net_bivalve=simulate_jao(a, d.paralarval_survival, d.larval_immigration,
                                  d.crab_diet_share, d.cannibalism, d.offshore_overlap,
                                  d.octopus_loss, d.is_type3 > 0.5 ? :type3_switching : :holling2))
        for d in draws for a in ACTIONS]

tbl = OutcomeTable(runs; outcomes=[:net_bivalve], parameters=draws, key=:draw)
prob = DecisionProblem(tbl, LinearUtility(:net_bivalve); baseline=:no_intervention)

evpi_est = evpi(prob, SampleAverage())
println("Act-now choice: ", first_choice(decide(prob, MaxExpectedUtility())),
        " | EVPI = ", round(evpi_est.value; digits=2), " ± ",
        round(evpi_est.standard_error; digits=2), " kg/ha")
```

    Act-now choice: integrated_mpa_trapping | EVPI = 17.82 ± 0.71 kg/ha

## Ranking the five review knowledge gaps via EVPPI

Which biological uncertainty drives the most decision regret? We compute
single-parameter and joint-pair EVPPI across the five review gaps using
three independent regression backends (`SplineRegression`,
`GAMRegression` from `GAM.jl`, and `GaussianProcessRegression`) and
audit regression fit quality with `regression_check`.

``` julia
gaps = [:larval_immigration, :cannibalism, :log10_sp, :crab_diet_share,
        :offshore_overlap, :octopus_loss]

evppi_rows = Any[]
spl_vals, gam_vals, gp_vals = Float64[], Float64[], Float64[]
for g in gaps
    es = evppi(prob, g, SplineRegression())
    eg = evppi(prob, g, GAMRegression())
    ep = evppi(prob, g, GaussianProcessRegression())
    push!(spl_vals, es.value); push!(gam_vals, eg.value); push!(gp_vals, ep.value)
    push!(evppi_rows, [g, es.value, es.standard_error, eg.value, ep.value])
end
# Joint EVPPI for the top two biological drivers and for an octopus-focused pilot pair
e_top2 = evppi(prob, (:larval_immigration, :cannibalism), GAMRegression())
e_oct2 = evppi(prob, (:log10_sp, :crab_diet_share), GAMRegression())
push!(evppi_rows, ["(`larval_immigration`, `cannibalism`)", NaN, NaN, e_top2.value, NaN])
push!(evppi_rows, ["(`log10_sp`, `crab_diet_share`)", NaN, NaN, e_oct2.value, NaN])

md_table(["uncertain parameter(s)", "Spline EVPPI", "Spline SE", "GAM EVPPI", "GP EVPPI"],
         [[r[1], isnan(r[2]) ? "-" : r[2], isnan(r[3]) ? "-" : r[3],
           r[4], isnan(r[5]) ? "-" : r[5]] for r in evppi_rows]; digits=2)
```

| uncertain parameter(s) | Spline EVPPI | Spline SE | GAM EVPPI | GP EVPPI |
|:---|---:|---:|---:|---:|
| `larval_immigration` | 5.64 | 0.64 | 6.45 | 5.75 |
| `cannibalism` | 6.37 | 0.61 | 6.41 | 6.13 |
| `log10_sp` | 2.61 | 0.88 | 2.96 | 3.4 |
| `crab_diet_share` | 2.21 | 0.89 | 1.94 | 2.04 |
| `offshore_overlap` | 0.51 | 0.58 | 0.46 | 0.71 |
| `octopus_loss` | 0.07 | 0.3 | 0 | 0.11 |
| (`larval_immigration`, `cannibalism`) | \- | \- | 11.84 | \- |
| (`log10_sp`, `crab_diet_share`) | \- | \- | 4.76 | \- |

``` julia
p_evppi = grouped_bars(gaps, ["Spline", "GAM", "GP"], hcat(spl_vals, gam_vals, gp_vals);
                       ylabel="EVPPI (native bivalve kg/ha)",
                       title="Value of resolving each review knowledge gap",
                       xrotation=22)
png_figure(p_evppi)
```

![](45_ecology_octopus_pilot_voi_files/figure-commonmark/cell-4-output-1.png)

All three regression estimators agree on the three-tier priority
grouping, with minor backend-level swaps within the top pair:

1.  **Adult cannibalism ($\kappa_c$)** (Spline 6.37, GAM 6.41, GP 6.13
    kg/ha) and **larval immigration ($I_J$)** (Spline 5.64, GAM 6.45, GP
    5.75 kg/ha; joint GAM EVPPI 11.84 kg/ha, two-thirds of total EVPI
    17.82 kg/ha) share the top tier (Spline and GP place cannibalism
    slightly first; GAM puts them virtually tied) because they govern
    whether local suppression can outpace Adriatic replenishment and
    whether adult-biased trapping triggers a Seadrift-style Hydra
    rebound.
2.  **Paralarval-to-settled survival ($\log_{10} s_p$)** (Spline 2.61,
    GAM 2.96, GP 3.4 kg/ha) ranks third and **field blue-crab diet share
    ($\phi_c$)** (Spline 2.21, GAM 1.94, GP 2.04 kg/ha; joint GAM EVPPI
    4.76 kg/ha) ranks fourth across all three backends, though their
    standard errors (~`0.9` kg/ha) overlap.
3.  **Offshore habitat overlap ($\eta$)** (Spline 0.51, GAM 0.46, GP
    0.71) and **octopus mortality/loss** (0.07 / 0.0 / 0.11) have low
    single-parameter EVPPI on their own.

Let us verify the GAM fit on the top driver (`larval_immigration`) using
`regression_check` and also inspect variance reduction for
**estimation** (Sobol main effects) via `variance_reduction_table`:

``` julia
chk = regression_check(prob, :larval_immigration, GAMRegression(); bins=8)
vrt = variance_reduction_table(prob, gaps,
                               [:octo_blu_gain => vec(prob.payoff.Q[4, :] .- prob.payoff.Q[1, :]),
                                :trapping_gain => vec(prob.payoff.Q[5, :] .- prob.payoff.Q[1, :]),
                                :integrated_gain => vec(prob.payoff.Q[6, :] .- prob.payoff.Q[1, :])])
md_table(["parameter", "R² on Octo-Blu gain", "R² on Trapping gain", "R² on Integrated gain"],
         [[Symbol(vrt.inputs[i]), vrt.share[i, 1], vrt.share[i, 2], vrt.share[i, 3]]
          for i in eachindex(vrt.inputs)]; digits=3)
```

| parameter | R² on Octo-Blu gain | R² on Trapping gain | R² on Integrated gain |
|:---|---:|---:|---:|
| `larval_immigration` | 0.086 | 0.556 | 0.278 |
| `cannibalism` | 0.232 | 0.341 | 0.562 |
| `log10_sp` | 0.115 | 0 | 0 |
| `crab_diet_share` | 0.213 | 0 | 0.021 |
| `offshore_overlap` | 0.081 | 0 | 0 |
| `octopus_loss` | 0.009 | 0.016 | 0.019 |

Notice how *estimation* variance ($R^2$) and *decision* value (EVPPI)
align and differ: `larval_immigration` (0.556) and `cannibalism` (0.341)
dominate trapping gain variance (and `cannibalism` leads integrated gain
variance at 0.562), while for `octo_blu_gain` the largest main-effect
variance share actually belongs to cannibalism (0.232), ahead of
`crab_diet_share` (0.213) and `log10_sp` (0.115).

## Concrete ecological study designs and PSIS $\hat{k}$ diagnostics

Perfect knowledge is unattainable; Emilia-Romagna can instead run finite
field studies. We compare four concrete study designs using both
`ImportanceSampling` (reporting Pareto-smoothed importance sampling
$\hat{k}$ and effective sample size diagnostics) and
`SummaryStatistics`:

1.  **Saltmarsh & nearshore juvenile quadrat survey**
    (`CountStudy(:juv_count_rate; n=30, dispersion=4.0)`): 30
    overdispersed quadrat counts measuring local larval replenishment
    (Marchessaux et al. 2023).
2.  **PIT-tag capture–recapture survey**
    (`CaptureRecaptureStudy(:settled_N, :pit_detection; occasions=4)`):
    4-occasion tagging along the 100-ha Riccione–Cesenatico barrier
    sector measuring post-release settled octopus abundance
    (Arechavala-Lopez et al. 2019).
3.  **BACI reef-corridor occupancy survey**
    (`OccupancyStudy(:offshore_overlap, :pit_detection; sites=40, visits=3)`):
    40 paired barrier/lagoon stations visited 3 times for octopus–crab
    encounter overlap.
4.  **Stable-isotope diet survey — bias-corrected vs. illustrative
    fractionation bias:** A
    `NormalStudy(:crab_diet_share; n=35, sd=0.22)` represents a
    calibrated trophic assay (e.g., stomach DNA or bias-corrected
    isotope mixing). Motivated by Prado et al.’s (2024) reported
    $\delta^{15}\text{N}$ fractionation of **$-1.1‰$** compared with the
    conventional $+3.4‰$ trophic enrichment factor (a $4.5‰$
    discrepancy), we impose an illustrative downward bias of `-0.28` on
    the inferred blue-crab diet share
    ($\hat{\phi}_{\text{naive}} = \phi_c - 0.28 + \varepsilon$,
    corresponding to a $4.5‰$ shift across a hypothetical $16‰$
    two-source isotope span) and evaluate the realised decision value
    when a manager updates naively assuming zero bias.

``` julia
s_cnt = CountStudy(:juv_count_rate; n=30, dispersion=4.0)
s_cr  = CaptureRecaptureStudy(:settled_N, :pit_detection; occasions=4)
s_occ = OccupancyStudy(:offshore_overlap, :pit_detection; sites=40, visits=3)
s_iso = NormalStudy(:crab_diet_share; n=35, sd=0.22)

e_cnt_is = evsi(prob, ImportanceSampling(prob.belief, s_cnt; seed=101))
e_cnt_ss = evsi(prob, SummaryStatistics(prob.belief, s_cnt; seed=101))
e_cr_is  = evsi(prob, ImportanceSampling(prob.belief, s_cr; seed=102))
e_cr_ss  = evsi(prob, SummaryStatistics(prob.belief, s_cr; seed=102))
e_occ_is = evsi(prob, ImportanceSampling(prob.belief, s_occ; seed=103))
e_iso_is = evsi(prob, ImportanceSampling(prob.belief, s_iso; seed=104))
e_iso_ss = evsi(prob, SummaryStatistics(prob.belief, s_iso; seed=104))

# Realised value of an UNCORRECTED Prado (-1.1 permil) biased isotope survey:
# Data come from shifted mean (diet - 0.28), but naive analyst uses unshifted Normal likelihood!
rng_iso = Xoshiro(104)
sd_bar = 0.22 / sqrt(35)
Q_mat = Float64.(prob.payoff.Q)
w_vec = Float64.(probabilities(prob.belief))
a_act = argmax(Q_mat * w_vec)
naive_gains = zeros(N)
naive_actions = Vector{Symbol}(undef, N)
for k in 1:N
    x_obs = draws[k].crab_diet_share - 0.28 + sd_bar * randn(rng_iso)
    # Naive likelihood assumes unbiased mean = crab_diet_share
    lw = [-0.5 * ((x_obs - d.crab_diet_share) / sd_bar)^2 for d in draws]
    m_lw = maximum(lw)
    post = exp.(lw .- m_lw) .* w_vec
    post ./= sum(post)
    a_naive = argmax(Q_mat * post)
    naive_actions[k] = ACTIONS[a_naive]
    # Realised gain evaluated under the true draw k
    naive_gains[k] = Q_mat[a_naive, k] - Q_mat[a_act, k]
end
naive_iso_realised = mean(naive_gains)
frac_non_predator = mean(a -> a in (:no_intervention, :targeted_trapping), naive_actions)

md_table(["study design", "EVSI (IS)", "IS SE", "median PSIS k̂", "frac k̂ > 0.7", "median ESS", "EVSI (SS)"],
         [["Juvenile quadrats (n=30, NB)", e_cnt_is.value, e_cnt_is.standard_error,
           e_cnt_is.details.median_pareto_k, e_cnt_is.details.high_pareto_k_fraction,
           e_cnt_is.details.median_ess, e_cnt_ss.value],
          ["PIT-tag capture-recapture (4 occ.)", e_cr_is.value, e_cr_is.standard_error,
           e_cr_is.details.median_pareto_k, e_cr_is.details.high_pareto_k_fraction,
           e_cr_is.details.median_ess, e_cr_ss.value],
          ["BACI corridor occupancy (40×3)", e_occ_is.value, e_occ_is.standard_error,
           e_occ_is.details.median_pareto_k, e_occ_is.details.high_pareto_k_fraction,
           e_occ_is.details.median_ess, "-"],
          ["Diet assay (calibrated, n=35)", e_iso_is.value, e_iso_is.standard_error,
           e_iso_is.details.median_pareto_k, e_iso_is.details.high_pareto_k_fraction,
           e_iso_is.details.median_ess, e_iso_ss.value],
          ["Naive δ¹⁵N isotope (Prado bias)", naive_iso_realised, "-", "-", "-", "-", "-"]];
         digits=2)
```

| study design | EVSI (IS) | IS SE | median PSIS k̂ | frac k̂ \> 0.7 | median ESS | EVSI (SS) |
|:---|---:|---:|---:|---:|---:|---:|
| Juvenile quadrats (n=30, NB) | 5.85 | 0.54 | -1.17 | 0.02 | 91.26 | 5.2 |
| PIT-tag capture-recapture (4 occ.) | 9.71 | 0.76 | 9.28 | 1 | 4.56 | 3.47 |
| BACI corridor occupancy (40×3) | 0.67 | 0.37 | -0.66 | 0.01 | 195.33 | \- |
| Diet assay (calibrated, n=35) | 2.2 | 0.89 | -1.28 | 0 | 97.48 | 2.04 |
| Naive δ¹⁵N isotope (Prado bias) | -2.15 | \- | \- | \- | \- | \- |

Look closely at two methodological safeguards revealed by that table:

- **PSIS $\hat{k}$ flags overconfident importance sampling:** For the
  PIT-tag `CaptureRecaptureStudy` over 4 occasions, posterior weights
  concentrate tightly on a small subset of `N = 500` draws
  (`frac k̂ > 0.7` = 1.0, `median ESS` = 4.56), inflating the IS point
  estimate (9.71 kg/ha) relative to `SummaryStatistics` (3.47 kg/ha). By
  contrast, `CountStudy` and the calibrated `NormalStudy` keep low
  $\hat{k}$ and healthy ESS. Reporting $\hat{k}$ alongside EVSI prevents
  analysts from trusting noisy importance weights blindly.
- **Uncorrected diet-share bias turns a useful assay harmful:** under
  this illustrative `-0.28` downward bias, naive Bayesian updating
  switches to non-predator arms (`:no_intervention` or
  `:targeted_trapping`) in 63% of draws, yielding a **negative**
  realised decision value (-2.15 kg/ha) compared with acting on the
  prior (integrated_mpa_trapping).

## Optimal pilot sample size (ENBS)

To size the juvenile recruitment survey (`CountStudy`), we evaluate
`GaussianApproximation` EVSI across sample sizes
$n \in \{5, 10, 15, 25, 40, 60, 90, 130, 180\}$ (with prior effective
sample size $n_0 = 18$) and compute `enbs_curve` and
`optimal_sample_size` scaled to a 10-site Emilia-Romagna coastal
management unit. Following `DecisionAnalysis`’s no-invented-prices
discipline, survey disturbance/effort burden is stated in the payoff’s
own ecological unit (**native-bivalve-equivalent kg**, illustrative
setup burden 12 kg plus 0.25 kg per sampled quadrat for benthic sampling
disturbance and survey effort).

``` julia
ns = [5, 10, 15, 25, 40, 60, 90, 130, 180]
ga_ests = evsi(prob, GaussianApproximation(:larval_immigration; n0=18, n=ns))
curve = enbs_curve(ga_ests; n=ns, setup_cost=12.0, per_sample_cost=0.25, population=10.0)
opt_n = optimal_sample_size(curve; near=0.05, smooth=true)

md_table(["quadrats n", "per-ha EVSI", "10-site EVSI", "survey burden", "ENBS (bivalve-eq kg)"],
         [[r.n, r.evsi, r.population_evsi, r.cost, r.enbs] for r in curve]; digits=2)
```

| quadrats n | per-ha EVSI | 10-site EVSI | survey burden | ENBS (bivalve-eq kg) |
|:-----------|------------:|-------------:|--------------:|---------------------:|
| 5          |        0.82 |         8.25 |         13.25 |                   -5 |
| 10         |        1.82 |        18.22 |          14.5 |                 3.72 |
| 15         |        2.47 |        24.73 |         15.75 |                 8.98 |
| 25         |        3.27 |        32.72 |         18.25 |                14.47 |
| 40         |        3.92 |        39.17 |            22 |                17.17 |
| 60         |        4.37 |        43.66 |            27 |                16.66 |
| 90         |        4.72 |        47.16 |          34.5 |                12.66 |
| 130        |        4.95 |        49.55 |          44.5 |                 5.05 |
| 180        |        5.12 |        51.22 |            57 |                -5.78 |

``` julia
println("Smoothed optimal quadrat sample size: n* = ", opt_n.n,
        " (near-optimal 5% band: ", opt_n.lower, "–", opt_n.upper,
        " quadrats; ENBS = ", round(opt_n.enbs; digits=1), " kg)")

p_enbs = Plots.plot([r.n for r in curve], [r.population_evsi for r in curve];
                    label="10-site population EVSI", lw=2.2, color=:steelblue,
                    xlabel="juvenile quadrat sample size (n)",
                    ylabel="native bivalve-equivalent kg",
                    title="Optimal juvenile-recruitment pilot size (ENBS)")
Plots.plot!(p_enbs, [r.n for r in curve], [r.cost for r in curve];
            label="survey burden", lw=1.8, ls=:dash, color=:gray45)
Plots.plot!(p_enbs, [r.n for r in curve], [r.enbs for r in curve];
            label="ENBS = EVSI − burden", lw=2.5, color=:darkorange)
Plots.vline!(p_enbs, [opt_n.n]; ls=:dot, color=:crimson, label="n* = $(opt_n.n)")
png_figure(p_enbs)
```

    Smoothed optimal quadrat sample size: n* = 48 (near-optimal 5% band: 35–63 quadrats; ENBS = 17.5 kg)

![](45_ecology_octopus_pilot_voi_files/figure-commonmark/cell-8-output-2.png)

## Scale up now or wait for a two-season BACI pilot?

Running a two-season BACI + PIT-tag pilot before scaling coastwide
carries an ecological opportunity cost: blue crabs continue grazing
native clam beds during the two delay seasons. We condense our 500 draws
into four interpretable macro-states (crossing `closed` vs. `open`
recruitment with `weak` vs. `strong` cannibalism) and apply
`value_of_waiting` across a range of ecological delay penalties
$\delta_{\text{delay}} \in [0, 15]$ kg/ha.

``` julia
imm_med = quantile([d.larval_immigration for d in draws], 0.5)
cann_med = quantile([d.cannibalism for d in draws], 0.5)
macro_names = [:closed_weak, :closed_strong, :open_weak, :open_strong]
groups = [d.larval_immigration <= imm_med ?
          (d.cannibalism <= cann_med ? :closed_weak : :closed_strong) :
          (d.cannibalism <= cann_med ? :open_weak : :open_strong) for d in draws]

Q_macro = zeros(length(ACTIONS), 4)
p_macro = zeros(4)
for (j, st) in enumerate(macro_names)
    idx = findall(==(st), groups)
    p_macro[j] = length(idx) / N
    for i in eachindex(ACTIONS)
        Q_macro[i, j] = mean(prob.payoff.Q[i, idx])
    end
end
macro_prob = DecisionProblem(PayoffTable(ACTIONS, macro_names, Q_macro), p_macro;
                             baseline=:no_intervention)

# Imperfect 2-season BACI + juvenile-quadrat pilot distinguishing the 4 macro-regimes
L_pilot = [0.78 0.14 0.10 0.04;
           0.12 0.74 0.05 0.12;
           0.07 0.06 0.75 0.14;
           0.03 0.06 0.10 0.70]
pilot_exp = Experiment(L_pilot;
                       signals=[:sig_closed_weak, :sig_closed_strong, :sig_open_weak, :sig_open_strong],
                       states=macro_names)

penalties = [0.0, 1.5, 3.0, 4.5, 6.0, 10.0, 15.0]
wait_rows = Any[]
wait_vals = Float64[]
for pen in penalties
    # Delay penalises all intervention arms (2 years of uncontrolled crab grazing before scale-up)
    Q_late = copy(Q_macro)
    for i in 2:length(ACTIONS), j in 1:4
        Q_late[i, j] -= pen * (j >= 3 ? 1.25 : 0.75)  # steeper delay loss under open recruitment
    end
    late_tbl = PayoffTable(ACTIONS, macro_names, Q_late)
    vw = value_of_waiting(macro_prob, late_tbl, pilot_exp)
    push!(wait_vals, vw.value)
    push!(wait_rows, [pen, vw.evsi_delayed, vw.delay_cost, vw.value, vw.wait ? "yes" : "no"])
end
md_table(["delay penalty (kg/ha)", "delayed EVSI", "delay cost", "value of waiting", "wait for pilot?"],
         wait_rows; digits=2)
```

| delay penalty (kg/ha) | delayed EVSI | delay cost | value of waiting | wait for pilot? |
|:---|---:|---:|---:|---:|
| 0 | 3.3 | 0 | 3.3 | yes |
| 1.5 | 3.48 | 1.5 | 1.98 | yes |
| 3 | 3.88 | 3 | 0.88 | yes |
| 4.5 | 4.28 | 4.5 | -0.22 | no |
| 6 | 4.68 | 6 | -1.32 | no |
| 10 | 5.75 | 10 | -4.25 | no |
| 15 | 8.11 | 15 | -6.89 | no |

## Risk-averse value of information (CARA)

Clam-aquaculture cooperatives are rarely risk-neutral: a catastrophic
Hydra rebound or total clam-bed collapse hurts far more than an
equivalent biomass windfall helps. Using `ce_evpi` and `ce_evsi` under
`ExponentialUtility(:net_bivalve; risk_aversion=r)` shows how risk
aversion changes the willingness to trade bivalve-equivalent units for
the two-season pilot:

``` julia
rs = [0.0, 0.005, 0.01, 0.02, 0.04]
ce_rows = Any[]
ce_evpi_vals, ce_evsi_vals = Float64[], Float64[]
for r in rs
    u = ExponentialUtility(:net_bivalve; risk_aversion=r)
    v_pi = ce_evpi(macro_prob, u)
    v_si = ce_evsi(macro_prob, u, pilot_exp)
    push!(ce_evpi_vals, v_pi.value); push!(ce_evsi_vals, v_si.value)
    push!(ce_rows, [r, v_pi.act_now_ce, v_pi.value, v_si.value])
end
md_table(["CARA risk aversion r", "act-now CE (kg/ha)", "CE-EVPI (kg/ha)", "CE-EVSI of pilot (kg/ha)"],
         ce_rows; digits=3)
```

| CARA risk aversion r | act-now CE (kg/ha) | CE-EVPI (kg/ha) | CE-EVSI of pilot (kg/ha) |
|:---|---:|---:|---:|
| 0 | 209.887 | 7.104 | 3.302 |
| 0.005 | 196.123 | 6.45 | 2.812 |
| 0.01 | 182.436 | 5.246 | 2.288 |
| 0.02 | 159.702 | 2.638 | 0.836 |
| 0.04 | 134.971 | 0.429 | 0 |

Notice an important feature of risk-averse VOI: as CARA risk aversion
$r$ increases, both `CE-EVPI` and `CE-EVSI` **fall** rather than rise.
Why? Because `:integrated_mpa_trapping` already serves as the
precautionary low-variance hedge across all four coastal macro-states; a
strongly risk-averse cooperative prefers locking in that safe hedge
immediately over gambling on a noisy two-season pilot that might tempt a
switch to a riskier single-tool option.

``` julia
p_wait = Plots.plot(penalties, wait_vals; lw=2.4, marker=:circle, color=:teal,
                    legend=false, xlabel="two-season delay penalty (kg/ha)",
                    ylabel="value of waiting (kg/ha)",
                    title="Wait for 2-season pilot vs. scale up now")
Plots.hline!(p_wait, [0.0]; ls=:dash, color=:black)

p_cara = Plots.plot(rs, ce_evpi_vals; lw=2.2, marker=:circle, color=:navy, label="CE-EVPI")
Plots.plot!(p_cara, rs, ce_evsi_vals; lw=2.2, marker=:square, color=:darkorange, label="CE-EVSI (pilot)")
Plots.xlabel!(p_cara, "CARA risk aversion r")
Plots.ylabel!(p_cara, "certainty-equivalent VOI (kg/ha)")
Plots.title!(p_cara, "Risk aversion lowers pilot VOI when hedging dominates")
png_figure(Plots.plot(p_wait, p_cara; layout=(1, 2), size=(940, 380)))
```

![](45_ecology_octopus_pilot_voi_files/figure-commonmark/cell-11-output-1.png)

## Four-season adaptive management

Finally, Emilia-Romagna does not face a one-shot irreversible choice:
actions taken in Year 1 generate informative field signals for Years
2–4. Suppose `:no_intervention` yields no structured monitoring signal,
`:native_mpa_protection` and `:artificial_dens` yield a coarse BACI
trend (`L_coarse`), while `:octo_blu_stocking` and
`:integrated_mpa_trapping` embed full PIT-tag + juvenile quadrat
monitoring (`L_pilot`). Over a 4-season horizon with annual discount
factor `0.95`:

``` julia
# Coarse monitoring: captures recruitment openness well, cannibalism weakly
L_coarse = [0.55 0.35 0.12 0.10;
            0.30 0.50 0.13 0.15;
            0.10 0.10 0.50 0.35;
            0.05 0.05 0.25 0.40]
coarse_exp = Experiment(L_coarse;
                        signals=[:sig_closed_weak, :sig_closed_strong, :sig_open_weak, :sig_open_strong],
                        states=macro_names)

action_exps = [:native_mpa_protection => coarse_exp,
               :artificial_dens => coarse_exp,
               :octo_blu_stocking => pilot_exp,
               :targeted_trapping => coarse_exp,
               :integrated_mpa_trapping => pilot_exp]

am = adaptive_management(macro_prob, action_exps; horizon=4, discount=0.95)
md_table(["management regime (4 seasons, γ = 0.95)", "expected cumulative net bivalve (kg/ha)", "gain over no-learning"],
         [["No learning (fixed open-loop)", am.no_learning, 0.0],
          ["Passive adaptive management", am.passive, am.passive - am.no_learning],
          ["Active adaptive management", am.active, am.active - am.no_learning],
          ["Perfect information bound", am.perfect, am.perfect - am.no_learning]]; digits=2)
```

| management regime (4 seasons, γ = 0.95) | expected cumulative net bivalve (kg/ha) | gain over no-learning |
|:---|---:|---:|
| No learning (fixed open-loop) | 778.66 | 0 |
| Passive adaptive management | 789.62 | 10.97 |
| Active adaptive management | 789.91 | 11.26 |
| Perfect information bound | 805.01 | 26.35 |

## Takeaways for Emilia-Romagna / Octo-Blu

1.  **Measure crab replenishment and cannibalism first, paralarval
    survival second:** `larval_immigration` and `cannibalism` carry more
    than twice the EVPPI of any single octopus parameter because they
    decide whether local suppression works at all and whether trapping
    triggers a Hydra rebound.
2.  **Beware uncorrected isotope diets:** Prado et al.’s $-1.1‰$
    $\delta^{15}\text{N}$ fractionation can turn a naive isotope survey
    into **negative** decision value; pair direct PIT-tag retention
    (`CaptureRecaptureStudy`) with juvenile crab quadrats (`CountStudy`)
    and audit importance sampling with PSIS $\hat{k}$.
3.  **Wait for a focused pilot only when ecological delay costs stay
    modest, and account for risk-averse hedging:** `value_of_waiting`
    flips negative between `3.0` and `4.5` kg/ha (`value_of_waiting` =
    0.88 at `3.0` kg/ha and -0.22 at `4.5` kg/ha), and strong CARA risk
    aversion (`ce_evsi`) reduces the value of postponing action because
    `:integrated_mpa_trapping` already functions as a precautionary
    low-variance hedge.
4.  **Adaptive management captures a meaningful fraction of the
    perfect-information gap:** over four seasons, active adaptive
    management improves expected cumulative net bivalve by 11.26 kg/ha —
    about 43% of the 26.35 kg/ha gap to perfect information. Passive
    (789.62) and active (789.91) adaptive management are nearly
    identical here because the optimal baseline action
    (`:integrated_mpa_trapping`) already carries the informative
    `pilot_exp` monitoring signal, leaving little extra incentive for
    active probing.
