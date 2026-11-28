# Antimicrobial resistance management under rare emergence tails
Simon Frost

- [Motivation](#motivation)
- [A heavy-tailed resistance-emergence
  simulator](#a-heavy-tailed-resistance-emergence-simulator)
- [Linear expectation vs. risk-averse utilities and
  CVaR](#linear-expectation-vs-risk-averse-utilities-and-cvar)
- [First-order vs. second-order stochastic dominance & exact Lean
  certificate](#first-order-vs-second-order-stochastic-dominance--exact-lean-certificate)
- [Certainty-equivalent value of rapid susceptibility testing
  (`ce_evpi`,
  `ce_evsi`)](#certainty-equivalent-value-of-rapid-susceptibility-testing-ce_evpi-ce_evsi)
- [What to take away](#what-to-take-away)

## Motivation

Hospital and agricultural antimicrobial stewardship policies — empiric
monotherapy, drug cycling (rotation), simultaneous mixing (mosaic
allocation), combination therapy, and narrow-spectrum stewardship —
differ sharply in **tail risk**. Under routine conditions, empiric
broad-spectrum monotherapy cures most patients with minimal immediate
failure. Yet heavy selective pressure on a single drug class carries a
small but catastrophic probability that a pan-resistant clone fixes in
the ward or catchment, causing severe treatment failure for months
(Bonhoeffer et al. 1997; Bergstrom et al. 2004; zur Wiesch et al. 2011).

When rare catastrophic tails dominate, **linear expected value is blind
to downside aversion**. Two policies with nearly identical mean cured
patients can separate sharply under:

1.  **Per-run nonlinear utility functions:** constant absolute risk
    aversion (`ExponentialUtility`) and constant relative risk aversion
    (`PowerUtility`), reporting `certainty_equivalent` and
    `risk_premium` in the outcome’s own unit;
2.  **Coherent tail-risk criteria:** conditional value at risk
    (`CVaR(α)`) and `Quantile(α)` across tail levels $\alpha$;
3.  **Stochastic dominance (`StochasticDominance`):** first-order
    dominance (`order = 1`, agreed by every monotone decision maker)
    versus second-order dominance (`order = 2`, agreed by every
    *risk-averse* decision maker), backed by an exact rational
    Lean-checkable certificate
    (`export_stochastic_dominance_certificate`);
4.  **Certainty-equivalent value of information (`ce_evpi`,
    `ce_evsi`):** how risk aversion changes the value of rapid molecular
    susceptibility diagnostics!

**All numbers are illustrative.** Outcomes are counted in **cured
patient-equivalents per 1,000 hospital admissions** (no monetary
prices), and every stewardship strategy is compared against an explicit
`:unrestricted_mono` baseline.

## A heavy-tailed resistance-emergence simulator

We simulate $S = 2{,}000$ hospital-year trajectories across five
stewardship policies:

- `:unrestricted_mono` (baseline): broad-spectrum empiric monotherapy —
  high cure rate when susceptible, highest risk of rapid single-drug
  resistance fixation;
- `:drug_cycling`: scheduled quarterly rotation between drug A and drug
  B;
- `:drug_mixing`: simultaneous 50/50 mosaic allocation of drugs A and B
  across patients;
- `:combination_therapy`: dual-drug combination regimen — slight
  toxicity/adherence penalty in routine admissions, dramatically
  suppresses de novo dual-resistance emergence;
- `:narrow_stewardship`: narrow-spectrum empiric therapy with rapid
  escalation — slightly lower day-1 coverage when resistance is absent,
  minimal selective pressure.

Uncertain biological parameters across draws are baseline carriage of
single-drug resistance (`p_res`), de novo mutation-and-fixation hazard
(`h_emerge`), and outbreak amplification severity (`amp`) when a
resistant clone establishes on the ward.

``` julia
using DecisionAnalysis
using Random: Xoshiro, randn
include(joinpath("..", "_common.jl"))

sample_mean(x) = sum(x) / length(x)
function sample_quantile(x, p::Float64)
    xs = sort(collect(Float64, x))
    pos = 1.0 + p * (length(xs) - 1)
    lo = floor(Int, pos)
    hi = ceil(Int, pos)
    return xs[lo] + (pos - lo) * (xs[hi] - xs[lo])
end

const AMR_ACTIONS = [:unrestricted_mono, :drug_cycling, :drug_mixing,
                     :combination_therapy, :narrow_stewardship]

function simulate_ward_year(rng, action::Symbol, θ)
    # Effective emergence hazard and routine cure rate per 1,000 admissions (illustrative)
    base_cure, pressure, tox_loss = if action === :unrestricted_mono
        (935.0, 1.00, 0.0)
    elseif action === :drug_cycling
        (928.0, 0.72, 2.0)
    elseif action === :drug_mixing
        (926.0, 0.52, 2.0)
    elseif action === :combination_therapy
        (916.0, 0.14, 32.0)
    else # :narrow_stewardship
        (912.0, 0.34, 6.0)
    end

    # Baseline resistance loss before any clonal fixation
    routine_loss = 180.0 * θ.p_res * (action === :combination_therapy ? 0.25 :
                                      action === :narrow_stewardship ? 0.65 : 0.90)
    # Rare catastrophic fixation event (probability increases with selective pressure)
    p_fix = 1.0 - exp(-pressure * θ.h_emerge)
    fixation_loss = rand(rng) < p_fix ? (260.0 + 180.0 * θ.amp) : 0.0

    # Small demographic/ward fluctuation
    noise = 8.0 * randn(rng)
    cured = clamp(base_cure - tox_loss - routine_loss - fixation_loss + noise, 150.0, 990.0)
    return (; cured)
end

rng = Xoshiro(43)
S = 2000
draws = (; p_res = clamp.(0.08 .+ 0.05 .* randn(rng, S), 0.01, 0.30),
         h_emerge = exp.(-2.7 .+ 0.95 .* randn(rng, S)),
         amp = clamp.(0.6 .+ 0.4 .* randn(rng, S), 0.05, 2.2))

# Build OutcomeTable with common random numbers across actions (one paired uniform/normal draw per S)
rows = NamedTuple[]
for d in 1:S
    θ = (p_res = draws.p_res[d], h_emerge = draws.h_emerge[d], amp = draws.amp[d])
    for a in AMR_ACTIONS
        # Shared seed per draw pairs the resistance-fixation event across strategies (CRN)
        o = simulate_ward_year(Xoshiro(100_000 + d), a, θ)
        push!(rows, (; draw = d, action = a, replicate = 1,
                     p_res = θ.p_res, h_emerge = θ.h_emerge, amp = θ.amp,
                     cured = o.cured))
    end
end

tab = OutcomeTable(rows; outcomes = [:cured], parameters = [:p_res, :h_emerge, :amp],
                   actions = AMR_ACTIONS)
belief = SampleBelief(tab)
run_counts(tab)
```

    (runs = 10000, ok = 10000, failed = 0, absent = 0)

## Linear expectation vs. risk-averse utilities and CVaR

Under `LinearUtility(:cured)`, the policies sit remarkably close in mean
cured patients. Applying `ExponentialUtility(:cured; risk_aversion)`
(CARA) and `PowerUtility(:cured; risk_aversion)` (CRRA) *per run* before
averaging exposes the hidden tail cost of resistance fixation, and
`certainty_equivalent` / `risk_premium` express that penalty back in
cured patients per 1,000 admissions.

``` julia
u_lin = LinearUtility(:cured)
u_cara_mod = ExponentialUtility(:cured; risk_aversion = 0.004)
u_cara_high = ExponentialUtility(:cured; risk_aversion = 0.010)
u_crra = PowerUtility(:cured; risk_aversion = 3.0)

prob_lin = DecisionProblem(payoff_table(tab, u_lin), belief; baseline = :unrestricted_mono)
prob_cara_m = DecisionProblem(payoff_table(tab, u_cara_mod), belief; baseline = :unrestricted_mono)
prob_cara_h = DecisionProblem(payoff_table(tab, u_cara_high), belief; baseline = :unrestricted_mono)
prob_crra = DecisionProblem(payoff_table(tab, u_crra), belief; baseline = :unrestricted_mono)

cvar10_scores = aggregate(CVaR(0.10), prob_lin)
summary_rows = map(enumerate(AMR_ACTIONS)) do (i, a)
    vals = prob_lin.payoff.Q[i, :]
    ce_m = certainty_equivalent(u_cara_mod, vals)
    rp_m = risk_premium(u_cara_mod, vals)
    ce_h = certainty_equivalent(u_cara_high, vals)
    ce_p = certainty_equivalent(u_crra, vals)
    cvar10 = cvar10_scores[i]
    q05 = sample_quantile(vals, 0.05)
    [a, sample_mean(vals), q05, cvar10, ce_m, rp_m, ce_h, ce_p]
end

md_table(["strategy", "mean cured", "5% quantile", "CVaR(10%)",
          "CE CARA 0.004", "risk prem.", "CE CARA 0.010", "CE CRRA γ=3"],
         summary_rows; digits = 1)
```

| strategy | mean cured | 5% quantile | CVaR(10%) | CE CARA 0.004 | risk prem. | CE CARA 0.010 | CE CRRA γ=3 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `unrestricted_mono` | 885.2 | 550.8 | 554.6 | 844.1 | 41.1 | 732 | 841.1 |
| `drug_cycling` | 887.8 | 583.3 | 655.5 | 857.2 | 30.7 | 754.7 | 854.7 |
| `drug_mixing` | 892.2 | 874.9 | 713.7 | 868.6 | 23.6 | 778.5 | 867 |
| `combination_therapy` | 875.9 | 865.4 | 821.5 | 869 | 6.8 | 821.9 | 867.7 |
| `narrow_stewardship` | 883.7 | 875.3 | 756.1 | 866.3 | 17.3 | 787 | 864.4 |

``` julia
# Rankings across rules
rule_rows = [
    ["Linear EU (`MaxExpectedUtility`)", first_choice(decide(prob_lin, MaxExpectedUtility()))],
    ["CVaR 20%", first_choice(decide(prob_lin, DecisionRule(CVaR(0.20))))],
    ["CVaR 10%", first_choice(decide(prob_lin, DecisionRule(CVaR(0.10))))],
    ["CARA γ = 0.004 (`ExponentialUtility`)", first_choice(decide(prob_cara_m, MaxExpectedUtility()))],
    ["CARA γ = 0.010 (`ExponentialUtility`)", first_choice(decide(prob_cara_h, MaxExpectedUtility()))],
    ["CRRA ρ = 3.0 (`PowerUtility`)", first_choice(decide(prob_crra, MaxExpectedUtility()))],
    ["Minimax regret", first_choice(decide(prob_lin, MinimaxRegret()))],
]
md_table(["criterion", "chosen strategy"], rule_rows)
```

| criterion                             |       chosen strategy |
|:--------------------------------------|----------------------:|
| Linear EU (`MaxExpectedUtility`)      |         `drug_mixing` |
| CVaR 20%                              | `combination_therapy` |
| CVaR 10%                              | `combination_therapy` |
| CARA γ = 0.004 (`ExponentialUtility`) | `combination_therapy` |
| CARA γ = 0.010 (`ExponentialUtility`) | `combination_therapy` |
| CRRA ρ = 3.0 (`PowerUtility`)         | `combination_therapy` |
| Minimax regret                        | `combination_therapy` |

``` julia
# Plot the left tail of cured patients and the CVaR(α) profile across tail levels
alphas = [0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.0]
cvar_mat = hcat([aggregate(CVaR(α), prob_lin) for α in alphas]...)
plt = Plots.plot(; xlabel = "Tail level α (CVaR_α; α = 1 is mean)",
                 ylabel = "Cured patient-equivalents / 1,000 admissions",
                 title = "Tail-risk profile CVaR(α) across stewardship strategies (illustrative)",
                 legend = :bottomright, size = (700, 400))
for (i, a) in enumerate(AMR_ACTIONS)
    Plots.plot!(plt, alphas, vec(cvar_mat[i, :]); lw = 2.5, marker = :circle, markersize = 3,
                label = String(a))
end
png_figure(plt)
```

![](43_epidemiology_antimicrobial_resistance_files/figure-commonmark/cell-5-output-1.png)

The crossover is unmistakable: at $\alpha = 1$ (expected value), the
strategies cluster narrowly, and `:unrestricted_mono` looks deceptively
competitive in routine years. Once $\alpha \le 0.20$ — or under moderate
CARA / CRRA risk aversion — `:combination_therapy` separates cleanly
from monotherapy and cycling by eliminating the catastrophic left tail
below 600 cured patients.

## First-order vs. second-order stochastic dominance & exact Lean certificate

Can we say that one strategy is strictly better for **every**
risk-averse decision maker, regardless of the specific functional form
of $u$ (CARA, CRRA, or any concave increasing utility)? That is the
exact definition of **second-order stochastic dominance (SSD)**.

We condense the ward-year model into an exact rational four-state
resistance-regime problem (`:susceptible`, `:single_res`,
`:outbreak_single`, `:pan_resistant`) so we can inspect both
`StochasticDominance(; order = 1)` (FSD) and
`StochasticDominance(; order = 2)` (SSD) in exact rational arithmetic
and export a Lean-verifiable certificate via
`export_stochastic_dominance_certificate`:

``` julia
reg_states = [:susceptible, :single_res, :outbreak_single, :pan_resistant]
# Exact cured patient-equivalents / 1,000 admissions (illustrative rational table)
Q_amr = Rational{Int}[
    935  840  520  380;   # :unrestricted_mono  (highest peak, catastrophic tail)
    928  850  640  450;   # :drug_cycling       (strictly SSD-dominated by :drug_mixing)
    922  865  740  520;   # :drug_mixing        (highest mean, SSD-undominated)
    880  868  840  790;   # :combination_therapy (highest floor, SSD-undominated)
    910  855  720  500    # :narrow_stewardship  (FSD-dominated by :drug_mixing)
]
prior_amr = FiniteBelief(reg_states, [65//100, 20//100, 10//100, 5//100])
prob_amr_ex = DecisionProblem(PayoffTable(AMR_ACTIONS, reg_states, Q_amr), prior_amr;
                              baseline = :unrestricted_mono)

fsd_res = decide(prob_amr_ex, StochasticDominance(; order = 1))
ssd_res = decide(prob_amr_ex, StochasticDominance(; order = 2))

md_table(["dominance test", "undominated strategies"],
         [["First-order (FSD, all monotone utilities)", fsd_res.chosen],
          ["Second-order (SSD, all risk-averse utilities)", ssd_res.chosen]])
```

| dominance test | undominated strategies |
|:---|---:|
| First-order (FSD, all monotone utilities) | `unrestricted_mono`, `drug_cycling`, `drug_mixing`, `combination_therapy` |
| Second-order (SSD, all risk-averse utilities) | `drug_mixing`, `combination_therapy` |

Notice the sharp theoretical distinction:

- `:narrow_stewardship` is **FSD-dominated** by `:drug_mixing` (strictly
  lower payoff in every state, so no monotone decision maker chooses
  it).
- `:unrestricted_mono` and `:drug_cycling` are **FSD-incomparable** with
  `:drug_mixing` (`935 > 928 > 922` in the susceptible state), yet both
  are **strictly SSD-dominated** by `:drug_mixing`: every concave
  risk-averse decision maker strictly prefers `:drug_mixing` over
  monotherapy and cycling!
- `:drug_mixing` and `:combination_therapy` remain **SSD-incomparable**:
  `:drug_mixing` has the higher mean (`872.3` vs. `869.1`), whereas
  `:combination_therapy` has the far safer left tail (`790` vs. `520`
  under pan-resistance).

We export the exact rational SSD certificate
(`STOCHASTIC_DOMINANCE_SCHEMA`), which records the verified FSD/SSD
dominance pairs for the Lean 4 `StochasticDominance` theorem:

``` julia
buf = IOBuffer()
export_stochastic_dominance_certificate(buf, prob_amr_ex; order = 2)
cert_json = String(take!(buf))
println(first(cert_json, 460), "\n...")
```

    {
      "schema": "stochastic-dominance-certificate/1",
      "actions": ["unrestricted_mono", "drug_cycling", "drug_mixing", "combination_therapy", "narrow_stewardship"],
      "states": ["susceptible", "single_res", "outbreak_single", "pan_resistant"],
      "payoff": [["935", "840", "520", "380"], ["928", "850", "640", "450"], ["922", "865", "740", "520"], ["880", "868", "840", "790"], ["910", "855", "720", "500"]],
      "prior": ["13/20", "1/5", "1/10", "1/20"],
      "order
    ...

## Certainty-equivalent value of rapid susceptibility testing (`ce_evpi`, `ce_evsi`)

Finally, suppose a rapid point-of-care molecular diagnostic
(`Experiment` with signals
`[:susceptible_call, :single_res_call, :pan_res_call]`) can test
incoming patients before empiric treatment starts. How does its value
change with the hospital’s risk aversion $\gamma$? Under CARA utility
`ExponentialUtility(:cured; risk_aversion = γ)`, `ce_evpi` and `ce_evsi`
compute the exact certainty-equivalent value of perfect and sample
information in cured patient-equivalents per 1,000 admissions.

``` julia
L_diag = [
    0.92 0.15 0.08 0.02;   # :susceptible_call
    0.07 0.78 0.72 0.18;   # :single_res_call
    0.01 0.07 0.20 0.80    # :pan_res_call
]
exp_diag = Experiment(L_diag; states = reg_states,
                      signals = [:susceptible_call, :single_res_call, :pan_res_call])

gammas = [0.0, 0.001, 0.002, 0.005, 0.010, 0.015]
ce_rows = map(gammas) do g
    if g == 0.0
        [string(g), Float64(evpi(prob_amr_ex)), Float64(evsi(prob_amr_ex, exp_diag)),
         first_choice(decide(prob_amr_ex, MaxExpectedUtility()))]
    else
        u = ExponentialUtility(:cured; risk_aversion = g)
        # Certainty-equivalent choice without information
        Q_f = Float64.(Q_amr)
        p_f = Float64.(probabilities(prior_amr))
        eu_scores = [sum(p_f[j] * u(Q_f[i, j]) for j in eachindex(p_f)) for i in eachindex(AMR_ACTIONS)]
        best_a = AMR_ACTIONS[argmax(eu_scores)]
        [string(g), ce_evpi(prob_amr_ex, u).value, ce_evsi(prob_amr_ex, u, exp_diag).value, best_a]
    end
end

md_table(["CARA risk aversion γ", "CE-EVPI (cured / 1,000)", "CE-EVSI rapid test",
          "no-test optimal strategy"], ce_rows; digits = 2)
```

| CARA risk aversion γ | CE-EVPI (cured / 1,000) | CE-EVSI rapid test | no-test optimal strategy |
|:---|---:|---:|---:|
| 0.0 | 32.55 | 25.88 | `drug_mixing` |
| 0.001 | 35 | 27.52 | `combination_therapy` |
| 0.002 | 34.24 | 25.69 | `combination_therapy` |
| 0.005 | 31.81 | 20.17 | `combination_therapy` |
| 0.01 | 27.39 | 13.95 | `combination_therapy` |
| 0.015 | 22.72 | 0.51 | `combination_therapy` |

``` julia
plt2 = Plots.plot(gammas, [r[2] for r in ce_rows]; lw = 2.5, marker = :circle,
                  label = "CE-EVPI (perfect susceptibility info)",
                  xlabel = "CARA risk aversion γ",
                  ylabel = "Certainty-equivalent VOI (cured / 1,000 admissions)",
                  title = "Value of rapid resistance diagnostics under risk aversion (illustrative)",
                  size = (700, 380))
Plots.plot!(plt2, gammas, [r[3] for r in ce_rows]; lw = 2.5, marker = :square, ls = :dash,
            label = "CE-EVSI (rapid molecular test)")
png_figure(plt2)
```

![](43_epidemiology_antimicrobial_resistance_files/figure-commonmark/cell-9-output-1.png)

Risk aversion reshapes the value of diagnostics non-monotonically: near
the indifference threshold where a moderately risk-averse hospital
switches from `:drug_mixing` to `:combination_therapy`, rapid
diagnostics achieve peak value because testing allows using low-toxicity
therapy in susceptible cases while still catching resistance before
fixation. At extreme risk aversion, the hospital plays
`:combination_therapy` almost regardless of imperfect signals, so
diagnostic CE-EVSI tapers off.

## What to take away

- **Linear expectation hides emergence tails:** `:unrestricted_mono` and
  `:drug_cycling` look competitive in mean cured patients, but
  `CVaR(α)`, `ExponentialUtility`, and `PowerUtility` reveal large risk
  premiums driven by rare pan-resistant fixation events.
- **Second-order stochastic dominance gives a utility-free guarantee:**
  `:drug_mixing` strictly SSD-dominates `:drug_cycling` even though
  neither FSD-dominates the other, and
  `export_stochastic_dominance_certificate` emits a Lean-checkable
  witness of that fact.
- **Risk aversion alters the value of diagnostics:** `ce_evpi` and
  `ce_evsi` peak near the risk-aversion switching boundary and fall once
  extreme risk aversion locks in `:combination_therapy`.
