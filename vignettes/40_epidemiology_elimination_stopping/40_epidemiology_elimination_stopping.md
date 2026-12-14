# When to declare an outbreak over: stopping rules, risk aversion, and info-gap robustness
Simon Frost

- [Motivation](#motivation)
- [1. Exact stopping thresholds via
  `adaptive_management(; method = :vectors)`](#1-exact-stopping-thresholds-via-adaptive_management-method--vectors)
- [2. Time-varying surveillance schedules: fatigue vs. ramping
  PCR/wastewater](#2-time-varying-surveillance-schedules-fatigue-vs-ramping-pcrwastewater)
- [3. Risk aversion delays declaring elimination (`ce_evsi` under
  CARA)](#3-risk-aversion-delays-declaring-elimination-ce_evsi-under-cara)
- [4. Info-gap robustness of candidate stopping rules and an exact Lean
  certificate](#4-info-gap-robustness-of-candidate-stopping-rules-and-an-exact-lean-certificate)
- [5. Evaluating surveillance risk scores with
  `decision_curve`](#5-evaluating-surveillance-risk-scores-with-decision_curve)
- [Summary of assumptions and
  provenance](#summary-of-assumptions-and-provenance)
- [References](#references)

## Motivation

After the last confirmed case of an epidemic (such as Ebola virus
disease, MERS-CoV or foot-and-mouth disease) has recovered or been
isolated, health authorities must decide when to stand down enhanced
active surveillance and **declare the outbreak over**. Stopping too
early risks an undetected transmission chain reigniting the epidemic;
continuing enhanced surveillance indefinitely ties up clinical
contact-tracing teams and laboratory capacity. This is the
epidemiological counterpart to the cryptic-species and weed eradication
stopping problems of [vignette
28](../28_ecology_chades_tiger/28_ecology_chades_tiger.md) (Chadès et
al. 2008) and [vignette
29](../29_ecology_regan_eradication/29_ecology_regan_eradication.md)
(Regan et al. 2006; Rout et al. 2009), studied in infectious-disease
epidemiology by Nishiura et al. (2016), Thompson et al. (2019) and
Djaafara et al. (2021).

**What is illustrative.** All epidemiological transition probabilities,
surveillance sensitivities, resurgence burdens and simulated district
risk scores in this vignette are **illustrative**. **No monetary
valuation is introduced**: following Regan et al. (2006), every payoff
is expressed in dimensionless **outbreak burden units** scaled so that
one fortnight of enhanced active surveillance equals `1` burden unit and
declaring the outbreak over while cryptic transmission persists incurs
`C_e = 120` burden units (the expected resurgence penalty in
surveillance-fortnight equivalents). The explicit baseline is
`:declare_over` (immediate stand-down with no further surveillance).

## 1. Exact stopping thresholds via `adaptive_management(; method = :vectors)`

Every fortnight (approximately one serial-interval window), the hidden
outbreak state is either `:circulating` (an undetected chain remains) or
`:eliminated`. Two actions are available:

- `:declare_over` (the `baseline`): stop active surveillance; pays `0`
  if `:eliminated` and `-120` burden units if `:circulating` (and once
  declared over, the decision terminates effectively by moving to an
  absorbing post-declaration reward of `0` via horizon payoffs, or
  equivalently comparing the terminal stand-down payoff against
  continuing surveillance);
- `:continue_surveillance`: maintain active case-finding and PCR testing
  for one more fortnight (cost `-1` unit when `:eliminated`, and `-6`
  units when `:circulating` — the `-1` surveillance fortnight plus `-5`
  expected focal-response burden while a cryptic chain is active). While
  `:circulating`, the cryptic chain dies out stochastically by the next
  fortnight with probability `1 - p_persist = 0.25`
  (`p_persist = 0.75`), and enhanced surveillance detects at least one
  case with sensitivity `q = 0.65` (with confirmed PCR specificity
  `1.0`). Once `:eliminated`, the outbreak stays eliminated.

To represent the irreversible stopping decision inside finite-horizon
`adaptive_management` with `method = :vectors`, `:declare_over`
transitions both states into `:eliminated` after incurring the one-time
resurgence penalty `-120` if `:circulating` (following the two-state
formulation of vignette 29), while `:continue_surveillance` maintains
active case-finding at `-1` burden unit per fortnight (plus `-5`
expected focal-response burden while a cryptic chain remains active).
Using exact α-vectors (`method = :vectors`) yields the exact
piecewise-linear value function and belief threshold $p^*$ below which
declaring the outbreak over is optimal:

``` julia
using DecisionAnalysis
using Random: Xoshiro
include(joinpath("..", "_common.jl"))

states = [:circulating, :eliminated]
actions = [:declare_over, :continue_surveillance]

# Per-fortnight payoffs in negative burden units (illustrative; 1 = one fortnight of
# enhanced active surveillance, 120 = missed-resurgence penalty).
Q_stat = PayoffTable(actions, states,
                     [-120.0   0.0;   # declare_over (baseline)
                        -6.0  -1.0])  # continue_surveillance (fortnight cost + minor response)

prior0 = FiniteBelief(states, [0.40, 0.60])
prob_stat = DecisionProblem(Q_stat, prior0; baseline=:declare_over)

# Column-stochastic transitions T[next, present]:
# - declare_over resolves the episode (moves both states to :eliminated after paying -120 if circulating).
# - continue_surveillance lets an undetected chain persist with probability 0.75 (0.25 natural fade-out).
T_stop = [0.00  0.00;
          1.00  1.00]
T_cont = [0.75  0.00;
          0.25  1.00]
transitions = (; declare_over=T_stop, continue_surveillance=T_cont)

# Surveillance experiments:
# - declare_over yields an uninformative :stand_down signal;
# - continue_surveillance detects a circulating chain with sensitivity q = 0.65 (PCR specificity 1.0).
obs_stop = Experiment([1.0 1.0;
                       0.0 0.0]; signals=[:no_case, :case_detected], states)
obs_q(q) = Experiment([1.0 - q  1.0;
                             q  0.0]; signals=[:no_case, :case_detected], states)
exps_stat = (; declare_over=obs_stop, continue_surveillance=obs_q(0.65))

H = 12
am_stat = adaptive_management(prob_stat, exps_stat; transitions, horizon=H,
                              discount=0.99, method=:vectors)

# Evaluate the exact α-vector value function (with H periods remaining) at belief b = [p, 1-p].
function eval_vf(am, b)
    pieces = am.value_function[end]
    vals = pieces.vectors * b
    k = argmax(vals)
    return (; value=vals[k], action=pieces.actions[k])
end

p_grid = collect(0.0:0.005:0.40)
vf_stat = [eval_vf(am_stat, [p, 1.0 - p]) for p in p_grid]
# Belief threshold p*: smallest p where :continue_surveillance beats :declare_over.
idx_sw = findfirst(r -> r.action == :continue_surveillance, vf_stat)
p_star_stat = p_grid[idx_sw]

# Consecutive silent fortnights needed from p0 = 0.40 under stationary Bayes updating:
function silent_fortnights(p0, p_persist, q_seq, p_thresh)
    p = p0
    for k in eachindex(q_seq)
        p <= p_thresh && return k - 1
        # Bayes update after :no_case, then persistence transition
        p_post = (p * (1.0 - q_seq[k])) / (p * (1.0 - q_seq[k]) + (1.0 - p))
        p = p_persist * p_post
    end
    return length(q_seq)
end

n_stat = silent_fortnights(0.40, 0.75, fill(0.65, H), p_star_stat)

md_table(["quantity (stationary q = 0.65, H = 12 fortnights)", "value"],
         [["Active adaptive value at p₀ = 0.40 (burden units)", am_stat.active],
          ["Fixed-schedule value at p₀ = 0.40", am_stat.no_learning],
          ["Perfect-information value", am_stat.perfect],
          ["Baseline (:declare_over immediately)", am_stat.baseline],
          ["Exact α-vector stopping threshold p*", p_star_stat],
          ["Consecutive silent fortnights from p₀ = 0.40", n_stat]]; digits=3)
```

| quantity (stationary q = 0.65, H = 12 fortnights) |   value |
|:--------------------------------------------------|--------:|
| Active adaptive value at p₀ = 0.40 (burden units) | -13.024 |
| Fixed-schedule value at p₀ = 0.40                 |  -18.91 |
| Perfect-information value                         |  -9.059 |
| Baseline (:declare_over immediately)              |     -48 |
| Exact α-vector stopping threshold p\*             |   0.015 |
| Consecutive silent fortnights from p₀ = 0.40      |       3 |

## 2. Time-varying surveillance schedules: fatigue vs. ramping PCR/wastewater

In real outbreaks, surveillance sensitivity rarely stays constant over
months of zero cases. Starting from baseline sensitivity `0.65`, under
**surveillance fatigue** community reporting and testing sensitivity
decay from `0.65` down to `0.25` across the 12 fortnights; under
**ramping wastewater + genomic surveillance**, environmental sampling
comes online and lifts sensitivity from `0.65` up to `0.92` while
per-fortnight operational burden edges down from `1.0` to `0.8` units.
Passing per-period vectors `experiments = [...]` and `payoffs = [...]`
directly into `adaptive_management(; method = :vectors)` solves both
non-stationary schedules exactly (backed by Lean
`AdaptiveTimeVarying.lean`):

``` julia
q_fatigue = [max(0.25, 0.65 - 0.04 * (t - 1)) for t in 1:H]
q_ramping = [min(0.92, 0.65 + 0.03 * (t - 1)) for t in 1:H]

exps_fatigue = [(; declare_over=obs_stop, continue_surveillance=obs_q(q_fatigue[t])) for t in 1:H]
exps_ramping = [(; declare_over=obs_stop, continue_surveillance=obs_q(q_ramping[t])) for t in 1:H]

payoffs_ramping = [PayoffTable(actions, states,
                               [-120.0   0.0;
                                  -6.0  -(1.0 - 0.02 * min(t - 1, 10))]) for t in 1:H]

am_fatigue = adaptive_management(prob_stat, exps_fatigue; transitions, horizon=H,
                                 discount=0.99, method=:vectors)
am_ramping = adaptive_management(prob_stat, exps_ramping; transitions,
                                 payoffs=payoffs_ramping, horizon=H,
                                 discount=0.99, method=:vectors)

p_star_fat = p_grid[findfirst(r -> r.action == :continue_surveillance,
                              [eval_vf(am_fatigue, [p, 1.0 - p]) for p in p_grid])]
p_star_ram = p_grid[findfirst(r -> r.action == :continue_surveillance,
                              [eval_vf(am_ramping, [p, 1.0 - p]) for p in p_grid])]

md_table(["surveillance schedule (H = 12)", "active value (p₀ = 0.40)",
          "stopping threshold p*", "silent fortnights from p₀ = 0.40"],
         [["Stationary (q = 0.65)", am_stat.active, p_star_stat, n_stat],
          ["Surveillance fatigue (q: 0.65 → 0.25)", am_fatigue.active, p_star_fat,
           silent_fortnights(0.40, 0.75, q_fatigue, p_star_fat)],
          ["Ramping wastewater PCR (q: 0.65 → 0.92)", am_ramping.active, p_star_ram,
           silent_fortnights(0.40, 0.75, q_ramping, p_star_ram)]]; digits=3)
```

| surveillance schedule (H = 12) | active value (p₀ = 0.40) | stopping threshold p\* | silent fortnights from p₀ = 0.40 |
|:---|---:|---:|---:|
| Stationary (q = 0.65) | -13.024 | 0.015 | 3 |
| Surveillance fatigue (q: 0.65 → 0.25) | -13.639 | 0.015 | 4 |
| Ramping wastewater PCR (q: 0.65 → 0.92) | -12.472 | 0.015 | 3 |

``` julia
plt_vf = Plots.plot(p_grid, [r.value for r in vf_stat]; label="Stationary (q = 0.65)",
                    xlabel="Current belief P(circulating)",
                    ylabel="Optimal expected value (burden units)",
                    title="Exact α-vector value functions across surveillance schedules")
Plots.plot!(plt_vf, p_grid, [eval_vf(am_fatigue, [p, 1.0 - p]).value for p in p_grid];
            label="Surveillance fatigue (0.65 → 0.25)", ls=:dash)
Plots.plot!(plt_vf, p_grid, [eval_vf(am_ramping, [p, 1.0 - p]).value for p in p_grid];
            label="Ramping wastewater (0.65 → 0.92)", ls=:dot)
png_figure(plt_vf)
```

![](40_epidemiology_elimination_stopping_files/figure-commonmark/cell-4-output-1.png)

Surveillance fatigue degrades expected value relative to stationary
monitoring (each silent fortnight rules out less cryptic transmission),
whereas ramping wastewater PCR reduces expected outbreak burden and
sustains strict stopping assurance.

## 3. Risk aversion delays declaring elimination (`ce_evsi` under CARA)

Consider a single-step stopping decision (`Q_step` below) near the
risk-neutral myopic indifference boundary ($p = 0.007$, just below the
single-step risk-neutral threshold
$p_{\text{1-step}}^* = 1 / 115 \approx 0.009$, compared with the
12-fortnight dynamic threshold $p^* =$ 0.015 in Section 1 where future
fortnights of surveillance also incur ongoing costs). A public-health
agency with constant absolute risk aversion
(`ExponentialUtility(:burden; risk_aversion = r)`) weighs a `-120`-unit
resurgence catastrophe far more heavily than its expectation. Using
`ce_evpi` and `ce_evsi`, we measure how risk aversion shifts the
single-step stopping belief threshold downward and changes the
certainty-equivalent value of one additional fortnight of PCR testing
(`obs_q(0.65)`):

``` julia
# Shift payoffs onto a positive scale (+120 = zero outbreak burden, 0 = missed resurgence)
# so certainty equivalents are directly readable as avoided resurgence burden units.
Q_step = PayoffTable(actions, states,
                     [  0.0  120.0;   # declare_over (baseline: 0 if circulating, 120 if eliminated)
                      114.0  119.0])  # continue_surveillance
prob_border = DecisionProblem(Q_step, FiniteBelief(states, [0.007, 0.993]);
                              baseline=:declare_over)
e_pcr = obs_q(0.65)

# Single-step stopping threshold p* under CARA ExponentialUtility(r):
# smallest p where CE(continue_surveillance) >= CE(declare_over).
function cara_threshold(r::Real)
    u = r == 0 ? LinearUtility(:burden) : ExponentialUtility(:burden; risk_aversion=r)
    for p in 0.0005:0.0005:0.05
        ce_stop = certainty_equivalent(u, vec(Q_step.Q[1, :]); weights=[p, 1.0 - p])
        ce_cont = certainty_equivalent(u, vec(Q_step.Q[2, :]); weights=[p, 1.0 - p])
        ce_cont >= ce_stop && return p
    end
    return 0.05
end

rs = [0.0, 0.005, 0.01, 0.025, 0.05]
ce_rows = map(rs) do r
    u = r == 0 ? LinearUtility(:burden) : ExponentialUtility(:burden; risk_aversion=r)
    ep = ce_evpi(prob_border, u)
    es = ce_evsi(prob_border, u, e_pcr)
    return [r == 0 ? "Linear (r = 0, risk neutral)" : "CARA Exponential (r = $r)",
            ep.act_now_ce, ep.value, es.value, cara_threshold(r)]
end

md_table(["risk attitude at p = 0.007", "act-now CE", "CE-EVPI", "CE-EVSI (1 fortnight PCR)",
          "stopping threshold p*"], ce_rows; digits=4)
```

| risk attitude at p = 0.007 | act-now CE | CE-EVPI | CE-EVSI (1 fortnight PCR) | stopping threshold p\* |
|:---|---:|---:|---:|---:|
| Linear (r = 0, risk neutral) | 119.16 | 0.798 | 0.5187 | 0.009 |
| CARA Exponential (r = 0.005) | 118.9646 | 0.9928 | 0.6053 | 0.0065 |
| CARA Exponential (r = 0.01) | 118.9641 | 0.9926 | 0.4411 | 0.0045 |
| CARA Exponential (r = 0.025) | 118.9627 | 0.992 | 0 | 0.0015 |
| CARA Exponential (r = 0.05) | 118.9603 | 0.9908 | 0 | 0.0005 |

As CARA risk aversion rises from `0` to `0.05`, the stopping threshold
$p^*$ falls nearly twenty-fold (from `0.009` down to `0.0005`),
requiring extra consecutive silent fortnights before declaring the
outbreak over. At $p = 0.007$, the certainty-equivalent value of an
additional PCR round (`ce_evsi`) peaks for moderate risk aversion (where
a single negative round tips the decision from continuing to declaring
over) and drops to zero once extreme risk aversion (`r ≥ 0.025`)
mandates continuing surveillance even after a negative result.

## 4. Info-gap robustness of candidate stopping rules and an exact Lean certificate

In practice, health agencies often adopt fixed-length calendar stopping
rules — such as declaring elimination after `k = 2, 3, 4, 5` or `6`
consecutive silent fortnights (WHO’s classic 42-day Ebola rule
corresponds to `k = 3` fortnights). Suppose our nominal prior over how
many silent fortnights `m` a cryptic chain can survive undetected is an
exact rational distribution over four transmission scenarios
(`:eliminated`, `:short_chain`, `:persistent_chain`,
`:cryptic_reservoir`). We compute `info_gap_robustness` and
`info_gap_opportuneness` across candidate stopping rules and export an
**exact rational `info-gap-certificate/1` JSON witness** backed by
Lean’s `RawInfoGap.accepts_sound`:

``` julia
ig_states = [:eliminated, :short_chain, :persistent_chain, :cryptic_reservoir]
ig_prior = FiniteBelief(ig_states, [65 // 100, 20 // 100, 10 // 100, 5 // 100])
ig_rules = [:stop_2f, :stop_3f_WHO, :stop_4f, :stop_5f, :stop_6f]

# Exact rational avoided-burden payoffs (120 = no resurgence & zero extra surveillance):
# Longer waiting pays 1 unit per extra fortnight, but catches progressively longer cryptic
# chains before declaring over (illustrative exact rational model).
Q_ig = PayoffTable(ig_rules, ig_states,
                   [118 // 1   30 // 1    0 // 1    0 // 1;   # stop_2f (baseline)
                    117 // 1  102 // 1   35 // 1    0 // 1;   # stop_3f_WHO (42 days)
                    116 // 1  113 // 1   92 // 1   25 // 1;   # stop_4f (56 days)
                    115 // 1  114 // 1  110 // 1   75 // 1;   # stop_5f (70 days)
                    114 // 1  114 // 1  112 // 1  106 // 1])  # stop_6f (84 days)

prob_ig = DecisionProblem(Q_ig, ig_prior; baseline=:stop_2f)
rob_105 = info_gap_robustness(prob_ig, 105 // 1)
opp_114 = info_gap_opportuneness(prob_ig, 114 // 1)

md_table(["stopping rule", "nominal EU", "robustness α̂ (≥ 105)",
          "opportuneness β̂ (≥ 114)"],
         [[a, Float64(aggregate(Expectation(), prob_ig)[i]),
           Float64(rob_105.robustness[i]), Float64(opp_114.opportuneness[i])]
          for (i, a) in enumerate(ig_rules)]; digits=3)
```

| stopping rule | nominal EU | robustness α̂ (≥ 105) | opportuneness β̂ (≥ 114) |
|:--------------|-----------:|---------------------:|------------------------:|
| `stop_2f`     |       82.7 |                    0 |                   0.305 |
| `stop_3f_WHO` |      99.95 |                    0 |                    0.15 |
| `stop_4f`     |     108.45 |                0.038 |                   0.092 |
| `stop_5f`     |      112.3 |                0.182 |                   0.042 |
| `stop_6f`     |      113.4 |                    1 |                    0.15 |

``` julia
# Plot info-gap robustness across critical requirements r_c, highlighting the crossing
# point where conservative rules overtake shorter rules under deep uncertainty.
req_grid = collect(80.0:1.0:115.0)
plt_ig = Plots.plot(; xlabel="Critical burden-avoidance requirement r_c",
                    ylabel="Info-gap robustness α̂ (TV radius)",
                    title="Info-gap robustness of end-of-outbreak stopping rules")
for (i, a) in enumerate(ig_rules)
    al = [Float64(info_gap_robustness(prob_ig, r).robustness[i]) for r in req_grid]
    Plots.plot!(plt_ig, req_grid, al; label=String(a))
end
png_figure(plt_ig)
```

![](40_epidemiology_elimination_stopping_files/figure-commonmark/cell-7-output-1.png)

Because `prob_ig` and the requirement `105 // 1` are exact rationals,
`export_info_gap_certificate` emits a self-contained JSON certificate
recording the exact horizon $\hat{\alpha}$, threshold $t$ and greedy
mass shift $\delta^*$ verifiable by the Lean 4 `check_certificate`
executable (`Certificate.RawInfoGap.accepts_sound`):

``` julia
cert_io = IOBuffer()
export_info_gap_certificate(cert_io, prob_ig, :stop_5f, 105 // 1)
println(String(take!(cert_io)))
```

    {
      "schema": "info-gap-certificate/1",
      "states": ["eliminated", "short_chain", "persistent_chain", "cryptic_reservoir"],
      "payoff_row": ["115", "114", "110", "75"],
      "prior": ["13/20", "1/5", "1/10", "1/20"],
      "requirement": "105",
      "horizon": "73/400",
      "threshold": "115",
      "shift": ["73/400", "0", "0", "0"]
    }

## 5. Evaluating surveillance risk scores with `decision_curve`

Finally, across `1,000` simulated post-outbreak districts where `12%`
still harbour cryptic transmission, we compare two end-of-outbreak risk
calculators using `decision_curve` (Vickers and Elkin 2006): a
**syndromic-only** score based on days since last reported case, and a
**syndromic + wastewater-PCR** score that incorporates environmental RNA
negatives. A threshold probability $p_t$ represents the relative
clinical harm of continuing surveillance unnecessarily versus missing a
resurgence (odds $p_t / (1 - p_t)$):

``` julia
rng = Xoshiro(202640)
n_dist = 1000
true_circ = [rand(rng) < 0.12 ? 1 : 0 for _ in 1:n_dist]

# Illustrative calibrated probability predictions from two risk scores:
logit_inv(z) = 1.0 / (1.0 + exp(-z))
pred_syn = [logit_inv(-2.1 + 1.1 * y + 0.8 * randn(rng)) for y in true_circ]
pred_ww  = [logit_inv(-2.6 + 2.3 * y + 0.7 * randn(rng)) for y in true_circ]

thresh = [0.02, 0.05, 0.10, 0.15, 0.20, 0.25]
dc_syn = decision_curve(true_circ, pred_syn; thresholds=thresh)
dc_ww  = decision_curve(true_circ, pred_ww; thresholds=thresh)

md_table(["threshold p_t", "treat all (keep surveilling)", "syndromic only NB",
          "syndromic + wastewater NB", "extensions avoided (wastewater)"],
         [[r1.threshold, r1.treat_all, r1.net_benefit, r2.net_benefit,
           r2.interventions_avoided] for (r1, r2) in zip(dc_syn, dc_ww)]; digits=3)
```

| threshold p_t | treat all (keep surveilling) | syndromic only NB | syndromic + wastewater NB | extensions avoided (wastewater) |
|:---|---:|---:|---:|---:|
| 0.02 | 0.104 | 0.104 | 0.105 | 0.03 |
| 0.05 | 0.076 | 0.081 | 0.09 | 0.278 |
| 0.1 | 0.024 | 0.059 | 0.093 | 0.613 |
| 0.15 | -0.033 | 0.048 | 0.1 | 0.756 |
| 0.2 | -0.098 | 0.042 | 0.106 | 0.813 |
| 0.25 | -0.171 | 0.036 | 0.098 | 0.806 |

``` julia
t_fine = collect(0.02:0.01:0.30)
dc_syn_f = decision_curve(true_circ, pred_syn; thresholds=t_fine)
dc_ww_f  = decision_curve(true_circ, pred_ww; thresholds=t_fine)

plt_dc = Plots.plot(t_fine, [r.net_benefit for r in dc_ww_f];
                    label="Syndromic + wastewater PCR", color=:teal,
                    xlabel="Resurgence risk threshold p_t",
                    ylabel="Net benefit (true resurgences caught eq.)",
                    ylims=(-0.03, 0.13),
                    title="Decision curve analysis for end-of-outbreak declaration")
Plots.plot!(plt_dc, t_fine, [r.net_benefit for r in dc_syn_f];
            label="Syndromic only", ls=:dash, color=:darkorange)
Plots.plot!(plt_dc, t_fine, [r.treat_all for r in dc_ww_f];
            label="Continue all", ls=:dot, color=:gray40)
Plots.hline!(plt_dc, [0.0]; label="Declare all over", color=:black, lw=1)
png_figure(plt_dc)
```

![](40_epidemiology_elimination_stopping_files/figure-commonmark/cell-10-output-1.png)

Across the entire clinically relevant threshold band
($p_t \in [0.05, 0.25]$), adding wastewater PCR delivers higher net
benefit than both syndromic surveillance alone and the blanket “continue
all” policy, avoiding unnecessary surveillance extensions without
sacrificing resurgence detection.

## Summary of assumptions and provenance

| Component | Status | Source / unit |
|:---|:---|:---|
| End-of-outbreak stopping structure | Published framework | Regan et al. (2006); Chadès et al. (2008); Nishiura et al. (2016); Djaafara et al. (2021) |
| Persistence (`0.75`), sensitivities (`0.25–0.92`), penalty ratio (`120 : 1`) | Illustrative | Dimensionless surveillance-fortnight burden equivalents (no money) |
| Exact rational stopping-rule info-gap certificate | Exact / Lean-backed | `export_info_gap_certificate` (`info-gap-certificate/1`, Lean `RawInfoGap.accepts_sound`) |
| Decision curve analysis | Published method | Vickers & Elkin (2006) on illustrative district scores |

## References

Chadès, I. et al. (2008). When to stop managing or surveying cryptic
threatened species. *PNAS* 105, 13936–13940.

Djaafara, B. A. et al. (2021). A quantitative framework for defining the
end of an infectious disease outbreak: application to Ebola virus
disease. *American Journal of Epidemiology* 190, 642–651.

Nishiura, H., Miyamatsu, Y. & Mizumoto, K. (2016). Objective
determination of end of MERS outbreak, South Korea, 2015. *Emerging
Infectious Diseases* 22(1), 146–148.
https://doi.org/10.3201/eid2201.151383

Regan, T. J. et al. (2006). Optimal eradication: when to stop looking
for an invasive plant. *Ecology Letters* 9, 759–766.

Rout, T. M., Thompson, C. J. & McCarthy, M. A. (2009). Robust decisions
for declaring eradication of invasive species. *Journal of Applied
Ecology* 46, 782–786.

Thompson, R. N. et al. (2019). End-of-outbreak probabilities in
infectious disease epidemiology. *Epidemics* 29, 100359.

Vickers, A. J. & Elkin, E. B. (2006). Decision curve analysis: a novel
method for evaluating prediction models. *Medical Decision Making* 26,
565–574.
