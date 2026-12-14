# Migratory bird conservation under climate deep uncertainty
Simon Frost

- [Motivation](#motivation)
- [A full-annual-cycle flyway model](#a-full-annual-cycle-flyway-model)
- [Scenario design and decision
  robustness](#scenario-design-and-decision-robustness)
  - [Sensitivity design and half-fraction
    check](#sensitivity-design-and-half-fraction-check)
- [Deep uncertainty across divergent GCM/SDM ensembles
  (`CredalSet`)](#deep-uncertainty-across-divergent-gcmsdm-ensembles-credalset)
- [Robust value of perfect and sample information (`robust_evpi`,
  `robust_evsi`)](#robust-value-of-perfect-and-sample-information-robust_evpi-robust_evsi)
- [What to take away](#what-to-take-away)

## Motivation

Conserving migratory birds across their full annual cycle — breeding
grounds, migratory stopover sites, and non-breeding (wintering) habitat
— is a classic problem of **deep uncertainty** (Rushing et al. 2020,
*Biological Reviews* 95:1109–1128). Climate change alters phenology,
storm frequency, and habitat suitability across all three seasons, yet
global circulation models (GCMs) and species distribution models (SDMs)
disagree sharply on how fast breeding ranges shift poleward, whether
stopover droughts intensify, and whether individuals can adaptively
short-stop their migrations. No single probability distribution across
divergent GCM/SDM projections is defensible.

Two complementary frameworks in `DecisionAnalysis.jl` address this
situation directly:

1.  **Scenario design** (Runge et al. 2024, *Epidemics*): treating a
    structured set of climate and conservation scenarios as an
    experimental design (`ScenarioAxis`, `ScenarioDesign`), testing
    whether the best conservation allocation reverses across climate
    axes (`decision_robustness`), quantifying factor main effects
    (`factor_effects`, `fractional_design`), and refusing to collapse
    unprobabilised scenarios into a single forecast unless explicit
    weights are supplied (`scenario_forecast`).
2.  **Imprecise probabilities (credal sets)**: representing the
    divergent GCM/SDM model ensembles as extreme priors in a
    `CredalSet`, pruning redundant consensus mixtures with exact LP
    certificates (`prune_generators`,
    `export_redundant_generator_witness`), and comparing `EAdmissible`,
    `Maximal`, `IntervalDominance`, `GammaMaximin`, `AlphaMaxmin`,
    `SmoothAmbiguity`, `robust_evpi`, and `robust_evsi`.

**All numbers are illustrative.** Payoffs are counted in **equilibrium
breeding pairs per 1,000-ha flyway conservation unit** (no monetary
prices), and every conservation allocation is compared against an
explicit `:no_action` baseline.

## A full-annual-cycle flyway model

We build a compact full-annual-cycle demographic model for a Neotropical
migratory songbird after Rushing et al. (2020). Five management
allocations compete for a fixed conservation effort:

- `:no_action` (baseline): status-quo habitat protection;
- `:breeding_habitat`: expanding core northern breeding forest;
- `:stopover_network`: restoring coastal and riparian migratory stopover
  wetlands;
- `:wintering_refugia`: protecting moisture-retaining non-breeding
  forest refugia;
- `:northern_corridor`: assisted poleward corridor restoration ahead of
  the current range edge.

Three deep climate/behavioural uncertainties govern the flyway:

- `range_shift`: slow vs. rapid poleward shift of suitable breeding
  climate;
- `stopover_drought`: stable vs. severe drying along migratory
  bottlenecks;
- `plasticity`: high vs. low behavioural flexibility (short-stopping and
  phenological tracking).

``` julia
using DecisionAnalysis
using Random: Xoshiro
include(joinpath("..", "_common.jl"))

const ACTIONS = [:no_action, :breeding_habitat, :stopover_network,
                 :wintering_refugia, :northern_corridor]

# Full-annual-cycle equilibrium breeding pairs per 1,000-ha flyway (illustrative)
function flyway_pairs(action::Symbol, range_shift::Symbol, stopover_drought::Symbol,
                      plasticity::Symbol)
    # Seasonal survival and productivity baselines
    s_breed = range_shift === :rapid ? (plasticity === :high ? 0.72 : 0.56) : 0.80
    s_stop  = stopover_drought === :severe ? 0.62 : 0.84
    s_wint  = range_shift === :rapid ? 0.74 : 0.80
    fec     = plasticity === :low && range_shift === :rapid ? 1.55 : 1.95

    if action === :breeding_habitat
        s_breed = min(0.95, s_breed + (range_shift === :slow ? 0.14 : 0.05))
        fec += range_shift === :slow ? 0.35 : 0.10
    elseif action === :stopover_network
        s_stop = min(0.95, s_stop + (stopover_drought === :severe ? 0.22 : 0.08))
    elseif action === :wintering_refugia
        s_wint = min(0.95, s_wint + 0.14)
        s_stop = min(0.95, s_stop + 0.03)
    elseif action === :northern_corridor
        if range_shift === :rapid
            s_breed = min(0.95, s_breed + (plasticity === :low ? 0.22 : 0.16))
            fec += 0.35
        else
            # Over-investing ahead of a slow shift yields little near-term benefit
            s_breed = min(0.95, s_breed + 0.03)
        end
    end

    # Annual net replacement translates to equilibrium carrying capacity in pairs / 1,000 ha
    lambda = s_breed * s_stop * s_wint * (0.5 * fec + 0.55)
    return round(Int, 400 * max(0.0, lambda - 0.18))
end

struct FlywayModel
    action::Symbol
    range_shift::Symbol
    stopover_drought::Symbol
    plasticity::Symbol
end
DecisionAnalysis.with_parameters(m::FlywayModel, θ) =
    FlywayModel(m.action, θ.range_shift, θ.stopover_drought, θ.plasticity)
DecisionAnalysis.apply_action(m::FlywayModel, a) =
    FlywayModel(a.allocation, m.range_shift, m.stopover_drought, m.plasticity)
DecisionAnalysis.simulate(m::FlywayModel; rng) =
    flyway_pairs(m.action, m.range_shift, m.stopover_drought, m.plasticity)
DecisionAnalysis.outcome(::FlywayModel, pairs) = (; pairs = Float64(pairs))
```

## Scenario design and decision robustness

Following Runge et al. (2024), we first build a **value-of-information
scenario design** crossing the five conservation allocations with the
$2^3 = 8$ climate/plasticity scenarios with **no probabilities
assigned**.

``` julia
ax_act = decision_axis(:allocation, ACTIONS)
ax_shift = uncertainty_axis(:range_shift, [:slow, :rapid])
ax_drought = uncertainty_axis(:stopover_drought, [:stable, :severe])
ax_plast = uncertainty_axis(:plasticity, [:high, :low])

voi_design = ScenarioDesign(ax_act, ax_shift, ax_drought, ax_plast;
                            purpose = :value_of_information,
                            audience = "flyway conservation partnership")

base_flyway = FlywayModel(:no_action, :slow, :stable, :high)
tbl = outcomes(base_flyway, design_actions(voi_design), design_draws(voi_design);
               replicates = 1, seed = 1)
scen_prob = DecisionProblem(voi_design, tbl, IndividualsUtility(:pairs);
                            baseline = :no_action)
gain_over_baseline(scen_prob)
```

**PayoffTable{Float64}: 5 actions × 8 states**

| action | `slow_stable_high` | `rapid_stable_high` | `slow_severe_high` | `rapid_severe_high` | `slow_stable_low` | `rapid_stable_low` | `slow_severe_low` | `rapid_severe_low` |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| `no_action` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `breeding_habitat` | 102.0 | 29.0 | 75.0 | 21.0 | 102.0 | 25.0 | 75.0 | 18.0 |
| `stopover_network` | 31.0 | 26.0 | 86.0 | 71.0 | 31.0 | 18.0 | 86.0 | 48.0 |
| `wintering_refugia` | 71.0 | 63.0 | 56.0 | 49.0 | 71.0 | 43.0 | 56.0 | 34.0 |
| `northern_corridor` | 12.0 | 99.0 | 9.0 | 73.0 | 12.0 | 107.0 | 9.0 | 79.0 |

Because no probability weights were assigned to the climate axes,
`design_belief(voi_design)` is a `ScenarioSet`. The key question for a
value-of-information design is whether the preferred allocation reverses
across climate scenarios (`decision_robustness`), and how
probability-free rules (`Maximin`, `MinimaxRegret`) rank the actions.

``` julia
rob = decision_robustness(scen_prob)
md_table(["climate scenario (shift_drought_plasticity)", "best allocation"],
         [[String(s), join(String.(a), ", ")] for (s, a) in rob.best])
```

| climate scenario (shift*drought*plasticity) |   best allocation |
|:--------------------------------------------|------------------:|
| slow*stable*high                            |  breeding_habitat |
| rapid*stable*high                           | northern_corridor |
| slow*severe*high                            |  stopover_network |
| rapid*severe*high                           | northern_corridor |
| slow*stable*low                             |  breeding_habitat |
| rapid*stable*low                            | northern_corridor |
| slow*severe*low                             |  stopover_network |
| rapid*severe*low                            | northern_corridor |

``` julia
md_table(["allocation", "worst regret across 8 scenarios (pairs)", "Maximin?", "MinimaxRegret?"],
         [[a, loss,
           a in decide(scen_prob, Maximin()).chosen,
           a in decide(scen_prob, MinimaxRegret()).chosen]
          for (a, loss) in rob.losses])
```

| allocation | worst regret across 8 scenarios (pairs) | Maximin? | MinimaxRegret? |
|:---|---:|---:|---:|
| `no_action` | 107 | \- | \- |
| `breeding_habitat` | 82 | \- | \- |
| `stopover_network` | 89 | \- | \- |
| `wintering_refugia` | 64 | \- | yes |
| `northern_corridor` | 90 | yes | \- |

The optimal conservation allocation **reverses cleanly across climate
axes** (`rob.reversal == true`): `:breeding_habitat` leads under slow
climate shifts with stable stopovers, `:stopover_network` leads under
slow shifts with severe stopover drought, and `:northern_corridor` leads
across all rapid range-shift scenarios. `MinimaxRegret` selects
`:wintering_refugia` as a cross-season hedge (worst regret 64 pairs),
whereas `Maximin` selects `:northern_corridor` to protect the worst-case
rapid-shift / severe-drought / low-plasticity scenario.

### Sensitivity design and half-fraction check

Next we separate the three climate uncertainties in a
`:sensitivity_analysis` design (no decision axis) under `:no_action` to
see which climate axis dominates baseline vulnerability, and compare the
full 8-scenario factorial against a 4-scenario `fractional_design`
(Resolution III half-fraction) to see how two-factor interaction
aliasing affects the estimated main effects.

``` julia
sens_design = ScenarioDesign(ax_shift, ax_drought, ax_plast;
                             purpose = :sensitivity_analysis)
y_full = [Float64(flyway_pairs(:no_action, s.range_shift, s.stopover_drought, s.plasticity))
          for s in scenarios(sens_design)]
fe_full = factor_effects(sens_design, y_full)

half_design = fractional_design(sens_design, :plasticity => (:range_shift, :stopover_drought))
y_half = [Float64(flyway_pairs(:no_action, s.range_shift, s.stopover_drought, s.plasticity))
          for s in scenarios(half_design)]
fe_half = factor_effects(half_design, y_half)

md_table(["uncertainty axis", "full effect (8 scenarios)", "variance share",
          "half-fraction effect (4 scenarios)"],
         [[String(a.axis), a.effect, a.share, b.effect]
          for (a, b) in zip(fe_full.main, fe_half.main)]; digits = 2)
```

| uncertainty axis | full effect (8 scenarios) | variance share | half-fraction effect (4 scenarios) |
|:---|---:|---:|---:|
| range_shift | -86.25 | 0.47 | -80.5 |
| stopover_drought | -72.75 | 0.33 | -111.5 |
| plasticity | -38.75 | 0.09 | -25.5 |

In the full 8-scenario factorial, `range_shift` (-86.25) has a larger
main effect than `stopover_drought` (-72.75). In the 4-scenario
half-fraction, however, two-factor interactions alias onto main effects
and reverse that top-two ordering (`stopover_drought` -111.5 versus
`range_shift` -80.5), illustrating why fractional screening must be
checked when ecological interactions are strong.

For contrast, attaching explicit prior weights to the three uncertainty
axes (still with no decision axis, so `design_class(fc_design)` is
`:uncertainty`) with `purpose = :forecasting` allows `scenario_forecast`
to combine the eight projections into one expected flyway size.

``` julia
fc_design = ScenarioDesign(uncertainty_axis(:range_shift, [:slow, :rapid]; weights = [2//5, 3//5]),
                           uncertainty_axis(:stopover_drought, [:stable, :severe]; weights = [1//2, 1//2]),
                           uncertainty_axis(:plasticity, [:high, :low]; weights = [1//2, 1//2]);
                           purpose = :forecasting)
fc = scenario_forecast(fc_design, y_full)
(design_class = design_class(fc_design),
 belief_type = nameof(typeof(design_belief(fc_design))),
 mean_baseline_pairs = round(fc.mean; digits = 1),
 between_scenario_sd = round(sqrt(fc.between); digits = 1))
```

    (design_class = :uncertainty, belief_type = :FiniteBelief, mean_baseline_pairs = 161.2, between_scenario_sd = 63.1)

## Deep uncertainty across divergent GCM/SDM ensembles (`CredalSet`)

In practice, climate impact hubs do not have zero information about
probabilities — nor do they have a single consensus prior. Suppose four
research groups supply exact rational probability vectors over the eight
scenarios, plus a fifth “committee average” that is a convex combination
of the first four:

1.  **GCM-A (warm-dry rapid shift):** high weight on rapid range shift
    and severe stopover drought;
2.  **GCM-B (moderate warming, wet stopovers):** high weight on slow
    shift and stable stopovers;
3.  **SDM-C (dispersal-limited / low plasticity):** high weight on rapid
    shift with low plasticity;
4.  **SDM-D (buffered coastal stopover):** moderate shift with severe
    drought risk;
5.  **Committee blend (redundant interior generator):** $\frac{1}{4}$ of
    each of the four groups.

We construct the payoff table in **exact `Rational{Int}` arithmetic** so
every LP witness and credal rule is exact.

``` julia
states8 = [s.scenario for s in scenarios(sens_design)]
Q_exact = Rational{Int}[flyway_pairs(a, s.range_shift, s.stopover_drought, s.plasticity) // 1
                        for a in ACTIONS, s in scenarios(sens_design)]
payoff_exact = PayoffTable(ACTIONS, states8, Q_exact)

p_gcmA = [1//40, 1//40, 3//40, 3//40, 4//40, 6//40, 10//40, 12//40]
p_gcmB = [14//40, 8//40, 6//40, 4//40, 4//40, 2//40, 1//40, 1//40]
p_sdmC = [2//40, 6//40, 2//40, 4//40, 3//40, 11//40, 3//40, 9//40]
p_sdmD = [4//40, 2//40, 10//40, 6//40, 3//40, 2//40, 8//40, 5//40]
p_blend = (p_gcmA .+ p_gcmB .+ p_sdmC .+ p_sdmD) .// 4

credal_raw = CredalSet(states8, [p_gcmA, p_gcmB, p_sdmC, p_sdmD, p_blend])
pruned_credal = prune_generators(credal_raw)
(raw_generators = length(extreme_points(credal_raw)),
 pruned_generators = length(extreme_points(pruned_credal)))
```

    (raw_generators = 5, pruned_generators = 4)

`prune_generators` strips generator 5 (the committee average) as
strictly redundant. We can export an exact, machine-checkable JSON
witness (`REDUNDANT_GENERATOR_WITNESS_SCHEMA`) proving that generator 5
lies in the convex hull of generators 1–4 — verifiable directly by the
Lean 4 checker in `DecisionAnalysis.jl/proofs`:

``` julia
buf = IOBuffer()
export_redundant_generator_witness(buf, credal_raw, 5)
witness_json = String(take!(buf))
println(first(witness_json, 420), "\n...")
```

    {
      "schema": "redundant-generator-witness/1",
      "priors": [["1/40", "1/40", "3/40", "3/40", "1/10", "3/20", "1/4", "3/10"], ["7/20", "1/5", "3/20", "1/10", "1/10", "1/20", "1/40", "1/40"], ["1/20", "3/20", "1/20", "1/10", "3/40", "11/40", "3/40", "9/40"], ["1/10", "1/20", "1/4", "3/20", "3/40", "1/20", "1/5", "1/8"], ["21/160", "17/160", "21/160", "17/160", "7/80", "21/160", "11/80", "27/160"]],
      "generator": 4,
      
    ...

Now we compare all credal decision rules side by side on the pruned
4-generator credal set:

``` julia
prob_credal = DecisionProblem(payoff_exact, pruned_credal; baseline = :no_action)
credal_rules = [
    "Γ-maximin"          => GammaMaximin(),
    "α-maxmin (α = 0.5)" => DecisionRule(AlphaMaxmin(1//2)),
    "Smooth ambiguity"   => DecisionRule(SmoothAmbiguity(0.02)),
    "E-admissible"       => EAdmissible(),
    "Maximal"            => Maximal(),
    "Interval dominance" => IntervalDominance(),
]
md_table(["rule", "chosen allocation(s)"],
         [[name, decide(prob_credal, rule).chosen] for (name, rule) in credal_rules])
```

| rule | chosen allocation(s) |
|:---|---:|
| Γ-maximin | `northern_corridor` |
| α-maxmin (α = 0.5) | `breeding_habitat` |
| Smooth ambiguity | `northern_corridor` |
| E-admissible | `breeding_habitat`, `stopover_network`, `wintering_refugia`, `northern_corridor` |
| Maximal | `breeding_habitat`, `stopover_network`, `wintering_refugia`, `northern_corridor` |
| Interval dominance | `no_action`, `breeding_habitat`, `stopover_network`, `wintering_refugia`, `northern_corridor` |

``` julia
# Expected breeding pairs under each of the 4 GCM/SDM extreme priors
E_mat = [Float64(sum(Q_exact[i, j] * q[j] for j in eachindex(states8)))
         for i in eachindex(ACTIONS), q in extreme_points(pruned_credal)]
plt = grouped_bars(ACTIONS, ["GCM-A (warm-dry)", "GCM-B (moderate)",
                             "SDM-C (low plast.)", "SDM-D (drought)"],
                   E_mat;
                   ylabel = "Expected breeding pairs / 1,000 ha",
                   title = "Expected flyway payoff across divergent GCM/SDM priors (illustrative)",
                   size = (720, 400))
png_figure(plt)
```

![](41_ecology_rushing_migratory_birds_files/figure-commonmark/cell-11-output-1.png)

Notice the exact nesting of set-valued credal criteria: `EAdmissible`
$\subseteq$ `Maximal` $\subseteq$ `IntervalDominance`. Here `:no_action`
is eliminated from both `EAdmissible` and `Maximal` (it is strictly
dominated by every active allocation under every convex combination of
the four GCM/SDM priors), yet still survives the looser
`IntervalDominance` filter because its upper expected payoff under mild
GCM-B overlaps the lower expected payoff of the active interventions
under severe GCM-A.

## Robust value of perfect and sample information (`robust_evpi`, `robust_evsi`)

When the climate models disagree, how much is resolving
climate/behavioural uncertainty worth? `robust_evpi` keeps the
rule-specific value (under `GammaMaximin`) separate from the tight exact
`[lower, upper]` LP envelope across all priors in the credal set. We
also evaluate a **long-term banding & satellite-tracking study**
(`Experiment` with signals
`[:coastal_bottleneck, :poleward_expansion, :stable_flyway]`) via
`robust_evsi`.

``` julia
revpi = robust_evpi(prob_credal; rule = GammaMaximin())

# Illustrative satellite-tracking + stopover-monitoring experiment (3 signals × 8 states)
L_track = Rational{Int}[
    1//10  1//10  5//10  5//10  1//10  1//10  6//10  6//10;   # :coastal_bottleneck
    1//10  2//10  1//10  2//10  6//10  7//10  3//10  3//10;   # :poleward_expansion
    8//10  7//10  4//10  3//10  3//10  2//10  1//10  1//10    # :stable_flyway
]
exp_track = Experiment(L_track; states = states8,
                       signals = [:coastal_bottleneck, :poleward_expansion, :stable_flyway])
revsi = robust_evsi(prob_credal, exp_track; rule = GammaMaximin())

md_table(["quantity (pairs / 1,000 ha)", "Γ-maximin value", "lower / min extreme prior", "upper / max extreme prior"],
         [["robust EVPI (perfect climate resolution; exact LP envelope)",
           Float64(revpi.value), Float64(revpi.lower), Float64(revpi.upper)],
          ["robust EVSI (satellite tracking + stopover survey; extreme priors)",
           Float64(revsi.value), Float64(minimum(revsi.members)), Float64(maximum(revsi.members))]]; digits = 2)
```

| quantity (pairs / 1,000 ha) | Γ-maximin value | lower / min extreme prior | upper / max extreme prior |
|:---|---:|---:|---:|
| robust EVPI (perfect climate resolution; exact LP envelope) | 36.28 | 20.88 | 38.45 |
| robust EVSI (satellite tracking + stopover survey; extreme priors) | 8.95 | 0 | 6.17 |

Notice the illuminating contrast between single-prior and credal VOI:
under every prior in the credal set, perfect climate resolution carries
high value (`[20.88, 38.45]` pairs). For the imperfect tracking study,
at least one extreme prior (moderate GCM-B) keeps its act-now choice
across all three signals (`min extreme-prior EVSI = 0`), yet under
`GammaMaximin` the study is worth `8.95` pairs — **more** than under any
single extreme prior alone — because observing the tracking signal lets
the ambiguity-averse manager hedge less harshly against the worst-case
GCM!

## What to take away

- **Unprobabilised scenario sets come first:** `ScenarioDesign` +
  `decision_robustness` reveals immediately that the optimal
  migratory-bird allocation reverses across range-shift and
  stopover-drought axes, without inventing arbitrary climate-model
  weights.
- **Exact credal pruning and certificates:** `prune_generators` strips
  redundant consensus mixtures from a multi-model ensemble and
  `export_redundant_generator_witness` emits an exact rational LP proof
  checkable by Lean 4.
- **Robust VOI without a single prior:** `robust_evpi` and `robust_evsi`
  keep the rule-specific value (`GammaMaximin`) distinct from the exact
  credal `[lower, upper]` envelope and extreme-prior range across all
  GCM/SDM mixtures.
