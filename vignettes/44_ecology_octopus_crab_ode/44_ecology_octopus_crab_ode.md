# Octopus biocontrol of invasive blue crabs: break-even dynamics, Hydra rebounds, and deep uncertainty
Simon Frost

- [Motivation](#motivation)
  - [What this is and is not](#what-this-is-and-is-not)
- [The seasonal $(J, A, O, B)$ ODE](#the-seasonal-j-a-o-b-ode)
- [Suppression versus Hydra
  rebounds](#suppression-versus-hydra-rebounds)
- [Ensemble simulation via the adapter
  verbs](#ensemble-simulation-via-the-adapter-verbs)
- [Scenario design and factor main
  effects](#scenario-design-and-factor-main-effects)
- [PRIM break-even discovery for Octo-Blu
  stocking](#prim-break-even-discovery-for-octo-blu-stocking)
- [Deep uncertainty: credal sets, stochastic dominance, info-gap, and
  EVMI](#deep-uncertainty-credal-sets-stochastic-dominance-info-gap-and-evmi)
- [Takeaways](#takeaways)

## Motivation

The rapid expansion of the invasive Atlantic blue crab (*Callinectes
sapidus*) across Mediterranean lagoons — and especially northern
Adriatic clam aquaculture beds in Emilia-Romagna — has prompted intense
interest in native predator enhancement. In June and August 2026,
Emilia-Romagna’s experimental **Octo-Blu** pilot released approximately
150,000 paralarvae of the native common octopus (*Octopus vulgaris*)
near artificial barriers and mussel farms along the Riccione–Cesenatico
coast.

Yet **individual consumption does not equal population control**.
Controlled tank trials show that captive *O. vulgaris* readily eat *C.
sapidus*, and wild photographs confirm encounters with mature and
ovigerous female crabs. Whether conserving or augmenting octopuses
produces a sustained drop in crab abundance or clam-bed damage depends
on demographic bottlenecks that no aquarium trial measures:
paralarval-to-settled survival, post-release den retention, open coastal
larval replenishment, habitat overlap between rocky reef barriers and
warm sandy lagoons, prey switching toward native fish and bivalves, and
stage-specific adult-on-juvenile cannibalism (which triggered a roughly
30-fold **Hydra rebound** after adult-biased trapping of invasive green
crabs in California’s Seadrift Lagoon; Grosholz et al. 2021).

This vignette implements the seasonal stage-structured $(J, A, O)$
differential-equation framework from the 2026 octopus–invasive-crab
literature review in pure Base Julia (no external ODE dependencies) and
applies `DecisionAnalysis.jl`’s deep-uncertainty, scenario-discovery,
and risk-dominance tools to compare six management options against an
explicit `:no_intervention` baseline. Its companion vignette ([vignette
45](../45_ecology_octopus_pilot_voi/45_ecology_octopus_pilot_voi.md))
uses the same dynamical engine to design the Octo-Blu pilot monitoring
programme via Value of Information.

### What this is and is not

- **Published empirical anchors** (with scope caveats respected
  throughout):
  - *Captive feeding capacity*: Falco et al. (2025, *Animals* 15:3566)
    measured ad-libitum wet soft-tissue intake of **415 g/day** in ~2 kg
    adult *O. vulgaris* ($p = 0.3547$ across crab sizes) and **272
    g/day** in ~1 kg subadults (329, 299, and 190 g/day on small, large,
    and extra-large crabs; $p = 0.0193$). Soft tissue is **53.9 ± 9.6%**
    of whole-crab wet mass; choice-trial capture times (225–926 min) are
    *not* Holling handling times, and ad-libitum trials identify neither
    field diet share nor a low-density functional response.
  - *Wild predation*: Fernández et al. (2025) recorded 3 wild encounters
    involving 4 mature/ovigerous females (16.0–17.0 cm carapace width,
    ~182–207 g) taken by 850–1,600 g octopuses, supporting capability
    and offshore exposure rather than a field kill rate.
  - *Octopus demography & space*: Arechavala-Lopez et al. (2019,
    *ICES J. Mar. Sci.* 76:585) estimated Mallorca settled density
    declining from **8.0 (5.8–10.9) to 2.5 (1.4–4.2) ind/ha** over 6
    months (median activity radius **121.8 m**, 4.6 ha), where loss
    confounds mortality and emigration. Zaragoza et al. (2026) document
    a 12–20 month semelparous lifespan and an ontogenetic **diet shift
    toward fish near ~11 cm mantle length**.
  - *Crab demography & Hydra risk*: Marchessaux, Gjoni & Sarà (2023,
    *PLoS ONE* 18:e0289611) documented winter early juveniles
    ($15 \pm 8\text{ m}^{-2}$) and September–October ovigerous females
    migrating seaward with **0.99M–2.16M eggs**. Grosholz et al. (2021,
    *PNAS* 118:e2003955118) showed adult-biased trapping in Seadrift
    Lagoon dropped green crabs from ~125,000 to \<10,000 before a
    ~300,000 rebound via release from adult cannibalism.
  - *Habitat resistance & welfare*: Noè et al. (2018) found lower
    invasive crab density in Sicilian no-take MPAs (assemblage
    resistance, not octopus stocking alone); Baba et al. (2024)
    highlighted alternative prey sustaining predators while allowing
    crab recovery; Powell et al. (2022) reviewed octopus aquaculture
    welfare constraints (paralarval rearing, cannibalism, trauma,
    disease, feed sustainability).
  - *Octo-Blu pilot (2026)*: ~150,000 paralarvae released in June/August
    2026 near Riccione–Cesenatico barriers; **no** published
    paralarval-to-settled survival curve and **no** treatment–control
    crab decline exist at the review date.
- **Illustrative decision-model elements:** functional-response
  search/handling coefficients, coastal larval immigration fluxes,
  paralarval survival priors, intervention effect sizes, and ecological
  effort/welfare burdens are **illustrative**. **Nothing here is a
  calibrated Adriatic forecast or operational release prescription.**
- **Outcome currency:** All outcomes are measured in ecological units —
  **native bivalve bed biomass preserved (kg/ha, Year 3 mean)** net of
  an explicit ecological/welfare intervention burden in the same unit,
  alongside invasive crab density (ind/ha) and peak rebound ratio. No
  fabricated monetary price per crab is used.

## The seasonal $(J, A, O, B)$ ODE

Let $J(t)$ and $A(t)$ be local juvenile and adult blue-crab densities
($\text{ind ha}^{-1}$), $O(t)$ the density of actively feeding settled
*O. vulgaris* ($\text{ind ha}^{-1}$), and $B(t)$ native clam-bed biomass
($\text{kg ha}^{-1}$, carrying capacity $K_B = 500$). Following the
review’s illustrative stage balance,

$$\frac{dJ}{dt} = \left(\frac{b(t) A}{1 + A / A_{50}} + \gamma I_J(t)\right) e^{-\kappa_c A} - (g + \mu_J + F_J) J - c_{AJ} A J - \alpha_J J^2 - O f_J(J, A),$$
$$\frac{dA}{dt} = g J + I_A(t) - (\mu_A + F_A) A - O f_A(J, A), \qquad \frac{dO}{dt} = S_O(t) - (d_O + \beta_O O) O.$$

Two ecological mechanisms are explicit:

1.  **Overcompensatory cannibalism ($e^{-\kappa_c A}$ and
    $c_{AJ} A J$):** High baseline adult density suppresses
    early-juvenile settlement and survival. Adult-biased baited trapping
    ($F_A \gg F_J$) can collapse this cannibalistic bottleneck while
    local saturating clutches and open coastal larvae ($I_J$) continue
    arriving, producing a transient Seadrift-style **Hydra pulse**.
2.  **Paralarvae are not settled predators:** Under
    `:octo_blu_stocking`, two seasonal releases of 150,000 paralarvae
    over a 100-ha focal reef corridor
    ($3{,}000\text{ ha}^{-1}\text{ yr}^{-1}$) enter $S_O(t)$ multiplied
    by the unknown paralarval-to-settled survival probability
    $s_p \in [10^{-4}, 2 \times 10^{-2}]$.

When immigration is absent and octopus density sits at $O_*$, the
linearized crab-free state is locally stable if and only if the
dimensionless threshold

$$R_{\text{crab}} = \frac{b_0 g}{D_J D_A} < 1, \qquad D_J = g + \mu_J + F_J + q_J O_*, \quad D_A = \mu_A + F_A + q_A O_*.$$

Six management actions compete against the explicit `:no_intervention`
baseline:

1.  `:no_intervention` (**baseline**): status-quo artisanal octopus
    fishing, no dens, no stocking, no crab trapping.
2.  `:native_mpa_protection`: local no-take protection cutting octopus
    loss and preserving native predator assemblages (Noè et al. 2018).
3.  `:artificial_dens`: submerged coastal reef dens along migration
    corridors without hatchery stocking.
4.  `:octo_blu_stocking`: artificial dens plus seasonal paralarval
    releases (~150,000 per pulse), carrying an explicit hatchery-welfare
    burden (Powell et al. 2022).
5.  `:targeted_trapping`: adult-biased baited crab trapping (vulnerable
    to Hydra rebounds when $\kappa_c$ is strong).
6.  `:integrated_mpa_trapping`: no-take protection, corridor dens, and
    balanced juvenile + adult trapping (highest combined effort burden).

``` julia
using DecisionAnalysis
using Random: Xoshiro
using Statistics: mean, std, quantile
include(joinpath("..", "_common.jl"))

const ACTIONS = [:no_intervention, :native_mpa_protection, :artificial_dens,
                 :octo_blu_stocking, :targeted_trapping, :integrated_mpa_trapping]

struct OctopusCrabModel
    action::Symbol
    paralarval_survival::Float64     # s_p in [1e-4, 2e-2]
    larval_immigration::Float64      # I_J (ind ha^-1 day^-1)
    crab_diet_share::Float64         # realized blue-crab fraction of octopus diet
    cannibalism::Float64             # kappa_c: adult-on-juvenile cannibalism (Hydra driver)
    offshore_overlap::Float64        # habitat overlap between reef corridors and crab beds
    octopus_loss::Float64            # d_O (day^-1): mortality + emigration
    functional_form::Symbol          # :holling2 or :type3_switching
end

# Falco et al. (2025): 415 g/d adult & 272 g/d subadult soft tissue (53.9% of whole-crab mass).
const MAX_CRABS_PER_OCT_DAY = 2.6

function simulate_jao(m::OctopusCrabModel; T::Int=1095, dt::Float64=1.0, trace::Bool=false)
    b0 = 0.095
    A_half = 32.0
    g  = 0.0075
    μJ = 0.014
    μA = 0.0045

    F_J, F_A = 0.0, 0.0
    S_O_nat = 0.017
    d_O = m.octopus_loss
    stocking_pulse_ha = 0.0
    overlap_boost = 1.0
    effort_burden = 0.0  # ecological / welfare / effort burden (native-bivalve-eq kg/ha)

    if m.action === :native_mpa_protection
        d_O = m.octopus_loss * 0.44
        S_O_nat = 0.032
        effort_burden = 14.0
    elseif m.action === :artificial_dens
        d_O = m.octopus_loss * 0.60
        S_O_nat = 0.026
        overlap_boost = 1.30
        effort_burden = 16.0
    elseif m.action === :octo_blu_stocking
        d_O = m.octopus_loss * 0.60
        S_O_nat = 0.026
        stocking_pulse_ha = 3000.0   # two pulses of 150,000 paralarvae over 100-ha reef sector
        overlap_boost = 1.35
        effort_burden = 38.0
    elseif m.action === :targeted_trapping
        F_A = 0.024
        F_J = 0.0004
        effort_burden = 38.0
    elseif m.action === :integrated_mpa_trapping
        d_O = m.octopus_loss * 0.54
        S_O_nat = 0.029
        overlap_boost = 1.18
        F_A = 0.013
        F_J = 0.011
        effort_burden = 70.0
    end

    eff_overlap = clamp(m.offshore_overlap * overlap_boost, 0.08, 0.98)
    q_J = 0.0085 * eff_overlap * m.crab_diet_share
    q_A = 0.0068 * eff_overlap * m.crab_diet_share
    h_J = 1.0 / (MAX_CRABS_PER_OCT_DAY * 1.5 * m.crab_diet_share)
    h_A = 1.0 / (MAX_CRABS_PER_OCT_DAY * m.crab_diet_share)

    J, A, O, B = 55.0, 65.0, 2.4, 220.0
    r_B, K_B = 0.0055, 500.0

    O_star_mean = (S_O_nat + (stocking_pulse_ha * m.paralarval_survival) / 365.0) / d_O
    D_J = g + μJ + F_J + q_J * O_star_mean
    D_A = μA + F_A + q_A * O_star_mean
    R_crab = (b0 * g) / (D_J * D_A)

    peak_total = J + A
    peak_J = J
    crab_days = 0.0
    bivalve_sum = 0.0
    nsteps = round(Int, T / dt)
    J_tr = trace ? Vector{Float64}(undef, nsteps + 1) : Float64[]
    A_tr = trace ? Vector{Float64}(undef, nsteps + 1) : Float64[]
    O_tr = trace ? Vector{Float64}(undef, nsteps + 1) : Float64[]
    B_tr = trace ? Vector{Float64}(undef, nsteps + 1) : Float64[]
    trace && (J_tr[1] = J; A_tr[1] = A; O_tr[1] = O; B_tr[1] = B)

    function rhs(t, y)
        Jv, Av, Ov, Bv = max(y[1], 0.0), max(y[2], 0.0), max(y[3], 0.0), max(y[4], 0.0)
        doy = mod(t, 365.0)
        season = max(0.0, sin(2π * (doy - 105.0) / 365.0))
        b_t = b0 * (0.20 + 1.80 * season)
        settlers_local = b_t * Av / (1.0 + Av / A_half)
        I_J = m.larval_immigration * (0.25 + 1.95 * max(0.0, sin(2π * (doy - 135.0) / 365.0)))
        I_A = 0.04 * m.larval_immigration

        cann_surv = exp(-m.cannibalism * Av)
        recruit_eff = (settlers_local + 2.8 * I_J) * cann_surv
        C_AJ = (0.012 * m.cannibalism) * Av * Jv
        self_J = 0.000012 * Jv * Jv

        if m.functional_form === :holling2
            denom = 1.0 + q_J * h_J * Jv + q_A * h_A * Av
            fJ = (q_J * Jv) / denom
            fA = (q_A * Av) / denom
        else
            N_half = 40.0
            sJ = Jv / (Jv + N_half)
            sA = Av / (Av + N_half)
            denom = 1.0 + q_J * sJ * h_J * Jv + q_A * sA * h_A * Av
            fJ = (q_J * sJ * Jv) / denom
            fA = (q_A * sA * Av) / denom
        end

        S_stock = 0.0
        if stocking_pulse_ha > 0.0
            for t_settle in (195.0, 260.0)
                if abs(doy - t_settle) <= 10.0
                    S_stock += (0.5 * stocking_pulse_ha * m.paralarval_survival) / 20.0
                end
            end
        end
        dO_eff = d_O + 0.00035 * Ov

        dJ = recruit_eff - (g + μJ + F_J) * Jv - C_AJ - self_J - Ov * fJ
        dA = g * Jv + I_A - (μA + F_A) * Av - Ov * fA
        dO = S_O_nat + S_stock - dO_eff * Ov

        crab_graze = (0.000032 * Jv + 0.000052 * Av) * Bv
        oct_nontarget = 0.00008 * (1.0 - m.crab_diet_share) * Ov * Bv
        dB = r_B * Bv * (1.0 - Bv / K_B) - crab_graze - oct_nontarget
        return (dJ, dA, dO, dB)
    end

    y = (J, A, O, B)
    for step in 1:nsteps
        t = (step - 1) * dt
        k1 = rhs(t, y)
        k2 = rhs(t + 0.5 * dt, y .+ 0.5 .* dt .* k1)
        k3 = rhs(t + 0.5 * dt, y .+ 0.5 .* dt .* k2)
        k4 = rhs(t + dt, y .+ dt .* k3)
        y = max.(0.0, y .+ (dt / 6.0) .* (k1 .+ 2.0 .* k2 .+ 2.0 .* k3 .+ k4))
        trace && (J_tr[step + 1] = y[1]; A_tr[step + 1] = y[2];
                  O_tr[step + 1] = y[3]; B_tr[step + 1] = y[4])
        tot = y[1] + y[2]
        tot > peak_total && (peak_total = tot)
        y[1] > peak_J && (peak_J = y[1])
        if step > nsteps - 365
            crab_days += tot
            bivalve_sum += y[4]
        end
    end

    mean_bivalves = bivalve_sum / 365.0
    return (; J_end=y[1], A_end=y[2], O_end=y[3], B_end=y[4],
            mean_bivalves, net_bivalve=mean_bivalves - effort_burden,
            mean_crabs=crab_days / 365.0,
            rebound_ratio=peak_total / 120.0,
            juv_rebound=peak_J / 55.0,
            R_crab, J_tr, A_tr, O_tr, B_tr)
end
```

    simulate_jao (generic function with 1 method)

## Suppression versus Hydra rebounds

Two contrasting parameter regimes show why static aquarium feeding
calculations mislead coastal managers:

- **Regime A (closed corridor, high paralarval survival, strong crab
  diet share):** $s_p = 1.5 \times 10^{-2}$, $I_J = 0.10$,
  $\phi_c = 0.78$, $\kappa_c = 0.015$, $\eta = 0.78$, Holling-II.
  Predator augmentation drives $R_{\text{crab}}$ well below 1 and
  suppresses crabs across all three years.
- **Regime B (open recruitment, strong adult cannibalism, sandy-lagoon
  mismatch):** $s_p = 4 \times 10^{-4}$, $I_J = 2.20$, $\phi_c = 0.30$,
  $\kappa_c = 0.042$, $\eta = 0.25$, Type-III prey switching. Stocking
  barely dents crab density, while adult-biased `:targeted_trapping`
  knocks adults down enough to release juveniles from cannibalism —
  pushing total crab density **above** the `:no_intervention` baseline!

``` julia
regA(a) = simulate_jao(OctopusCrabModel(a, 0.015, 0.10, 0.78, 0.015, 0.78, 0.0070, :holling2); trace=true)
regB(a) = simulate_jao(OctopusCrabModel(a, 0.0004, 2.20, 0.30, 0.042, 0.25, 0.0070, :type3_switching); trace=true)

t_yrs = (0:1095) ./ 365.0
p1 = Plots.plot(; title="A: Closed corridor + high survival", xlabel="years",
                ylabel="total crabs (J + A, ind/ha)", legend=:topright)
p2 = Plots.plot(; title="B: Open recruitment + strong cannibalism (Hydra)", xlabel="years",
                ylabel="total crabs (J + A, ind/ha)", legend=:topright)
for (a, col, ls) in ((:no_intervention, :black, :dash),
                     (:native_mpa_protection, :teal, :solid),
                     (:octo_blu_stocking, :darkorange, :solid),
                     (:targeted_trapping, :crimson, :solid),
                     (:integrated_mpa_trapping, :navy, :solid))
    rA, rB = regA(a), regB(a)
    Plots.plot!(p1, t_yrs, rA.J_tr .+ rA.A_tr; label=String(a), color=col, linestyle=ls)
    Plots.plot!(p2, t_yrs, rB.J_tr .+ rB.A_tr; label=String(a), color=col, linestyle=ls)
end
png_figure(Plots.plot(p1, p2; layout=(1, 2), size=(940, 380)))
```

![](44_ecology_octopus_crab_ode_files/figure-commonmark/cell-3-output-1.png)

``` julia
regime_rows = Any[]
for a in ACTIONS
    rA, rB = regA(a), regB(a)
    push!(regime_rows, [a, rA.R_crab, rA.mean_crabs, rA.net_bivalve,
                        rB.R_crab, rB.mean_crabs, rB.juv_rebound, rB.net_bivalve])
end
md_table(["action", "A: R_crab", "A: crabs/ha", "A: net bivalve",
          "B: R_crab", "B: crabs/ha", "B: juv rebound", "B: net bivalve"],
         regime_rows; digits=2)
```

| action | A: R_crab | A: crabs/ha | A: net bivalve | B: R_crab | B: crabs/ha | B: juv rebound | B: net bivalve |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `no_intervention` | 1.44 | 30.79 | 370.98 | 5.39 | 66.44 | 1 | 209.62 |
| `native_mpa_protection` | 0.2 | 8.82 | 435.45 | 2.59 | 65.7 | 1 | 186.83 |
| `artificial_dens` | 0.31 | 9.77 | 433.07 | 3.11 | 65.75 | 1 | 191.08 |
| `octo_blu_stocking` | 0.01 | 2.54 | 421.71 | 2.79 | 65.53 | 1 | 168.94 |
| `targeted_trapping` | 0.54 | 14.03 | 405.49 | 1.02 | 84.64 | 2.29 | 170.74 |
| `integrated_mpa_trapping` | 0.16 | 5.95 | 395.12 | 0.84 | 66.34 | 1.68 | 167.63 |

In Regime A, `:native_mpa_protection` and `:artificial_dens` already
achieve most of the ecological gain at far lower burden than
`:octo_blu_stocking`, even though stocking drives crabs lowest
(`2.5 ind/ha`, $R_{\text{crab}} = 0.01$). In Regime B,
`:targeted_trapping` triggers a $2.29\times$ juvenile surge and raises
Year-3 crab density from `66.4` to `84.6 ind/ha`, leaving its net
bivalve score below `:no_intervention`.

## Ensemble simulation via the adapter verbs

We wire `OctopusCrabModel` to `DecisionAnalysis.outcomes` across 500
draws spanning all seven biological uncertainties simultaneously
(paralarval survival across two orders of magnitude, open larval
immigration, field blue-crab diet share, adult cannibalism, offshore
habitat overlap, settled octopus loss rate, and Holling-II vs. Type-III
prey-switching functional form). Every action is evaluated on the exact
same parameter draws (common random numbers).

``` julia
DecisionAnalysis.with_parameters(::OctopusCrabModel, θ) = OctopusCrabModel(
    :no_intervention, θ.paralarval_survival, θ.larval_immigration, θ.crab_diet_share,
    θ.cannibalism, θ.offshore_overlap, θ.octopus_loss,
    θ.is_type3 > 0.5 ? :type3_switching : :holling2)

DecisionAnalysis.apply_action(m::OctopusCrabModel, a::Symbol) = OctopusCrabModel(
    a, m.paralarval_survival, m.larval_immigration, m.crab_diet_share,
    m.cannibalism, m.offshore_overlap, m.octopus_loss, m.functional_form)

DecisionAnalysis.simulate(m::OctopusCrabModel; rng=nothing) = simulate_jao(m)

function DecisionAnalysis.outcome(::OctopusCrabModel, r)
    return (; net_bivalve=r.net_bivalve, mean_bivalves=r.mean_bivalves,
            mean_crabs=r.mean_crabs, rebound_ratio=r.rebound_ratio,
            juv_rebound=r.juv_rebound, O_end=r.O_end, R_crab=r.R_crab)
end

rng = Xoshiro(20261128)
N = 500
log_sp = -4.0 .+ 2.30 .* rand(rng, N)         # paralarval survival in [1e-4, 2e-2]
draws = [(; draw=i,
            paralarval_survival=10.0^log_sp[i],
            log10_sp=log_sp[i],
            larval_immigration=0.05 + 2.45 * rand(rng)^1.3,
            crab_diet_share=0.20 + 0.65 * rand(rng),
            cannibalism=0.004 + 0.042 * rand(rng),
            offshore_overlap=0.18 + 0.68 * rand(rng),
            octopus_loss=0.0045 + 0.0065 * rand(rng),
            is_type3=rand(rng) < 0.5 ? 0.0 : 1.0) for i in 1:N]

base_model = OctopusCrabModel(:no_intervention, 0.002, 0.5, 0.5, 0.02, 0.5, 0.007, :holling2)
belief = SampleBelief(draws)
tbl = outcomes(base_model, ACTIONS, belief; replicates=1, seed=20261128)
prob = DecisionProblem(tbl, LinearUtility(:net_bivalve); baseline=:no_intervention)
```

    DecisionProblem(6 feasible of 6 actions × 500 states, SampleBelief)

Let us compare expected net bivalve preservation, gain over
`:no_intervention`, probability each action is optimal across draws, and
Hydra rebound tail risk:

``` julia
meu = decide(prob, MaxExpectedUtility())
gains = expected_gain_over_baseline(prob)
p_opt = probability_optimal(prob)
cvar10 = aggregate(CVaR(0.10), prob)
rebound_tbl = payoff_table(tbl, LinearUtility(:juv_rebound))
hydra_prob = [mean(>(2.0), view(rebound_tbl.Q, i, :)) for i in eachindex(ACTIONS)]

md_table(["action", "E[net bivalve]", "gain vs baseline", "CVaR(10%)", "P(optimal)", "P(juv rebound > 2×)"],
         [[ACTIONS[i], meu.scores[i], gains[i], cvar10[i], Float64(p_opt[i].probability), hydra_prob[i]]
          for i in eachindex(ACTIONS)]; digits=2)
```

| action | E\[net bivalve\] | gain vs baseline | CVaR(10%) | P(optimal) | P(juv rebound \> 2×) |
|:---|---:|---:|---:|---:|---:|
| `no_intervention` | 190.19 | 0 | 24.07 | 0.24 | 0.22 |
| `native_mpa_protection` | 202.94 | 12.75 | 28.26 | 0.13 | 0.27 |
| `artificial_dens` | 201.58 | 11.39 | 25.18 | 0.04 | 0.26 |
| `octo_blu_stocking` | 198.59 | 8.4 | 16.12 | 0.19 | 0.25 |
| `targeted_trapping` | 201.02 | 10.83 | 28.89 | 0.17 | 0.61 |
| `integrated_mpa_trapping` | 209.89 | 19.7 | 43.49 | 0.23 | 0.35 |

No single strategy dominates across all parameter regimes:
`:no_intervention` (24%), `:integrated_mpa_trapping` (23%),
`:octo_blu_stocking` (19%), `:targeted_trapping` (17%), and
`:native_mpa_protection` (13%) each win across a meaningful slice of
parameter space, whereas `:artificial_dens` is optimal in only 4% of
draws. Meanwhile, `:targeted_trapping` triggers a 2× juvenile rebound in
61% of draws: its `CVaR(10%)` (28.89) sits sharply below
`:integrated_mpa_trapping` (43.49), though slightly above
`:native_mpa_protection` (28.26).

## Scenario design and factor main effects

Before assigning any prior weights across deep structural uncertainties,
`ScenarioDesign` treats the biological unknowns as a structured
factorial experiment: **larval openness** (`:closed` vs. `:open`),
**adult cannibalism** (`:weak` vs. `:strong`), **functional response**
(`:holling2` vs. `:type3_switching`), and **paralarval survival**
(`:low` vs. `:high`).

``` julia
design = ScenarioDesign(
    decision_axis(:management, ACTIONS),
    uncertainty_axis(:immigration, [:closed, :open]),
    uncertainty_axis(:cannibalism, [:weak, :strong]),
    uncertainty_axis(:functional_form, [:holling2, :type3_switching]),
    uncertainty_axis(:paralarval_survival, [:low, :high]);
    purpose=:value_of_information)

scen_vals = map(scenarios(design)) do s
    sp = s.paralarval_survival === :high ? 0.012 : 0.0004
    imm = s.immigration === :open ? 1.80 : 0.12
    cann = s.cannibalism === :strong ? 0.038 : 0.008
    return simulate_jao(OctopusCrabModel(s.management, sp, imm, 0.55, cann, 0.55, 0.0070,
                                         s.functional_form)).net_bivalve
end
fe = factor_effects(design, scen_vals)

# Build the 16-state unprobabilised ScenarioSet problem for decision_robustness
unc_states = [(imm, cann, ff, sp)
              for imm in (:closed, :open)
              for cann in (:weak, :strong)
              for ff in (:holling2, :type3_switching)
              for sp in (:low, :high)]
state_syms = [Symbol(u[1], :_, u[2], :_, u[3] === :holling2 ? :h2 : :t3, :_, u[4])
              for u in unc_states]
Q_scen = [simulate_jao(OctopusCrabModel(a,
                                        u[4] === :high ? 0.012 : 0.0004,
                                        u[1] === :open ? 1.80 : 0.12,
                                        0.55,
                                        u[2] === :strong ? 0.038 : 0.008,
                                        0.55, 0.0070, u[3])).net_bivalve
          for a in ACTIONS, u in unc_states]
scen_prob = DecisionProblem(PayoffTable(ACTIONS, state_syms, Q_scen),
                            ScenarioSet(state_syms); baseline=:no_intervention)
rob = decision_robustness(scen_prob)

md_table(["axis", "kind", "main effect (kg/ha)", "variance share"],
         [[m.axis, m.kind, m.effect, m.share] for m in fe.main]; digits=3)
```

| axis                  |          kind | main effect (kg/ha) | variance share |
|:----------------------|--------------:|--------------------:|---------------:|
| `management`          |    `decision` |              38.176 |           0.01 |
| `immigration`         | `uncertainty` |            -202.358 |          0.639 |
| `cannibalism`         | `uncertainty` |             117.883 |          0.217 |
| `functional_form`     | `uncertainty` |             -38.133 |          0.023 |
| `paralarval_survival` | `uncertainty` |               7.524 |          0.001 |

``` julia
wins = [count(p -> a in p.second, rob.best) for a in ACTIONS]
max_reg = Dict(rob.losses)
md_table(["action", "scenarios won (of $(length(state_syms)))", "mean net bivalve", "worst scenario", "max regret"],
         [[ACTIONS[i], wins[i], mean(Q_scen[i, :]), minimum(Q_scen[i, :]), max_reg[ACTIONS[i]]]
          for i in eachindex(ACTIONS)]; digits=1)
```

| action | scenarios won (of 16) | mean net bivalve | worst scenario | max regret |
|:---|---:|---:|---:|---:|
| `no_intervention` | 2 | 201.4 | 21 | 168.5 |
| `native_mpa_protection` | 0 | 228.4 | 28 | 115.3 |
| `artificial_dens` | 3 | 227.5 | 24.7 | 116.5 |
| `octo_blu_stocking` | 4 | 235.7 | 8.3 | 126.1 |
| `targeted_trapping` | 5 | 237.8 | 21.8 | 120.2 |
| `integrated_mpa_trapping` | 2 | 239.6 | 44.9 | 78 |

`decision_robustness` confirms that **larval openness** and
**cannibalism** exert far larger main effects than functional-response
curvature, and no single intervention wins across all 16 structural
corners.

## PRIM break-even discovery for Octo-Blu stocking

When does `:octo_blu_stocking` actually beat both
`:native_mpa_protection` and `:no_intervention`? We apply `prim_boxes`
(Patient Rule Induction Method) directly to the 500-draw ensemble,
restricting attention to the primitive biological parameters.

``` julia
Q = prob.payoff.Q
i_oct = findfirst(==(:octo_blu_stocking), ACTIONS)
i_mpa = findfirst(==(:native_mpa_protection), ACTIONS)
i_non = findfirst(==(:no_intervention), ACTIONS)
oct_beats_mpa = [Q[i_oct, j] > max(Q[i_mpa, j], Q[i_non, j]) for j in axes(Q, 2)]

prim_draws = [(; paralarval_survival=d.paralarval_survival,
                 larval_immigration=d.larval_immigration,
                 crab_diet_share=d.crab_diet_share,
                 cannibalism=d.cannibalism,
                 offshore_overlap=d.offshore_overlap,
                 octopus_loss=d.octopus_loss) for d in draws]
boxes = prim_boxes(SampleBelief(prim_draws), oct_beats_mpa; peel_alpha=0.05, min_mass=0.08)

println("Base rate where Octo-Blu beats MPA & baseline: ",
        round(100 * boxes.base_rate; digits=1), "%")
best_box = boxes.frontier[end]
sample_idx = unique(vcat(1:5:length(boxes.frontier), length(boxes.frontier)))
md_table(["PRIM frontier box", "density", "coverage", "mass", "restricted dimensions"],
         [[k, boxes.frontier[k].density, boxes.frontier[k].coverage, boxes.frontier[k].mass,
           boxes.frontier[k].restricted_dimensions] for k in sample_idx]; digits=3)
```

    Base rate where Octo-Blu beats MPA & baseline: 26.2%

| PRIM frontier box | density | coverage | mass | restricted dimensions |
|:---|---:|---:|---:|---:|
| 1 | 0.47 | 1 | 0.558 | `paralarval_survival`, `crab_diet_share` |
| 6 | 0.611 | 0.947 | 0.406 | `paralarval_survival`, `crab_diet_share`, `offshore_overlap` |
| 11 | 0.721 | 0.847 | 0.308 | `paralarval_survival`, `crab_diet_share`, `offshore_overlap` |
| 16 | 0.803 | 0.718 | 0.234 | `paralarval_survival`, `larval_immigration`, `crab_diet_share`, `offshore_overlap` |
| 21 | 0.843 | 0.573 | 0.178 | `paralarval_survival`, `larval_immigration`, `crab_diet_share`, `offshore_overlap` |
| 26 | 0.925 | 0.473 | 0.134 | `paralarval_survival`, `larval_immigration`, `crab_diet_share`, `cannibalism`, `offshore_overlap` |
| 29 | 1 | 0.427 | 0.112 | `paralarval_survival`, `larval_immigration`, `crab_diet_share`, `cannibalism`, `offshore_overlap` |

``` julia
b_bounds = best_box.bounds
md_table(["parameter", "break-even box lower", "break-even box upper"],
         [[p, b_bounds[p][1], b_bounds[p][2]] for p in best_box.restricted_dimensions]; digits=4)
```

| parameter             | break-even box lower | break-even box upper |
|:----------------------|---------------------:|---------------------:|
| `paralarval_survival` |               0.0026 |               0.0149 |
| `larval_immigration`  |               0.2661 |               2.0055 |
| `crab_diet_share`     |               0.3074 |               0.8492 |
| `cannibalism`         |               0.0041 |               0.0331 |
| `offshore_overlap`    |               0.2013 |               0.8567 |

``` julia
sp_all = [d.paralarval_survival for d in draws]
imm_all = [d.larval_immigration for d in draws]
p_prim = Plots.scatter(sp_all[.!oct_beats_mpa], imm_all[.!oct_beats_mpa];
                       xscale=:log10, color=:gray75, ms=3.5, alpha=0.6,
                       label="MPA or baseline better",
                       xlabel="paralarval-to-settled survival (s_p)",
                       ylabel="larval immigration flux (I_J)",
                       title="PRIM break-even region for Octo-Blu stocking")
Plots.scatter!(p_prim, sp_all[oct_beats_mpa], imm_all[oct_beats_mpa];
               color=:darkorange, ms=4.5, alpha=0.85, label="Octo-Blu beats MPA & baseline")
if haskey(b_bounds, :paralarval_survival) && haskey(b_bounds, :larval_immigration)
    xlo, xhi = b_bounds[:paralarval_survival]
    ylo, yhi = b_bounds[:larval_immigration]
    Plots.plot!(p_prim, [xlo, xhi, xhi, xlo, xlo], [ylo, ylo, yhi, yhi, ylo];
                color=:black, lw=2.5, ls=:dash, label="PRIM high-density box")
end
png_figure(p_prim)
```

![](44_ecology_octopus_crab_ode_files/figure-commonmark/cell-11-output-1.png)

The PRIM box makes the review’s demographic verdict concrete:
`:octo_blu_stocking` beats simpler native habitat protection **only**
when paralarval-to-settled survival sits near the upper end of the
plausible range ($s_p \gtrsim 3 \times 10^{-3}$), crab diet share is
high, and coastal larval immigration is modest.

## Deep uncertainty: credal sets, stochastic dominance, info-gap, and EVMI

Experts reviewing Emilia-Romagna’s coast disagree sharply on the prior
over recruitment openness and stocking survival. Rather than collapsing
those views into a single average prior, we build a `CredalSet` over
three extreme beliefs derived by importance-reweighting our 500 draws:

1.  **Optimistic closed-corridor prior:** upweights high $s_p$, low
    $I_J$, high habitat overlap;
2.  **Neutral uniform prior:** the baseline sample weights;
3.  **Skeptical open-Adriatic prior:** upweights low $s_p$, high $I_J$,
    strong cannibalism, Type-III prey switching.

``` julia
w_opt = [exp(1.2 * (d.log10_sp + 2.8) - 1.4 * d.larval_immigration + 1.5 * d.offshore_overlap) for d in draws]
w_opt ./= sum(w_opt)
w_neu = fill(1.0 / N, N)
w_skp = [exp(-1.2 * (d.log10_sp + 2.8) + 1.1 * d.larval_immigration + 35.0 * d.cannibalism + 0.8 * d.is_type3) for d in draws]
w_skp ./= sum(w_skp)

credal_prob = DecisionProblem(prob.payoff, CredalSet(state_labels(prob), [w_opt, w_neu, w_skp]);
                              baseline=:no_intervention)

r_eadm = decide(credal_prob, EAdmissible())
r_max  = decide(credal_prob, Maximal())
r_gmm  = decide(credal_prob, GammaMaximin())
r_sa   = decide(credal_prob, DecisionRule(SmoothAmbiguity(0.02)))
r_fsd  = decide(prob, StochasticDominance(; order=1))
r_ssd  = decide(prob, StochasticDominance(; order=2))
ig     = info_gap_robustness(prob, 165.0)

md_table(["rule / criterion", "chosen / non-dominated actions"],
         [["MaxExpectedUtility (neutral prior)", meu.chosen],
          ["GammaMaximin (credal worst prior)", r_gmm.chosen],
          ["SmoothAmbiguity (α = 0.02)", r_sa.chosen],
          ["E-Admissible set", r_eadm.chosen],
          ["Maximal set", r_max.chosen],
          ["FSD non-dominated (neutral)", r_fsd.chosen],
          ["SSD non-dominated (risk-averse)", r_ssd.chosen],
          ["Info-gap most robust (req ≥ 165 kg/ha)", ig.chosen]])
```

| rule / criterion | chosen / non-dominated actions |
|:---|---:|
| MaxExpectedUtility (neutral prior) | `integrated_mpa_trapping` |
| GammaMaximin (credal worst prior) | `no_intervention` |
| SmoothAmbiguity (α = 0.02) | `native_mpa_protection` |
| E-Admissible set | `no_intervention`, `native_mpa_protection`, `artificial_dens`, `integrated_mpa_trapping` |
| Maximal set | `no_intervention`, `native_mpa_protection`, `artificial_dens`, `integrated_mpa_trapping` |
| FSD non-dominated (neutral) | `no_intervention`, `native_mpa_protection`, `artificial_dens`, `octo_blu_stocking`, `targeted_trapping`, `integrated_mpa_trapping` |
| SSD non-dominated (risk-averse) | `no_intervention`, `native_mpa_protection`, `targeted_trapping`, `integrated_mpa_trapping` |
| Info-gap most robust (req ≥ 165 kg/ha) | `integrated_mpa_trapping` |

We also compute the **Expected Value of Model Improvement (`evmi`)** for
resolving structural uncertainty between the Holling-II functional
response and Type-III prey switching (alternative prey sustaining
octopuses while blue crabs recover; Baba et al. 2024):

``` julia
idx_h2 = [i for (i, d) in enumerate(draws) if d.is_type3 < 0.5]
idx_t3 = [i for (i, d) in enumerate(draws) if d.is_type3 >= 0.5]
p_h2 = DecisionProblem(PayoffTable(ACTIONS, state_labels(prob)[idx_h2], prob.payoff.Q[:, idx_h2]),
                       fill(1.0 / length(idx_h2), length(idx_h2)); baseline=:no_intervention)
p_t3 = DecisionProblem(PayoffTable(ACTIONS, state_labels(prob)[idx_t3], prob.payoff.Q[:, idx_t3]),
                       fill(1.0 / length(idx_t3), length(idx_t3)); baseline=:no_intervention)
m_evmi_ff = evmi([p_h2, p_t3], [0.5, 0.5])

# Contrast with structural uncertainty over adult cannibalism strength (weak vs. strong Hydra regime)
cann_cut = quantile([d.cannibalism for d in draws], 0.5)
idx_cw = [i for (i, d) in enumerate(draws) if d.cannibalism <= cann_cut]
idx_cs = [i for (i, d) in enumerate(draws) if d.cannibalism > cann_cut]
p_cw = DecisionProblem(PayoffTable(ACTIONS, state_labels(prob)[idx_cw], prob.payoff.Q[:, idx_cw]),
                       fill(1.0 / length(idx_cw), length(idx_cw)); baseline=:no_intervention)
p_cs = DecisionProblem(PayoffTable(ACTIONS, state_labels(prob)[idx_cs], prob.payoff.Q[:, idx_cs]),
                       fill(1.0 / length(idx_cs), length(idx_cs)); baseline=:no_intervention)
m_evmi_cann = evmi([p_cw, p_cs], [0.5, 0.5])

md_table(["structural contrast", "model 1 optimal", "model 2 optimal", "EVMI (kg/ha)"],
         [["Functional form (Holling-II vs. Type-III)",
           first(m_evmi_ff.chosen_per_model[1]), first(m_evmi_ff.chosen_per_model[2]), m_evmi_ff.value],
          ["Cannibalism regime (weak vs. strong Hydra)",
           first(m_evmi_cann.chosen_per_model[1]), first(m_evmi_cann.chosen_per_model[2]), m_evmi_cann.value]];
         digits=2)
```

| structural contrast | model 1 optimal | model 2 optimal | EVMI (kg/ha) |
|:---|---:|---:|---:|
| Functional form (Holling-II vs. Type-III) | `integrated_mpa_trapping` | `integrated_mpa_trapping` | 0 |
| Cannibalism regime (weak vs. strong Hydra) | `integrated_mpa_trapping` | `artificial_dens` | 5.79 |

``` julia
p_cred = grouped_bars(ACTIONS, ["optimistic", "neutral", "skeptical"],
                      hcat(prob.payoff.Q * w_opt, prob.payoff.Q * w_neu, prob.payoff.Q * w_skp);
                      ylabel="expected net bivalve (kg/ha)",
                      title="Expected net bivalve biomass across credal priors",
                      xrotation=20)
p_ig = Plots.bar(String.(ACTIONS), ig.robustness;
                 color=:steelblue, legend=false, xrotation=20,
                 ylabel="TV-ball horizon α̂ (req ≥ 165 kg/ha)",
                 title="Info-gap robustness to prior misspecification")
png_figure(Plots.plot(p_cred, p_ig; layout=(1, 2), size=(960, 390), bottom_margin=8Plots.mm))
```

![](44_ecology_octopus_crab_ode_files/figure-commonmark/cell-14-output-1.png)

## Takeaways

1.  **Octo-Blu paralarval stocking is not robust under deep
    uncertainty:** it is excluded from both the `EAdmissible` set across
    our three coastal priors and the risk-averse second-order stochastic
    dominance (`SSD`) efficient set, and trails
    `:integrated_mpa_trapping` and `:native_mpa_protection` under
    `GammaMaximin`, `SmoothAmbiguity`, and info-gap robustness.
2.  **Adult-biased trapping carries genuine Hydra tail risk:** although
    `:targeted_trapping` has high expected payoff when cannibalism is
    weak, 61% of draws produce a $>2\times$ juvenile surge, dragging its
    `CVaR(10%)` and info-gap horizon well below
    `:integrated_mpa_trapping`.
3.  **Balanced suppression (`:integrated_mpa_trapping`) and low-burden
    native protection (`:native_mpa_protection`) anchor the robustness
    frontier**, while `evmi` shows that resolving adult cannibalism
    strength matters far more than distinguishing Holling-II from
    Type-III curvature — motivating the Value of Information pilot
    design in [vignette
    45](../45_ecology_octopus_pilot_voi/45_ecology_octopus_pilot_voi.md).
