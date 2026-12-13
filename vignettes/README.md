# Vignettes

Forty-three vignettes. Twenty-one are tutorials on illustrative examples (1 to 21; 1 to 15 are ordered
from basic to advanced); the other twenty-two are case studies (22 to 29, 36 to 39, and 41 to 42 in ecology; 30 to
35, 40, and 43 in human epidemiology), in a section of their own below. Each
lives in its own directory `NN_name/NN_name.qmd` and is rendered to GitHub-flavoured
Markdown (`NN_name.md` plus the figures in `NN_name_files/`), self-contained HTML
(`NN_name.html`) and PDF (`NN_name.pdf`). All rendered files are kept next to the
`.qmd` and committed.

| | Vignette | Covers |
|---|---|---|
| 1 | [A first decision table](01_first_decision_table/01_first_decision_table.md) | `PayoffTable`, `individuals_payoff`, `FiniteBelief`, `PointBelief`, `DecisionProblem`, feasibility, expected utility, the baseline and gains over it |
| 2 | [Decision rules side by side](02_decision_rules/02_decision_rules.md) | expected utility, maximin, maximax, Hurwicz, Laplace, minimax regret, satisficing, CVaR and quantile, ties |
| 3 | [Regret](03_regret/03_regret.md) | regret tables, expected and maximum regret, the identity with EVPI, relative regret, menu-dependence of minimax regret |
| 4 | [Experiments and the value of sample information](04_experiments_and_evsi/04_experiments_and_evsi.md) | `Experiment`, `infection_payoff`, `bayes_invert`, `evsi`, zero-value information and `information_can_change_decision`, `enbs` |
| 5 | [Partial information](05_partial_information/05_partial_information.md) | `evppi` over partitions, beliefs from FiniteKernels states, `restrict_scenarios` |
| 6 | [Comparing experiments](06_comparing_experiments/06_comparing_experiments.md) | `garble`, `is_garbling_of`, `deficiency`, incomparable designs, experiments from kernels |
| 7 | [Uncertain beliefs](07_uncertain_beliefs/07_uncertain_beliefs.md) | `CredalSet`, `ScenarioSet`, Γ-maximin, α-maxmin, E-admissibility, maximality, interval dominance, the same linear programme by the default exact route, by HiGHS with exact verification and by CDDLib (`eadmissibility_model`, `optimizer=`), robust value of information, robustness metrics, `total_variation`, `decision_loss_bound` |
| 8 | [Several objectives](08_several_objectives/08_several_objectives.md) | `ParetoFront` over named payoff tables, arithmetic on tables, the weight sweep |
| 9 | [The decision report](09_decision_report/09_decision_report.md) | `DecisionReport` with named experiments, partitions and objectives, its Markdown and 80-column text forms, Tables.jl output |
| 10 | [Exact arithmetic and certificates](10_exact_arithmetic_and_certificates/10_exact_arithmetic_and_certificates.md) | rational problems, the three exporters, the Lean checker |
| 11 | [Sample beliefs and outcome tables](11_sample_beliefs_and_outcome_tables/11_sample_beliefs_and_outcome_tables.md) | `SampleBelief`, the adapter verbs and `outcomes`, `OutcomeTable` from a table of runs, `crn_correlation`, `IndividualsUtility`, `InfectionUtility`, `payoff_table` with standard errors, `single_replicate`, rules on a sample, `policy_regions`, `weight_sweep`, `evpi` with a method, `variance_components`, the sample-based report |
| 12 | [EVPPI from a sample](12_evppi_methods/12_evppi_methods.md) | `evppi` with `Grouping`, `StrongOakley`, `Sadatsafavi`, `SplineRegression`, `GAMRegression`, `GaussianProcessRegression` and the choice of method by the number of focal parameters; `conditional_problem`, bootstrap standard errors, closed-form check on the normal model of the R `voi` vignette |
| 13 | [EVSI from a sample](13_evsi_methods/13_evsi_methods.md) | `evsi` with `SummaryStatistics`, `ImportanceSampling` (`importance_loglikelihoods`) and `GaussianApproximation`; the two parts of the importance-sampling standard error and its effective sample sizes; `enbs` in animals and `optimal_design`; closed-form check |
| 14 | [Bd epizootic response](14_bd_epizootic_response/14_bd_epizootic_response.md) | The cached Drawert et al. (2017) outcome table of `Chytridiomycosis.jl`: count and infection utilities, gains with standard errors, groups as scenarios, the weight sweep, EVPI, EVPPI, and the EVSI of a pre-intervention survey by importance sampling |
| 15 | [Risk attitude and several attributes](15_risk_attitude_and_attributes/15_risk_attitude_and_attributes.md) | `LinearUtility`, `ExponentialUtility`, `PowerUtility`, `certainty_equivalent`, `risk_premium`, a non-linear utility applied per run, `AdditiveUtility`, `MultiplicativeUtility` |
| 17 | [Survey first or act now, under a budget](17_survey_or_act/17_survey_or_act.md) | `survey_or_act` and `select_under_budget` on synthetic parcels, after Raymond et al. (2020): the closed form of the rule, never, always and mixed surveying under a budget, expected against largest cost, more than one species |
| 18 | [Act now, or wait and learn?](18_value_of_waiting/18_value_of_waiting.md) | `value_of_waiting` on an invented outbreak in a herd: the value of a test result to the late decision, the cost of the delay, the best length of wait, and why EVSI with the delay ignored overstates |
| 19 | [Learning while managing](19_adaptive_management/19_adaptive_management.md) | `adaptive_management` on an invented bird colony: no learning, passive and active adaptive management and perfect information over several years, the value of updating against the value of probing, the policy tree, and how both depend on the horizon and the prior |
| 20 | [Managing a state that changes](20_changing_state/20_changing_state.md) | `adaptive_management` with `transitions` on an invented reserve and weed: the fixed plan as a schedule, why the passive manager must plan ahead, an inspection as an action taken only to learn, and which state the signal is about |
| 21 | [From influence diagrams and Bayesian networks to a decision table](21_influence_diagrams/21_influence_diagrams.md) | `normal_form` with InfluenceDiagrams.jl: the published umbrella problem (Shachter 1986) and the pond as a diagram; the diagram's values of information as `evsi` and `evpi`, checked against its own solver; other rules, regret and a credal set on the same table; which variables make the state; the same from Bayesian networks with BayesianNetworks.jl: one network with a management node, the EVSI of every observable node, and rival networks as hypotheses |

## Case studies

Case studies 22–35 replicate published value-of-information analyses from the tables (cases 36–45 are illustrative applied examples)
printed in the paper and its supplement. They are grouped by field: ecology, which
includes diseases of animals, and human epidemiology. A case study's directory is named
`NN_ecology_*` or `NN_epidemiology_*`, and `docs/make.jl` files it by that name. Their numbers are the papers', not
illustrations; each result is shown beside the published one, and each vignette says
what was reproduced, what was not and why, and then adds something the paper did not
report. The same comparisons, with the provenance and licence of every input, are
`test/fixtures/replications/*.json` and `test/test_replications.jl`.

### Ecology (including diseases of animals)

| | Vignette | Paper and unit | Covers |
|---|---|---|---|
| 22 | [Adaptive culling for foot-and-mouth disease](22_ecology_shea_fmd/22_ecology_shea_fmd.md) | Shea et al. 2014, doi:10.1371/journal.pbio.1001970; cost of livestock lost, GBP million (the paper's valuation) | a misprint found in the paper's Table 2; `evpi`; `two_stage_value` for the adaptive policy and the share of EVPI it recovers; regret; a credal set over the kernel weights; a coarser partition for what monitoring must establish |
| 23 | [Learning by doing for whooping cranes](23_ecology_runge_cranes/23_ecology_runge_cranes.md) | Runge et al. 2011, doi:10.1016/j.biocon.2010.12.020; weighted score on 0-1, and fledging rate | `hypothesis_partition` (the paper's "EVPXI"); `gaussian_experiment` and the EVSI of trying a strategy; the trial net of the score forgone; `robust_evpi` |
| 24 | [Biological and operational uncertainty in weed control](24_ecology_li_thistle/24_ecology_li_thistle.md) | Li et al. 2021, doi:10.1111/1365-2664.13904; population growth rate λ | a payoff table from matrix models; `evppi` by model, by effectiveness and by agent; non-additivity of partial values; a replication that fails in part, with the reason |
| 25 | [The value of imperfect water-quality monitoring](25_ecology_luhede_monitoring/25_ecology_luhede_monitoring.md) | Luhede et al. 2024, doi:10.1016/j.ecolecon.2024.108128; EUR million per year (the paper's valuation) | `evsi` of single and repeated imperfect readings; `information_can_change_decision`; break-even cost and the best programme against its price; `optimal_design`; `robust_evsi` |
| 26 | [Recovery planning for a turtle](26_ecology_christensen_turtle/26_ecology_christensen_turtle.md) | Christensen et al. 2026, doi:10.1111/csp2.70421; decision-maker value on 0-1, and years | `evpi` under four value functions and three measures; `evppi` of threat magnitude and of extent |
| 27 | [Which species to monitor, and how](27_ecology_bal_monitoring/27_ecology_bal_monitoring.md) | Bal et al. 2018, doi:10.1111/2041-210X.13037; species declining, of three | a payoff table from a model of 64 hypotheses and a budget split; `Experiment` for surveillance and for targeted monitoring with detection errors; `evsi` against the budget |
| 28 | [When to stop managing or surveying a cryptic species](28_ecology_chades_tiger/28_ecology_chades_tiger.md) | Chadès et al. 2008, doi:10.1073/pnas.0805265105; USD per year (the paper's valuation) | `adaptive_management` with `transitions`, `signal_of=:next` and `method=:vectors`; `value_function` and the switching beliefs by years left; the long-run schedule against a 30-year horizon; the four ways of managing over 30 years |
| 29 | [When to stop looking for an invasive plant](29_ecology_regan_eradication/29_ecology_regan_eradication.md) | Regan et al. 2006, doi:10.1111/j.1461-0248.2006.00920.x, and Rout et al. 2009, doi:10.1111/j.1365-2664.2009.01678.x; cost in units of one annual survey (the escape cost is the authors' valuation) | a closed-form rule and its discounted form; a stopping problem as `adaptive_management` with `transitions` and `method=:vectors` over 300 years; info-gap robustness of the stopping time |
| 36 | [Mitigating Bsal invasion in fire salamanders under expert uncertainty and imperfect detection](36_ecology_canessa_bsal/36_ecology_canessa_bsal.md) | Canessa et al. 2018, doi:10.1111/1365-2664.13089 (via `Chytridiomycosis.jl`); salamanders on the 0.475-ha transect and density ratio | live 8-action × 1,000-draw Dryad ensemble; `StochasticDominance`; `ce_evpi`; `GAMRegression` (`edf`/`k_check`, `bam`); `prim_boxes` for $R_0 < 1$; `CredalSet`/`SmoothAmbiguity`/`prune_generators`; `OccupancyStudy` EVSI with PSIS $\hat{k}$ |
| 37 | [Dynamic Bayesian networks, multi-objective grazing, and model discrimination](37_ecology_dynamic_bn_grazing/37_ecology_dynamic_bn_grazing.md) | Reference ecological models of `InfluenceDiagrams.jl` and `BayesianNetworks.jl` (illustrative) | multi-objective `normal_form` + `ParetoFront` + `two_way_policy_regions`; `BayesianNetworkInference.mutual_information` vs. `evsi`; rival-BN model-discrimination `evsi`; lag-1 `DynamicBayesModel` → `adaptive_management` cross-checked with `FiniteKernel` and `ResilienceCore.MarkovKernel` |
| 38 | [Coral reef restoration under warming bleaching schedules and deep uncertainty](38_ecology_coral_reef_restoration/38_ecology_coral_reef_restoration.md) | Illustrative Mo'orea-inspired reef model (Kayal et al. 2018); living coral colonies per 10 m² | non-stationary warming `adaptive_management`; sample-based `value_of_waiting` with `CountStudy`; `ce_evpi`/`ce_evsi`; `info_gap_robustness`/`info_gap_opportuneness`; `decision_curve`; `evim` and `evmi` |
| 39 | [Spatial search and destroy for an invasive plant under imperfect detection](39_ecology_hauser_search_destroy/39_ecology_hauser_search_destroy.md) | Illustrative alpine bog willow landscape (after Hauser & McCarthy 2009; Moore & Runge 2012); protected bog hectares and field-crew person-days | `survey_or_act` (exact Lean threshold `d C (1 - p) > M`); `select_under_budget(; method=:exact)` vs. `:greedy`; `budget_selection_model` LP & HiGHS MILP; budget-dependent VOI curve; `constrained_policy_model` with expectation and chance constraints; `OccupancyStudy` EVSI with PSIS $\hat{k}$ and `MultilevelMC` |
| 41 | [Migratory bird conservation under climate deep uncertainty](41_ecology_rushing_migratory_birds/41_ecology_rushing_migratory_birds.md) | Illustrative full-annual-cycle flyway model (after Rushing et al. 2020); equilibrium breeding pairs per 1,000-ha flyway | `ScenarioDesign` (`:value_of_information`, `:sensitivity_analysis`, `:forecasting`), `decision_robustness`, `factor_effects`, `fractional_design`, `scenario_forecast`; exact rational `CredalSet` across divergent GCM/SDM priors, `prune_generators`, `export_redundant_generator_witness`; `EAdmissible`/`Maximal`/`IntervalDominance`/`GammaMaximin`/`AlphaMaxmin`/`SmoothAmbiguity`; `robust_evpi` and `robust_evsi` |
| 42 | [Emergency vaccination and two-patch wastewater surveillance: sample-based EVSI and optimal design](42_ecology_bradbury_fmd_vaccination/42_ecology_bradbury_fmd_vaccination.md) | Part 1: illustrative FMD ring-vaccination capacity (motivated by Bradbury et al. 2017; uninfected farms / 1,000-farm district); Part 2: Impalli et al. 2025, doi:10.1371/journal.pcbi.1012858 two-patch WES model (paper's cost units) | `CountStudy` & `MvNormalStudy` cross-checked across `SummaryStatistics`, `ImportanceSampling` (PSIS $\hat{k}$, ESS), and conjugate `MomentMatching`; `enbs_curve` & `optimal_sample_size(; smooth=true)`; two-patch to one-patch WES switch, non-monotonic ENGS with coupling $\eta$, and false-positive shutdown threshold optimum |
| 44 | [Octopus biocontrol of invasive blue crabs: break-even dynamics, Hydra rebounds, and deep uncertainty](44_ecology_octopus_crab_ode/44_ecology_octopus_crab_ode.md) | Illustrative Mediterranean *O. vulgaris*–*C. sapidus* seasonal $(J, A, O, B)$ ODE (anchored to Falco et al. 2025; Arechavala-Lopez et al. 2019; Marchessaux et al. 2023; Grosholz et al. 2021; Octo-Blu 2026); native bivalve biomass preserved (kg/ha) | Pure-Base RK4 seasonal ODE + CRN `outcomes`; analytical crab-free threshold $R_{\text{crab}}$ & Seadrift-style Hydra rebound tails; `ScenarioDesign` (`factor_effects`, `decision_robustness`); `prim_boxes` break-even discovery for Octo-Blu; `CredalSet`/`EAdmissible`/`GammaMaximin`/`SmoothAmbiguity`; `CVaR` & `StochasticDominance`; `info_gap_robustness` and `evmi` |
| 45 | [Designing the Emilia-Romagna Octo-Blu pilot: value of information, study design, and adaptive management](45_ecology_octopus_pilot_voi/45_ecology_octopus_pilot_voi.md) | Illustrative Octo-Blu pilot VOI design on the vignette 44 ODE (anchored to Arechavala-Lopez et al. 2019; Marchessaux et al. 2023; Prado et al. 2024); native bivalve-equivalent kg/ha | `evpi`, `evppi` (`SplineRegression`, `GAMRegression`, `GaussianProcessRegression`), `variance_reduction_table`; `CountStudy`/`CaptureRecaptureStudy`/`OccupancyStudy`/`NormalStudy` EVSI with PSIS $\hat{k}$ & Prado $-1.1‰$ isotope bias analysis; `enbs_curve`/`optimal_sample_size`; `value_of_waiting`; CARA `ce_evpi`/`ce_evsi`; 4-season `adaptive_management` |

### Human epidemiology

| | Vignette | Paper and unit | Covers |
|---|---|---|---|
| 30 | [ICU beds, and EVPXI against EVPPI](30_epidemiology_eze_icu/30_epidemiology_eze_icu.md) | Eze et al. 2023, doi:10.1186/s12913-023-09479-4; mismatch in ICU beds | EVPI against a weight in the loss; the value of testing a scenario, the collapsed "per-parameter EVPI" and the EVPPI of a parameter as three different numbers; non-additivity; a credal set of the paper's four beliefs |
| 31 | [Which entomological uncertainty matters for malaria control](31_epidemiology_kim_malaria/31_epidemiology_kim_malaria.md) | Kim et al. 2017, doi:10.1111/risa.12606; USD per person over ten years (the paper's valuation) | `evpi` on four pairs of parameters; `evppi` of each parameter of a pair; overlap and complementarity of partial values |
| 32 | [Epidemiological and operational uncertainty in Ebola control](32_epidemiology_li_ebola/32_epidemiology_li_ebola.md) | Li et al. 2019, doi:10.1098/rspb.2019.0774; cases in a simulated population of 10,000 | a payoff table of 999 states (37 models × 27 cost combinations) read from the fixture; `evpi`; `evppi` by model, by cost combination and by each intervention's cost function; non-additivity; `MinimaxRegret` beside expected value |
| 33 | [Vaccinating before the efficacy is known](33_epidemiology_atkins_vaccination/33_epidemiology_atkins_vaccination.md) | Atkins et al. 2020, doi:10.1016/j.jtbi.2020.110380; cost in units of one infection, and days of outbreak (the paper's weights) | an SEIR model with vaccination, integrated in the vignette; a two-decision problem as `adaptive_management` with `transitions` carrying the first action; the paper's passive and active approaches as `passive` and `active`; how many monitored vaccinations make starting worthwhile |
| 34 | [What surveillance is worth: closing mink farms](34_epidemiology_devries_mink/34_epidemiology_devries_mink.md) | de Vries et al. 2021, doi:10.1136/bmjgh-2021-006597; EUR million (the paper's figures, two of them its authors' illustrations) | a two-by-two table; `evpi` against the probability of infection and the cost of closing; `evsi` of an imperfect test by sensitivity and specificity; `information_can_change_decision` |
| 35 | [Seventeen models of reopening, and what knowing the right one is worth](35_epidemiology_shea_covid_models/35_epidemiology_shea_covid_models.md) | Shea et al. 2023, doi:10.1073/pnas.2207537120; infections, deaths, hospital beds and days closed, as the models projected them | a linear opinion pool of the models' quantile submissions, read from the fixture; a payoff table with the models as states; `evpi` over models for each outcome; `MinimaxRegret`; a sweep of the rate at which a day of closure is traded against deaths |
| 40 | [When to declare an outbreak over: stopping rules, risk aversion, and info-gap robustness](40_epidemiology_elimination_stopping/40_epidemiology_elimination_stopping.md) | Illustrative end-of-outbreak stopping model (after Regan et al. 2006; Chadès et al. 2008; Nishiura et al. 2016; Djaafara et al. 2021); dimensionless surveillance-fortnight burden units | `adaptive_management(; method=:vectors)` exact α-vector stopping thresholds; time-varying surveillance fatigue vs. ramping wastewater schedules; CARA `ExponentialUtility` `ce_evpi`/`ce_evsi` delaying elimination declaration; `info_gap_robustness`/`info_gap_opportuneness` with exact rational `export_info_gap_certificate`; `decision_curve` |
| 43 | [Antimicrobial resistance management under rare emergence tails](43_epidemiology_antimicrobial_resistance/43_epidemiology_antimicrobial_resistance.md) | Illustrative hospital stewardship model (after Bonhoeffer et al. 1997; Bergstrom et al. 2004); cured patient-equivalents per 1,000 admissions | Per-run `LinearUtility`, CARA `ExponentialUtility`, CRRA `PowerUtility`, `certainty_equivalent`, `risk_premium`, and `CVaR(α)` profile; exact rational FSD vs. SSD `StochasticDominance` + Lean-checkable `export_stochastic_dominance_certificate`; non-monotonic CARA `ce_evpi` and `ce_evsi` for rapid susceptibility diagnostics |

Their conventions differ from those of the tutorials in two ways: **the unit is
the paper's own** (individuals or another count where the paper has no valuation, money
where the paper supplies one, always labelled as the paper's), and **no cost is
invented**: where a paper gives no cost of information, the vignette reports the
break-even cost. The baseline is the paper's no-intervention or status-quo action, or
its least intervention where it has neither (vignette 22).

## Conventions of the examples

- **In vignettes 1 to 15, utility is counted in individuals, never in money**: the number of animals of the
  focal species. For an infectious disease there are two counts, uninfected individuals
  (higher is better) and infected individuals (lower is better), combined as
  uninfected − w × infected and shown at w = 0, at w = 1 and as a sweep. Infected but
  living animals are not counted as population.
- **Every vignette has a no-intervention action**, sets it as the `baseline` of the
  `DecisionProblem`, and reports each action's gain over it.
- **All numbers of vignettes 1 to 15 are illustrative.** They are not data and not estimates for any real
  system, and each vignette says so. Vignette 14 reads a cached table of runs of a
  published model; the numbers read from that table are labelled as such, and
  everything computed from them is illustrative.
- **Vignettes 11 to 13 and 15 share a toy simulator**, `_toy_pond.jl`. **Vignette 14 needs
  `Chytridiomycosis.jl`**, which the vignette environment finds through a `[sources]` URL; the
  package itself does not depend on it. Vignette 12 loads GAM.jl for the optional regression backend.

## Rendering: the code runs once

```sh
julia scripts/render_vignettes.jl                # from the package root: all of them
julia scripts/render_vignettes.jl 04 07          # only some
julia scripts/render_vignettes.jl --no-execute   # HTML and PDF again from the .md on disk
julia scripts/sync_vignettes.jl                  # copy the Markdown into docs/src/tutorials
```

The script does the following for each vignette, in this order.

1. `quarto render NN_name.qmd --to gfm` executes the Julia code (native Julia engine)
   and writes `NN_name.md` and the PNG figures under `NN_name_files/`. **This is the
   only step that runs code.** The script then rewrites the `<img>` tags Quarto uses
   for figures as Markdown images, a change of markup only.
2. pandoc converts `NN_name.md` to `NN_name.html`: standalone, with the figures and the
   style sheet `_pandoc/vignette.css` embedded.
3. pandoc converts `NN_name.md` to `NN_name.pdf` with `lualatex` and the preamble
   `_pandoc/header.tex`.

HTML and PDF are made from the executed Markdown, so the three formats show the same
numbers and the same figures by construction. pandoc is the one bundled with Quarto
(`quarto pandoc`).

Do not run a bare `quarto render` for HTML or PDF, and do not add `html` or `pdf` to
`_quarto.yml` or to a vignette's front matter. Quarto executes a document once per
format, and its freeze cache is keyed by format, so it would not reuse the Markdown
run. `_quarto.yml` therefore declares the `gfm` format only.

Figures are PNG. The helper `png_figure` in `_common.jl` wraps a plot so that it is
stored as PNG and not SVG; a PNG goes into all three formats without a converter.

The first render on a machine may have to precompile the plotting extension of the
Quarto Julia worker, and Quarto would capture that message into the first cell. The
script detects this and renders that vignette once more; later runs execute once.

## Requirements

- Julia 1.13 or later, and this directory's environment (`Project.toml`: the package
  and FiniteKernels by path, Plots, Tables, and the solvers HiGHS and CDDLib that
  vignette 07 uses; the package itself depends on no solver). The script instantiates
  and precompiles it.
- Quarto 1.9 or later (Julia engine).
- For the PDF: `lualatex` with `koma-script`, `fvextra`, `float` and `unicode-math`.
  TinyTeX from `quarto install tinytex` is found even when it is not on the `PATH`.

## Fonts of the PDF

The sibling packages set text in STIX Two Text and STIX Two Math and code in JuliaMono,
loaded from a workspace directory `../fonts/JuliaMono/` beside the package. The script
uses exactly that when it is there. When it is not, it falls back, in order, to Menlo
and DejaVu Sans Mono if installed, and otherwise to the LaTeX default, and prints which
it used. STIX Two is used when `fc-list` finds it, otherwise the LaTeX default text
fonts. To get JuliaMono, unpack
[`JuliaMono-ttf.tar.gz`](https://github.com/cormullion/juliamono/releases/latest) into
`../fonts/JuliaMono/` relative to the package root.

The PDF does not set a document language, because pandoc's language support under
`lualatex` needs the `selnolig` package, which a minimal TinyTeX lacks. Hyphenation is
therefore the LaTeX default. The HTML is marked `en-GB`.

## Files

- `_quarto.yml`: the Quarto project (Julia engine, `gfm` only).
- `_common.jl`: plotting helpers and a small Markdown table for summaries assembled by
  hand, included by every vignette. It computes no result. Payoff tables, regret
  tables, rule results and reports display themselves as tables.
- `_pandoc/`: the style sheet of the HTML and the LaTeX preamble of the PDF.
- `Project.toml`, `Manifest.toml`: the environment, as in the sibling packages.
- `NN_name/_out/`: files a vignette writes while it runs (the certificates of
  vignette 10). Ignored by git.

Vignette 10 runs the Lean checker `proofs/.lake/build/bin/check_certificate` when it
has been built (`cd proofs && lake exe cache get && lake build check_certificate`) and
prints a notice in its place when it has not. Build it before rendering the copy that
is committed.
