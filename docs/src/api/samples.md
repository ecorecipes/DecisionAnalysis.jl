# Sample-based analysis

Outcome tables from model runs, utilities counted in individuals, the estimators of
the value of information with their standard errors, and decision sensitivity.

## Outcome tables

```@docs
OutcomeTable
outcomes
outcome_names
replicate_counts
run_counts
failed_runs
combine_actions
crn_correlation
```

## Adapter verbs

```@docs
EcologicalInterfaces.with_parameters
EcologicalInterfaces.apply_action
EcologicalInterfaces.simulate
EcologicalInterfaces.outcome
EcologicalInterfaces.parameter_draws
EcologicalInterfaces.draw_weights
EcologicalInterfaces.AbstractEcologicalAction
EcologicalInterfaces.NoIntervention
EcologicalInterfaces.no_intervention
```

## Utilities

```@docs
EcologicalInterfaces.AbstractUtility
IndividualsUtility
InfectionUtility
EcologicalInterfaces.FunctionUtility
payoff_table
```

Utilities with a risk attitude and over several attributes are on [their own page](utilities.md).

## Estimates and their errors

```@docs
VOIEstimate
expected_utility_estimates
probability_optimal
expected_gain_estimates
variance_components
conditional_problem
```

## Methods

```@docs
AbstractVOIMethod
AbstractRegression
SampleAverage
Grouping
StrongOakley
Sadatsafavi
SplineRegression
GAMRegression
BARTRegression
GaussianProcessRegression
fitted_conditional_means
```

## Studies for EVSI

Built-in [`AbstractStudyDesign`](@ref) types can also be passed directly to [`evsi`](@ref)
for exact preposterior marginalisation (see [Model-based methods, study designs and estimation](methods.md)).

```@docs
SummaryStatistics
ImportanceSampling
importance_loglikelihoods
GaussianApproximation
```

## Sensitivity

```@docs
policy_regions
one_way_thresholds
two_way_policy_regions
decision_curve
weight_sweep
rank_reversals
```
