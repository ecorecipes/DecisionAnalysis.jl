# Experiments and exact value of information

The definitions on finite problems. The same functions, called with a method or a study, estimate these quantities from a sample: see [Sample-based analysis](samples.md). Designs, waiting and decisions repeated over time are in [Designs, waiting and sequential decisions](sequential.md).

## Experiments

```@docs
Experiment
signal_labels
random_experiment
gaussian_experiment
bayes_invert
BayesianInversion
garble
is_garbling
is_garbling_of
garbling_witness
garbling_result
GarblingResult
deficiency
joint_experiment
```

## Value of information

```@docs
act_now_value
value_with_information
evpi
evppi
hypothesis_partition
two_stage_value
evsi
enbs
evim
evmi
information_can_change_decision
robust_evpi
robust_evsi
RobustVOI
ConjunctiveVOIScreen
conjunctive_voi_screen
StudyPortfolioResult
select_studies_under_budget
ValueFrameVOIReport
value_frame_voi
```

## Influence diagrams

```@docs
normal_form
```

## Fidelity

```@docs
total_variation
decision_loss_bound
payoff_range
largest_action_range
largest_regret
deficiency_value_bound
proxy_monitor_bound
```
