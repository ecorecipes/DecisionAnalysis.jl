# The six adapter verbs (`with_parameters`, `apply_action`, `simulate`, `outcome`,
# `parameter_draws`, `draw_weights`) and the `AbstractEcologicalAction` / `NoIntervention`
# / `no_intervention` intervention baseline are owned by `EcologicalInterfaces` and
# re-exported here with zero piracy.

parameter_draws(b::SampleBelief) = b.draws
draw_weights(b::SampleBelief) = b.weights
