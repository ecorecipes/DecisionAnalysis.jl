# The six adapter verbs (`with_parameters`, `apply_action`, `simulate`, `outcome`,
# `parameter_draws`, `draw_weights`) and the `AbstractEcologicalAction` / `NoIntervention`
# / `no_intervention` intervention baseline are owned by `EcologicalInterfaces` and
# re-exported here with zero piracy.

parameter_draws(b::SampleBelief) = b.draws
draw_weights(b::SampleBelief) = b.weights

# Private abstract stub so static analysis sees the open adapter verbs (`with_parameters`,
# `simulate`) as extensible even when no model package or extension is loaded.
abstract type _AbstractAdapterModel end
@noinline with_parameters(m::_AbstractAdapterModel, θ) =
    throw(MethodError(with_parameters, (m, θ)))
@noinline simulate(m::_AbstractAdapterModel; rng::AbstractRNG) =
    throw(MethodError(simulate, (m,)))
