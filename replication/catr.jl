using RDataGet
using Random: Xoshiro; rng = Xoshiro(42)
using FittedItemBanks: ItemBank3PL, resp, ItemResponse
using ComputerAdaptiveTesting
using ComputerAdaptiveTesting: Aggregators, NextItemRules, TerminationConditions, Sim, AbilityIntegrator
using PsychometricsBazaarBase.Integrators: even_grid
using PsychometricsBazaarBase.Optimizers: OneDimOptimOptimizer, NelderMead
using AdaptiveTestPlots
using CairoMakie
using MakiePublication
theme_jss(; kwargs...) = theme_acs(; width=6.12619, kwargs...)
set_theme!(theme_jss())

# Prepare the data
tcals = dataset("catR", "tcals")
item_bank = ItemBank3PL(tcals[!, :b], tcals[!, :a], tcals[!, :c])
groups = tcals[!, :Group]

# Set up abilities and numerics
integrator = even_grid(-4.0, 4.0, 41)
optimizer = OneDimOptimOptimizer(-4.0, 4.0, NelderMead())
ability_distribution = Aggregators.PosteriorAbilityEstimator()
ability_estimator = Aggregators.ModeAbilityEstimator(ability_distribution, optimizer)
ability_integrator = AbilityIntegrator(integrator)

# Set up the next item rule
next_item = NextItemRules.GreedyForcedContentBalancer(
    Dict(
        "Audio1" => 0.1,
        "Audio2" => 0.2,
        "Written1" => 0.2,
        "Written2" => 0.2,
        "Written3" => 0.3,
    ),
    groups,
    NextItemRules.PointwiseFirstNextItemRule(
        NextItemRules.TotalItemInformation(NextItemRules.ObservedInformationPointwiseItemCategoryCriterion()),
        -2.0:1.0:2.0,
        NextItemRules.ItemCriterionRule(
            NextItemRules.RandomesqueStrategy(4),
            ability_estimator,
            NextItemRules.AbilityVariance(ability_distribution, ability_integrator),
        )
    )
)

# Generate a random response vector for a learner of ability 0.0 using the item bank
responses = rand(rng, length(item_bank)) .< resp.(ItemResponse.(item_bank, eachindex(item_bank)), true, 0.0)

# TODO:
#  1. Make this all a single function for a recorded response memory simulation
#  2. Make it so CatRecroder can be initialised with a CatLoop; it's tightly coupled anyway

# Run the CAT
recorder = Sim.CatRecorder(
    0,
    20;
    likelihood=(;
        points=-4.0:0.1:4.0,
        type=:ability_distribution,
        estimator=ability_distribution,
        integrator=ability_integrator,
    ),
    ability=(;
        type=:ability,
        estimator=ability_estimator
    ),
    #=ability_stddev=(;
        type=:ability_stddev,
        estimator=ability_estimator
    ),=#
)
rules = CatRules(
    next_item,
    TerminationConditions.FixedLength(12),
    ability_estimator,
)
Sim.run_cat(
    CatLoop(;
        rules,
        get_response=Sim.auto_responder(responses),
        recorder
    ),
    item_bank
)
recorder.recording
summary_plot(recorder)
save("catr.pdf", summary_plot(recorder))