using ComputerAdaptiveTesting: ComputerAdaptiveTesting, Aggregators,
                               CatConfig, NextItemRules,
                               TerminationConditions, preallocate
using ComputerAdaptiveTesting.Aggregators: AbilityIntegrator,
                                           GriddedAbilityTracker,
                                           LikelihoodAbilityEstimator,
                                           MeanAbilityEstimator
using ComputerAdaptiveTesting.NextItemRules: catr_next_item_aliases
using ComputerAdaptiveTesting: Comparison
using CondaPkg: CondaPkg
using Distributions: Distributions
using FittedItemBanks: FittedItemBanks, SimpleItemBankSpec, responses, StdModel4PL, OneDimContinuousDomain, BooleanResponse
using FittedItemBanks.DummyData: dummy_full
using PsychometricsBazaarBase: Integrators
using ItemResponseDatasets.VocabIQ: VocabIQ
using JSON3: JSON3
using RCall: RCall
using RIrtWrappers: RIrtWrappers
using RIrtWrappers.Mirt: Mirt
using Random: Random, Xoshiro
using CATExperiments: write_rec, param, ctx
using ComputerAdaptiveTesting: Stateful

MirtCat = RIrtWrappers.require_mirtcat()
num_questions = param(10^8, 100)
sizes = round.(Int, 10 .^ (1.5:0.25:8))
sizes = [size for size in sizes if size <= num_questions]

function write_next_item(rw, info)
    write_rec(
        rw;
        quantity="next_item",
        system=info.system,
        next_item=info.next_item,
        time=info.timing.time
    )
end

function mk_catjl(item_bank)
    integrator = Integrators.even_grid(-6.0, 6.0, 61)
    lh_ability_est = LikelihoodAbilityEstimator()
    lh_grid_tracker = GriddedAbilityTracker(lh_ability_est, integrator)
    ability_integrator = AbilityIntegrator(integrator, lh_grid_tracker)
    ability_estimator = MeanAbilityEstimator(lh_ability_est, ability_integrator)
    next_item_rule = preallocate(catr_next_item_aliases["MEPV"](ability_estimator))
    return Stateful.StatefulCatConfig(CatConfig.CatRules(;
        next_item=next_item_rule,
        termination_condition=TerminationConditions.RunForeverTerminationCondition(),
        ability_estimator=ability_estimator
    ), item_bank)
end

function main(outfn)
    rng = Xoshiro(42)
    (full_item_bank, abilities, responses) = dummy_full(
        rng,
        SimpleItemBankSpec(StdModel4PL(), OneDimContinuousDomain(), BooleanResponse());
        num_questions=num_questions,
        num_testees=1
    )

    systems = (;
        catjl=mk_catjl(full_item_bank),
        mirtcat=MirtCat.StatefulMirtCatNoRollbacks(MirtCat.make_mirtcat(full_item_bank; criteria="MEPV")[1])
    )

    ctx(outfn) do rw
        strategy = Comparison.IncreaseItemBankSizeExecutionStrategy(full_item_bank, sizes, 0, false, 10)
        comparison = Comparison.CatComparisonConfig(;
            rules=systems,
            strategy,
            phases=(;
                after_next_item=(info) -> write_next_item(rw, info),
            )
        )
        Comparison.run_comparison(comparison)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS[1])
end
