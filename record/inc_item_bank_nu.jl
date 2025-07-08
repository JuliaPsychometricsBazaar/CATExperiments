using ComputerAdaptiveTesting: ComputerAdaptiveTesting, Aggregators,
                               NextItemRules, CatRules,
                               TerminationConditions, preallocate
using ComputerAdaptiveTesting.Aggregators: AbilityIntegrator,
                                           GriddedAbilityTracker,
                                           PosteriorAbilityEstimator,
                                           MeanAbilityEstimator
using ComputerAdaptiveTesting.Compat.CatR: next_item_aliases
using ComputerAdaptiveTesting: Comparison
using CondaPkg: CondaPkg
CondaPkg.activate!(ENV)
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

const lo = -6.0
const hi = 6.0
const pts = 121

MirtCAT = RIrtWrappers.require_mirtcat()
CatR = RIrtWrappers.require_catr()
num_questions = param(10^8, 100)
sizes = round.(Int, 10 .^ (1.5:0.25:8))
sizes = [size for size in sizes if size <= num_questions]

function write_next_item(rw, info)
    write_rec(
        rw;
        quantity="runtime",
        system=info.system,
        next_item=info.next_item,
        time=info.timing.time,
        num_items=info.num_items,
        system_name=info.system_name
    )
end

function mk_mk_catjl()
    integrator = Integrators.even_grid(lo, hi, pts)
    ability_distribution = Aggregators.PosteriorAbilityEstimator()
    tracker = Aggregators.GriddedAbilityTracker(ability_distribution, integrator)
    ability_integrator = Aggregators.AbilityIntegrator(integrator, tracker)
    ability_estimator = Aggregators.MeanAbilityEstimator(ability_distribution, ability_integrator)
    next_item_rule = preallocate(
        NextItemRules.FixedFirstItem(1,
            NextItemRules.ItemCriterionRule(
                ability_estimator,
                NextItemRules.AbilityVariance(ability_distribution, ability_integrator),
            )
        )
    )
    return (item_bank) -> Stateful.StatefulCat(CatRules(;
        next_item=next_item_rule,
        termination_condition=TerminationConditions.RunForever(),
        ability_estimator=ability_estimator
    ), item_bank)
end

function mk_mirtcat(item_bank)
    MirtCAT.StatefulMirtCatNoRollbacks(MirtCAT.make_mirtcat(
        item_bank;
        criteria="MEPV",
        method="EAP",
        start_item=1,
        quadpts=pts,
        theta_range=(lo, hi),
    )[1])
end

function mk_catr(item_bank)
    CatR.StatefulCatR(
        item_bank;
        start_item=1,
        criterion="MEPV",
        method="EAP",
        lower=lo,
        upper=hi,
        nqp=pts,
    )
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
        catjl=mk_mk_catjl(),
        mirtcat=mk_mirtcat,
        catr=mk_catr,
    )

    ctx(outfn) do rw
        strategy = Comparison.IncreaseItemBankSizeExecutionStrategy(full_item_bank, sizes, responses[:, 1], 10, false, 1.0)
        comparison = Comparison.CatComparisonConfig(;
            rules=systems,
            strategy,
            phases=(;
                after_next_item=(info) -> write_next_item(rw, info),
            )
        )
        Comparison.run_warmup(comparison)
        Comparison.run_comparison(comparison)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS[1])
end
