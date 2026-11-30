using ComputerAdaptiveTesting: ComputerAdaptiveTesting, Aggregators,
                               NextItemRules, CatRules,
                               TerminationConditions, preallocate
using ComputerAdaptiveTesting.Aggregators: AbilityIntegrator,
                                           GriddedAbilityTracker,
                                           PosteriorAbilityEstimator,
                                           MeanAbilityEstimator
using ComputerAdaptiveTesting.Compat.CatR: next_item_aliases
using ComputerAdaptiveTesting.Comparison
using CondaPkg: CondaPkg
CondaPkg.activate!(ENV)
using Distributions: Distributions
using FittedItemBanks: FittedItemBanks, SimpleItemBankSpec, item_params,
                       responses, StdModel4PL, OneDimContinuousDomain,
                       BooleanResponse
using FittedItemBanks.DummyData: dummy_full
using PsychometricsBazaarBase: Integrators
using ItemResponseDatasets.VocabIQ: VocabIQ
using JSON3: JSON3
using RCall: RCall
using RIrtWrappers: RIrtWrappers
using RIrtWrappers.Mirt: Mirt
using Random: Random, Xoshiro
using SuperFastCat: SuperFastCat
using CATExperiments: write_rec, param, ctx, mk_cat
using ComputerAdaptiveTesting: Stateful

const lo = -4.0
const hi = 4.0
const pts = 33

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

systems = Dict(
    [s => mk_cat(Val(:cat1d), Val(s)) for s in [:catjl, :catjllog, :catjlhybrid, :mirtcat, :catr, :superfastcat]]...
)

function main(outfn)
    rng = Xoshiro(42)
    (full_item_bank, abilities, responses) = dummy_full(
        rng,
        SimpleItemBankSpec(StdModel4PL(), OneDimContinuousDomain(), BooleanResponse());
        num_questions=num_questions,
        num_testees=1
    )

    ctx(outfn) do rw
        strategy = IncreaseItemBankSizeExecutionStrategy(full_item_bank, sizes, responses[:, 1], 10, false, 1.0)
        comparison = CatComparisonConfig(;
            systems=systems,
            strategy,
            phases=(;
                after_next_item=(info) -> write_next_item(rw, info),
            )
        )
        run_warmup(comparison)
        run_comparison(comparison)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS[1])
end
