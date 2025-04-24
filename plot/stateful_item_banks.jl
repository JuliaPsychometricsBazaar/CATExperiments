using AdaptiveTestPlots: plot_item_bank_comparison, stateful_plot_item_response_cb, @automakie
using FittedItemBanks.DummyData: dummy_full
using FittedItemBanks: OneDimContinuousDomain, SimpleItemBankSpec, StdModel3PL, BooleanResponse
using ComputerAdaptiveTesting.Aggregators: AbilityEstimator, TrackedResponses
using ComputerAdaptiveTesting.TerminationConditions: RunForeverTerminationCondition
using ComputerAdaptiveTesting.NextItemRules: RandomNextItemRule
using ComputerAdaptiveTesting: CatRules, Stateful
using Random: Xoshiro
using RIrtWrappers: RIrtWrappers

@automakie()

MirtCAT = RIrtWrappers.require_mirtcat()
CatR = RIrtWrappers.require_catr()

struct DummyAbilityEstimator <: AbilityEstimator
    val::Any
end

function (est::DummyAbilityEstimator)(_::TrackedResponses)
    est.val
end

function main()
    rng = Xoshiro(42)
    (item_bank, abilities, true_responses) = dummy_full(
        rng,
        SimpleItemBankSpec(StdModel3PL(), OneDimContinuousDomain(), BooleanResponse());
        num_questions = 4,
        num_testees = 2
    )
    cats = [
        (
            "ComputerAdaptiveTesting",
            Stateful.StatefulCatConfig(
                CatRules(
                    RunForeverTerminationCondition(),
                    DummyAbilityEstimator(0.0),
                    RandomNextItemRule()
                ),
                item_bank
            ),
        ),
        (
            "MirtCAT",
            MirtCAT.StatefulMirtCatNoRollbacks(MirtCAT.make_mirtcat(
                item_bank;
                criteria="MEPV",
                method="EAP",
                start_item=1
            )[1])
        ),
        (
            "CatR",
            CatR.StatefulCatR(
                item_bank;
                start_item=1,
                criterion="MEPV",
                method="EAP",
            )
        )
    ]
    fig = plot_item_bank_comparison(
        cats;
        items=1:4,
        include_item_toggles=true,
        lims = (-3.0, 3.0),
        plot_item_response_cb = stateful_plot_item_response_cb,
        size=(1200, 800)
    )
    DataInspector(fig)
    fig
end


if abspath(PROGRAM_FILE) == @__FILE__
    main()
end

