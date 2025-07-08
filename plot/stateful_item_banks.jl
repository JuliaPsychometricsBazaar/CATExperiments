using AdaptiveTestPlots: plot_item_bank_comparison, stateful_2d_plot_item_response_cb, stateful_plot_item_response_cb, @automakie
using FittedItemBanks.DummyData: dummy_full
using FittedItemBanks: VectorContinuousDomain, OneDimContinuousDomain, SimpleItemBankSpec, StdModel4PL, BooleanResponse
using FittedItemBanks: item_params
using ComputerAdaptiveTesting.Aggregators: AbilityEstimator, TrackedResponses
using ComputerAdaptiveTesting.TerminationConditions: RunForever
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

function main(use_2d)
    rng = Xoshiro(42)
    if use_2d
        (item_bank, _, __) = dummy_full(
            rng,
            SimpleItemBankSpec(StdModel4PL(), VectorContinuousDomain(), BooleanResponse()),
            2;
            num_questions = 10,
            num_testees = 2
        )
    else
        (item_bank, _, __) = dummy_full(
            rng,
            SimpleItemBankSpec(StdModel4PL(), OneDimContinuousDomain(), BooleanResponse());
            num_questions = 10,
            num_testees = 2
        )
    end
    cats = [
        (
            "ComputerAdaptiveTesting",
            Stateful.StatefulCatRules(
                CatRules(
                    RunForever(),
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
                criteria=use_2d ? "Drule" : "MEPV",
                method="EAP",
                start_item=1
            )[1])
        ),
    ]
    if !use_2d
        push!(cats, (
            "CatR",
            CatR.StatefulCatR(
                item_bank;
                start_item=1,
                criterion="MEPV",
                method="EAP",
            )
        ))
    end
    for idx in 1:length(item_bank)
        @info "Item $(idx)" item_params(item_bank, idx)
    end
    fig = plot_item_bank_comparison(
        cats;
        items=1:10,
        include_item_toggles=true,
        lims = use_2d ? ([-3.0, -3.0], [3.0, 3.0]) : (-3.0, 3.0),
        plot_item_response_cb = use_2d ? stateful_2d_plot_item_response_cb : stateful_plot_item_response_cb,
        size=(1200, 800)
    )
    DataInspector(fig)
    fig
end

if abspath(PROGRAM_FILE) == @__FILE__
    main((length(ARGS) > 0) ? ARGS[1] == "2d" : false)
end