using ComputerAdaptiveTesting: ComputerAdaptiveTesting, Aggregators,
                               NextItemRules, Responses, Sim,
                               TerminationConditions, preallocate
using ComputerAdaptiveTesting.Aggregators: AbilityIntegrator,
                                           GriddedAbilityTracker,
                                           LikelihoodAbilityEstimator,
                                           MeanAbilityEstimator,
                                           TrackedResponses, track!
using ComputerAdaptiveTesting.NextItemRules: best_item, catr_next_item_aliases, PointResponseExpectation
using CondaPkg: CondaPkg
using Distributions: Distributions
using FittedItemBanks.DummyData: dummy_full, std_normal, std_mv_normal
using FittedItemBanks: FittedItemBanks, ItemBank4PL, ResponseType, SimpleItemBankSpec, responses, StdModel4PL, OneDimContinuousDomain, BooleanResponse
using ItemResponseDatasets.VocabIQ: VocabIQ
using JSON3: JSON3
using RCall: RCall
using RIrtWrappers: RIrtWrappers
using RIrtWrappers.Mirt: Mirt
using Random: Random, Xoshiro
using CATExperiments: open_rec_writer, write_info, RandomItemBanks , CatJLSystem, MirtCatSystem, SuperFastCatSystem
using ComputerAdaptiveTesting.Stateful: StatefulCatRules

MirtCat = RIrtWrappers.require_mirtcat()

all_num_items = round.(Int, 10 .^ (1.5:0.25:8))

quick = "QUICK" in keys(ENV)
num_questions = quick ? 10 : 10^8

function item_bank_to_params(item_bank, num_items)
    return [
        item_bank.inner_bank.difficulties[1:num_items],
        item_bank.inner_bank.discriminations[1:num_items],
        item_bank.guesses[1:num_items],
        item_bank.slips[1:num_items],
    ]
end

function run_systems(rw, systems, num_items, params, responses; write=true)
    next_systems = []
    for (system_name, mk_system) in systems
        @info "running" system_name num_items
        system = mk_system(params, responses)
        t = @timed system()
        time = t[:time]
        value = RCall.rcopy(t[:value])
        @info "value" value typeof(value)
        if write
            write_rec(
                rw;
                system_name=system_name,
                quantity="runtime",
                num_items=num_items,
                time=time
            )
            write_rec(
                rw;
                system_name=system_name,
                quantity="result",
                num_items=num_items,
                item_idx=value
            )
        end
        if time < 1.0
            push!(next_systems, (system_name, mk_system))
        end
    end
    return next_systems
end

function mk_catjl()
    return (item_bank) -> begin
        integrator = Integrators.even_grid(-6.0, 6.0, 61)
        lh_ability_est = LikelihoodAbilityEstimator()
        lh_grid_tracker = GriddedAbilityTracker(lh_ability_est, integrator)
        ability_integrator = AbilityIntegrator(integrator, lh_grid_tracker)
        ability_estimator = MeanAbilityEstimator(lh_ability_est, ability_integrator)
        next_item_rule = preallocate(catr_next_item_aliases["MEPV"](ability_estimator))
        return Stateful.StatefulCatRules(CatRules(;
            next_item=next_item_rule,
            termination_condition=RunForever(),
            ability_estimator=ability_estimator
        ), item_bank)
    end
end

function main(outfn)
    rng = Xoshiro(42)
    (full_item_bank, abilities, responses) = dummy_full(
        rng,
        SimpleItemBankSpec(StdModel4PL(), OneDimContinuousDomain(), BooleanResponse());
        num_questions=num_questions,
        num_testees=1
    )

    systems = [
        #("catjl", CatJLSystem),
        #("mirtcat", MirtCatSystem),
        #("superfastcat", SuperFastCatSystem),
        ("catjl", mk_catjl),
        ("mirtcat", MirtCatSystem),
        ("superfastcat", SuperFastCatSystem),
    ]

    open_rec_writer(outfn) do rw
        withenv() do
            # warmup
            sample_size = min(20, num_questions)
            run_systems(rw, systems, sample_size, item_bank_to_params(full_item_bank, sample_size), responses; write=false)

            for num_items in all_num_items
                next_systems = run_systems(rw, systems, num_items, item_bank_to_params(full_item_bank, num_items), responses)
                @info "iterating" systems
                if isempty(next_systems)
                    break
                end
                systems = next_systems
            end
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS[1])
end
