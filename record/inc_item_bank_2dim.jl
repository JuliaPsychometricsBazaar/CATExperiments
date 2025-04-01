using ComputerAdaptiveTesting: ComputerAdaptiveTesting, Aggregators,
                               NextItemRules, Responses, Sim,
                               TerminationConditions, preallocate
using ComputerAdaptiveTesting.Aggregators: AbilityIntegrator,
                                           LikelihoodAbilityEstimator,
                                           MeanAbilityEstimator,
                                           PointAbilityTracker,
                                           TrackedResponses, track!
using ComputerAdaptiveTesting.NextItemRules: DRuleItemCriterion, NextItemRule,
                                             best_item
using CondaPkg: CondaPkg
using Distributions: Distributions
using FittedItemBanks: FittedItemBanks, ItemBankMirt4PL, ResponseType,
                       SimpleItemBankSpec, responses, StdModel4PL, OneDimContinuousDomain, BooleanResponse
using ItemResponseDatasets.VocabIQ: VocabIQ
using JSON3: JSON3
using QuasiMonteCarlo: QuasiMonteCarlo
using RCall: RCall
using RIrtWrappers.Mirt: Mirt
using Random: Xoshiro
using CATExperiments: write_info, RandomItemBanks, CatJLSystem, MirtCatSystem, SuperFastCatSystem, write_rec

MirtCat = Base.get_extension(RIrtWrappers, :MirtCat)
@assert MirtCat !== nothing

all_num_items = round.(Int, 10 .^ (1.5:0.25:8))

quick = "QUICK" in keys(ENV)
num_questions = quick ? 10 : 10^8

function item_bank_to_params(item_bank, num_items)
    return (
        item_bank.inner_bank.inner_bank.difficulties[1:num_items],
        item_bank.inner_bank.inner_bank.discriminations[:, 1:num_items],
        item_bank.inner_bank.guesses[1:num_items],
        item_bank.slips[1:num_items],
    )
end

function mk_catconfig()
    integrator = Integrators.even_grid([-6.0, -6.0], [6.0, 6.0], 31)
    lh_ability_est = LikelihoodAbilityEstimator()
    #lh_grid_tracker = GriddedAbilityTracker(lh_ability_est, integrator)
    ability_integrator = AbilityIntegrator(integrator)
    ability_estimator = MeanAbilityEstimator(lh_ability_est, ability_integrator)
    next_item_rule = preallocate(NextItemRule(DRuleItemCriterion(ability_estimator)))
    # XXX: This is bad that preallocate breaks maybe_tracked_ability_estimate
    lh_point_tracker = PointAbilityTracker(ability_estimator, [NaN, NaN])
    @info "mk_catconfig" lh_point_tracker
    return (lh_point_tracker, next_item_rule)
end

function run_systems(rw, systems, num_items, params, responses; write=true)
    next_systems = []
    for (system_name, mk_system) in systems
        @info "running" system_name num_items
        t = @timed mk_system(params, responses)
        system = t[:value]
        init_time = t[:time]
        if write
            write_rec(
                rw;
                system_name=system_name,
                quantity="init_time",
                num_items=num_items,
                time=init_time
            )
        end
        t = @timed system()
        run_time = t[:time]
        value = RCall.rcopy(t[:value])
        @info "value" value typeof(value)
        total_time = init_time + run_time
        if write
            write_rec(
                rw;
                system_name=system_name,
                quantity="runtime",
                num_items=num_items,
                time=total_time
            )
            write_rec(
                rw;
                system_name=system_name,
                quantity="next_item_rule_runtime",
                num_items=num_items,
                time=run_time
            )
            write_rec(
                rw;
                system_name=system_name,
                quantity="result",
                num_items=num_items,
                item_idx=value
            )
        end
        if total_time < 1.0
            push!(next_systems, (system_name, mk_system))
        end
    end
    return next_systems
end

function main(outfn)
    rng = Xoshiro(42)
    (full_item_bank, abilities, responses) = dummy_full(
        rng,
        SimpleItemBankSpec(StdModel4PL(), VectorContinuousDomain(), BooleanResponse()),
        2;
        num_questions=num_questions,
        num_testees=1
    )
    @info "main" full_item_bank

    systems = [
        ("catjl", CatJLSystem),
        ("mirtcat", MirtCatSystem),
    ]

    open_rec_writer(outfn) do rw
        withenv() do
            # warmup
            run_systems(rw, systems, 32, item_bank_to_params(full_item_bank, 32), responses; write=false)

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
