using ComputerAdaptiveTesting.Comparison: CatComparisonConfig,
    IncreaseItemBankSizeExecutionStrategy, ReplayResponsesExecutionStrategy,
    run_comparison, run_warmup
using ComputerAdaptiveTesting.Responses: BareResponses
using FittedItemBanks: BooleanResponse, OneDimContinuousDomain, ResponseType, SimpleItemBankSpec,
    StdModel4PL, VectorContinuousDomain
using FittedItemBanks.DummyData: dummy_full
using StatsBase: sample

struct RecWriter
    io::IO
    ctx::Vector{Dict}
end

function open_rec_writer(f, filename)
    open(filename, "w") do io
        f(RecWriter(io, []))
    end
end

function rec_ctx(f, rw::RecWriter; kwargs...)
    push!(rw.ctx, Dict(kwargs...))
    f()
    pop!(rw.ctx)
end

function ctx(f, outfn)
    open_rec_writer(outfn) do rw
        CondaPkg.withenv() do
            f(rw)
        end
    end
end

function write_rec(rw::RecWriter; kwargs...)
    out_rec = merge(reverse([rw.ctx..., kwargs])...)
    JSON.json(rw.io, out_rec; allownan=true)
    println(rw.io)
    flush(rw.io)
end

function proc_timed(timed)
    (
        timed.value,
        Dict(
            :time => timed[:time],
            :bytes => timed[:bytes],
            :gctime => timed[:gctime],
            :allocd => timed[:gcstats].allocd,
            :total_time => timed[:gcstats].total_time,
        )
    )
end

function write_info(rw, info)
    println("$(info.system): $(info.phase) $(info.timing.time)s")
    flush(stdout)
    if info.phase == :after_next_item
        write_rec(
            rw;
            quantity="next_item",
            system=info.system,
            next_item=info.next_item,
            items_answered=info.items_answered,
            time=info.timing.time
        )
    elseif info.phase == :after_ranked_items
        write_rec(
            rw;
            quantity="item_rankings",
            system=info.system,
            item_rankings=info.ranked_items,
            items_answered=info.items_answered,
            time=info.timing.time
        )
    elseif info.phase == :after_item_criteria
        write_rec(
            rw;
            quantity="item_scores",
            system=info.system,
            item_scores=info.item_criteria,
            items_answered=info.items_answered,
            time=info.timing.time
        )
    elseif info.phase == :after_ability
        local ability, ability_var
        ability = info.ability[1]
        ability_var = info.ability[2]
        write_rec(
            rw;
            quantity="ability",
            system=info.system,
            items_answered=info.items_answered,
            ability=ability,
            ability_var=ability_var,
        )
    elseif info.phase == :after_likelihood
        write_rec(
            rw;
            quantity="likelihood",
            system=info.system,
            items_answered=info.items_answered,
            sample_points=info.sample_points,
            likelihood=info.likelihood,
        )
    end
end

function dummy_4pl(rng, num_questions)
    spec = SimpleItemBankSpec(StdModel4PL(), OneDimContinuousDomain(), BooleanResponse())
    return dummy_full(rng, spec; num_questions, num_testees=1)
end

function dummy_4pl(rng, num_questions, dimensions)
    spec = SimpleItemBankSpec(StdModel4PL(), VectorContinuousDomain(), BooleanResponse())
    return dummy_full(rng, spec, dimensions; num_questions, num_testees=1)
end

function record_item_bank_growth(outfn, item_bank, responses, systems;
        include_setup=false, starting_responses=10, time_limit=1.0)
    sizes = filter(round.(Int, 10 .^ (1.5:0.25:8))) do size
        starting_responses < size <= length(item_bank)
    end
    isempty(sizes) && throw(ArgumentError("Item bank is too small for the growth benchmark"))
    strategy = IncreaseItemBankSizeExecutionStrategy(
        item_bank, sizes, responses, starting_responses, false, time_limit;
        include_setup_in_time_limit=include_setup,
    )

    ctx(outfn) do rw
        function write_growth(info)
            time = info.timing.time
            if include_setup
                init_time = info.init_time + info.response_add_time
                write_rec(rw; quantity="init_time", info.system_name, info.num_items, time=init_time)
                write_rec(rw; quantity="runtime", info.system_name, info.num_items, time=init_time + time)
                write_rec(rw; quantity="next_item_rule_runtime", info.system_name, info.num_items, time)
                write_rec(rw; quantity="result", info.system_name, info.num_items, item_idx=info.next_item)
            else
                write_rec(rw; quantity="runtime", info.system, info.system_name, info.num_items, info.next_item, time)
            end
        end
        comparison = CatComparisonConfig(; systems, strategy, phases=(; after_next_item=write_growth))
        run_warmup(comparison)
        run_comparison(comparison)
    end
end

const agreement_phases = (
    :after_next_item, :after_ranked_items, :after_item_criteria, :after_ability,
)

function record_agreement(outfn, rng, item_bank, responses, num_responses, systems;
        phases=agreement_phases, kwargs...)
    indices = sample(rng, 1:length(item_bank), num_responses; replace=false)
    replay = BareResponses(ResponseType(item_bank), indices, responses[indices])
    strategy = ReplayResponsesExecutionStrategy(item_bank, replay)

    ctx(outfn) do rw
        run_comparison(CatComparisonConfig(;
            systems,
            strategy,
            phases,
            callback=info -> write_info(rw, info),
            kwargs...,
        ))
    end
end
