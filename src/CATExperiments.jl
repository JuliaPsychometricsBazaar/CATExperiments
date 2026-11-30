module CATExperiments

using CondaPkg: CondaPkg
using Distributions: Distributions, Normal, Product, sample
using FittedItemBanks: FittedItemBanks, ItemBank4PL, ResponseType, responses
using JSON3

export param, ctx, write_rec


function mk_cat end

include("./mk_cat.jl")

pclamp(x) = clamp.(x, 0.0, 1.0)
abs_rand(rng, dist, dims...) = abs.(rand(rng, dist, dims...))
clamp_rand(rng, dist, dims...) = pclamp.(rand(rng, dist, dims...))

function clumpy_4pl_item_bank(rng, num_clumps, num_questions)
    clump_dist_mat = hcat(
        Normal.(rand(rng, Normal(), num_clumps), 0.1),  # Difficulty
        Normal.(abs_rand(rng, Normal(1.0, 0.2), num_clumps), 0.1),  # Discrimination
        Normal.(clamp_rand(rng, Normal(0.1, 0.2), num_clumps), 0.02),  # Guess
        Normal.(clamp_rand(rng, Normal(0.1, 0.2), num_clumps), 0.02)  # Slip
    )
    params_clumps = mapslices(Product, clump_dist_mat; dims=[2])[:, 1]
    # TODO: Resample the clumps to create a correlated distribution
    params = Array{Float64, 2}(undef, num_questions, 4)
    for (question_idx, clump) in enumerate(sample(rng, params_clumps, num_questions; replace=true))
        (difficulty, discrimination, guess, slip) = rand(rng, clump)
        params[question_idx, :] = [difficulty, abs(discrimination), pclamp(guess), pclamp(slip)]
    end
    ItemBank4PL(params[:, 1], params[:, 2], params[:, 3], params[:, 4])
end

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
            (f(rw))
        end
    end
end

function write_rec(rw::RecWriter; kwargs...)
    out_rec = merge(reverse([rw.ctx..., kwargs])...)
    JSON3.write(rw.io, out_rec; allow_inf=true)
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

struct CatJLSystem{A, B, C}
    item_bank::A
    tracked_responses::B
    next_item_rule::C
end

function CatJLSystem(params, responses)
    lh_grid_tracker, next_item_rule = mk_catconfig()
    item_bank = ItemBank4PL(params...)
    tracked_responses = TrackedResponses(
        BareResponses(ResponseType(item_bank), collect(1:10), collect(responses[1:10])),
        item_bank,
        lh_grid_tracker
    )
    CatJLSystem(item_bank, tracked_responses, next_item_rule)
end

@inline function (system::CatJLSystem)()
    track!(system.tracked_responses)
    best_item(system.next_item_rule, system.tracked_responses, system.item_bank)
end

struct MirtCatSystem{A}
    mirt_design::A
end

function MirtCatSystem(params, responses)
    params_mat = hcat(params...)
    mirt_design = MirtCat.make_mirtcat(MirtCat.params_to_mirt_4pl(params_mat); criteria="MEPV")[1]
    for i in 1:10
        MirtCat.add_response!(mirt_design, i, responses[i])
    end
    MirtCatSystem(mirt_design)
end

@inline function (system::MirtCatSystem)()
    MirtCat.next_item(system.mirt_design)
end

struct SuperFastCatSystem{A}
    state::A
end

function SuperFastCatSystem(params, responses)
    params_mat = hcat(params...)
    state = SuperFastCat.FixedRectSimState(
        params_mat,
        i -> responses[i],
        11;
        quadpts=61,
        theta_lo=-6.0f0,
        theta_hi=6.0f0
    )
    SuperFastCat.precompute!(state)
    for i in 1:10
        SuperFastCat.advance_next_item!(state, i, responses[i])
    end
    SuperFastCatSystem(state)
end

@inline function (system::SuperFastCatSystem)()
    SuperFastCat.get_next_item!(system.state)
end

function param(normal_value, quick_value; min=nothing)
    quick = "QUICK" in keys(ENV)
    result = quick ? quick_value : normal_value
    if min !== nothing
        result = max(result, min)
    end
    return result
end

end
