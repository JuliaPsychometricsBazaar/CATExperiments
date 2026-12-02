module CATExperiments

using CondaPkg: CondaPkg
using Distributions: Normal, Product
using FittedItemBanks: ItemBank4PL
using JSON: JSON

export param, ctx, write_rec

function mk_cat end

include("mk_cat.jl")
include("recording.jl")
include("agreement.jl")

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

function param(normal_value, quick_value; min=nothing)
    quick = "QUICK" in keys(ENV)
    result = quick ? quick_value : normal_value
    if min !== nothing
        result = max(result, min)
    end
    return result
end

end
