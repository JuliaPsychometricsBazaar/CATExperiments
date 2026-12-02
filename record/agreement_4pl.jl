using CATExperiments: agreement_4pl_systems, agreement_phases, dummy_4pl, param,
    record_agreement, skip_mirtcat_likelihood
using Random: Xoshiro

function main(outfn; filter_system=nothing)
    rng = Xoshiro(42)
    num_questions = param(200, 10)
    item_bank, _, responses = dummy_4pl(rng, num_questions)
    systems = agreement_4pl_systems(; filter_system)
    # Replay selects one more item after the last response.
    num_responses = min(20, num_questions - 1)
    record_agreement(outfn, rng, item_bank, responses[:, 1], num_responses, systems;
        phases=(agreement_phases..., :after_likelihood),
        skip_callback=skip_mirtcat_likelihood,
        sample_points=collect(-6.0:0.1:6),
    )
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS[1])
end
