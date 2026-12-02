using CATExperiments: agreement_2d_systems, dummy_4pl, param, record_agreement
using Random: Xoshiro

function main(outfn)
    rng = Xoshiro(42)
    num_questions = param(200, 10)
    item_bank, _, responses = dummy_4pl(rng, num_questions, 2)
    num_responses = max(div(num_questions, 10), 2)
    record_agreement(outfn, rng, item_bank, responses[:, 1], num_responses, agreement_2d_systems())
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS[1])
end
