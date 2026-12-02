using CATExperiments: dummy_4pl, mk_cat, param, record_item_bank_growth
using Random: Xoshiro

function main(outfn)
    rng = Xoshiro(42)
    item_bank, _, responses = dummy_4pl(rng, param(10^8, 100))
    systems = Dict(
        name => mk_cat(Val(:cat1d), Val(name))
        for name in (:catjl, :catjllog, :catjlhybrid, :mirtcat, :catr, :superfastcat)
    )
    record_item_bank_growth(outfn, item_bank, responses[:, 1], systems)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS[1])
end
