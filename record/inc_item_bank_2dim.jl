using CATExperiments: dummy_4pl, mk_cat, param, record_item_bank_growth
using Random: Xoshiro

function main(outfn)
    rng = Xoshiro(42)
    item_bank, _, responses = dummy_4pl(rng, param(10^8, 100), 2)
    systems = Dict(
        name => mk_cat(Val(:cat2d), Val(name)) for name in (:catjl, :mirtcat)
    )
    record_item_bank_growth(outfn, item_bank, responses[:, 1], systems; include_setup=true)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS[1])
end
