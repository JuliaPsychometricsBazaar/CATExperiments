using AdaptiveTestPlots: AdaptiveTestPlots, plot_item_bank_comparison
using CairoMakie: CairoMakie
using Serialization: Serialization, deserialize


function main(dir)
    fit_fns = readdir(dir, sort=false)
    fits = []
    for fit_fn in fit_fns
        fit, labels = deserialize(dir * "/" * fit_fn)
        push!(fits, fit)
    end

    #=for fit in fits[1:end]
        push!(fits, LogItemBank(fit))
    end=#

    plot_item_bank_comparison(fits; items=1:8, include_item_toggles=true, ignore_domain_indices=[4, 5, 6])
end


if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS[1])
end
