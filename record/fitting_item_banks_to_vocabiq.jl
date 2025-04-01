"""
This script fits and plots a comparison of different item banks fitted on the VocabIQ dataset and dumps them.
"""

using CondaPkg: CondaPkg
using Markdown: Markdown
using RCall: RCall
using RIrtWrappers.Mirt: Mirt, fit_2pl, fit_4pl, fit_mirt_2pl, fit_monopoly,
                         fit_spline
using Serialization: Serialization, serialize



function main()
    marked_df = get_marked_df_cached()
    fits = []

    function fit_one(method, dump_name, long_name; kwargs...)
        @info "Fitting $long_name"
        fit, labels = method(marked_df; dump_raw="fitted/vocabiq/R/$dump_name.Rds", kwargs...)
        push!(fits, fit)
        serialize("fitted/vocabiq/julia/$dump_name.jls", (fit, labels))
    end

    fit_one(fit_2pl, "2pl", "2PL"; TOL=0.001)
    fit_one(fit_4pl, "4pl", "4PL"; TOL=0.001)
    fit_one(fit_ks_dichotomous, "ks", "KS")
    fit_one(fit_monopoly, "monopoly", "monopoly"; TOL=0.001)
    fit_one(fit_spline, "spline", "b-spline"; TOL=0.001)
    fit_one(fit_mirt_2pl, "mirt2pl", "2-dimensional, 2-parameter mirt"; TOL=0.001)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end