"""
This script fits and plots a comparison of different item banks fitted on the VocabIQ dataset and dumps them.
"""
using Markdown
using Makie: CURRENT_DEFAULT_THEME
using GLMakie
using ItemResponseDatasets.VocabIQ: get_marked_df_cached
using RIrtWrappers.Mirt
using ItemResponsePlots
using PsychometricsBazaarBase.Integrators: QuadGKIntegrator
using RIrtWrappers.KernSmoothIRT: fit_ks_dichotomous
using RCall
using CondaPkg

GLMakie.activate!()
marked_df = get_marked_df_cached()
fits = []
@info "Fitting 2PL"
fit, labels = fit_2pl(marked_df; dump_raw="raw2pl.Rds")
push!(fits, fit)
@info "Fitting 4PL"
fit, labels = fit_4pl(marked_df; dump_raw="raw4pl.Rds")
push!(fits, fit)
@info "Fitting KS"
fit, labels = fit_ks_dichotomous(marked_df; dump_raw="rawks.Rds")
push!(fits, fit)
@info "Fitting monopoly"
fit, labels = fit_monopoly(marked_df; dump_raw="rawmonopoly.Rds")
push!(fits, fit)
@info "Fitting b-spline"
fit, labels = fit_spline(marked_df; dump_raw="rawspline.Rds")
push!(fits, fit)

plot_item_bank_comparison(fits; items=1:8, include_item_toggles=true, ignore_domain_indices=[4, 5])
