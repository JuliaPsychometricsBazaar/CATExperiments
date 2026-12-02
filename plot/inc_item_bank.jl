using AlgebraOfGraphics: AlgebraOfGraphics, data, draw, mapping, nonnumeric,
                         set_aog_theme!, smooth, visual, renamer, direct
using CairoMakie: CairoMakie, Scatter, save
using DataFrames: DataFrames, DataFrame, groupby
using Loess: Loess, predict
using Parquet2: Dataset
using LaTeXStrings

using CairoMakie: set_theme!;
using MakiePublication
theme_jss(; kwargs...) = theme_acs(; width=6.12619, kwargs...)


function load(inf)
    ds = Dataset(inf)
    DataFrame(ds; copycols=false)
end


function main(inf, outf)
    df = load(inf)
    df[!, :num_items] = Int.(df[!, :num_items])
    df[!, :time] = Float64.(df[!, :time])
    CairoMakie.activate!()
    set_theme!(theme_jss())
    # Small timing series can have zero residual degrees of freedom.
    specs = data(df) * mapping(
        :num_items => "Number of items",
        :time => "Runtime",
        color=:system_name => (nonnumeric ∘ renamer([
            "catr" => "catR",
            "mirtcat" => "mirtCAT",
            "catjllog" => "Log CAT.jl",
            "catjlhybrid" => "Hybrid CAT.jl",
            "catjl" => "CAT.jl",
            "superfastcat" => "SuperFastCAT",
        ])) => "System"
    ) * (
        (
            mapping(; linewidth = direct(0.1)) * smooth(; interval=nothing)
        ) + visual(Scatter)
    )

    # ERROR: LoadError: No aesthetic mapping defined yet for plot type Plot{Makie.hlines} with scientific eltypes (AlgebraOfGraphics.Continuous(), AlgebraOfGraphics.Continuous()). AlgebraOfGraphics can only use plot types if it is told which attributes and input arguments map to which aesthetics like color, markersize or linewidth for example.
    #specs += mapping([0.5], [0.5]) * visual(HLines, linestyle = :dash)
    fig = draw(
        specs;
        axis = (
            limits = (
                (10, 10^6),
                (-0.05, 1.0)
            ),
            xscale = log10,
            #xticks = ([10, 100, 1000, 10000, 100000, 1000000], ["10", "10^2", "10^3", "10^4", "10^5", "10^6"]),
            xlabelpadding = 5,
            ylabelpadding = 5,
            #xlabel = "Number of items",
            xtickformat = "{:.2f}",
        ),
        figure = (;
            figure_padding = 5
        ),
        legend = (; position = :bottom)
    )
    for ((system_name,), grp_df) in pairs(groupby(df, :system_name))
        num_items = grp_df[!, :num_items]
        model = Loess.loess(num_items, grp_df[!, :time]; span=0.75, degree=2)
        start = grp_df[!, :num_items][1]
        endval = grp_df[!, :num_items][end]
        xs = range(start, endval, length=1000)
        preds = predict(model, xs)
        min_idx = argmin(abs.(preds .- 0.5))
        num_items = xs[min_idx]
        println("$system_name: 0.5s @$num_items")
    end
    save(outf, fig)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS...)
end
