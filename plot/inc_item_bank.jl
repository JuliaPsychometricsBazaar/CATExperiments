using AlgebraOfGraphics: AlgebraOfGraphics, data, draw, mapping, nonnumeric,
                         set_aog_theme!, smooth, visual
using CairoMakie: CairoMakie, Scatter, save
using DataFrames: DataFrames, DataFrame, groupby
using Loess: Loess, predict
using Parquet2: Dataset


function load(inf)
    ds = Dataset(inf)
    DataFrame(ds; copycols=false)
end


function main(inf, outf)
    df = load(inf)
    df[!, :num_items] = Int.(df[!, :num_items])
    df[!, :time] = Float64.(df[!, :time])
    CairoMakie.activate!()
    set_aog_theme!()
    #fig = Figure()
    #ax = Axis(fig[1, 1])
    #scatter!(ax, df[!, :num_items], df[!, :time])
    specs = data(df) * mapping(:num_items, :time, color=:system_name => nonnumeric) * (smooth() + visual(Scatter))
    # ERROR: LoadError: No aesthetic mapping defined yet for plot type Plot{Makie.hlines} with scientific eltypes (AlgebraOfGraphics.Continuous(), AlgebraOfGraphics.Continuous()). AlgebraOfGraphics can only use plot types if it is told which attributes and input arguments map to which aesthetics like color, markersize or linewidth for example.
    #specs += mapping([0.5], [0.5]) * visual(HLines, linestyle = :dash)
    fig = draw(
        specs;
        axis = (
            limits = (
                (32, 10^7),
                (-0.05, 1.0)
            ),
            xscale = log10,
            xlabel = "Number of items",
            xtickformat = "{:.2f}",
            ylabel = "Runtime"
        ),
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
