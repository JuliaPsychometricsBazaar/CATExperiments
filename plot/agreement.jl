using AdaptiveTestPlots: AdaptiveTestPlots, @automakie
using AlgebraOfGraphics: AlgebraOfGraphics
using AxisKeys: AxisKeys, KeyedArray
using CSV: CSV
using Clustering: Clustering, hclust
using DataFrames: DataFrames, DataFrame, Tables, coalesce, disallowmissing,
                  ismissing, nrow, select
using DimensionalData: DimensionalData, DimArray, Not, DimTable
using DuckDB: DuckDB, DBInterface
using Tables: columns
using Measures: Measures, cm
using ResumableFunctions: ResumableFunctions, @resumable, @yield
using StatsPlots: StatsPlots
using StatsBase: corkendall
using IterTools: chain
using AlgebraOfGraphics: AlgebraOfGraphics as AG
using Makie: Figure
using Printf: @printf

@automakie


function write_crosstab_sq_tbl(crosstab, csv_out, img_out)
    df = DataFrame(crosstab)
    df[!, Not(:system1)] = sqrt.(df[!, Not(:system1)])
    CSV.write(csv_out, df)
    nomissing = coalesce.(select(df, Not(:system1)), NaN)
    mat = Matrix{Float64}(disallowmissing(nomissing))
    systems = df[!, :system1]
    mat = KeyedArray(mat; system1=systems, system2=systems)
    dendrogram = hclust(mat; uplo=:U, branchorder=:optimal)
    p = StatsPlots.plot(
        dendrogram,
        xticks=(1:length(systems), systems),
        x_foreground_color_border=RGBAf(1.0, 1.0, 1.0, 1.0),
        xrotation=90,
        size=(1920, 1080),
        dpi=300,
        margin=5cm
    )
    StatsPlots.savefig(p, img_out)
end

function mat_to_xtab_df(mat, systems)
    DataFrame(["systems" => systems, (system => col for (system, col) in zip(systems, eachcol(mat)))...])
end

function write_crosstab_ka(crosstab, csv_out, img_out)
    systems = DimensionalData.parent(DimensionalData.parent(DimensionalData.dims(crosstab)[1]))
    CSV.write(csv_out, mat_to_xtab_df(crosstab, systems))
    dendrogram = hclust(crosstab; uplo=:U, branchorder=:optimal)
    p = StatsPlots.plot(
        dendrogram,
        xticks=(1:length(systems), systems),
        x_foreground_color_border=RGBAf(1.0, 1.0, 1.0, 1.0),
        xrotation=90,
        size=(1920, 1080),
        dpi=300,
        margin=5cm
    )
    StatsPlots.savefig(p, img_out)
end


function mk_ability_crosstab(con, csv_out, img_out)
    ability_type = DataFrame(DuckDB.query(con,
        "SELECT typeof(ability) AS t FROM ability_v LIMIT 1"))[1, :t]
    # Multidimensional abilities are stored as lists; parallel unnests in the
    # same SELECT expand in lockstep, giving one row per dimension
    sq_diff = endswith(ability_type, "[]") ?
        "(unnest(a1.ability) - unnest(a2.ability)) ** 2" :
        "(a1.ability - a2.ability) ** 2"
    crosstab = DuckDB.query(con,
        """
        WITH joined AS (
            SELECT
                a1.system AS system1,
                a2.system AS system2,
                $sq_diff AS sq_diff
            FROM
                ability_v AS a1,
                ability_v AS a2
            WHERE a1.system < a2.system
            AND a1.items_answered = a2.items_answered
        )
        PIVOT joined
        ON system2
        USING sum(sq_diff)
        ORDER BY system1
        """
    )
    write_crosstab_sq_tbl(crosstab, csv_out, img_out)
end

function mk_item_score_crosstab(con, csv_out, img_out)
    crosstab = DuckDB.query(con,
        """
        WITH joined AS (
            SELECT
                s1.system AS system1,
                s2.system AS system2,
                (unnest(s1.item_scores) - unnest(s2.item_scores)) ** 2 AS sq_diff
            FROM
                item_scores_v AS s1,
                item_scores_v AS s2
            WHERE s1.system < s2.system
            AND s1.items_answered = s2.items_answered
        )
        PIVOT joined
        ON system2
        USING sum(sq_diff)
        ORDER BY system1
        """
    )
    write_crosstab_sq_tbl(crosstab, csv_out, img_out)
end

struct RankingCrossTab
    groups
    systems
end

function RankingCrossTab(con)
    result = DuckDB.query(con,
    """
    SELECT
        item_rankings.system AS system,
        item_rankings.item_rankings AS ranking,
        items_answered
    FROM item_rankings_v AS item_rankings
    """
    )
    df = DataFrame(result)
    systems = unique(df[!, :system])
    sort!(systems)
    RankingCrossTab(
        DataFrames.groupby(df, :items_answered, sort=true),
        systems
    )
end

nitems(ct::RankingCrossTab) = length(ct.groups)
sys(ct::RankingCrossTab) = ct.systems

function grab1(df, system)
    system_df = df[df[!, :system] .== system, :]
    @assert nrow(system_df) == 1
    return coalesce.(system_df[1, :ranking], 0)
end

@resumable function iterate_rankings(ct::RankingCrossTab)
    for ia_df in ct.groups, (i, system1) in enumerate(ct.systems), (j, system2) in enumerate(ct.systems)
        if j < i
            continue
        end
        num_answered = ia_df[1, :items_answered]
        ranking_i = grab1(ia_df, system1)
        ranking_j = grab1(ia_df, system2)
        @yield (num_answered, i, j, ranking_i, ranking_j)
    end
end

struct FallbackRankingCrossTab
    inner
    fallback_systems
    fallback_groups
end

function FallbackRankingCrossTab(con)
    inner = RankingCrossTab(con)
    result = DuckDB.query(con,
    """
    SELECT
        next_item.system AS system,
        next_item.next_item AS next_item,
        items_answered
    FROM next_item_v AS next_item
    """
    )
    next_item_df = DataFrame(result)
    next_item_systems = unique(next_item_df[!, :system])
    sort!(next_item_systems)
    fallback_systems = setdiff(next_item_systems, inner.systems)
    fallback_groups = DataFrames.groupby(next_item_df, :items_answered, sort=true)
    FallbackRankingCrossTab(inner, fallback_systems, fallback_groups)
end

nitems(ct::FallbackRankingCrossTab) = nitems(ct.inner)
sys(ct::FallbackRankingCrossTab) = vcat(ct.inner.systems, ct.fallback_systems)

function grab1_fallback(df, fallback_df, system)
    system_df = df[df[!, :system] .== system, :]
    hits = nrow(system_df)
    @assert hits <= 1
    if hits == 1
        return coalesce.(system_df[1, :ranking], 0)
    end
    system_df = fallback_df[fallback_df[!, :system] .== system, :]
    @assert nrow(system_df) == 1
    return coalesce.(system_df[1, :next_item], 0)
end

@resumable function iterate_rankings(ct::FallbackRankingCrossTab)
    all_systems_enumerated = enumerate(chain(ct.inner.systems, ct.fallback_systems))
    zipped_groups = zip(ct.inner.groups, ct.fallback_groups)
    for (main_df, fallback_df) in zipped_groups, (i, system1) in all_systems_enumerated, (j, system2) in all_systems_enumerated
        if j < i
            continue
        end
        num_answered = main_df[1, :items_answered]
        ranking_i = grab1_fallback(main_df, fallback_df, system1)
        ranking_j = grab1_fallback(main_df, fallback_df, system2)
        @yield (num_answered, i, j, ranking_i, ranking_j)
    end
end

function mk_simple_crosstab(metric, crosstab, csv_out, img_out)
    systems = sys(crosstab)
    num_items_answered = nitems(crosstab)
    mat = zeros((length(systems), length(systems)))
    for (num_answered, i, j, ranking_i, ranking_j) in iterate_rankings(crosstab)
        mat[i, j] += metric(ranking_i, ranking_j)
    end
    mat /= num_items_answered
    mat = 1 .- mat
    mat = DimArray(mat, (system1=systems, system2=systems))
    write_crosstab_ka(mat, csv_out, img_out)
end


function rr(needle, haystack)
    1 / findfirst(x -> x == needle, haystack)
end

function sym_rr(ranking_i, ranking_j)
    (rr(ranking_i[1], ranking_j) + rr(ranking_j[1], ranking_i)) / 2
end

fallback_rr(ranking_i::Int, ranking_j::Int) = ranking_i == ranking_j ? 1.0 : 0.0
fallback_rr(ranking_i::Int, ranking_j::AbstractVector) = rr(ranking_i, ranking_j)
fallback_rr(ranking_i::AbstractVector, ranking_j::Int) = rr(ranking_j, ranking_i)
function fallback_rr(ranking_i::AbstractVector, ranking_j::AbstractVector)
    min(
        rr(ranking_i[1], ranking_j),
        rr(ranking_j[1], ranking_i)
    )
end

function crosstab_filenames(outdir, base)
    out = joinpath(outdir, "$(base)_crosstab.csv")
    img = joinpath(outdir, "$(base)_dendrogram.png")
    return out, img
end

"""
This function takes the data collected from each system in the DuckDB database
and cross tabulates different distance metrics. For each one a cross tabulation
CSV file and a dendrogram image are saved.
"""
function generate_crosstabs(con, outdir)
    mk_ability_crosstab(con, crosstab_filenames(outdir, "ability")...)
    mk_item_score_crosstab(con, crosstab_filenames(outdir, "fscore")...)
    #crosstab = RankingCrossTab(con)
    #mk_simple_crosstab(corkendall, crosstab, crosstab_filenames(outdir, "ranked")...)
    #mk_simple_crosstab(sym_rr, crosstab, crosstab_filenames(outdir, "mrr")...)
    crosstab = FallbackRankingCrossTab(con)
    mk_simple_crosstab(fallback_rr, crosstab, crosstab_filenames(outdir, "fullrr")...)
end

function likelihood_plot(con)
    fig = Figure(size = (1000, 700))

    (; items_answered) = columns(DBInterface.execute(con, "SELECT DISTINCT items_answered FROM likelihood_v"))
    lsgrid = SliderGrid(
        fig[1, 2][1, 1],
        (label = "Time step", range = 0:(length(items_answered) - 1), format = "{:d}"),
        width = 350,
        height = 200
    )

    function get_series(time_step)
        result = DBInterface.execute(con, "SELECT system, sample_points, likelihood FROM likelihood_v WHERE items_answered = $time_step")
        df = DataFrame(result)
        xs = df[1, "sample_points"]
        ys = df[:, "likelihood"]
        systems = df[:, "system"]
        return (;systems, xs, ys)
    end
    ax = Axis(fig[1, 1])
    leg = nothing
    on(lsgrid.sliders[1].value) do time_step
        current_data = get_series(time_step)
        empty!(ax)
        if leg !== nothing
            delete!(leg)
        end
        for (idx, (system, ys)) in enumerate(zip(current_data.systems, current_data.ys))
            lines!(ax, current_data.xs, ys, label = system, color = Cycled(idx))
        end
        leg = axislegend(ax)
    end

    fig
end

function ability_plot(con)
    df = DataFrame(DBInterface.execute(con, "SELECT * FROM ability_v"))
    df = ifelse.(ismissing.(df), NaN, df)
    #Main.infiltrate(@__MODULE__, Base.@locals, @__FILE__, @__LINE__)
    specs = (
        AG.data(df) *
        AG.mapping(:items_answered, :ability, color=:system => AG.nonnumeric, dodge_x = :system => AG.nonnumeric) *
        AG.visual(AG.Lines)
    )
    AG.draw(
        specs,
        AG.scales(
            DodgeX = (; width = 0.3),
        );
        axis=(
            xlabel="Items answered",
            xtickformat="{:.2f}",
            ylabel="Ability"
        ),
        figure = (;
            size = (1024, 768),
        )
    )
end

function next_item_plot(con)
    df = DataFrame(DBInterface.execute(con, "SELECT * FROM next_item_v"))
    specs = (
        AG.data(df) *
        AG.mapping(:items_answered, :next_item, color=:system => AG.nonnumeric, dodge_x = :system => AG.nonnumeric) *
        AG.visual(AG.Lines)
    )
    AG.draw(
        specs,
        AG.scales(
            DodgeX = (; width = 0.3),
        );
        axis=(
            xlabel="Items answered",
            xtickformat="{:.2f}",
            ylabel="Next item"
        ),
        figure = (;
            size = (1024, 768),
        )
    )
end

"""
This function takes the data collected from each system in the DuckDB database
and generates plots for different quantities after different numbers of items
answered.
"""
function generate_plots(con, outdir)
    save(joinpath(outdir, "ability.png"), ability_plot(con))
    save(joinpath(outdir, "next_item.png"), next_item_plot(con))
end

function next_item_accuracy(con, system_gold, system_test)
    (; accuracy) = columns(DBInterface.execute(con,
        """
        SELECT
            sum(n1.next_item = n2.next_item) / count(*) AS accuracy
        FROM next_item_v AS n1,
             next_item_v AS n2
        WHERE n1.system = '$system_gold'
          AND n2.system = '$system_test'
          AND n1.items_answered = n2.items_answered
        """
    ))
    return accuracy[1]
end

function report_matches(con)
    (; systems) = DataFrame(DBInterface.execute(con, "SELECT DISTINCT system as systems FROM next_item_v"))
    accs = []
    for system in systems
        local system_base
        local other_system
        if startswith(system, "catjl_catrcompat_")
            system_base = system[length("catjl_catrcompat_") + 1:end]
            other_system = "catr_" * system_base
        elseif startswith(system, "catjl_mirtcatcompat_")
            system_base = system[length("catjl_mirtcatcompat_") + 1:end]
            other_system = "mirtcat_" * system_base
        else
            continue
        end
        acc = next_item_accuracy(con, system, other_system)
        push!(accs, (acc, other_system))
    end
    sort!(accs)
    for (acc, system_base) in accs
        @printf "%6.2f\t%s\n" (acc * 100) system_base
    end
end

function setup_views(con, filter_system)
    where_clause = filter_system === nothing ? "" : "WHERE system SIMILAR TO '$filter_system'"
    for table in ["ability", "item_scores", "next_item", "item_rankings", "likelihood"]
        DuckDB.query(
            con,
            """
            CREATE TEMP VIEW $(table)_v AS SELECT * FROM $table
            $where_clause;
            """
        )
    end
end

function setup_database(inf, filter_system=nothing)
    config = DuckDB.Config()
    DuckDB.set_config(config, "access_mode", "READ_ONLY")
    con = DBInterface.connect(DuckDB.DB, inf, config)
    setup_views(con, filter_system)
    return con
end

function main(inf, outdir; filter_system=nothing)
    Base.Filesystem.mkpath(outdir)
    con = setup_database(inf, filter_system)
    generate_crosstabs(con, outdir)
    report_matches(con)
    generate_plots(con, outdir)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS[1], ARGS[2])
end
