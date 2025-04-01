using AdaptiveTestPlots: AdaptiveTestPlots, @automakie
using AlgebraOfGraphics: AlgebraOfGraphics
using AxisKeys: AxisKeys, KeyedArray
using CSV: CSV
using Clustering: Clustering, hclust
using DataFrames: DataFrames, DataFrame, Tables, coalesce, disallowmissing,
                  ismissing, nrow, select
using DimensionalData: DimensionalData, DimArray, Not
using DuckDB: DuckDB, DBInterface
using Measures: Measures, cm
using ResumableFunctions: ResumableFunctions, @resumable, @yield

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
        x_foreground_color_border=RGBA(1.0, 1.0, 1.0, 1.0),
        xrotation=90,
        size=(1920, 1080),
        dpi=300,
        margin=5cm
    )
    StatsPlots.savefig(p, img_out)
end


function write_crosstab_ka(crosstab, csv_out, img_out)
    systems = DimensionalData.dims(crosstab)[1]
    @info "dimdata" crosstab
    @info "systems" systems
    @show crosstab
    println()
    println()
    println()
    show(crosstab)
    println()
    println()
    println()
    println(crosstab)
    println()
    println()
    println()
    show(IOContext(stdout, :limit => true), crosstab)
    println()
    println()
    println()
    show(IOContext(stdout, :limit => true, :color => true), crosstab)
    println()
    println()
    println()
    show(IOContext(stdout, :limit => true, :color => true, :displaysize => (1000, 1000)), crosstab)
    #CSV.write(csv_out, crosstab)
    CSV.write(csv_out, Tables.table(crosstab))
    #nomissing = coalesce.(select(df, Not(:system1)), NaN)
    #mat = Matrix{Float64}(disallowmissing(nomissing))
    #systems = df[!, :system1]
    #mat = KeyedArray(mat; system1=systems, system2=systems)
    dendrogram = hclust(crosstab; uplo=:U, branchorder=:optimal)
    p = StatsPlots.plot(
        dendrogram,
        xticks=(1:length(systems), systems),
        x_foreground_color_border=RGBA(1.0, 1.0, 1.0, 1.0),
        xrotation=90,
        size=(1920, 1080),
        dpi=300,
        margin=5cm
    )
    StatsPlots.savefig(p, img_out)
end


function mk_ability_crosstab(con, csv_out, img_out)
    crosstab = DuckDB.query(con,
        # XXX: does unnest when its not an array?
        """
        WITH joined AS (
            SELECT
                a1.system AS system1,
                a2.system AS system2,
                (a1.ability - a2.ability) ** 2 AS sq_diff
            FROM
                ability AS a1,
                ability AS a2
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
                item_scores AS s1,
                item_scores AS s2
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
        FROM item_rankings
        """
    )
    df = DataFrame(result)
    num_items_answered = 0
    systems = unique(df[!, :system])
    sort!(systems)
    RankingCrossTab(
        DataFrames.groupby(df, :items_answered),
        systems
    )
end

@resumable function iterate_rankings(ct::RankingCrossTab)
    for ia_df in ct.groups
        for (i, system1) in enumerate(ct.systems)
            for (j, system2) in enumerate(ct.systems)
                if j < i
                    continue
                end
                system1_df = ia_df[ia_df[!, :system] .== system1, :]
                @assert nrow(system1_df) == 1
                ranking_i = coalesce.(system1_df[1, :ranking], 0)
                system2_df = ia_df[ia_df[!, :system] .== system2, :]
                @assert nrow(system2_df) == 1
                ranking_j = coalesce.(system2_df[1, :ranking], 0)
                num_answered = ia_df[1, :items_answered]
                @yield (num_answered, i, j, ranking_i, ranking_j)
            end
        end
    end
end

function mk_ranked_score_crosstab(con, csv_out, img_out)
    crosstab = RankingCrossTab(con)
    systems = crosstab.systems
    num_items_answered = length(crosstab.groups)
    mat = zeros((length(systems), length(systems)))
    for (num_answered, i, j, ranking_i, ranking_j) in iterate_rankings(crosstab)
        mat[i, j] += corkendall(ranking_i, ranking_j)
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

function mk_mrr_crosstab(con, csv_out, img_out)
    crosstab = RankingCrossTab(con)
    systems = crosstab.systems
    num_items_answered = length(crosstab.groups)
    mat = zeros((length(systems), length(systems)))
    for (num_answered, i, j, ranking_i, ranking_j) in iterate_rankings(crosstab)
        mat[i, j] += sym_rr(ranking_i, ranking_j)
    end
    mat /= num_items_answered
    mat = 1 .- mat
    mat = DimArray(mat, (system1=systems, system2=systems))
    write_crosstab_ka(mat, csv_out, img_out)
end

function main(inf, outdir)
    Base.Filesystem.mkpath(outdir)
    config = DuckDB.Config()
    DuckDB.set_config(config, "access_mode", "READ_ONLY")
    con = DBInterface.connect(DuckDB.DB, inf, config)
    df = DataFrame(DBInterface.execute(con, "SELECT * FROM ability"))
    df = ifelse.(ismissing.(df), NaN, df)
    #=set_aog_theme!()
    show(df)=#
    abil_out = joinpath(outdir, "ability_crosstab.csv")
    abil_img = joinpath(outdir, "ability_dendrogram.png")
    mk_ability_crosstab(con, abil_out, abil_img)
    fscore_out = joinpath(outdir, "fscore_crosstab.csv")
    fscore_img = joinpath(outdir, "fscore_dendrogram.png")
    mk_item_score_crosstab(con, fscore_out, fscore_img)
    ranked_out = joinpath(outdir, "ranked_crosstab.csv")
    ranked_img = joinpath(outdir, "ranked_dendrogram.png")
    mk_ranked_score_crosstab(con, ranked_out, ranked_img)
    mrr_out = joinpath(outdir, "mrr_crosstab.csv")
    mrr_img = joinpath(outdir, "mrr_dendrogram.png")
    mk_mrr_crosstab(con, mrr_out, mrr_img)
    #=specs = data(df) * mapping(:items_answered, :ability, color=:system => nonnumeric) * (smooth() + visual(Scatter))
    fig = draw(
        specs;
        axis=(
            xlabel="Items answered",
            xtickformat="{:.2f}",
            ylabel="Ability"
        ),
    )
    if outf == nothing
        display(fig)
        readline()
    else
        save(outf, fig)
    end=#
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS[1], ARGS[2])
end
