using DrWatson
using Random

quick = "QUICK" in keys(ENV)

PIPELINE_INFOS = [
    (name="inc_item_bank_1dim_4pl", type="inc"),
    (name="inc_item_bank_2dim", type="inc"),
    (name="inc_item_bank_nonparametric", type="inc"),
    (name="inc_item_bank_nu", type="inc"),
    (name="agreement_4pl", type="agree"),
    (name="agreement_2d", type="agree"),
]

SCRIPTS = Dict()
PIPELINES = Dict()

function add_julia!(path, args...; script="$path.jl")
    SCRIPTS[path] = (script, args...)
end

function add_script!(path, args...)
    SCRIPTS[path] = args
end

function ddir(args...; is_dir=false)
    if quick
        args = ("quick", args...)
    end
    to_make = datadir(args...)
    if is_dir
        mkpath(to_make)
    else
        mkpath(dirname(to_make))
    end
    return to_make
end

for info in PIPELINE_INFOS
    jsonl = ddir("jsonls", "$(info.name).jsonl")
    add_julia!("record/$(info.name)", jsonl)
    if info.type == "inc"
        plot = ddir("plots", "$(info.name).pdf")
        parquet = ddir("parquet", "$(info.name).parquet")
        add_script!("proc/$(info.name)", "proc/inc_item_bank.sh", jsonl, parquet)
        add_julia!("plot/$(info.name)", parquet, plot; script="plot/inc_item_bank.jl")
        PIPELINES[info.name] = ["record/$(info.name)", "proc/$(info.name)", "plot/$(info.name)"]
    else # info.type == "agree"
        plot = ddir("plots", "$(info.name)"; is_dir=true)
        duckdb = ddir("parquet", "$(info.name).duckdb")
        add_script!("proc/$(info.name)", "proc/agreement.sh", jsonl, duckdb)
        add_julia!("plot/$(info.name)", duckdb, plot; script="plot/agreement.jl")
        PIPELINES[info.name] = ["record/$(info.name)", "proc/$(info.name)", "plot/$(info.name)"]
    end
end


function selfcheck()
    for (name, args) in pairs(SCRIPTS)
        if !isfile(args[1])
            error("Missing script file in script $name: $(args[1])")
        end
    end
    for (name, steps) in pairs(PIPELINES)
        for step in steps
            if !haskey(SCRIPTS, step)
                error("Missing script in pipeline $name: $step")
            end
        end
    end
end


selfcheck()


function runner_main(script)
    if script == "help"
        println("Available scripts:")
        for name in sort(collect(keys(SCRIPTS)))
            println("  $name")
        end
        println()
        println("Available pipelines:")
        for name in sort(collect(keys(PIPELINES)))
            println("  $name")
        end
        println()
        println("Other commands:")
        println("  help")
        println("  all")
        return
    end
    if script == "all"
        for name in keys(PIPELINES)
            try
                runner_main(name)
            catch e
                println("Exception while running $name")
                Base.showerror(stdout, e)
                Base.show_backtrace(stdout, Base.catch_backtrace())
                println()
            end
        end
        return
    end
    println("Running pipeline: $script")
    if script in keys(PIPELINES)
        for sub_script in PIPELINES[script]
            println("Running named script: $sub_script")
            runner_main(sub_script)
        end
        return
    end
    args = SCRIPTS[script]
    println("Running script with arguments:")
    println(join((repr(a) for a in args), " "))
    if endswith(args[1], ".sh")
        run(`$args`)
    else
        modname = replace(script, "/" => "__")
        modsym = Symbol("RunnerScript_$(modname)")
        @eval module $(modsym)
            using DrWatson: projectdir
            include(projectdir($(args[1])))
        end
        @eval begin
            $(Symbol("RunnerScript_$(modname)")).main($(args[2:end]...))
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    runner_main(ARGS[1], ARGS[2:end]...)
end
