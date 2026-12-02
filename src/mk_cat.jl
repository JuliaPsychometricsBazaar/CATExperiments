using ComputerAdaptiveTesting: Aggregators, NextItemRules, Stateful
using ComputerAdaptiveTesting.NextItemRules: preallocate
using ComputerAdaptiveTesting.Rules: CatRules
using ComputerAdaptiveTesting.TerminationConditions: RunForever
using ComputerAdaptiveTesting.Aggregators: LogSpace
using ComputerAdaptiveTesting.Comparison: SelfResetSystem, FullRebuildSystem
using FittedItemBanks: item_params
using PsychometricsBazaarBase: Integrators
using SuperFastCat: SuperFastCat
using RIrtWrappers: RIrtWrappers

const lo = -4.0
const hi = 4.0
const pts = 33

const MirtCAT = RIrtWrappers.require_mirtcat()
const CatR = RIrtWrappers.require_catr()


# Some components share trackers within one CAT, but replay systems need independent caches.
catjl_factory(rules::CatRules) = item_bank -> Stateful.StatefulCat(deepcopy(rules), item_bank)

function catjl_factory(ability_estimator, criterion)
    return catjl_factory(CatRules(;
        next_item=NextItemRules.NextItemRule(criterion),
        termination_condition=RunForever(),
        ability_estimator,
    ))
end

function mirtcat_factory(; kwargs...)
    return item_bank -> MirtCAT.StatefulMirtCatNoRollbacks(
        first(MirtCAT.make_mirtcat(item_bank; kwargs...)),
    )
end

catr_factory(; kwargs...) = item_bank -> CatR.StatefulCatR(item_bank; start_item=1, kwargs...)

function mk_cat_jl(use_log, evaluation...)
    integrator = Integrators.even_grid(lo, hi, pts)
    if use_log
        ability_distribution = Aggregators.PosteriorAbilityEstimator(LogSpace())
    else
        ability_distribution = Aggregators.PosteriorAbilityEstimator()
    end
    tracker = Aggregators.AbilityTracker(
        Aggregators.GriddedAbilityTracker, ability_distribution, integrator, evaluation...)
    ability_integrator = Aggregators.AbilityIntegrator(integrator, tracker)
    ability_estimator = Aggregators.MeanAbilityEstimator(ability_distribution, ability_integrator)
    next_item_rule = preallocate(
        NextItemRules.FixedFirstItem(1,
            NextItemRules.ItemCriterionRule(
                ability_estimator,
                NextItemRules.AbilityVariance(ability_distribution, ability_integrator),
            )
        )
    )
    return SelfResetSystem(catjl_factory(ability_estimator, next_item_rule))
end

mk_cat(::Val{:cat1d}, ::Val{:catjllog}) = mk_cat_jl(true)
mk_cat(::Val{:cat1d}, ::Val{:catjl}) = mk_cat_jl(false)
mk_cat(::Val{:cat1d}, ::Val{:catjlhybrid}) = mk_cat_jl(true, Aggregators.LinearEvaluation())

function mk_cat(::Val{:cat1d}, ::Val{:mirtcat})
    return SelfResetSystem(mirtcat_factory(;
        criteria="MEPV", method="EAP", start_item=1, quadpts=pts, theta_range=(lo, hi),
    ))
end

function mk_cat(::Val{:cat1d}, ::Val{:catr})
    return catr_factory(; criterion="MEPV", method="EAP", lower=lo, upper=hi, nqp=pts)
end

function mk_cat(::Val{:cat1d}, ::Val{:superfastcat})
    function mk_cat(item_bank)
        params = Matrix{Float64}(undef, length(item_bank), 4)
        for index in eachindex(item_bank)
            item = item_params(item_bank, index)
            params[index, :] .= (
                item.difficulty,
                item.discrimination / SuperFastCat.logistic_normal_scaler,
                item.guess,
                item.slip,
            )
        end
        SuperFastCat.FixedRectSimState(
            params,
            _ -> false,
            11;
            quadpts=pts,
            theta_lo=Float32(lo),
            theta_hi=Float32(hi),
        )
    end
    return FullRebuildSystem(mk_cat)
end

function mk_cat(::Val{:cat2d}, ::Val{:catjl})
    return FullRebuildSystem() do item_bank
        integrator = Integrators.even_grid([-6.0, -6.0], [6.0, 6.0], 31)
        ability_estimator = Aggregators.MeanAbilityEstimator(
            Aggregators.LikelihoodAbilityEstimator(), Aggregators.AbilityIntegrator(integrator),
        )
        next_item = preallocate(NextItemRules.NextItemRule(NextItemRules.DRuleItemCriterion(ability_estimator)))
        rules = CatRules(;
            next_item,
            termination_condition=RunForever(),
            ability_estimator,
            ability_tracker=Aggregators.PointAbilityTracker(ability_estimator, [NaN, NaN]),
        )
        Stateful.StatefulCat(rules, item_bank)
    end
end

mk_cat(::Val{:cat2d}, ::Val{:mirtcat}) = mirtcat_factory(; criteria="DPrule")
