module MkCat1dMEPV

using ComputerAdaptiveTesting: ComputerAdaptiveTesting, Aggregators,
                                NextItemRules, CatRules,
                                TerminationConditions, preallocate
using ComputerAdaptiveTesting.Aggregators: LogSpace
using ComputerAdaptiveTesting.Comparison: SelfResetSystem, FullRebuildSystem
using ComputerAdaptiveTesting: Stateful
using FittedItemBanks: item_params
using PsychometricsBazaarBase: Integrators
using SuperFastCat: SuperFastCat
using RIrtWrappers: RIrtWrappers

import ..mk_cat

const lo = -4.0
const hi = 4.0
const pts = 33

MirtCAT = RIrtWrappers.require_mirtcat()
CatR = RIrtWrappers.require_catr()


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
    function mk_cat(item_bank)
        return Stateful.StatefulCat(CatRules(;
            next_item=next_item_rule,
            termination_condition=TerminationConditions.RunForever(),
            ability_estimator=ability_estimator
        ), item_bank)
    end
    return SelfResetSystem(mk_cat)
end

mk_cat(::Val{:cat1d}, ::Val{:catjllog}) = mk_cat_jl(true)
mk_cat(::Val{:cat1d}, ::Val{:catjl}) = mk_cat_jl(false)
mk_cat(::Val{:cat1d}, ::Val{:catjlhybrid}) = mk_cat_jl(true, Aggregators.LinearEvaluation())

function mk_cat(::Val{:cat1d}, ::Val{:mirtcat})
    function mk_cat(item_bank)
        MirtCAT.StatefulMirtCatNoRollbacks(MirtCAT.make_mirtcat(
            item_bank;
            criteria="MEPV",
            method="EAP",
            start_item=1,
            quadpts=pts,
            theta_range=(lo, hi),
        )[1])
    end
    return SelfResetSystem(mk_cat)
end

function mk_cat(::Val{:cat1d}, ::Val{:catr})
    function mk_cat(item_bank)
        CatR.StatefulCatR(
            item_bank;
            start_item=1,
            criterion="MEPV",
            method="EAP",
            lower=lo,
            upper=hi,
            nqp=pts,
        )
    end
    return mk_cat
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

end
