using ComputerAdaptiveTesting: Compat
using ComputerAdaptiveTesting.Aggregators: AbilityIntegrator, LikelihoodAbilityEstimator,
    MeanAbilityEstimator, ModeAbilityEstimator, PosteriorAbilityEstimator, distribution_estimator
using ComputerAdaptiveTesting.NextItemRules: AbilityCovarianceStateMultiCriterion,
    AbilityVariance, DeterminantScalarizer, DistributionResponseExpectation, DRuleItemCriterion,
    EmpiricalInformationPointwiseItemCategoryCriterion, ExpectationBasedItemCriterion,
    InformationItemCriterion, LikelihoodWeightedItemCategoryCriterion, LikelihoodWeightedItemCriterion,
    NextItemRule, ObservedInformationPointwiseItemCategoryCriterion, PointItemCategoryCriterion,
    PointItemCriterion, PointResponseExpectation, RawEmpiricalInformationPointwiseItemCategoryCriterion,
    ScalarizedStateCriterion, TotalItemInformation, TraceScalarizer, TRuleItemCriterion
using PsychometricsBazaarBase: Optimizers

function agreement_ability_estimators(integrator, optimizer; ncomp=0)
    posterior = PosteriorAbilityEstimator(; ncomp)
    likelihood = LikelihoodAbilityEstimator()
    return (
        mean=MeanAbilityEstimator(posterior, integrator),
        mode=ModeAbilityEstimator(posterior, optimizer),
        mean_lh=MeanAbilityEstimator(likelihood, integrator),
        mode_lh=ModeAbilityEstimator(likelihood, optimizer),
    )
end

function criterion_method_factories(make_factory, prefix, criteria, methods)
    return Dict(
        Symbol(prefix, '_', lowercase(criterion), '_', lowercase(method)) =>
            make_factory(criterion, method)
        for criterion in criteria for method in methods
    )
end

function mirtcat_factories(criteria)
    return criterion_method_factories("mirtcat", criteria, ("EAP", "MAP", "ML", "WLE")) do criteria, method
        mirtcat_factory(; criteria, method)
    end
end

function catjl_factories(prefix, components)
    return Dict(
        Symbol(prefix, '_', name) => catjl_factory(ability_estimator, criterion)
        for (name, (ability_estimator, criterion)) in pairs(components)
    )
end

function agreement_4pl_components(integrator, optimizer)
    abil_ests = agreement_ability_estimators(integrator, optimizer)
    est_next_item_rule_pairs = Dict()
    for (abil_est_nick, abil_est) in pairs(abil_ests)
        expectable_info_crits = Tuple{String, Union{NextItemRules.ItemCriterion, NextItemRules.ItemCategoryCriterion}}[
            ("icc", InformationItemCriterion(abil_est)),
        ]
        for (comb_nick, comb) in (
            ("lwiccc_", iccc -> LikelihoodWeightedItemCategoryCriterion(iccc, integrator, distribution_estimator(abil_est))),
            ("piccc_", iccc -> PointItemCategoryCriterion(iccc, abil_est)),
        )
            for (iccc_nick, iccc) in (
                ("reipicc", RawEmpiricalInformationPointwiseItemCategoryCriterion),
                ("eipicc", EmpiricalInformationPointwiseItemCategoryCriterion),
                ("oipicc", ObservedInformationPointwiseItemCategoryCriterion)
            )
                push!(expectable_info_crits, ("$(comb_nick)$(iccc_nick)", comb(iccc())))
            end
        end

        abil_est_str = String(abil_est_nick)
        resp_exp_nick_pairs = (
            (PointResponseExpectation(abil_est), "pointexp"),
            (DistributionResponseExpectation(distribution_estimator(abil_est), AbilityIntegrator(integrator)), "distexp")
        )
        for (resp_exp, resp_exp_nick) in resp_exp_nick_pairs
            est_next_item_rule_pairs[Symbol("$(abil_est_str)_exp_$(resp_exp_nick)_abilvar")] = (abil_est, preallocate(NextItemRule(
                ExpectationBasedItemCriterion(resp_exp, AbilityVariance(integrator, distribution_estimator(abil_est)))
            )))
            for (info_nick, info_crit) in expectable_info_crits
                est_next_item_rule_pairs[Symbol("$(abil_est_str)_exp_$(resp_exp_nick)_$(info_nick)")] = (abil_est, preallocate(NextItemRule(
                    ExpectationBasedItemCriterion(resp_exp, info_crit)
                )))
            end
        end
        est_next_item_rule_pairs[Symbol("$(abil_est_str)_iic")] = (abil_est, InformationItemCriterion(abil_est))
        # All equivalent to icc
        for (info_nick, info_crit) in (
            ("tic_reipicc", TotalItemInformation(RawEmpiricalInformationPointwiseItemCategoryCriterion())),
            ("tic_eipicc", TotalItemInformation(EmpiricalInformationPointwiseItemCategoryCriterion())),
            ("tic_oipicc", TotalItemInformation(ObservedInformationPointwiseItemCategoryCriterion())),
        )
            est_next_item_rule_pairs[Symbol("$(abil_est_str)_lwic_$(info_nick)")] = (abil_est,
                LikelihoodWeightedItemCriterion(
                    info_crit,
                    distribution_estimator(abil_est),
                    integrator
                )
            )
            est_next_item_rule_pairs[Symbol("$(abil_est_str)_pic_$(info_nick)")] = (abil_est,
                PointItemCriterion(
                    info_crit,
                    abil_est
                )
            )
        end
    end
    return est_next_item_rule_pairs
end

function agreement_4pl_systems(; filter_system=nothing)
    integrator = Compat.MirtCAT.setup_integrator()
    optimizer = Compat.MirtCAT.setup_optimizer()
    systems = Dict{Symbol, Function}(catjl_factories("catjl_ok", agreement_4pl_components(integrator, optimizer)))

    merge!(systems, mirtcat_factories(("MEPV", "MI", "MLWI", "MPWI", "MEI")))
    merge!(systems, criterion_method_factories(
        "catjl_mirtcatcompat", ("MEPV", "MI", "MEI", "MLWI", "MPWI"), ("EAP", "MAP", "ML"),
    ) do criteria, method
        item_bank -> Stateful.StatefulCat(Compat.MirtCAT.assemble_rules(; criteria, method), item_bank)
    end)
    merge!(systems, criterion_method_factories(
        "catjl_catrcompat", ("MFI", "bOpt", "MEPV", "MEI"), ("EAP", "BM", "ML"),
    ) do criterion, method
        item_bank -> Stateful.StatefulCat(Compat.CatR.assemble_rules(; criterion, method), item_bank)
    end)

    catr_methods = ("BM", "ML", "WL", "EAP", "ROB")
    catr_criteria = ("MFI", "bOpt", "thOpt", "MLWI", "MPWI", "MEI", "MEPV",
        "progressive", "proportional", "KL", "KLP", "GDI", "GDIP")
    merge!(systems, criterion_method_factories("catr", catr_criteria, catr_methods) do criterion, method
        catr_factory(; criterion, method)
    end)
    for method in catr_methods
        systems[Symbol("catr_mei_", lowercase(method), "_fisher")] =
            catr_factory(; criterion="MEI", method, info_type="Fisher")
    end

    if filter_system !== nothing
        filter!(pair -> occursin(filter_system, String(first(pair))), systems)
    end
    return systems
end

function agreement_2d_systems()
    lo = [-6.0, -6.0]
    hi = [6.0, 6.0]
    pts = Compat.MirtCAT.mirtcat_quadpts(2)
    integrator = Integrators.even_grid(lo, hi, pts; impl=Integrators.IterativeFixedGridIntegrator)
    matint = Integrators.even_grid(lo, hi, pts; impl=Integrators.IterativeFixedGridIntegrator)
    optimizer = Optimizers.even_grid(lo, hi, pts)
    components = Dict()
    for (name, ability_estimator) in pairs(agreement_ability_estimators(integrator, optimizer; ncomp=2))
        components[Symbol(name, "_drule")] = (ability_estimator, DRuleItemCriterion(ability_estimator))
        components[Symbol(name, "_trule")] = (ability_estimator, TRuleItemCriterion(ability_estimator))
        covariance = AbilityCovarianceStateMultiCriterion(distribution_estimator(ability_estimator), matint)
        for (suffix, scalarizer) in (("_mepv_det", DeterminantScalarizer()), ("_mepv_tr", TraceScalarizer()))
            criterion = ExpectationBasedItemCriterion(
                PointResponseExpectation(ability_estimator), ScalarizedStateCriterion(covariance, scalarizer),
            )
            components[Symbol(name, suffix)] = (ability_estimator, criterion)
        end
    end

    return merge(
        catjl_factories("catjl", components),
        mirtcat_factories(("Drule", "Trule", "Arule", "Erule", "Wrule",
            "DPrule", "TPrule", "APrule", "EPrule", "WPrule")),
    )
end

skip_mirtcat_likelihood(_, cat, phase) = phase === :after_likelihood && cat isa MirtCAT.StatefulMirtCat
