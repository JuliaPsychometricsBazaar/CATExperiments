using ComputerAdaptiveTesting: ComputerAdaptiveTesting, Aggregators, CatRules,
                               NextItemRules, Responses, Sim,
                               TerminationConditions, preallocate,
                               Stateful
using ComputerAdaptiveTesting.Aggregators: AbilityIntegrator,
                                           LikelihoodAbilityEstimator,
                                           MeanAbilityEstimator,
                                           ModeAbilityEstimator,
                                           PosteriorAbilityEstimator,
                                           distribution_estimator
using ComputerAdaptiveTesting.Comparison: Comparison, CatComparisonConfig,
                                          ReplayResponsesExecutionStrategy,
                                          run_comparison
using ComputerAdaptiveTesting.NextItemRules: AbilityVariance,
                                             ExpectationBasedItemCriterion,
                                             InformationItemCriterion,
                                             NextItemRule,
                                             PointResponseExpectation,
                                             DistributionResponseExpectation,
                                             PosteriorAbilityEstimator,
                                             LikelihoodWeightedItemCriterion,
                                             LikelihoodWeightedItemCategoryCriterion,
                                             PointItemCriterion,
                                             PointItemCategoryCriterion,
                                             LikelihoodAbilityEstimator,
                                             TotalItemInformation,
                                             RawEmpiricalInformationPointwiseItemCategoryCriterion,
                                             EmpiricalInformationPointwiseItemCategoryCriterion,
                                             ObservedInformationPointwiseItemCategoryCriterion,
                                             InformationItemCriterion
using ComputerAdaptiveTesting.ItemBanks: LogItemBank
using ComputerAdaptiveTesting.Responses: BareResponses
using ComputerAdaptiveTesting.TerminationConditions: RunForever
using ComputerAdaptiveTesting: Compat
using FittedItemBanks: FittedItemBanks,
                       ResponseType,
                       responses,
                       SimpleItemBankSpec,
                       StdModel4PL,
                       OneDimContinuousDomain,
                       BooleanResponse,
                       StdModel4PL,
                       OneDimContinuousDomain,
                       BooleanResponse,
                       convert_parameter_type
using FittedItemBanks.DummyData: dummy_full
using JSON3: JSON3
using RCall: RCall
using RIrtWrappers: require_mirtcat, require_catr
using CATExperiments: write_info, open_rec_writer
using PsychometricsBazaarBase: Integrators, Optimizers
using Random: Xoshiro
using StatsBase: sample
using IterTools: chain

MirtCat = require_mirtcat()
CatR = require_catr()

quick = "QUICK" in keys(ENV)
num_questions = quick ? 10 : 200

function mk_accurate_numtools()
    lo = BigFloat(-6.0)
    hi = BigFloat(6.0)
    rtol = BigFloat(1e-5)
    return (;
        integrator=Integrators.QuadGKIntegrator{BigFloat}(; lo, hi, rtol),
        optimizer=Optimizers.NativeOneDimOptimOptimizer{BigFloat, Optimizers.Brent}(; lo, hi, method=Optimizers.Brent(), rel_tol=rtol)
    )
end

function mk_mirtcat_compat_numtools()
    return (;
        integrator=Compat.MirtCAT.setup_integrator(),
        optimizer=Compat.MirtCAT.setup_optimizer(),
    )
end

function mk_catjl_abil_ests(numtools)
    retval = Dict()
    for (dist_ability_est, maybe_lh) in ((PosteriorAbilityEstimator(), ""), (LikelihoodAbilityEstimator(), "_lh"))
        ability_ests = (
            (MeanAbilityEstimator(dist_ability_est, numtools.integrator), "mean"),
            (ModeAbilityEstimator(dist_ability_est, numtools.optimizer), "mode"),
        )
        for (ability_est, nick) in ability_ests
            retval[Symbol(nick * maybe_lh)] = ability_est
        end
    end
    return retval
end

function mk_catjl_components(numtools)
    abil_ests = mk_catjl_abil_ests(numtools)
    posterior_abilest = PosteriorAbilityEstimator()
    lh_abilest = LikelihoodAbilityEstimator()
    est_next_item_rule_pairs = Dict()
    for (abil_est_nick, abil_est) in pairs(abil_ests)
        expectable_info_crits = []
        push!(expectable_info_crits, ("icc", InformationItemCriterion(abil_est)))
        # TODO: Could put everything icc equivalent here too
        for (comb_nick, comb) in (
            ("lwiccc_", iccc -> LikelihoodWeightedItemCategoryCriterion(iccc, numtools.integrator, distribution_estimator(abil_est))),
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
        # (ability_estimator, state_criterion) ->
        # DistributionExpectationBasedItemCriterion(distribution_estimator(ability_estimator),
        # FunctionIntegrator(numtools.integrator), state_criterion)
        resp_exp_nick_pairs = (
            (PointResponseExpectation(abil_est), "pointexp"),
            (DistributionResponseExpectation(distribution_estimator(abil_est), AbilityIntegrator(numtools.integrator)), "distexp")
        )
        for (resp_exp, resp_exp_nick) in resp_exp_nick_pairs
            est_next_item_rule_pairs[Symbol("$(abil_est_str)_exp_$(resp_exp_nick)_abilvar")] = (abil_est, preallocate(NextItemRule(
                ExpectationBasedItemCriterion(resp_exp, AbilityVariance(numtools.integrator, distribution_estimator(abil_est)))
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
                    numtools.integrator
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

function build_acc_catjl_systems(item_bank)
    cmps = mk_catjl_components(mk_accurate_numtools())
    retval = Dict()
    item_bank = convert_parameter_type(BigFloat, item_bank)
    log_item_bank = LogItemBank(item_bank)
    for (nick, (abil_est, next_item_rule)) in pairs(cmps)
        for (log_nick, cur_item_bank) in (("", item_bank), ("_log", log_item_bank))
            if isa(cur_item_bank, LogItemBank)
                break
            end
            full_nick = "catjl_acc_$(nick)$(log_nick)"
            retval[Symbol(full_nick)] = Stateful.StatefulCatRules(CatRules(;
                    next_item=next_item_rule,
                    termination_condition=RunForever(),
                    ability_estimator=abil_est
                ), cur_item_bank)
        end
    end
    return retval
end

function build_ok_catjl_systems(item_bank)
    cmps = mk_catjl_components(mk_mirtcat_compat_numtools())
    retval = Dict()
    for (nick, (abil_est, next_item_rule)) in pairs(cmps)
        full_nick = "catjl_ok_$(nick)"
        retval[Symbol(full_nick)] = Stateful.StatefulCatRules(CatRules(;
                next_item=next_item_rule,
                termination_condition=RunForever(),
                ability_estimator=abil_est
            ), item_bank)
    end
    return retval
end

function build_mirtcat_compat_catjl_systems(item_bank)
    retval = Dict()
    #log_item_bank = LogItemBank(item_bank)
    log_item_bank = item_bank
    for criteria in ("MEPV", "MI", "MEI", "MLWI", "MPWI")
        for method in ("EAP", "MAP", "ML")
            system_name = Symbol("catjl_mirtcatcompat_$(lowercase(criteria))_$(lowercase(method))")
            retval[system_name] = Stateful.StatefulCatRules(Compat.MirtCAT.assemble_rules(;
                criteria,
                method
            ), log_item_bank)
        end
    end
    return retval
end

function build_catr_compat_catjl_systems(item_bank)
    retval = Dict()
    for criterion in ("MFI", "bOpt", "MEPV", "MEI")
        for method in ("EAP", "BM", "ML")
            system_name = Symbol("catjl_catrcompat_$(lowercase(criterion))_$(lowercase(method))")
            retval[system_name] = Stateful.StatefulCatRules(Compat.CatR.assemble_rules(;
                criterion,
                method
            ), item_bank)
        end
    end
    return retval
end

function build_mirtcat_systems(item_bank)
    retval = Dict()
    for criterion in ("MEPV", "MI", "MLWI", "MPWI", "MEI")
        for method in ("EAP", "MAP", "ML", "WLE")
            system_name = Symbol("mirtcat_$(lowercase(criterion))_$(lowercase(method))")
            mirtcat_design = MirtCat.make_mirtcat(
                item_bank;
                criteria=criterion,
                method=method
            )[1]
            retval[system_name] = MirtCat.StatefulMirtCatNoRollbacks(mirtcat_design)
        end
    end
    return retval
end

function build_catr_systems(item_bank)
    retval = Dict()
    function add_system(name, criterion, method; kwargs...)
        retval[name] = CatR.StatefulCatR(
            item_bank;
            start_item=1,
            criterion=criterion,
            method=method,
            kwargs...
        )
    end
    for criterion in ("MFI", "bOpt", "thOpt", "MLWI", "MPWI", "MEI", "MEPV", "progressive", "proportional", "KL", "KLP", "GDI", "GDIP")
        for method in ("BM", "ML", "WL", "EAP", "ROB")
            system_name = "catr_$(lowercase(criterion))_$(lowercase(method))"
            add_system(Symbol(system_name), criterion, method)
            if criterion == "MEI"
                add_system(Symbol(system_name * "_fisher"), criterion, method; info_type="Fisher")
            end
        end
    end
    return retval
end

function record_4pl(outfn; filter_system=nothing)
    rng = Xoshiro(42)
    (item_bank, abilities, responses) = dummy_full(
        rng,
        SimpleItemBankSpec(StdModel4PL(), OneDimContinuousDomain(), BooleanResponse());
        num_questions=num_questions,
        num_testees=1
    )

    sample_size = min(20, num_questions)
    indices = sample(rng, 1:num_questions, sample_size; replace=false)
    replay_responses = BareResponses(
        ResponseType(item_bank),
        indices,
        responses[indices, 1]
    )
    strategy = ReplayResponsesExecutionStrategy(replay_responses)
    rules_iter = (
        (k, v) for (k, v) in chain(
            build_catr_compat_catjl_systems(item_bank),
            build_mirtcat_compat_catjl_systems(item_bank),
            build_mirtcat_systems(item_bank),
            build_catr_systems(item_bank),
            build_ok_catjl_systems(item_bank)
        )
        if filter_system === nothing || occursin(filter_system, String(k))
    )
    rules = (;
        # XXX: Problem estimating ability with BigFloat + QuadGK
        # XXX: Is the problem how quickly different quantities get promoted to BigFloat?
        # Over 60s: get_ability     catjl_acc_mean_mepv_distexp
        # Even more next_item       catjl_acc_mean_mepv_pointexp
        #build_acc_catjl_systems(item_bank)...,
        rules_iter...
    )

    open_rec_writer(outfn) do rw
        run_comparison(CatComparisonConfig(
            rules=rules,
            strategy=strategy,
            callback=info -> write_info(rw, info),
            skip_callback= (name, cat, phase) -> (
                (
                    (cat isa MirtCat.StatefulMirtCat) && (phase == :after_likelihood)
                )
            ),
            phases=Set((:after_next_item, :after_ranked_items, :after_item_criteria, :after_likelihood, :after_ability)),
            timeout=300.0,
            sample_points=collect(-6.0:0.1:6)
            #skips=Set((
        ))
        # Find the timing
        # Compare the ability estimate
        # Compare the best item
        # Compare the score of the best item
        # Find the rank of the best items according to the other

        #=strat = DecisionTreeExecutionStrategy(full_item_bank, 4)
        run_comparison(strat, configs)
        run(rw, systems, 32, item_bank_to_params(full_item_bank, 32), responses; write=false)

        for num_items in all_num_items
            next_systems = run(rw, systems, num_items, item_bank_to_params(full_item_bank, num_items), responses)
            @info "iterating" systems
            if isempty(next_systems)
                break
            end
            systems = next_systems
        end=#
    end
end

function main(outfn)
    # TODO: Check next item same for each pair of
    # catjl_catrcompat_ <-> catr_
    # catjl_mirtcatcompat_ <-> mirtcat_
    record_4pl(outfn)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS[1])
end
