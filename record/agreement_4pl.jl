using ComputerAdaptiveTesting: ComputerAdaptiveTesting, Aggregators, CatRules,
                               NextItemRules, Responses, Sim,
                               TerminationConditions, preallocate,
                               Stateful
using ComputerAdaptiveTesting.Aggregators: AbilityIntegrator,
                                           LikelihoodAbilityEstimator,
                                           MeanAbilityEstimator,
                                           ModeAbilityEstimator,
                                           PriorAbilityEstimator,
                                           distribution_estimator
using ComputerAdaptiveTesting.Comparison: Comparison, CatComparisonConfig,
                                          ReplayResponsesExecutionStrategy,
                                          run_comparison
using ComputerAdaptiveTesting.NextItemRules: AbilityVarianceStateCriterion,
                                             ExpectationBasedItemCriterion,
                                             InformationItemCriterion,
                                             NextItemRule,
                                             mirtcat_quadpts,
                                             PointResponseExpectation,
                                             DistributionResponseExpectation
using ComputerAdaptiveTesting.ItemBanks: LogItemBank
using ComputerAdaptiveTesting.Responses: BareResponses
using ComputerAdaptiveTesting.TerminationConditions: RunForeverTerminationCondition
using FittedItemBanks: FittedItemBanks,
                       ResponseType,
                       responses,
                       SimpleItemBankSpec,
                       StdModel4PL,
                       OneDimContinuousDomain,
                       BooleanResponse,
                       StdModel4PL,
                       OneDimContinuousDomain,
                       BooleanResponse
using FittedItemBanks.DummyData: dummy_full
using JSON3: JSON3
using RCall: RCall
using RIrtWrappers: require_mirtcat, require_catr
using CATExperiments: write_info, open_rec_writer
using PsychometricsBazaarBase: Integrators, Optimizers
using Random: Xoshiro
using StatsBase: sample

MirtCat = require_mirtcat()
CatR = require_catr()

quick = "QUICK" in keys(ENV)
num_questions = quick ? 10 : 200

function item_bank_to_params(item_bank)
    return [
        item_bank.inner_bank.inner_bank.difficulties,
        item_bank.inner_bank.inner_bank.discriminations,
        item_bank.inner_bank.guesses,
        item_bank.slips,
    ]
end

function mk_catjl_numtools()
    return (;
        integrator=Integrators.even_grid(-6.0, 6.0, mirtcat_quadpts(1)),
        optimizer=Optimizers.even_grid(-6.0, 6.0, mirtcat_quadpts(1)),
    )
end

function mk_catjl_abil_ests(numtools)
    retval = Dict()
    for (dist_ability_est, maybe_lh) in ((PriorAbilityEstimator(), ""), (LikelihoodAbilityEstimator(), "_lh"))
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

function mk_catjl_components()
    numtools = mk_catjl_numtools()
    abil_ests = mk_catjl_abil_ests(numtools)
    est_next_item_rule_pairs = Dict()
    for (abil_est_nick, abil_est) in pairs(abil_ests)
        abil_est_str = String(abil_est_nick)
        # (ability_estimator, state_criterion) ->
        # DistributionExpectationBasedItemCriterion(distribution_estimator(ability_estimator),
        # FunctionIntegrator(numtools.integrator), state_criterion)
        resp_exp_nick_pairs = (
            (PointResponseExpectation(abil_est), "pointexp"),
            (DistributionResponseExpectation(distribution_estimator(abil_est), AbilityIntegrator(numtools.integrator)), "distexp")
        )
        for (resp_exp, resp_exp_nick) in resp_exp_nick_pairs
            next_item_rule = NextItemRule(
                ExpectationBasedItemCriterion(resp_exp, AbilityVarianceStateCriterion(numtools.integrator, distribution_estimator(abil_est)))
            )
            next_item_rule = preallocate(next_item_rule)
            est_next_item_rule_pairs[Symbol("$(abil_est_str)_mepv_$(resp_exp_nick)")] = (abil_est, next_item_rule)
            next_item_rule = NextItemRule(
                ExpectationBasedItemCriterion(resp_exp, InformationItemCriterion(abil_est))
            )
            next_item_rule = preallocate(next_item_rule)
            est_next_item_rule_pairs[Symbol("$(abil_est_str)_mei_$(resp_exp_nick)")] = (abil_est, next_item_rule)
        end
        est_next_item_rule_pairs[Symbol("$(abil_est_str)_mi")] = (abil_est, InformationItemCriterion(abil_est))
    end
    return est_next_item_rule_pairs
end

function build_catjl_systems(item_bank)
    cmps = mk_catjl_components()
    retval = Dict()
    log_item_bank = LogItemBank(item_bank)
    for (nick, (abil_est, next_item_rule)) in pairs(cmps)
        for (log_nick, cur_item_bank) in (("", item_bank), ("_log", log_item_bank))
            if isa(cur_item_bank, LogItemBank)
                continue

            end
            retval[Symbol("catjl_$(nick)$(log_nick)")] = Stateful.StatefulCatConfig(CatRules(;
                    next_item=next_item_rule,
                    termination_condition=RunForeverTerminationCondition(),
                    ability_estimator=abil_est
                ), cur_item_bank)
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
    for criterion in ("MFI", "bOpt", "thOpt", "MLWI", "MPWI", "MEI", "MEPV", "progressive", "proportional", "KL", "KLP", "GDI", "GDIP")
        for method in ("BM", "ML", "WL", "EAP", "ROB")
            system_name = Symbol("catr_$(lowercase(criterion))_$(lowercase(method))")
            retval[system_name] = CatR.StatefulCatR(
                item_bank;
                start_item=1,
                criterion=criterion,
                method=method,
            )
        end
    end
    return retval
end

function record_4pl(outfn)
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

    open_rec_writer(outfn) do rw
        run_comparison(CatComparisonConfig(
            rules=(;
                build_catjl_systems(item_bank)...,
                build_mirtcat_systems(item_bank)...,
                build_catr_systems(item_bank)...
            ),
            strategy=strategy,
            callback=info -> write_info(rw, info),
            skip_callback= (name, cat, phase) -> (
                (cat isa CatR.StatefulCatR) && (
                (phase in (:before_ranked_items, :before_item_criteria, :after_ranked_items, :after_item_criteria))
            )),
            phases=Set((:after_next_item, :after_ranked_items, :after_item_criteria, :after_ability))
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
    record_4pl(outfn)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS[1])
end
