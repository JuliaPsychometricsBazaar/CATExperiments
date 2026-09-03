using ComputerAdaptiveTesting: ComputerAdaptiveTesting, Aggregators, CatRules,
                               NextItemRules, Responses, Sim, Stateful,
                               TerminationConditions
using ComputerAdaptiveTesting.Aggregators: LikelihoodAbilityEstimator,
                                           MeanAbilityEstimator,
                                           ModeAbilityEstimator,
                                           PosteriorAbilityEstimator,
                                           distribution_estimator
using ComputerAdaptiveTesting.Comparison: Comparison, CatComparisonConfig,
                                          ReplayResponsesExecutionStrategy,
                                          run_comparison
using ComputerAdaptiveTesting.NextItemRules: AbilityCovarianceStateMultiCriterion,
                                             DRuleItemCriterion,
                                             DeterminantScalarizer,
                                             DistributionResponseExpectation,
                                             PointResponseExpectation,
                                             ScalarizedStateCriterion,
                                             TRuleItemCriterion,
                                             TraceScalarizer
using ComputerAdaptiveTesting.Compat.MirtCAT: mirtcat_quadpts
using ComputerAdaptiveTesting.Responses: BareResponses
using ComputerAdaptiveTesting.TerminationConditions: RunForever
using PsychometricsBazaarBase: Integrators, Optimizers
using FittedItemBanks: FittedItemBanks, ResponseType, SimpleItemBankSpec,
                       VectorContinuousDomain, responses, StdModel4PL, OneDimContinuousDomain, BooleanResponse
using FittedItemBanks.DummyData: dummy_full
using JSON3: JSON3
using RCall: RCall
using RIrtWrappers: RIrtWrappers
using CATExperiments: write_info, open_rec_writer
using Random: Xoshiro
using StatsBase: sample

# Missing method in ComputerAdaptiveTesting v0.4.1: run_comparison with the
# default timeout=Inf builds a NullWatchdog, but start! only accepts WatchdogTask
Comparison.start!(f, ::Comparison.NullWatchdog) = f()

RIrtWrappersExt = Base.get_extension(RIrtWrappers, :ComputerAdaptiveTestingExt)
@assert RIrtWrappersExt !== nothing
MirtCat = RIrtWrappersExt.MirtCAT

quick = "QUICK" in keys(ENV)
num_questions = quick ? 10 : 200

function mk_2d_catjl_numtools()
    return (;
        integrator=Integrators.even_grid([-6.0, -6.0], [6.0, 6.0], mirtcat_quadpts(2); impl=Integrators.IterativeFixedGridIntegrator),
        matint=Integrators.even_grid([-6.0, -6.0], [6.0, 6.0], mirtcat_quadpts(2); impl=Integrators.IterativeFixedGridIntegrator),
        #Integrators.HCubatureIntegrator([-6.0, -6.0], [6.0, 6.0]),
        optimizer=Optimizers.even_grid([-6.0, -6.0], [6.0, 6.0], mirtcat_quadpts(2)),
    )
end

function mk_2d_catjl_abil_ests(numtools)
    # XXX: Copy pasted
    retval = Dict()
    for (dist_ability_est, maybe_lh) in ((PosteriorAbilityEstimator(ncomp=2), ""), (LikelihoodAbilityEstimator(), "_lh"))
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

function mk_2d_catjl_components()
    numtools = mk_2d_catjl_numtools()
    abil_ests = mk_2d_catjl_abil_ests(numtools)
    est_next_item_rule_pairs = Dict()
    for (abil_est_nick, abil_est) in pairs(abil_ests)
        abil_est_str = String(abil_est_nick)
        est_next_item_rule_pairs[Symbol("$(abil_est_str)_drule")] = (abil_est, DRuleItemCriterion(abil_est))
        est_next_item_rule_pairs[Symbol("$(abil_est_str)_trule")] = (abil_est, TRuleItemCriterion(abil_est))
        dist_est = distribution_estimator(abil_est)
        est_next_item_rule_pairs[Symbol("$(abil_est_str)_mepv_det")] = (
            abil_est,
            ScalarizedStateCriterion(AbilityCovarianceStateMultiCriterion(dist_est, numtools.matint), DeterminantScalarizer())
        )
        est_next_item_rule_pairs[Symbol("$(abil_est_str)_mepv_tr")] = (
            abil_est,
            ScalarizedStateCriterion(AbilityCovarianceStateMultiCriterion(dist_est, numtools.matint), TraceScalarizer())
        )
    end
    return est_next_item_rule_pairs
end

function build_2d_catjl_systems(item_bank)
    cmps = mk_2d_catjl_components()
    retval = Dict()
    for (nick, (abil_est, next_item_rule)) in pairs(cmps)
        retval[Symbol("catjl_$(nick)")] = Stateful.StatefulCatRules(CatRules(;
                next_item=next_item_rule,
                termination_condition=RunForever(),
                ability_estimator=abil_est
            ), item_bank)
    end
    return retval
end

function build_2d_mirtcat_systems(mirtcat_item_bank)
    retval = Dict()
    for criterion in ("Drule", "Trule", "Arule", "Erule", "Wrule", "DPrule", "TPrule", "APrule", "EPrule", "WPrule")
        for method in ("EAP", "MAP", "ML", "WLE")
            system_name = Symbol("mirtcat_$(lowercase(criterion))_$(lowercase(method))")
            mirtcat_design = MirtCat.make_mirtcat(
                mirtcat_item_bank;
                criteria=criterion,
                method=method
            )[1]
            retval[system_name] = MirtCat.StatefulMirtCatNoRollbacks(mirtcat_design)
        end
    end
    return retval
end

function record_2d(outfn)
    rng = Xoshiro(42)
    (item_bank, abilities, responses) = dummy_full(
        rng,
        SimpleItemBankSpec(StdModel4PL(), VectorContinuousDomain(), BooleanResponse()),
        2;
        num_questions=num_questions,
        num_testees=1
    )

    num_responses = max(div(num_questions, 10), 2)
    indices = sample(rng, 1:num_questions, num_responses; replace=false)
    replay_responses = BareResponses(
        ResponseType(item_bank),
        indices,
        responses[indices, 1]
    )
    strategy = ReplayResponsesExecutionStrategy(replay_responses)

    open_rec_writer(outfn) do rw
        run_comparison(CatComparisonConfig(
            rules=(;
                build_2d_catjl_systems(item_bank)...,
                build_2d_mirtcat_systems(item_bank)...
            ),
            strategy=strategy,
            callback=info -> write_info(rw, info),
            phases=Set((:after_next_item, :after_ranked_items, :after_item_criteria, :after_ability))
        ))
    end
end

function main(outfn)
    record_2d(outfn)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS[1])
end
