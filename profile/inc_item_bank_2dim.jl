include("../record/inc_item_bank_2dim.jl")

using Profile


function main()
    rng = Xoshiro(42)
    (full_item_bank, abilities, responses) = dummy_full(
        rng,
        SimpleItemBankSpec(StdModel4PL(), VectorContinuousDomain(), BooleanResponse()),
        2;
        num_questions=1000,
        num_testees=1
    )

    params = item_bank_to_params(full_item_bank, 1000)
    system = CatJLSystem(params, responses)

    ## ComputerAdaptiveTesting.jl
    Profile.clear()
    @profile begin
        system()
    end
    VSCodeServer.view_profile()
end