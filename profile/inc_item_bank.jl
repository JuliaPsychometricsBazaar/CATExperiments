using CATExperiments: dummy_4pl, mk_cat
using ComputerAdaptiveTesting: Stateful
using ComputerAdaptiveTesting.Comparison: init_cat
using Profile
using Random: Xoshiro

function profilecatsuperfastcat()
    Profile.init(; delay=0.00002)
    item_bank, _, responses = dummy_4pl(Xoshiro(42), 100000)

    for name in (:catjl, :superfastcat)
        cat = init_cat(mk_cat(Val(:cat1d), Val(name)), item_bank)
        for index in 1:10
            Stateful.add_response!(cat, index, responses[index, 1])
        end
        Stateful.next_item(cat)
        Profile.clear()
        @profile Stateful.next_item(cat)
        VSCodeServer.view_profile()
    end
end
