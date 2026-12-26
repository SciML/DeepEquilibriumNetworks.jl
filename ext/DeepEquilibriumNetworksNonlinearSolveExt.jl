module DeepEquilibriumNetworksNonlinearSolveExt

using DeepEquilibriumNetworks: DeepEquilibriumNetwork
using Lux: Chain, Dense, Parallel
using LuxCore: LuxCore
using NonlinearSolve: NewtonRaphson
using PrecompileTools: @compile_workload, @setup_workload
using Random: Xoshiro

@setup_workload begin
    @compile_workload begin
        # Match the documented quick-start forward path (Chain + NewtonRaphson).
        rng = Xoshiro(0)
        model = Chain(
            Dense(2 => 2),
            DeepEquilibriumNetwork(
                Parallel(
                    +, Dense(2 => 2; use_bias = false), Dense(2 => 2; use_bias = false)
                ),
                NewtonRaphson(),
            ),
        )
        ps, st = LuxCore.setup(rng, model)
        x = ones(Float32, 2, 3)
        _ = model(x, ps, st)
    end
end

end
