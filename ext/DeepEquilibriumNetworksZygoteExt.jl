module DeepEquilibriumNetworksZygoteExt

using DeepEquilibriumNetworks: DeepEquilibriumNetwork
using Lux: Chain, Dense, Parallel
using LuxCore: LuxCore
using NonlinearSolve: NewtonRaphson
using PrecompileTools: @compile_workload, @setup_workload
using Random: Xoshiro
using Zygote: Zygote

@setup_workload begin
    @compile_workload begin
        # Match the documented quick-start Zygote gradient path.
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
        y = ones(Float32, 2, 3)
        _ = Zygote.gradient(p -> sum(abs2, first(model(x, p, st)) .- y), ps)
    end
end

end
