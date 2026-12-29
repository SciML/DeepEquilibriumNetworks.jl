# Run on CPU with OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 julia --project=docs docs/test/basic_mnist_deq.jl
using Test

tutorial = joinpath(@__DIR__, "..", "src", "tutorials", "basic_mnist_deq.md")
for example in eachmatch(r"(?ms)^```@example basic_mnist_deq\n(.*?)^```$", read(tutorial, String))
    code = only(example.captures)
    startswith(code, "train_model(") && continue
    include_string(@__MODULE__, code, tutorial)
end

@testset "VCAB3 MNIST at the default dataset size" begin
    Random.seed!(3)
    model, ps, st = train_model(VCAB3(), :deq)
    _, validation_data = loadmnist(32, 0.8; nimages = 2500) |> gdev

    # Allow five percentage points below the tutorial's 70% target.
    @test accuracy(model, ps, st, validation_data) >= 0.65
end
