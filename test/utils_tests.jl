include("shared_testsetup.jl")

using SciMLBase
using ChainRulesCore: ChainRulesCore as CRC

@testset "split_and_reshape" begin
    for (mode, aType, dev, ongpu) in MODES
        x1 = ones(Float32, 4, 4) |> aType
        x2 = fill(0.5f0, 2, 4) |> aType
        x3 = zeros(Float32, 1, 4) |> aType

        x = vcat(x1, x2, x3)
        split_idxs = Val(cumsum((0, size(x1, 1), size(x2, 1), size(x3, 1))))
        shapes = Val((size(x1, 1), size(x2, 1), size(x3, 1)))
        x_split = DEQs.split_and_reshape(x, split_idxs, shapes)

        @test x1 == x_split[1]
        @test x2 == x_split[2]
        @test x3 == x_split[3]

        @jet DEQs.split_and_reshape(x, split_idxs, shapes)
    end
end

@testset "flatten_vcat" begin
    for (_, aType, _, _) in MODES
        x1 = aType(fill(1.0f0, 1, 2))
        x2 = aType(fill(2.0f0, 2, 2))
        x3 = aType(fill(3.0f0, 1, 2))
        x4 = aType(fill(4.0f0, 1, 2))
        x = (x1, x2, x3, x4)
        for single in (x1, view(x1, :, :))
            inputs = (single,)
            expected = mapreduce(DEQs.flatten, vcat, inputs)
            actual = @inferred DEQs.flatten_vcat(inputs)
            @test actual == expected
            @test typeof(actual) === typeof(expected)
            @test (actual === single) == (expected === single)
        end
        @test (@inferred DEQs.flatten_vcat((x1, x2))) == aType(Float32[1 1; 2 2; 2 2])
        @test (@inferred DEQs.flatten_vcat(x)) == aType(Float32[1 1; 2 2; 2 2; 3 3; 4 4])
        @test DEQs.flatten_vcat(collect(x)) == aType(Float32[1 1; 2 2; 2 2; 3 3; 4 4])
        y1 = DEQs.flatten_vcat([x1])
        @test y1 == x1
        @test (y1 === x1) == (mapreduce(identity, vcat, [x1]) === x1)
        @test_throws DimensionMismatch DEQs.flatten_vcat((x1, aType(ones(Float32, 1, 3))))
        @jet DEQs.flatten_vcat(x)

        dx = only(Zygote.gradient(xs -> sum(abs2, DEQs.flatten_vcat(xs)), x))
        @test dx == map(xi -> 2 .* xi, x)
    end

    if VERSION < v"1.11"
        @test_throws MethodError DEQs.flatten_vcat(())
        @test_throws MethodError DEQs.flatten_vcat(Matrix{Float32}[])
    else
        @test_throws ArgumentError DEQs.flatten_vcat(())
        @test_throws ArgumentError DEQs.flatten_vcat(Matrix{Float32}[])
    end
    @test (@inferred DEQs.flatten_vcat((Float32[1, 2],))) == Float32[1; 2;;]
    x = (fill(2^24 + 1, 1, 1), zeros(Float32, 1, 1), zeros(Float64, 1, 1))
    y = DEQs.flatten_vcat(x)
    @test eltype(y) === Float64
    @test y == Float64[16_777_216; 0; 0;;]
end

@testset "flatten_vcat allocations" begin
    x = ntuple(i -> fill(Float32(i), 64, 16), 16)
    out = DEQs.flatten_vcat(x)
    @test (@allocated DEQs.flatten_vcat(x)) < 2 * sizeof(out)
end

@testset "split_and_reshape tuple" begin
    for (_, aType, _, _) in MODES
        x1 = aType(fill(1.0f0, 1, 4))
        x2 = aType(fill(2.0f0, 2, 4))
        x3 = aType(fill(3.0f0, 2, 1, 4))
        x4 = aType(fill(4.0f0, 4))
        x = (x1, x2, x3, x4)
        y = aType(repeat(Float32[1, 2, 2, 3, 3, 4], 1, 4))

        @test (@inferred DEQs.split_and_reshape(y, ())) == Union{}[]
        @test (@inferred DEQs.split_and_reshape(y, (x1,))) == [x1]
        y2 = copy(view(y, 1:3, :))
        @test (@inferred DEQs.split_and_reshape(y2, (x1, x2))) == [x1, x2]
        @test DEQs.split_and_reshape(y2, [x1, x2]) == [x1, x2]
        @test DEQs.split_and_reshape(y, x) == [x...]
        @test DEQs.split_and_reshape(y, (aType(zeros(Float32, 0, 4)), x1)) ==
            [aType(zeros(Float32, 0, 4)), x1]
        @test_throws DimensionMismatch DEQs.split_and_reshape(y, (aType(zeros(Float32, 6)),))
        @test_throws BoundsError DEQs.split_and_reshape(y2, (x2, x2))
        @jet DEQs.split_and_reshape(y, x)

        y_copy = copy(y)
        split = DEQs.split_and_reshape(y_copy, x)
        fill!(y_copy, 0)
        @test split == [x...]

        scales = (x1, x2, x3, aType(fill(4.0f0, 1, 4)))
        dx = only(Zygote.gradient(xs -> sum(abs2, DEQs.flatten_vcat(xs)), scales))
        @test dx == map(xi -> 2 .* xi, scales)
    end
end

@testset "flatten_vcat rrule with thunked cotangent" begin
    x = (ones(Float32, 4, 3), fill(0.5f0, 2, 3))
    y, pb = CRC.rrule(DEQs.flatten_vcat, x)
    ∂y = CRC.@thunk(2 .* y)
    _, ∂x = pb(∂y)
    @test ∂x[1] == fill(2.0f0, 4, 3)
    @test ∂x[2] == fill(1.0f0, 2, 3)
end

@testset "unrolled_mode check" begin
    @test SciMLBase._unwrap_val(DEQs.check_unrolled_mode(Val(10)))
    @test !SciMLBase._unwrap_val(DEQs.check_unrolled_mode(Val(0)))
    @test SciMLBase._unwrap_val(DEQs.check_unrolled_mode((; fixed_depth = Val(10))))
    @test !SciMLBase._unwrap_val(DEQs.check_unrolled_mode((; fixed_depth = Val(0))))
end

@testset "deep equilibrium solution" begin
    sol = @test_nowarn DeepEquilibriumSolution(
        randn(10), randn(10), randn(10), 0.4, 10, nothing
    )
    @test_nowarn println(sol)
end
