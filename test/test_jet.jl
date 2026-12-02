using JET
using DecisionAnalysis
using Test

@testset "JET static analysis" begin
    JET.test_package(DecisionAnalysis; target_modules = (DecisionAnalysis,), toplevel_logger = nothing)
end
