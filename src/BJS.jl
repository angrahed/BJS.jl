"""
    BJS

The imputation estimator of Borusyak, Jaravel and Spiess (2024), "Revisiting Event-Study
Designs: Robust and Efficient Estimation", for difference-in-differences with staggered
treatment adoption. [`did_imputation`](@ref) follows the Stata command of the same name;
[`eventstudy`](@ref) tabulates its coefficients by period and [`lincom`](@ref) combines them.
"""
module BJS

using Dates
using LinearAlgebra
using Printf: @printf
using StatsAPI
using StatsAPI: coef, vcov, stderror, coefnames, confint, coeftable, nobs, responsename
using StatsBase: CoefTable
using StatsFuns: normccdf, norminvcdf, fdistccdf
using Tables
using Random: Xoshiro
using RecipesBase: @recipe, @series
using PrecompileTools: @compile_workload, @setup_workload

export did_imputation, DIDImputation, ImputationError, eventstudy, lincom
export coef, vcov, stderror, coefnames, confint, coeftable, nobs, responsename

include("grouping.jl")
include("panel.jl")
include("design.jl")
include("solve.jl")
include("estimands.jl")
include("variance.jl")
include("result.jl")
include("post.jl")
include("api.jl")

@setup_workload begin
    units = repeat(1:40; inner = 8)
    periods = repeat(1:8; outer = 40)
    event = [u % 4 == 0 ? missing : 3 + u % 4 for u in units]
    x = sin.(units .* periods)
    y = 0.1 .* units .+ 0.2 .* periods .+ x .+ coalesce.(periods .>= event, false)
    data = (; y, i = units, t = periods, ei = event, x)
    data = merge(data, (; w = 1.0 .+ abs.(x), g = units .% 3))
    # Two tables whose observations are not the rows as they come: one sorted by period, so that
    # the panel is reordered, and one with an outcome missing, so that a row leaves the sample.
    # Reversing the rows would not do: each unit's rows would still lie together.
    byperiod = map(v -> v[sortperm(periods)], data)
    holed = merge(data, (; y = [r == 7 ? missing : v for (r, v) in enumerate(y)]))
    @compile_workload begin
        # Unit and period effects, for the three layouts of the table, with and without weights.
        for d in (data, byperiod, holed), weights in (nothing, :w)
            did_imputation(d, :y, :i, :t, :ei; weights)
            m = did_imputation(d, :y, :i, :t, :ei; weights, horizons = 0:2, pretrends = 2, controls = [:x], minn = 0)
            sprint(show, m)
            eventstudy(m); lincom(m, "tau1" => 1, "tau0" => -1)
            # Several outcomes on one sample.
            did_imputation(d, [:y, :x], :i, :t, :ei; weights, horizons = 0:2, pretrends = 2, minn = 0)
        end
        # The commonest other models, with and without weights: unit-specific trends, and a third fixed effect.
        for weights in (nothing, :w)
            did_imputation(data, :y, :i, :t, :ei; weights, unitcontrols = :t, horizons = 0:1, pretrends = 1, minn = 0, autosample = true)
            did_imputation(data, :y, :i, :t, :ei; weights, fe = (:i, :t, :g), horizons = 0:1, pretrends = 1, controls = [:x], minn = 0)
        end
        # Unit effects alone, and slopes that differ by period.
        did_imputation(data, :y, :i, :t, :ei; fe = (:i,), horizons = 0:1, pretrends = 1, controls = [:x], minn = 0)
        did_imputation(data, :y, :i, :t, :ei; timecontrols = :w, horizons = 0:1, pretrends = 1, controls = [:x], minn = 0)
        # The two ways of solving for fixed effects with many levels.
        try
            for solver in (:components, :iterative)
                SOLVER[] = solver
                for d in (data, byperiod)
                    did_imputation(d, :y, :i, :t, :ei; fe = (:i, "g#t"), horizons = 0:1, pretrends = 1, controls = [:x], minn = 0)
                end
                for weights in (nothing, :w)
                    did_imputation(data, :y, :i, :t, :ei; weights, fe = (:i, :t, :g), horizons = 0:1, pretrends = 1, controls = [:x], minn = 0)
                end
            end
        finally
            SOLVER[] = :auto
        end
    end
end

end
