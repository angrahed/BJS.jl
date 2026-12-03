# BJS.jl against Stata's did_imputation on two models with many fixed effects, each on 180,000
# rows: unit, period and 15,000 firm effects, and unit and 12,000 cell-by-period effects.
# Run from the package root:
#   julia --project=. benchmark/fe_bench.jl data      writes the two panels to benchmark/data
#   (cd benchmark && stata-mp -b do stata_fe_bench.do)  runs Stata on them
#   julia --project=. benchmark/fe_bench.jl           times BJS.jl and compares
using BJS, Logging, Printf, Random

function panel(levels; units = 30_000, periods = 6)
    rng = Xoshiro(1)
    i = repeat(1:units; inner = periods); t = repeat(1:periods; outer = units)
    ei = [u % 3 == 0 ? missing : 3 + u % (periods - 3) for u in i]
    firm = rand(rng, 1:levels, units * periods)                 # changes from row to row
    cell = repeat(rand(rng, 1:levels, units); inner = periods)  # fixed within the unit
    x = randn(rng, units * periods)
    y = randn(rng, units * periods) .+ 0.5 .* x .+ 0.01 .* firm ./ levels .+ coalesce.(t .>= ei, false)
    return (; y, i, t, ei, firm, cell, x)
end

const CASES = ["firm" => (levels = 15_000, fe = (:i, :t, :firm)), "cell" => (levels = 2_000, fe = (:i, "cell#t"))]
dir = @__DIR__

if get(ARGS, 1, "") == "data"
    mkpath(joinpath(dir, "data"))
    for (tag, case) in CASES
        d = panel(case.levels)
        open(joinpath(dir, "data", "panel_fe_$tag.csv"), "w") do io
            println(io, join(keys(d), ','))
            for r in eachindex(d.y)
                println(io, join((ismissing(v[r]) ? "" : v[r] isa AbstractFloat ? repr(v[r]) : string(v[r]) for v in values(d)), ','))
            end
        end
    end
    exit()
end

# Stata's estimates and seconds, by case and setting (0: default tolerance, 1: tol(1e-10)).
stata = Dict{String,Dict{String,NTuple{3,Float64}}}()
for line in readlines(joinpath(dir, "results", "stata_fe.csv"))[2:end]
    case, name, b, se, seconds = strip.(split(line, ','))
    get!(stata, case, Dict())[name] = (parse(Float64, b), se == "." ? NaN : parse(Float64, se), parse(Float64, seconds))
end

median(v) = sort(v)[(length(v) + 1) ÷ 2]
quiet(f) = with_logger(f, NullLogger())
@printf("180000 rows, %d threads\n", Threads.nthreads())
@printf("%-5s %-10s %9s %9s %7s %12s %12s\n", "case", "Stata tol", "Stata s", "median s", "ratio", "max diff b", "max diff se")
for (tag, case) in CASES
    d = panel(case.levels)
    run() = quiet(() -> did_imputation(d, :y, :i, :t, :ei; fe = case.fe, autosample = true, horizons = 0:2, pretrends = 1, controls = [:x]))
    m = run()
    seconds = median([@elapsed(run()) for _ in 1:9])
    for (setting, label) in ("0" => "default", "1" => "1e-10")
        ref = stata[tag*setting]
        nobs(m) == ref["N"][1] || error("samples differ in case $tag")
        db = maximum(abs(b - ref[n][1]) / abs(ref[n][1]) for (n, b) in zip(coefnames(m), coef(m)))
        dse = maximum(abs(s - ref[n][2]) / ref[n][2] for (n, s) in zip(coefnames(m), stderror(m)))
        @printf("%-5s %-10s %9.2f %9.4f %7.0f %12.1e %12.1e\n", tag, label, ref["N"][3], seconds, ref["N"][3] / seconds, db, dse)
    end
end
