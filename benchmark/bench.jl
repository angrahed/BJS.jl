# Compare BJS.jl with Stata's did_imputation on a panel written by stata_bench.do.
# Run from the package root:  julia --project=. benchmark/bench.jl medium
using BJS, Printf

include(joinpath(@__DIR__, "readcsv.jl"))

function readresults(path)
    out = Dict{String,Dict{String,Tuple{Float64,Float64}}}()
    for line in readlines(path)[2:end]
        spec, name, b, se = strip.(split(line, ','))
        get!(out, spec, Dict{String,Tuple{Float64,Float64}}())[name] = (parse(Float64, b), se == "." ? NaN : parse(Float64, se))
    end
    return out
end

tag = isempty(ARGS) ? "medium" : ARGS[1]
dir = @__DIR__
data = readcsv(joinpath(dir, "data", "panel_$tag.csv"))
stata = readresults(joinpath(dir, "results", "stata_$tag.csv"))
seconds = Dict{String,Float64}()                    # Stata's fastest run of each specification
for line in readlines(joinpath(dir, "results", "stata_time_$tag.csv"))[2:end]
    spec, _, t = split(line, ',')
    seconds[spec] = min(get(seconds, spec, Inf), parse(Float64, t))
end

specs = ["att" => (;),
         "event" => (; allhorizons = true, pretrends = 5, controls = [:x1], minn = 0),
         "eventnose" => (; allhorizons = true, pretrends = 5, controls = [:x1], minn = 0, se = false)]

# Julia's time is the median of 15 runs after a first call; the fastest run is shown beside it
# because it leaves out garbage collection, which the median includes.
median(v) = sort(v)[(length(v) + 1) ÷ 2]

@printf("%d rows, %d threads\n", length(data.Y), Threads.nthreads())
@printf("%-10s %9s %9s %9s %9s %7s %12s %12s\n", "spec", "Stata s", "first s", "median s", "best s", "ratio", "max diff b", "max diff se")
for (id, kw) in specs
    first = @elapsed m = did_imputation(data, :Y, :i, :t, :Ei; kw...)   # first call in a new session
    runs = [@elapsed(did_imputation(data, :Y, :i, :t, :Ei; kw...)) for _ in 1:15]
    ref = stata[id]
    db = maximum(abs(b - ref[n][1]) / abs(ref[n][1]) for (n, b) in zip(coefnames(m), coef(m)))
    dse = id == "eventnose" ? NaN : maximum(abs(s - ref[n][2]) / ref[n][2] for (n, s) in zip(coefnames(m), stderror(m)))
    @printf("%-10s %9.2f %9.3f %9.4f %9.4f %7.0f %12.1e %12.1e\n", id, seconds[id], first, median(runs), minimum(runs),
            seconds[id] / median(runs), db, dse)
end
