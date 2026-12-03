# BJS.jl with its neighbours: panels made by Wrangle.jl, charts drawn by Charts.jl. Neither is
# registered, so these tests have an environment of their own, which expects the two packages in
# ../Charts and ../Data beside this one (Julia 1.11 or later, for `[sources]`):
#
#   julia --project=test/neighbours -e 'import Pkg; Pkg.instantiate()'
#   julia --project=test/neighbours -t 4 test/neighbours/runtests.jl
using BJS, Charts, Wrangle, DataFrames, PooledArrays, Dates, Random, Tables, Test

@testset "BJS.jl with Wrangle.jl and Charts.jl" begin
    @test isempty(intersect(names(BJS), names(Charts)))
    @test isempty(intersect(names(BJS), names(Wrangle)))

    # Sales by firm and month, and each firm's month of reform (missing if it never reforms).
    rng = Xoshiro(1); N, T = 400, 24
    months = [Date(2020, 1, 1) + Month(s) for s in 0:T-1]
    firms = ["F$(lpad(u, 4, '0'))" for u in 1:N]
    first_month = [u % 5 == 0 ? missing : 8 + u % 10 for u in 1:N]
    unit = repeat(1:N; inner = T); s = repeat(1:T; outer = N)
    k = coalesce.(s .- first_month[unit], -1)
    sales = exp.(0.01 .* unit .+ 0.02 .* s .+ (k .>= 0) .* (0.3 .+ 0.02 .* k) .+ randn(rng, N * T) ./ 5)
    raw = DataFrame(firm = firms[unit], month = months[s], region = ["North", "South", "East", "West"][1 .+ unit .% 4], sales = sales)
    reforms = DataFrame(firm = firms, reform = [ismissing(f) ? missing : months[f] for f in first_month])

    p = @pipeline begin
        join(reforms, on = :firm, expect = :many_to_one)
        panel(:firm, :month)
        derive(lsales = log(:sales), growth = :sales / lag(:sales) - 1)
        where(:month >= Date(2020, 2, 1))
    end
    kw = (; horizons = 0:5, pretrends = 3)
    same(a, b) = coefnames(a) == coefnames(b) && coef(a) ≈ coef(b) && vcov(a) ≈ vcov(b) && nobs(a) == nobs(b)

    # The same panel with whole numbers for firms and months, made without Wrangle.
    keep = s .>= 2
    plain = (; lsales = log.(sales[keep]), firm = unit[keep], month = s[keep], reform = first_month[unit][keep],
             growth = [x == 1 ? missing : sales[r] / sales[r-1] - 1 for (r, x) in enumerate(s)][keep],
             region = raw.region[keep])
    reference = did_imputation(plain, :lsales, :firm, :month, :reform; kw...)

    @testset "tables that a pipeline returns" begin
        frame = raw |> p
        @test frame isa DataFrame && frame.month isa Vector{Date} && eltype(frame.reform) == Union{Missing,Date}
        @test same(did_imputation(frame, :lsales, :firm, :month, :reform; kw...), reference)
        columns = Tables.columntable(raw) |> p
        @test columns isa NamedTuple && same(did_imputation(columns, :lsales, :firm, :month, :reform; kw...), reference)
        table = Wrangle.Table(raw) |> p
        @test table isa Wrangle.Table && same(did_imputation(table, :lsales, :firm, :month, :reform; kw...), reference)
        # String ids come back dictionary-encoded, and pooled ones too.
        @test frame.firm isa Wrangle.DictVector
        pooled = transform(raw, :firm => PooledArray => :firm, :region => PooledArray => :region) |> p
        options = (; kw..., cluster = :region, fe = (:firm, "region#month"))
        @test same(did_imputation(pooled, :lsales, :firm, :month, :reform; options...),
                   did_imputation(plain, :lsales, :firm, :month, :reform; options...))
        # An outcome with the missing values a lag leaves, alone and beside another.
        growth = did_imputation(frame, :growth, :firm, :month, :reform; kw...)
        @test same(growth, did_imputation(plain, :growth, :firm, :month, :reform; kw...))
        both = did_imputation(frame, [:lsales, :growth], :firm, :month, :reform; kw...)
        @test same(both[1], reference) && same(both[2], growth)
        @test same(did_imputation(frame, :lsales, :firm, :month, :reform; kw..., delta = Month(1), unitcontrols = :month, autosample = true),
                   did_imputation(plain, :lsales, :firm, :month, :reform; kw..., unitcontrols = :month, autosample = true))
        @test report(frame) isa Wrangle.Report
    end

    @testset "results into a pipeline" begin
        frame = raw |> p
        es = eventstudy(did_imputation(frame, :lsales, :firm, :month, :reform; kw...))
        post = es |> @pipeline begin
            where(:period >= 0)
            derive(percent = 100 * (exp(:estimate) - 1))
        end
        @test post isa NamedTuple && post.period == 0:5 && post.percent ≈ 100 .* (exp.(es.estimate[4:end]) .- 1)
        averages = DataFrame(es) |> @pipeline summarise(by = :group, mean = mean(:estimate), n = count())
        @test averages isa DataFrame && averages.n == [9]
    end

    @testset "charts" begin
        frame = raw |> p
        m = did_imputation(frame, :lsales, :firm, :month, :reform; kw...)
        es = eventstudy(m)
        # From the table, in the grammar.
        c = chart(data(es) * (mapping(:period, ymin = :lower, ymax = :upper) * errorbar() + mapping(:period, :estimate) * point());
                  title = "Sales rose by a third after the reform")
        drawn = svg(c)
        @test occursin("<svg", drawn) && occursin("Sales rose by a third", drawn)
        @test count("<circle", drawn) >= length(es.period) || count("data-id", drawn) >= length(es.period)
        # From the result: BJS.jl's extension for Charts.jl.
        @test Base.get_extension(BJS, :BJSChartsExt) !== nothing
        quick = chart(m; title = "Sales rose by a third after the reform", source = "Source: simulated data")
        @test quick isa Charts.Chart && occursin("Periods since treatment", svg(quick))
        @test occursin("Effect on lsales", svg(chart(m)))
        @test occursin("Log sales", svg(chart(m, scale(:y; label = "Log sales"))))
        grouped = chart(did_imputation(frame, :lsales, :firm, :month, :reform; horizons = 0:2, pretrends = 1, hetby = :region); level = 0.9)
        @test all(label -> occursin(label, svg(grouped)), ["pre-trend", "North", "South", "East", "West"])
        @test_throws ArgumentError chart(did_imputation(frame, :lsales, :firm, :month, :reform))
        mktempdir() do dir
            for file in ("es.png", "es.pdf", "es.html")
                save(joinpath(dir, file), quick)
                @test filesize(joinpath(dir, file)) > 1_000
            end
        end
    end
end
