using BJS, Test, Dates, DelimitedFiles, LinearAlgebra, Logging, Random
import RecipesBase

const FIXTURES = joinpath(@__DIR__, "fixtures")

# Panels exported by Stata: an empty field is a missing value.
function loadpanel(name)
    raw, header = readdlm(joinpath(FIXTURES, "panel_$name.csv"), ','; header = true)
    columns = map(axes(raw, 2)) do c
        v = raw[:, c]
        blank = [x isa AbstractString for x in v]
        V = all(x -> isinteger(x), v[.!blank]) ? Int : Float64
        any(blank) ? Union{Missing,V}[b ? missing : V(x) for (x, b) in zip(v, blank)] : V.(v)
    end
    return NamedTuple{Tuple(Symbol.(vec(header)))}(columns)
end

# Results written by test/stata/make_fixtures.do, grouped by specification.
function loadstata(name)
    raw = readdlm(joinpath(FIXTURES, "stata_$name.csv"), ','; skipstart = 1)
    specs = Dict{String,Dict{String,Any}}()
    for r in axes(raw, 1)
        spec, kind, n1, n2, value, se = raw[r, :]
        s = get!(specs, spec) do
            Dict{String,Any}("names" => String[], "b" => Float64[], "se" => Float64[],
                             "V" => Dict{Tuple{String,String},Float64}(), "Nt" => Dict{String,Int}(),
                             "scalar" => Dict{String,Float64}(), "droplist" => String[],
                             "autosample_drop" => String[], "autosample_trim" => String[])
        end
        if kind == "b"
            push!(s["names"], string(n1)); push!(s["b"], value)
            push!(s["se"], se isa Number ? se : NaN)
        elseif kind == "V"
            value isa Number && (s["V"][(string(n1), string(n2))] = value)    # "." with nose
        elseif kind == "Nt"
            s["Nt"][string(n1)] = Int(value)
        elseif kind == "scalar"
            s["scalar"][string(n1)] = value
        else
            push!(s[kind], string(n1))
        end
    end
    return specs
end

quiet(f) = with_logger(f, NullLogger())

# Stata reports a coefficient it does not estimate as exactly zero; here it is NaN.
function compare(m, ref; rtol = 1e-7)
    @test coefnames(m) == ref["names"]
    kept = ref["b"] .!= 0
    @test isnan.(coef(m)) == .!kept
    @test coef(m)[kept] ≈ ref["b"][kept] rtol = rtol atol = 1e-9
    if !isempty(ref["V"])
        @test stderror(m)[kept] ≈ ref["se"][kept] rtol = rtol atol = 1e-9
        V = [ref["V"][(a, b)] for a in ref["names"], b in ref["names"]]
        @test all(iszero, V[.!kept, :]) && all(isnan, vcov(m)[.!kept, :]) && all(isnan, vcov(m)[:, .!kept])
        V = V[kept, kept]
        scale = sqrt.(diag(V)) * sqrt.(diag(V))'
        @test maximum(abs.(vcov(m)[kept, kept] .- V) ./ max.(scale, 1e-12)) < 10rtol
    else
        @test all(isnan, vcov(m))
    end
    @test m.Nt == [ref["Nt"][n] for n in ref["names"][1:length(m.Nt)]]
    @test nobs(m) == ref["scalar"]["N"]
    @test m.Nc == ref["scalar"]["Nc"]
    if haskey(ref["scalar"], "pre_F")
        @test m.pre_F ≈ ref["scalar"]["pre_F"] rtol = 100rtol
        @test m.pre_p ≈ ref["scalar"]["pre_p"] rtol = 100rtol
        @test m.pre_df == ref["scalar"]["pre_df"]
    end
    @test sort(m.droplist) == sort(ref["droplist"])
    @test sort(m.autosample_drop) == sort(ref["autosample_drop"])
    @test sort(m.autosample_trim) == sort(ref["autosample_trim"])
end

const SPECS = Dict(
    "p1" => (args = (:Y, :i, :t, :Ei), specs = [
        "a01" => (;),
        "a02" => (; horizons = 0:5, pretrends = 3, controls = [:x1, :x2]),
        "a03" => (; weights = :w, horizons = 0:5, pretrends = 3, controls = [:x1], cluster = :state, leaveout = true),
        "a04" => (; allhorizons = true, pretrends = 5, controls = [:x1], minn = 0),
        "a05" => (; allhorizons = true, minn = 80),
        "a06" => (; horizons = 0:3, avgeffectsby = [:K]),
        "a07" => (; avgeffectsby = [:D], leaveout = true),
        "a08" => (; horizons = 0:4, pretrends = 2, controls = [:x1], cluster = :g),
        "a09" => (; horizons = 0:4, shift = 2),
        "a10" => (; horizons = 0:5, pretrends = 2, controls = [:x1, :x3, :x2]),
        "a11" => (; weights = :w, allhorizons = true, pretrends = 4, controls = [:x1, :x2], leaveout = true, minn = 0),
        "a12" => (; horizons = [2, 0, 5]),
        "a13" => (; horizons = 0:5, pretrends = 3, controls = [:x1], se = false),
        "a14" => (; weights = :w, pretrends = 2, cluster = :g, leaveout = true, avgeffectsby = [:K]),
        "a15" => (; horizons = 0:3, pretrends = 2, controls = [:x1], cluster = :t),
        "a16" => (; horizons = 0:3, pretrends = 2, controls = [:state, :x1, :t]),
        "a17" => (; wtr = :wt1),
        "a18" => (; wtr = [:wt1, :wt2], pretrends = 2, controls = [:x1]),
        "a19" => (; wtr = :wt2, horizons = 0:4),
        "a20" => (; wtr = :wt2, allhorizons = true, minn = 0),
        "a21" => (; weights = :w, sum = true),
        "a22" => (; weights = :w, wtr = [:wsigned, :wt1], sum = true, cluster = :state),
        "a23" => (; horizons = 0:3, hbalance = true),
        "a24" => (; weights = :wu, horizons = 0:5, hbalance = true, pretrends = 2, controls = [:x1]),
        "a25" => (; hetby = :het),
        "a26" => (; weights = :w, horizons = 0:2, hetby = :het2, leaveout = true),
        "a27" => (; project = :z1),
        "a28" => (; weights = :w, horizons = 0:3, project = [:z1, :z2], controls = [:x1]),
        "a29" => (; wtr = :wt1, hetby = :het, sum = true),
        "a30" => (; horizons = 0:8, hbalance = true, minn = 0, pretrends = 1),
        "a31" => (; project = [:z1, :z3]),
        "a32" => (; horizons = 0:2, hbalance = true, project = :z1, cluster = :state),
        "a33" => (; weights = :w, horizons = 0:2, pretrends = 1, controls = [:x1], cluster = :state, leaveout = true),
        # other models of the untreated outcome
        "m01" => (; fe = (:i, "state#t"), horizons = 0:3, pretrends = 2, controls = [:x1], autosample = true),
        "m02" => (; fe = (), horizons = 0:2, controls = [:x1]),
        "m03" => (; fe = (:t,), horizons = 0:3),
        "m04" => (; fe = (:i,), horizons = 0:3, pretrends = 2),
        "m05" => (; weights = :w, fe = (:state, :t), cluster = :state, horizons = 0:4, pretrends = 2, controls = [:x1]),
        "m06" => (; fe = (:i, :t, :g), horizons = 0:3, pretrends = 2, controls = [:x1]),
        "m07" => (; unitcontrols = :t, horizons = 0:3),
        "m08" => (; weights = :w, unitcontrols = :t, horizons = 0:4, pretrends = 2, controls = [:x1], cluster = :state),
        "m09" => (; timecontrols = :wu, horizons = 0:3, pretrends = 2),
        "m10" => (; unitcontrols = :t, timecontrols = :wu, controls = [:x1], horizons = 0:2, leaveout = true),
        "m11" => (; fe = (:i, (:t, :het)), horizons = 0:3, pretrends = 1),
        "m12" => (; unitcontrols = :x2, horizons = 0:2),
        "m13" => (; fe = ("state#t",), horizons = 0:2, cluster = :state, autosample = true),
        "m14" => (; fe = (:i, "state#t"), wtr = :wt1, hetby = :het, autosample = true),
    ]),
    "p2" => (args = (:Y, :uid, :t, :Ei), specs = [
        "b01" => (; allhorizons = true, autosample = true, pretrends = 2),
        "b02" => (; autosample = true, leaveout = true),
        "b03" => (; weights = :w, horizons = 0:6, autosample = true, controls = [:x1], cluster = :state),
        "b04" => (; allhorizons = true, autosample = true, minn = 0, pretrends = 3, controls = [:x1]),
        "b05" => (; weights = :w, allhorizons = true, autosample = true, pretrends = 3, controls = [:x1],
                  leaveout = true, avgeffectsby = [:K]),
        "b07" => (; wtr = :wt, hetby = :h, horizons = 0:6, autosample = true),
        "b08" => (; fe = (:uid, "t#h"), horizons = 0:6, autosample = true),
    ]),
    "p3" => (args = (:Y, :i, :t, :Ei), specs = [
        "c01" => (; delta = 2, horizons = 0:4, pretrends = 2, controls = [:x1]),
    ]),
)

@testset "BJS.jl" begin
    panels = Dict(name => loadpanel(name) for name in keys(SPECS))
    stata = Dict(name => loadstata(name) for name in keys(SPECS))

    @testset "agreement with Stata, $chunks chunk(s)" for chunks in (1, 3)
        BJS.NCHUNKS[] = chunks
        for (name, (args, specs)) in SPECS, (id, kw) in specs
            @testset "$id" begin
                m = quiet(() -> did_imputation(panels[name], args...; kw...))
                compare(m, stata[name][id])
            end
        end
        BJS.NCHUNKS[] = 0
    end

    # Every specification again with the fixed-effect system solved the two other ways: one
    # dense matrix per connected set of columns, and conjugate gradients.
    @testset "agreement with Stata, $solver solver" for solver in (:components, :iterative)
        BJS.SOLVER[] = solver; BJS.NCHUNKS[] = 2
        for (name, (args, specs)) in SPECS, (id, kw) in specs
            @testset "$id" begin
                m = quiet(() -> did_imputation(panels[name], args...; kw...))
                compare(m, stata[name][id])
            end
        end
        BJS.SOLVER[] = :auto; BJS.NCHUNKS[] = 0
    end

    @testset "imputation failure" begin
        p2 = panels["p2"]
        err = try
            did_imputation(p2, :Y, :uid, :t, :Ei; horizons = 0:6)
        catch e
            e
        end
        @test err isa ImputationError
        @test err.n == stata["p2"]["b06"]["scalar"]["cannot_impute"] == count(err.cannot_impute)
        @test occursin("autosample", sprint(showerror, err))
        m = quiet(() -> did_imputation(p2, :Y, :uid, :t, :Ei; horizons = 0:6, autosample = true))
        @test m.cannot_impute == err.cannot_impute
        @test !any(m.esample .& m.cannot_impute)
        @test_logs (:warn, r"dropped") match_mode = :any did_imputation(p2, :Y, :uid, :t, :Ei; autosample = true)

        # Two groups of units observed untreated in disjoint periods: the period effects of one
        # group say nothing about the other, even though every unit and period has untreated data.
        i = repeat(1:6; inner = 4); t = repeat(1:4; outer = 6)
        keep = [(u <= 3) == (s <= 2) || (u == 1 && s == 3) for (u, s) in zip(i, t)]
        ei = [u == 1 ? 3 : missing for u in i]
        d = (; y = Float64.(i .+ t)[keep], i = i[keep], t = t[keep], ei = ei[keep])
        err = try
            did_imputation(d, :y, :i, :t, :ei)
        catch e
            e
        end
        @test err isa ImputationError && err.n == 1
        @test err.early == 0 && !occursin("should be missing", sprint(showerror, err))
    end

    @testset "input checks" begin
        p1 = panels["p1"]; n = length(p1.Y)
        treated = coalesce.(p1.t .>= p1.Ei, false)
        failure(f) = try f(); nothing catch e; e end

        # An event date that changes within a unit, or is missing in some of its rows.
        moved = [u % 10 == 0 && s % 2 == 0 && !ismissing(e) ? e + 1 : e for (u, s, e) in zip(p1.i, p1.t, p1.Ei)]
        err = failure(() -> did_imputation(merge(p1, (; Ei = moved)), :Y, :i, :t, :Ei))
        @test err isa ArgumentError && occursin("more than one value", err.msg) && occursin(":i = 10", err.msg)
        u1 = first(p1.i[treated])
        partly = [u == u1 && s > 10 ? missing : e for (u, s, e) in zip(p1.i, p1.t, p1.Ei)]
        err = failure(() -> did_imputation(merge(p1, (; Ei = partly)), :Y, :i, :t, :Ei))
        @test err isa ArgumentError && occursin("within 1 unit ", err.msg)
        # The unit need not be an effect of the model, and its ids need not be numbers.
        @test_throws ArgumentError did_imputation(merge(p1, (; Ei = moved)), :Y, :i, :t, :Ei; fe = (:state, :t))
        @test_throws ArgumentError did_imputation(merge(p1, (; Ei = moved, i = string.(p1.i))), :Y, :i, :t, :Ei)

        # Rows that repeat a unit and period draw a warning when the model has a unit effect,
        # whether or not that effect is the one with most levels.
        dup = map(v -> vcat(v, v[1:25]), p1)
        @test_logs (:warn, r"25 rows repeat a unit and period") did_imputation(dup, :Y, :i, :t, :Ei)
        few = map(v -> v[p1.i .<= 30], p1)
        kw = (; fe = (:i, "state#t"), autosample = true, minn = 0)
        @test_logs (:warn, r"dropped") did_imputation(few, :Y, :i, :t, :Ei; kw...)
        @test_logs (:warn, r"1 row repeats") (:warn, r"dropped") did_imputation(map(v -> vcat(v, v[1:1]), few), :Y, :i, :t, :Ei; kw...)
        @test_logs did_imputation(dup, :Y, :i, :t, :Ei; fe = (:state, :t))

        # Infinite values in the sample are an error; in a row that has left the sample they are not.
        for name in (:Y, :x1, :w, :t, :wu)
            v = Float64.(p1[name]); v[3] = name == :Y ? -Inf : Inf
            err = failure(() -> did_imputation(merge(p1, (; name => v)), :Y, :i, :t, :Ei;
                                               controls = [:x1], weights = :w, timecontrols = :wu))
            @test err isa ArgumentError && occursin(":$name is infinite in row 3", err.msg)
        end
        y = Float64.(p1.Y); y[3] = Inf
        x = Vector{Union{Missing,Float64}}(p1.x1); x[3] = missing
        @test did_imputation(merge(p1, (; Y = y, x1 = x)), :Y, :i, :t, :Ei; controls = [:x1]) isa DIDImputation
        wt = coalesce.(p1.wt1, 0.0)
        wt[findfirst(.!treated)] = Inf
        @test did_imputation(merge(p1, (; wt1 = wt)), :Y, :i, :t, :Ei; wtr = :wt1) isa DIDImputation
        wt[findfirst(treated)] = Inf
        @test_throws ArgumentError did_imputation(merge(p1, (; wt1 = wt)), :Y, :i, :t, :Ei; wtr = :wt1)
        @test_throws ArgumentError did_imputation(merge(p1, (; z1 = wt)), :Y, :i, :t, :Ei; project = :z1)

        # No treated observation, and standard errors from a single cluster.
        err = failure(() -> did_imputation(merge(p1, (; Ei = fill(missing, n))), :Y, :i, :t, :Ei))
        @test err isa ArgumentError && occursin("no treated observations", err.msg)
        one = merge(p1, (; one = ones(Int, n)))
        err = failure(() -> did_imputation(one, :Y, :i, :t, :Ei; cluster = :one))
        @test err isa ArgumentError && occursin("two clusters", err.msg)
        @test did_imputation(one, :Y, :i, :t, :Ei; cluster = :one, se = false) isa DIDImputation

        # Never-treated units given an event date of zero look treated throughout. With no unit
        # left untreated, the last periods of the other units cannot be imputed either.
        err = failure(() -> did_imputation(merge(p1, (; Ei = coalesce.(p1.Ei, 0))), :Y, :i, :t, :Ei))
        @test err isa ImputationError && err.early == count(ismissing, p1.Ei) < err.n
        @test occursin("should be missing", sprint(showerror, err))
        # The same count when the periods are a tenth apart, a step that is not exact in binary.
        whole = merge(p1, (; Ei = coalesce.(p1.Ei, minimum(p1.t))))
        tenths = merge(whole, (; t = whole.t ./ 10, Ei = whole.Ei ./ 10))
        err = failure(() -> did_imputation(whole, :Y, :i, :t, :Ei))
        scaled = failure(() -> did_imputation(tenths, :Y, :i, :t, :Ei; delta = 0.1))
        @test scaled isa ImputationError && scaled.n == err.n && scaled.early == err.early > 0
    end

    @testset "other models" begin
        p1 = panels["p1"]; n = length(p1.Y)
        # State-by-period cells without an untreated observation cannot be imputed; Stata flags the same rows.
        for (id, kw) in ("m15" => (; horizons = 0:3), "m16" => (;))
            err = try
                did_imputation(p1, :Y, :i, :t, :Ei; fe = (:i, "state#t"), kw...)
            catch e
                e
            end
            @test err isa ImputationError && err.n == stata["p1"][id]["scalar"]["cannot_impute"]
        end

        # The default model spelled out, in any order and notation.
        base = did_imputation(p1, :Y, :i, :t, :Ei; horizons = 0:3, pretrends = 2, controls = [:x1])
        for fe in ((:i, :t), ("t", "i"), [[:i], [:t]], (:i, :t, :i))
            m = did_imputation(p1, :Y, :i, :t, :Ei; fe, horizons = 0:3, pretrends = 2, controls = [:x1])
            @test coef(m) ≈ coef(base) && vcov(m) ≈ vcov(base) && m.pre_F ≈ base.pre_F
        end
        @test_throws ArgumentError did_imputation(p1, :Y, :i, :t, :Ei; fe = (:nosuchcolumn,))
        @test_throws ArgumentError did_imputation(p1, :Y, :i, :t, :Ei; unitcontrols = :nosuchcolumn)

        # On the first 300 units, where explicit dummy-variable matrices are small: the weights
        # reproduce the estimates, are orthogonal to every fixed effect, slope and control of the
        # model, and with the residuals reproduce the covariance matrix; imputed outcomes of
        # untreated observations are the fitted values of a regression on them.
        sub = map(v -> v[p1.i .<= 300], p1); n = length(sub.Y)
        dummies(code) = (D = zeros(n, maximum(code)); foreach(r -> D[r, code[r]] = 1.0, 1:n); D)
        cells = Dict(c => a for (a, c) in enumerate(unique(zip(sub.t, sub.het))))
        cell = [cells[c] for c in zip(sub.t, sub.het)]
        designs = [
            (; fe = (:i, :t, :g), controls = [:x1], horizons = 0:2) => hcat(dummies(sub.i), dummies(sub.t), dummies(sub.g), sub.x1),
            (; unitcontrols = :t, weights = :w, cluster = :state, horizons = 0:2) => hcat(dummies(sub.i), dummies(sub.i) .* sub.t, dummies(sub.t)),
            (; timecontrols = :wu, unitcontrols = :x2, cluster = :g) => hcat(dummies(sub.i), dummies(sub.i) .* sub.x2, dummies(sub.t), dummies(sub.t) .* sub.wu),
            (; fe = (:i, (:t, :het)), hetby = :het, leaveout = true) => hcat(dummies(sub.i), dummies(cell)),
            (; fe = (), controls = [:x1], horizons = 0:1, cluster = :state) => hcat(ones(n), sub.x1),
            (; fe = (:state, :t), weights = :w, sum = true, wtr = [:wsigned, :wt1], minn = 0) => hcat(dummies(sub.state), dummies(sub.t)),
        ]
        untreated = .!coalesce.(sub.t .>= sub.Ei, false)
        for (kw, Z) in designs
            m = did_imputation(sub, :Y, :i, :t, :Ei; kw..., saveweights = true, saveresid = true, saveestimates = true)
            KE = length(m.Nt)
            w = haskey(kw, :weights) ? Float64.(sub.w) : ones(n)
            get(kw, :sum, false) || (w .*= n / sum(w))
            wW = w .* m.weights
            @test vec(sum(wW .* sub.Y; dims = 1)) ≈ coef(m)[1:KE]
            @test maximum(abs, Z' * wW) < 1e-8 * maximum(abs, wW) * n
            cl = sub[get(kw, :cluster, :i)]
            scores = zeros(maximum(cl), KE)
            for r in 1:n
                scores[cl[r], :] .+= wW[r, :] .* coalesce.(m.residuals[r, :], 0.0)
            end
            @test scores' * scores ≈ vcov(m)[1:KE, 1:KE]
            Z0 = Z[untreated, :] .* sqrt.(w[untreated])
            fitted = Z[untreated, :] * (pinv(Z0) * (sub.Y[untreated] .* sqrt.(w[untreated])))
            @test Float64.(m.imputed[untreated]) ≈ fitted rtol = 1e-7
        end

        # A unit observed untreated once does not pin down its own trend. Stata's check lets such
        # units through; here they are flagged, and autosample drops them.
        late = merge(p1, (; Ei = [ismissing(e) ? missing : (u % 7 == 0 ? 2 : e) for (u, e) in zip(p1.i, p1.Ei)]))
        err = try
            did_imputation(late, :Y, :i, :t, :Ei; unitcontrols = :t, horizons = 0:2)
        catch e
            e
        end
        @test err isa ImputationError
        flagged = unique(late.i[err.cannot_impute])
        @test !isempty(flagged) && all(u -> u % 7 == 0, flagged)
        m = quiet(() -> did_imputation(late, :Y, :i, :t, :Ei; unitcontrols = :t, horizons = 0:2, autosample = true))
        @test !any(m.esample .& err.cannot_impute) && all(isfinite, coef(m)) && all(isfinite, stderror(m))
        # Without trends only the units never observed untreated are flagged.
        plain = try
            did_imputation(late, :Y, :i, :t, :Ei; horizons = 0:2); 0
        catch e
            e.n
        end
        @test plain < err.n
    end

    @testset "large fixed effects" begin
        failure(f) = try f(); nothing catch e; e end
        with(f, solver) = try BJS.SOLVER[] = solver; quiet(f) finally BJS.SOLVER[] = :auto end
        # Whether the last call iterated: conjugate gradients count their passes over the data.
        iterated(f) = (BJS.ITERATIONS[] = 0; quiet(f); BJS.ITERATIONS[] > 0)

        # The observations that cannot be imputed are the same however the system is solved.
        p1 = panels["p1"]; p2 = panels["p2"]
        for solver in (:components, :iterative)
            for (id, kw) in ("m15" => (; horizons = 0:3), "m16" => (;))
                err = with(() -> failure(() -> did_imputation(p1, :Y, :i, :t, :Ei; fe = (:i, "state#t"), kw...)), solver)
                @test err isa ImputationError && err.n == stata["p1"][id]["scalar"]["cannot_impute"]
            end
            err = with(() -> failure(() -> did_imputation(p2, :Y, :uid, :t, :Ei; horizons = 0:6)), solver)
            @test err isa ImputationError && err.n == stata["p2"]["b06"]["scalar"]["cannot_impute"]
        end

        # Workers who mostly stay with their firm, so that firm effects are tied together only
        # through the movers. Firms 1 and 2 are cut off from the rest: their workers never move.
        function workers(N, T, L; seed = 1)
            rng = Xoshiro(seed)
            i = repeat(1:N; inner = T); t = repeat(1:T; outer = N)
            firm = Vector{Int}(undef, N * T)
            for u in 1:N
                f = u <= 20 ? 1 + u % 2 : rand(rng, 3:L)
                for s in 1:T
                    u > 20 && rand(rng) < 0.1 && (f = rand(rng, 3:L))
                    firm[(u-1)*T+s] = f
                end
            end
            ei = [u % 3 == 0 ? missing : 3 + u % (T - 3) for u in i]
            x = randn(rng, N * T); w = 0.5 .+ rand(rng, N * T)
            y = randn(rng, N * T) .+ 0.5 .* x .+ 0.3 .* sin.(firm) .+ coalesce.(t .>= ei, false)
            return (; y, i, t, ei, firm, x, w, region = repeat(rand(rng, 1:60, N); inner = T))
        end
        agree(a, b; rtol) = coefnames(a) == coefnames(b) && isapprox(coef(a), coef(b); rtol) &&
                            isapprox(stderror(a), stderror(b); rtol) && isapprox(a.pre_F, b.pre_F; rtol = 100rtol, nans = true) &&
                            a.esample == b.esample && a.Nt == b.Nt

        # 600 firms: by default one dense matrix per connected set. 1,500 firms on these few
        # rows: conjugate gradients. Both agree with a single dense matrix.
        for (d, iterates) in (workers(2_000, 8, 600) => false, workers(4_000, 8, 1_500) => true)
            for kw in ((; fe = (:i, :t, :firm), horizons = 0:3, pretrends = 2, controls = [:x]),
                       (; fe = (:i, :t, :firm), unitcontrols = :t, weights = :w, horizons = 0:2, controls = [:x], cluster = :firm),
                       (; fe = (:i, :t, :firm), timecontrols = :w, wtr = :w, leaveout = true, avgeffectsby = [:t]))
                run() = did_imputation(d, :y, :i, :t, :ei; kw..., autosample = true, minn = 0)
                dense = with(run, :dense)
                @test iterated(run) == iterates
                @test agree(quiet(run), dense; rtol = 1e-7)
                @test agree(with(run, :components), dense; rtol = 1e-9)
                @test agree(with(run, :iterative), dense; rtol = 1e-7)
                @test any(dense.cannot_impute)
                err = failure(() -> did_imputation(d, :y, :i, :t, :ei; kw...))
                @test err isa ImputationError && err.cannot_impute == dense.cannot_impute
            end
        end

        # Region-by-period effects: 480 columns in 60 connected sets of 8, solved set by set.
        d = workers(2_000, 8, 600)
        kw = (; fe = (:i, "region#t"), horizons = 0:3, pretrends = 2, controls = [:x], autosample = true, minn = 0)
        run() = did_imputation(d, :y, :i, :t, :ei; kw...)
        @test !iterated(run)
        @test agree(quiet(run), with(run, :dense); rtol = 1e-9)
        m = did_imputation(d, :y, :i, :t, :ei; kw..., saveweights = true)
        @test vec(sum(m.weights .* d.y; dims = 1)) ≈ coef(m)[1:4]

        # The direct solves use the triangular factor of the system's independent columns and never
        # its inverse: on the cross-products of two sets of dummies, which have one null vector.
        a = rand(Xoshiro(5), 1:5, 200); b = rand(Xoshiro(6), 1:4, 200)
        Z = hcat([a .== l for l in 1:5]..., [b .== l for l in 1:4]...) .* 1.0
        A = Z' * Z
        factor, null = BJS.fixed_effect_factor(copy(A), diag(A))
        @test length(factor.used) == 8 && size(null) == (9, 1) && maximum(abs, A * null) < 1e-10
        B = randn(Xoshiro(7), 3, 9) * A                             # right-hand sides in the row space
        X = BJS.solve(factor, B)
        @test X * A ≈ B && all(iszero, X[:, setdiff(1:9, factor.used)])

        # The iteration's settings.
        d = workers(4_000, 8, 1_500)
        kw = (; fe = (:i, :t, :firm), autosample = true)
        err = failure(() -> quiet(() -> did_imputation(d, :y, :i, :t, :ei; kw..., maxit = 2)))
        @test err isa ErrorException && occursin("did not converge", err.msg) && occursin("maxit", err.msg)
        # A loose tolerance moves the estimates but not the sample: which observations can be
        # imputed is settled to a tolerance of its own.
        loose = quiet(() -> did_imputation(d, :y, :i, :t, :ei; kw..., tol = 1e-3))
        tight = quiet(() -> did_imputation(d, :y, :i, :t, :ei; kw...))
        @test coef(loose) != coef(tight) && isapprox(coef(loose), coef(tight); rtol = 1e-2)
        @test loose.esample == tight.esample && loose.cannot_impute == tight.cannot_impute
        @test_throws ArgumentError did_imputation(d, :y, :i, :t, :ei; kw..., tol = 0)
        @test_throws ArgumentError did_imputation(d, :y, :i, :t, :ei; kw..., maxit = 0)
    end

    @testset "several outcomes" begin
        failure(f) = try f(); nothing catch e; e end
        with(f, solver) = try BJS.SOLVER[] = solver; quiet(f) finally BJS.SOLVER[] = :auto end
        p1 = panels["p1"]; n = length(p1.Y); rng = Xoshiro(11)
        # Y, Y2 and Y5 are complete; Y3 and Y4 lack the same rows, one as missing and one as NaN.
        hole = [r % 13 == 0 for r in 1:n]
        d = merge(p1, (; Y2 = p1.Y .+ randn(rng, n), Y3 = [h ? missing : y + 1 for (h, y) in zip(hole, p1.Y)],
                         Y4 = [h ? NaN : 2y for (h, y) in zip(hole, p1.Y)], Y5 = round.(Int, 10 .* p1.Y)))
        ys = [:Y, :Y3, :Y2, :Y4, :Y5]
        alike(a, b; rtol = 1e-10) = (ismissing.(a) == ismissing.(b)) && isapprox(collect(skipmissing(a)), collect(skipmissing(b)); rtol)
        function same(a, b; rtol)
            responsename(a) == responsename(b) && coefnames(a) == coefnames(b) &&
                isapprox(coef(a), coef(b); rtol, nans = true) && isapprox(vcov(a), vcov(b); rtol, nans = true) &&
                isapprox(a.pre_F, b.pre_F; rtol = 100rtol, nans = true) && a.pre_df == b.pre_df &&
                a.Nt == b.Nt && nobs(a) == nobs(b) && a.Nc == b.Nc && a.esample == b.esample &&
                a.cannot_impute == b.cannot_impute && a.droplist == b.droplist &&
                a.autosample_trim == b.autosample_trim
        end
        specs = [(;),
                 (; weights = :w, horizons = 0:4, pretrends = 2, controls = [:x1, :x2], cluster = :state, leaveout = true),
                 (; fe = (:i, "state#t"), horizons = 0:3, pretrends = 2, controls = [:x1], autosample = true),
                 (; fe = (:i, :t, :g), unitcontrols = :t, wtr = :wt2, hetby = :het, minn = 0, autosample = true),
                 (; allhorizons = true, minn = 80, se = false),
                 (; weights = :w, wtr = [:wsigned, :wt1], sum = true, controls = [:state, :x1])]
        for solver in (:auto, :components, :iterative), kw in specs
            rtol = solver == :iterative ? 1e-7 : 1e-10
            together = with(() -> did_imputation(d, ys, :i, :t, :Ei; kw...), solver)
            @test together isa Vector{DIDImputation} && responsename.(together) == string.(ys)
            for (y, m) in zip(ys, together)
                @test same(m, with(() -> did_imputation(d, y, :i, :t, :Ei; kw...), solver); rtol)
            end
        end
        @test nobs(did_imputation(d, :Y3, :i, :t, :Ei)) < nobs(did_imputation(d, :Y, :i, :t, :Ei))

        # Saved output is each outcome's own, except the weights, which the outcomes of a sample share.
        kw = (; horizons = 0:2, pretrends = 1, controls = [:x1], saveestimates = true, saveweights = true, saveresid = true)
        together = did_imputation(d, ("Y", "Y3", "Y2"), "i", "t", "Ei"; kw...)
        for (y, m) in zip((:Y, :Y3, :Y2), together)
            alone = did_imputation(d, y, :i, :t, :Ei; kw...)
            @test alike(m.effects, alone.effects) && alike(m.imputed, alone.imputed)
            @test m.weights ≈ alone.weights && alike(vec(m.residuals), vec(alone.residuals))
        end
        @test together[1].weights === together[3].weights && together[1].weights != together[2].weights
        together[3].Nt .= 0; together[3].esample .= false
        @test all(>(0), together[1].Nt) && any(together[1].esample)

        @test did_imputation(d, [:Y], :i, :t, :Ei) isa Vector{DIDImputation}
        @test_throws ArgumentError did_imputation(d, Symbol[], :i, :t, :Ei)
        @test_throws ArgumentError did_imputation(d, [:Y, :Y2, :Y], :i, :t, :Ei)
        @test_throws ArgumentError did_imputation(d, [:Y, :nosuchcolumn], :i, :t, :Ei)
        @test_throws ArgumentError did_imputation(merge(d, (; s = string.(d.i))), [:Y, :s], :i, :t, :Ei)
        bad = copy(d.Y2); bad[5] = Inf
        err = failure(() -> did_imputation(merge(d, (; Y2 = bad)), [:Y, :Y2], :i, :t, :Ei))
        @test err isa ArgumentError && occursin(":Y2 is infinite in row 5", err.msg)
        @test_throws ImputationError did_imputation(panels["p2"], [:Y, :x1], :uid, :t, :Ei; horizons = 0:6)
    end

    @testset "event-study table, linear combinations and plot" begin
        p1 = panels["p1"]
        m = did_imputation(p1, :Y, :i, :t, :Ei; horizons = 0:3, pretrends = 2, controls = [:x1])
        at(m, name) = findfirst(==(name), coefnames(m))
        es = eventstudy(m)
        @test es.name == ["pre2", "pre1", "tau0", "tau1", "tau2", "tau3"]
        @test es.period == [-2, -1, 0, 1, 2, 3] && all(isempty, es.group)
        rows = [at(m, name) for name in es.name]
        @test es.estimate == coef(m)[rows] && es.se == stderror(m)[rows]
        @test es.lower == confint(m)[rows, 1] && es.upper == confint(m)[rows, 2]
        wide = eventstudy(m; level = 0.99)
        @test all(wide.lower .< es.lower) && all(wide.upper .> es.upper) && wide.estimate == es.estimate
        @test BJS.Tables.istable(es) && BJS.Tables.columnnames(es) == (:name, :period, :group, :estimate, :se, :lower, :upper)
        @test_throws ArgumentError eventstudy(m; level = 1)

        # Groups from `hetby` and regressors from `project`; the pre-trend coefficients belong to no group.
        es = eventstudy(did_imputation(p1, :Y, :i, :t, :Ei; horizons = 0:1, pretrends = 1, hetby = :het))
        @test es.name == ["pre1", "tau0_0", "tau1_0", "tau0_1", "tau1_1", "tau0_2", "tau1_2"]
        @test es.group == ["", "0", "0", "1", "1", "2", "2"] && es.period == [-1, 0, 1, 0, 1, 0, 1]
        es = eventstudy(did_imputation(p1, :Y, :i, :t, :Ei; horizons = 0:1, project = :z1))
        @test es.group == ["cons", "cons", "z1", "z1"] && es.period == [0, 1, 0, 1]
        # What is not an estimate, or belongs to no period, is left out.
        suppressed = quiet(() -> did_imputation(p1, :Y, :i, :t, :Ei; allhorizons = true, minn = 80))
        @test "tau14" in suppressed.droplist && eventstudy(suppressed).name == ["tau$h" for h in 0:13]
        many = quiet(() -> did_imputation(p1, :Y, :i, :t, :Ei; pretrends = 40))
        @test "pre40" in coefnames(many) && !("pre40" in eventstudy(many).name) && "pre1" in eventstudy(many).name
        @test isempty(eventstudy(did_imputation(p1, :Y, :i, :t, :Ei; wtr = [:wt1, :wt2])).period)
        # A control named like a pre-trend coefficient is not taken for one.
        named = did_imputation(merge(p1, (; pre1 = p1.x1)), :Y, :i, :t, :Ei; horizons = 0:1, pretrends = 1, controls = [:pre1])
        es = eventstudy(named)
        @test es.name == ["pre1", "tau0", "tau1"] && es.estimate[1] == coef(named)[3] != coef(named)[4]
        nose = eventstudy(did_imputation(p1, :Y, :i, :t, :Ei; horizons = 0:1, se = false))
        @test nose.period == [0, 1] && all(isnan, nose.se)

        # Linear combinations.
        V = vcov(m); a = at(m, "tau1"); b = at(m, "tau0")
        l = lincom(m, "tau1" => 1, "tau0" => -1)
        @test l.estimate ≈ coef(m)[a] - coef(m)[b]
        @test l.se ≈ sqrt(V[a, a] + V[b, b] - 2V[a, b])
        @test l.z ≈ l.estimate / l.se && 0 < l.p < 1 && l.lower < l.estimate < l.upper
        @test (l.upper - l.lower) / 2 ≈ 1.959963984540054 * l.se
        w = zeros(length(coef(m))); w[a] = 1; w[b] = -1
        @test lincom(m, w) == l == lincom(m, [:tau1 => 1, :tau0 => -1]) == lincom(m, "tau1" => 0.5, "tau0" => -1, "tau1" => 0.5)
        one = lincom(m, "tau2" => 1; level = 0.9)
        @test one.estimate == coef(m)[at(m, "tau2")] && one.se ≈ stderror(m)[at(m, "tau2")]
        @test [one.lower, one.upper] ≈ confint(m; level = 0.9)[at(m, "tau2"), :]
        # An effect against a pre-trend coefficient uses their covariance.
        mixed = lincom(m, "tau0" => 1, "pre1" => -1); c = at(m, "pre1")
        @test mixed.se ≈ sqrt(V[b, b] + V[c, c] - 2V[b, c]) && V[b, c] != 0
        average = lincom(m, ["tau$h" => 1 / 4 for h in 0:3])
        @test average.estimate ≈ sum(coef(m)[1:4]) / 4 && average.se ≈ sqrt(sum(V[1:4, 1:4])) / 4
        @test isnan(lincom(did_imputation(p1, :Y, :i, :t, :Ei; horizons = 0:1, se = false), "tau0" => 1).se)
        for bad in (() -> lincom(m, "nosuch" => 1), () -> lincom(m, [1.0, 2.0]), () -> lincom(m, Pair{String,Int}[]),
                    () -> lincom(m, "tau0" => 1; level = 0), () -> lincom(suppressed, "tau14" => 1, "tau0" => -1),
                    () -> lincom(many, "pre40" => 1))
            @test_throws ArgumentError bad()
        end
        @test lincom(suppressed, "tau13" => 1, "tau0" => -1).se > 0
        @test isnan(coef(suppressed)[end]) && isnan(stderror(suppressed)[end]) && all(isnan, vcov(suppressed)[end, :])
        @test occursin("NaN", sprint(show, suppressed)) && occursin("Suppressed", sprint(show, suppressed))
        @test count(isnan, coef(many)) == count(isnan, stderror(many)) > 0 && occursin("Pre-trend test: F(", sprint(show, many))

        # The plot recipe: a zero line, then one series per group with its confidence intervals.
        es = eventstudy(m)
        series = RecipesBase.apply_recipe(Dict{Symbol,Any}(), m)
        @test length(series) == 2 && series[1].plotattributes[:seriestype] == :hline
        @test series[2].args == (es.period, es.estimate)
        @test series[2].plotattributes[:yerror] == (es.estimate .- es.lower, es.upper .- es.estimate)
        byhet = RecipesBase.apply_recipe(Dict{Symbol,Any}(), did_imputation(p1, :Y, :i, :t, :Ei; horizons = 0:1, pretrends = 1, hetby = :het))
        @test [s.plotattributes[:label] for s in byhet] == ["", "pre-trend", "0", "1", "2"]
        @test_throws ArgumentError RecipesBase.apply_recipe(Dict{Symbol,Any}(), did_imputation(p1, :Y, :i, :t, :Ei))
    end

    @testset "dates as periods" begin
        p1 = panels["p1"]; n = length(p1.Y)
        kw = (; weights = :w, horizons = 0:4, pretrends = 2, controls = [:x1], cluster = :state)
        base = did_imputation(p1, :Y, :i, :t, :Ei; kw...)
        same(m, b = base) = coefnames(m) == coefnames(b) && coef(m) ≈ coef(b) && vcov(m) ≈ vcov(b) &&
                            m.esample == b.esample && isapprox(m.pre_F, b.pre_F; nans = true)
        dated(f) = merge(p1, (; t = f.(p1.t), Ei = [ismissing(e) ? missing : f(e) for e in p1.Ei]))
        yearly = dated(s -> Date(2000 + s, 1, 1)); monthly = dated(s -> Date(2000, 1, 1) + Month(s))
        quarterly = dated(s -> Date(2000, 1, 1) + Month(3s)); daily = dated(s -> Date(2000, 1, 15) + Day(s))
        weekly = dated(s -> Date(2000, 1, 5) + Week(s)); hourly = dated(s -> DateTime(2020) + Hour(s))

        # The length of a period is the smallest gap between two periods, unless it is given.
        for d in (yearly, monthly, quarterly, daily, weekly, hourly)
            @test same(did_imputation(d, :Y, :i, :t, :Ei; kw...))
        end
        for (d, delta) in ((yearly, Year(1)), (yearly, Month(12)), (yearly, Quarter(4)), (quarterly, Quarter(1)),
                           (monthly, Month(1)), (weekly, Week(1)), (weekly, Day(7)), (daily, Day(1)),
                           (hourly, Hour(1)), (hourly, Minute(60)))
            @test same(did_imputation(d, :Y, :i, :t, :Ei; kw..., delta))
        end
        # Dates that are not the first of their month are counted in days.
        @test same(did_imputation(dated(s -> Date(2000, 1, 31) + Day(7s)), :Y, :i, :t, :Ei; kw...))

        # The period in the model: unit trends, an interaction with the period, anticipation, groups.
        for extra in ((; unitcontrols = :t), (; fe = (:i, "state#t"), autosample = true), (; shift = 2),
                      (; avgeffectsby = [:Ei]), (; hbalance = true), (; timecontrols = :wu))
            a = quiet(() -> did_imputation(monthly, :Y, :i, :t, :Ei; horizons = 0:3, extra...))
            @test same(a, quiet(() -> did_imputation(p1, :Y, :i, :t, :Ei; horizons = 0:3, extra...)))
        end
        # With dates `shift` counts periods; with numbers it is in units of the period column, as in Stata.
        shifted = did_imputation(p1, :Y, :i, :t, :Ei; horizons = 0:3, shift = 1)
        @test same(did_imputation(quarterly, :Y, :i, :t, :Ei; horizons = 0:3, shift = 1), shifted)
        doubled = merge(p1, (; t = 2 .* p1.t, Ei = [ismissing(e) ? missing : 2e for e in p1.Ei]))
        @test same(did_imputation(doubled, :Y, :i, :t, :Ei; horizons = 0:3, shift = 2, delta = 2), shifted)
        @test_throws ArgumentError did_imputation(doubled, :Y, :i, :t, :Ei; horizons = 0:3, shift = 1, delta = 2)

        # A table that has never-treated units only has a column of missing event dates.
        err = try did_imputation(merge(monthly, (; Ei = fill(missing, n))), :Y, :i, :t, :Ei) catch e; e end
        @test err isa ArgumentError && occursin("no treated observations", err.msg)

        failure(f) = try f(); nothing catch e; e end
        problems = [
            (() -> did_imputation(merge(monthly, (; Ei = p1.Ei)), :Y, :i, :t, :Ei)) => "same kind of date",
            (() -> did_imputation(merge(p1, (; Ei = monthly.Ei)), :Y, :i, :t, :Ei)) => "same kind of date",
            (() -> did_imputation(monthly, :Y, :i, :t, :Ei; delta = 1)) => "with dates",
            (() -> did_imputation(p1, :Y, :i, :t, :Ei; delta = Month(1))) => "is a number",
            (() -> did_imputation(daily, :Y, :i, :t, :Ei; delta = Month(1))) => "first of its month",
            (() -> did_imputation(monthly, :Y, :i, :t, :Ei; delta = Hour(1))) => "does not go with dates",
            (() -> did_imputation(hourly, :Y, :i, :t, :Ei; delta = Month(1))) => "does not go with times",
            (() -> did_imputation(monthly, :Y, :i, :t, :Ei; delta = Month(0))) => "positive",
            (() -> did_imputation(p1, :Y, :i, :t, :Ei; delta = 0)) => "positive",
            (() -> did_imputation(merge(p1, (; t = string.(p1.t))), :Y, :i, :t, :Ei)) => "numbers or dates",
            # A period twice the data's, and event dates in the middle of a month, leave periods since treatment that are not whole.
            (() -> did_imputation(yearly, :Y, :i, :t, :Ei; delta = Year(2))) => "not a whole number",
            (() -> did_imputation(merge(monthly, (; Ei = [ismissing(e) ? missing : e + Day(14) for e in monthly.Ei])), :Y, :i, :t, :Ei)) => "not a whole number",
            (() -> did_imputation(monthly, :Y, :i, :t, :Ei; controls = [:t])) => "numeric",
        ]
        for (attempt, words) in problems
            err = failure(attempt)
            @test err isa ArgumentError && occursin(words, err.msg)
        end
    end

    @testset "invariance" begin
        p1 = panels["p1"]
        kw = (; weights = :w, horizons = 0:4, pretrends = 2, controls = [:x1], cluster = :state, leaveout = true)
        base = did_imputation(p1, :Y, :i, :t, :Ei; kw...)
        same(m) = coef(m) ≈ coef(base) && vcov(m) ≈ vcov(base) && m.pre_F ≈ base.pre_F && nobs(m) == nobs(base)

        perm = shuffle(Xoshiro(1), 1:length(p1.Y))
        shuffled = map(v -> v[perm], p1)
        m = did_imputation(shuffled, :Y, :i, :t, :Ei; kw...)
        @test same(m)
        @test m.esample[invperm(perm)] == base.esample
        # The order of the rows is not part of the panel's type: a shuffled table, or one that loses a
        # row, runs the code compiled for a table in order.
        panelof(d) = BJS.Panel(BJS.Tables.columns(d), :Y, :i, :t, :Ei; weights = nothing, controls = Symbol[],
                               cluster = :i, avgeffectsby = [:Ei, :t], shift = 0, delta = nothing)
        holed = merge(p1, (; Y = [r == 7 ? missing : v for (r, v) in enumerate(p1.Y)]))
        @test panelof(p1).rows isa UnitRange && panelof(shuffled).rows isa Vector{Int} && panelof(holed).rows isa Vector{Int}
        @test typeof(panelof(shuffled)) === typeof(panelof(holed)) === typeof(panelof(p1))
        # Nor is `did_imputation` compiled again for a table of another type or options written another way.
        body = Base.bodyfunction(which(did_imputation, (Any, Vector{Symbol}, Symbol, Symbol, Symbol)))
        compiled() = sum(length(collect(Base.specializations(method))) for method in methods(body))
        before = compiled()
        wider = merge(p1, (; extra = p1.Y))
        @test same(did_imputation(wider, [:Y], "i", :t, :Ei; kw..., horizons = [0, 1, 2, 3, 4], controls = :x1)[1])
        @test compiled() == before

        @test same(did_imputation(merge(p1, (; i = string.("unit", p1.i))), :Y, :i, :t, :Ei; kw...))
        @test same(did_imputation(merge(p1, (; w = 250 .* p1.w)), :Y, :i, :t, :Ei; kw...))
        @test same(did_imputation(merge(p1, (; t = 1990.0 .+ p1.t, Ei = 1990 .+ p1.Ei)), :Y, :i, :t, :Ei; kw...))
        # Periods a tenth apart: (0.7 - 0.3) / 0.1 is not 4 in binary, yet four periods have passed.
        @test same(did_imputation(merge(p1, (; t = p1.t ./ 10, Ei = p1.Ei ./ 10)), :Y, :i, :t, :Ei; kw..., delta = 0.1))
        rowtable = [NamedTuple{keys(p1)}(row) for row in zip(values(p1)...)]
        @test same(did_imputation(rowtable, "Y", "i", "t", "Ei"; kw...))
    end

    @testset "dense algebra" begin
        # The same estimator from explicit dummy-variable regressions on a small panel.
        rng = Xoshiro(7)
        N, T = 40, 8
        i = repeat(1:N; inner = T); t = repeat(1:T; outer = N)
        ei = [u % 5 == 0 ? 0 : 3 + u % 4 for u in i]                 # 0: never treated
        x = randn(rng, N * T)
        D = (ei .> 0) .& (t .>= ei)
        y = 0.3 .* i .+ 0.5 .* t .+ 0.7 .* x .+ D .* (1 .+ 0.1 .* (t .- ei)) .+ randn(rng, N * T)
        Z = hcat([i .== u for u in 1:N]..., [t .== s for s in 1:T]..., x) .* 1.0
        Z0 = Z[.!D, :]; Z1 = Z[D, :]
        beta = pinv(Z0) * y[.!D]
        effects = y[D] .- Z1 * beta
        w1 = fill(1 / count(D), count(D))
        v0 = -Z0 * (pinv(Z0' * Z0) * (Z1' * w1))
        resid = zeros(N * T)
        resid[.!D] .= y[.!D] .- Z0 * beta
        cohort = [(e, s) for (e, s) in zip(ei[D], t[D])]
        resid[D] .= [tau - sum(effects[cohort .== Ref(c)]) / count(cohort .== Ref(c)) for (tau, c) in zip(effects, cohort)]
        v = zeros(N * T); v[.!D] .= v0; v[D] .= w1
        score = [sum(v[i .== u] .* resid[i .== u]) for u in 1:N]
        m = did_imputation((; y, i, t, ei = replace(ei, 0 => missing), x), :y, :i, :t, :ei; controls = :x)
        @test coef(m)[1] ≈ sum(w1 .* effects)
        @test stderror(m)[1] ≈ sqrt(sum(abs2, score))
        @test coef(m)[2] ≈ beta[end]
    end

    @testset "per-observation output" begin
        p1 = panels["p1"]
        kw = (; weights = :w, horizons = 0:2, pretrends = 1, controls = [:x1], cluster = :state, leaveout = true)
        base = did_imputation(p1, :Y, :i, :t, :Ei; kw...)
        m = did_imputation(p1, :Y, :i, :t, :Ei; kw..., saveestimates = true, saveweights = true, saveresid = true)
        @test coef(m) == coef(base) && vcov(m) == vcov(base)
        @test base.effects === base.imputed === base.weights === base.residuals === nothing

        # Stata's saveestimates, saveweights and saveresid for the same specification.
        raw, _ = readdlm(joinpath(FIXTURES, "obs_p1.csv"), ','; header = true)
        rowof = Dict((i, t) => r for (r, (i, t)) in enumerate(zip(p1.i, p1.t)))
        rows = [rowof[(Int(raw[r, 1]), Int(raw[r, 2]))] for r in axes(raw, 1)]
        has = [x isa Number for x in raw[:, 3]]
        @test ismissing.(m.effects[rows]) == .!has
        @test Float64.(m.effects[rows][has]) ≈ Float64.(raw[has, 3]) rtol = 1e-7
        @test m.weights[rows, :] ≈ Float64.(raw[:, 4:6]) rtol = 1e-7
        for e in 1:3
            mine = m.residuals[rows, e]
            there = findall(!ismissing, mine)
            @test count(ismissing, mine) > 0
            @test Float64.(mine[there]) ≈ Float64.(raw[there, 6+e]) rtol = 1e-7
        end
        treated = coalesce.(p1.t .>= p1.Ei, false)
        @test all(!ismissing, m.imputed)
        @test m.imputed[treated] ≈ p1.Y[treated] .- m.effects[treated]
        @test all(ismissing, m.effects[.!treated])

        # The weights reproduce the estimates, sum to zero over each unit, period and control,
        # and with the residuals reproduce the covariance matrix.
        specs = [(; weights = :w, horizons = 0:3, controls = [:x1, :x2], cluster = :g),
                 (; hetby = :het, wtr = :wt2, leaveout = true),
                 (; horizons = 0:2, hbalance = true, project = [:z1], cluster = :state),
                 (; weights = :w, wtr = [:wsigned, :wt1], sum = true, minn = 0)]
        for kw in specs
            m = did_imputation(p1, :Y, :i, :t, :Ei; kw..., saveweights = true, saveresid = true)
            KE = length(m.Nt)
            w = haskey(kw, :weights) ? Float64.(p1.w) : ones(length(p1.Y))
            get(kw, :sum, false) || (w .*= length(w) / sum(w))
            wW = w .* m.weights
            @test vec(sum(wW .* p1.Y; dims = 1)) ≈ coef(m)[1:KE]
            scale = maximum(abs, wW)
            for by in (p1.i, p1.t)
                totals = zeros(maximum(by), KE)
                for r in eachindex(by)
                    totals[by[r], :] .+= wW[r, :]
                end
                @test maximum(abs, totals) < 1e-9 * scale * length(w)
            end
            for x in get(kw, :controls, Symbol[])
                @test maximum(abs, sum(wW .* p1[x]; dims = 1)) < 1e-9 * scale * length(w)
            end
            cl = p1[get(kw, :cluster, :i)]
            scores = zeros(maximum(cl), KE)
            for r in eachindex(cl)
                scores[cl[r], :] .+= wW[r, :] .* coalesce.(m.residuals[r, :], 0.0)
            end
            @test scores' * scores ≈ vcov(m)[1:KE, 1:KE]
            @test all(iszero, m.weights[.!m.esample, :])
        end
    end

    @testset "estimand options" begin
        p1 = panels["p1"]
        # Groups named by strings give the same estimates as the same groups numbered.
        a = did_imputation(p1, :Y, :i, :t, :Ei; hetby = :het, horizons = 0:1)
        b = did_imputation(merge(p1, (; het = string.("g", p1.het))), :Y, :i, :t, :Ei; hetby = :het, horizons = 0:1)
        @test coef(a) == coef(b) && vcov(a) == vcov(b)
        @test coefnames(b) == ["tau0_g0", "tau0_g1", "tau0_g2", "tau1_g0", "tau1_g1", "tau1_g2"]
        # A difference between two groups is a sum with weights of opposite sign.
        treated = coalesce.(p1.t .>= p1.Ei, false)
        share(g) = (p1.het .== g) ./ count((p1.het .== g) .& treated)
        d = did_imputation(merge(p1, (; diff = share(1) .- share(0))), :Y, :i, :t, :Ei; wtr = :diff, sum = true)
        byhet = did_imputation(p1, :Y, :i, :t, :Ei; hetby = :het)
        @test coef(d)[1] ≈ coef(byhet)[2] - coef(byhet)[1]
        @test_throws ArgumentError did_imputation(merge(p1, (; diff = share(1) .- share(0))), :Y, :i, :t, :Ei; wtr = :diff)
        # Weights on untreated observations play no part (in Stata they alter the standard errors).
        noisy = merge(p1, (; wt1 = coalesce.(p1.wt1, 7.0), wt2 = ifelse.(treated, p1.wt2, 3.0)))
        for kw in ((; wtr = :wt1), (; wtr = [:wt1, :wt2], sum = true))
            a = did_imputation(p1, :Y, :i, :t, :Ei; kw...)
            b = did_imputation(noisy, :Y, :i, :t, :Ei; kw...)
            @test coef(a) == coef(b) && vcov(a) == vcov(b) && a.esample == b.esample
        end
        # A regression line passes through the means, so the projection recovers the average effect.
        proj = did_imputation(p1, :Y, :i, :t, :Ei; project = :z1)
        @test coef(proj)[1] + coef(proj)[2] * sum(p1.z1[treated]) / count(treated) ≈
              coef(did_imputation(p1, :Y, :i, :t, :Ei))[1]

        extra = merge(p1, (; neg = -p1.het))
        for kw in ((; wtr = [:wt1, :wt2], horizons = 0:2), (; hbalance = true), (; sum = true, autosample = true),
                   (; horizons = 0:2, hbalance = true, autosample = true), (; project = :z1, autosample = true),
                   (; project = :z1, hetby = :het), (; project = :z1, sum = true), (; project = :z1, wtr = :wt1),
                   (; saveresid = true, se = false), (; hetby = :x1), (; hetby = :neg), (; hetby = :g),
                   (; hetby = :wt1), (; weights = :w, horizons = 0:2, hbalance = true))
            @test_throws ArgumentError did_imputation(extra, :Y, :i, :t, :Ei; kw...)
        end
        @test_logs (:warn, r"collinearity") did_imputation(p1, :Y, :i, :t, :Ei; project = [:z1, :z3])
        # The slope on a projection variable does not depend on where the other variables lie: far from
        # zero they are not taken for the constant and left out of the regression.
        proj = did_imputation(p1, :Y, :i, :t, :Ei; project = [:z1, :z2])
        far = did_imputation(merge(p1, (; z1 = 1e4 .+ p1.z1, z2 = 2e4 .+ p1.z2)), :Y, :i, :t, :Ei; project = [:z1, :z2])
        @test coefnames(far) == coefnames(proj) == ["tau_cons", "tau_z1", "tau_z2"]
        @test isapprox(coef(far)[2:3], coef(proj)[2:3]; rtol = 1e-6) && isapprox(stderror(far)[2:3], stderror(proj)[2:3]; rtol = 1e-6)
        @test coef(far)[1] + 1e4 * coef(far)[2] + 2e4 * coef(far)[3] ≈ coef(proj)[1] rtol = 1e-6      # the same line
        @test_throws ArgumentError quiet(() -> did_imputation(merge(p1, (; one = ones(length(p1.Y)))), :Y, :i, :t, :Ei; project = :one))
    end

    @testset "allocation" begin
        # A type instability in an inner loop allocates on every row; the working memory of a
        # call is otherwise a few columns' worth.
        p1 = panels["p1"]
        did_imputation(p1, :Y, :i, :t, :Ei)
        @test @allocated(did_imputation(p1, :Y, :i, :t, :Ei)) < 100 * length(p1.Y)
        kw = (; horizons = 0:5, pretrends = 3, controls = [:x1])
        did_imputation(p1, :Y, :i, :t, :Ei; kw...)
        @test @allocated(did_imputation(p1, :Y, :i, :t, :Ei; kw...)) < 160 * length(p1.Y)
    end

    @testset "interface" begin
        p1 = panels["p1"]
        m = did_imputation(p1, :Y, :i, :t, :Ei; horizons = 0:2, pretrends = 2, controls = [:x1])
        @test responsename(m) == "Y"
        @test size(confint(m)) == (6, 2)
        ct = coeftable(m)
        @test ct.rownms == coefnames(m)
        lo, hi = confint(m)[1, :]
        @test lo < coef(m)[1] < hi
        @test (hi - lo) / 2 ≈ 1.959963984540054 * stderror(m)[1]
        out = sprint(show, m)
        @test occursin("tau0", out) && occursin("Pre-trend test", out)
        @test_throws ArgumentError did_imputation(p1, :Y, :i, :t, :Ei; horizons = 0:2, allhorizons = true)
        @test_throws ArgumentError did_imputation(p1, :Y, :i, :t, :Ei; horizons = [-1])
        # A single horizon given as a number, as in Stata's `horizons(3)`.
        single = did_imputation(p1, :Y, :i, :t, :Ei; horizons = 3)
        @test coefnames(single) == ["tau3"] && coef(single) == coef(did_imputation(p1, :Y, :i, :t, :Ei; horizons = [3]))
        @test_throws ArgumentError did_imputation(merge(p1, (; w = -p1.w)), :Y, :i, :t, :Ei; weights = :w)
        @test_throws ArgumentError did_imputation(merge(p1, (; t = p1.t .+ 0.5)), :Y, :i, :t, :Ei)
        @test_throws ArgumentError did_imputation(merge(p1, (; Ei = fill(1, length(p1.Y)))), :Y, :i, :t, :Ei)

        # A control that only varies among treated observations has no coefficient to impute with.
        onlytreated = p1.D .* p1.x1
        @test_throws ArgumentError did_imputation(merge(p1, (; z = onlytreated)), :Y, :i, :t, :Ei; controls = [:z])
        # Next to fixed effects the level of a control changes nothing, however far from zero it lies;
        # a control that is dropped as collinear is named in a warning.
        near = did_imputation(p1, :Y, :i, :t, :Ei; horizons = 0:3, controls = [:x1])
        far = did_imputation(merge(p1, (; x1 = 1e7 .+ p1.x1)), :Y, :i, :t, :Ei; horizons = 0:3, controls = [:x1])
        @test isapprox(coef(far), coef(near); rtol = 1e-8) && isapprox(vcov(far), vcov(near); rtol = 1e-8)
        @test_logs (:warn, r"Controls dropped because of collinearity: state\.") did_imputation(p1, :Y, :i, :t, :Ei; controls = [:state, :x1])
        # Controls are centred and scaled before anything is computed from them, so their units of
        # measurement change nothing but the size of their own coefficients.
        kw = (; horizons = 0:3, pretrends = 2, controls = [:x1, :x2], weights = :w, cluster = :state)
        plain = did_imputation(p1, :Y, :i, :t, :Ei; kw...)
        rescaled = did_imputation(merge(p1, (; x1 = 1e-9 .* p1.x1, x2 = 3e11 .+ 1e9 .* p1.x2)), :Y, :i, :t, :Ei; kw...)
        factor = vcat(ones(6), 1e9, 1e-9)
        @test isapprox(coef(rescaled), coef(plain) .* factor; rtol = 1e-9)
        @test isapprox(stderror(rescaled), stderror(plain) .* factor; rtol = 1e-9)
        @test isapprox(rescaled.pre_F, plain.pre_F; rtol = 1e-8)
        # Nor does the unit of a slope variable change what its slopes cost in degrees of freedom.
        kw = (; unitcontrols = :x2, horizons = 0:2, pretrends = 2, controls = [:x1], autosample = true, minn = 0)
        plain = quiet(() -> did_imputation(p1, :Y, :i, :t, :Ei; kw...))
        rescaled = quiet(() -> did_imputation(merge(p1, (; x2 = 1e-9 .* p1.x2)), :Y, :i, :t, :Ei; kw...))
        @test coef(rescaled) ≈ coef(plain) && stderror(rescaled) ≈ stderror(plain) && rescaled.pre_F ≈ plain.pre_F
        # The matrix of controls is filled a tile of observations at a time: the same numbers across the
        # tiles' boundaries and for rows out of order, with a constant left at zero.
        rng = Xoshiro(3); n = 3 * BJS.TILE + 17
        columns = [5 .+ randn(rng, n), rand(rng, 1:9, n), [r % 5 == 0 ? missing : sqrt(r) for r in 1:n], fill(3.0, n)]
        sel = [r % 5 != 0 for r in 1:n]
        rows = shuffle(rng, findall(sel))
        X, scale = BJS.control_matrix(columns, rows, sel)
        for (c, column) in enumerate(columns)
            v = Float64.(column[rows]); centre = sum(v) / length(v); spread = sqrt(sum(abs2, v .- centre) / length(v))
            @test c == 4 ? scale[c] == 1 && all(iszero, X[c, :]) : scale[c] ≈ spread && X[c, :] ≈ (v .- centre) ./ spread
        end

        # Leave-out averages need more than one cluster in each avgeffectsby group.
        i = repeat(1:6; inner = 5); t = repeat(1:5; outer = 6)
        ei = [u == 1 ? 3 : u == 2 ? 4 : missing for u in i]
        d = (; y = Float64.(i .* t), i, t, ei)
        @test_throws ArgumentError did_imputation(d, :y, :i, :t, :ei; leaveout = true, minn = 0)
        @test did_imputation(d, :y, :i, :t, :ei; minn = 0) isa DIDImputation
    end
end
