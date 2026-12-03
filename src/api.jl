symbols(x::Union{Symbol,AbstractString}) = [Symbol(x)]
symbols(::Nothing) = Symbol[]
symbols(x) = Symbol[Symbol(v) for v in x]

# Fixed effects as lists of the columns they interact: `:state` is one column, `"state#t"` or
# `(:state, :t)` the interaction of two.
feterm(x::Symbol) = feterm(String(x))
feterm(x::AbstractString) = Symbol[Symbol(strip(v)) for v in split(x, '#')]
feterm(x) = Symbol[Symbol(v) for v in x]
feterms(::Nothing) = Vector{Symbol}[]
feterms(x::Union{Symbol,AbstractString}) = [feterm(x)]
feterms(x) = Vector{Symbol}[feterm(v) for v in x]

"""
    did_imputation(table, y, i, t, ei; kwargs...) -> DIDImputation
    did_imputation(table, [y1, y2, ...], i, t, ei; kwargs...) -> Vector{DIDImputation}

Imputation estimator of Borusyak, Jaravel and Spiess (2024) for staggered-adoption
difference-in-differences, following Stata's `did_imputation`.

`table` is any Tables.jl table; `y` is the outcome, `i` the unit, `t` the period and `ei` the
period in which the unit is first treated (missing for never-treated units). An observation is
treated when `t >= ei`. Periods are numbers, or `Date`s or `DateTime`s in both columns.

Given several outcomes, the same specification is estimated for each and the results come
back in the order given. Each equals the result of a separate call. Outcomes that are
missing in the same rows share their sample, the fit of the model's regressors and the
weights of the estimands, so every outcome after the first costs a fraction of a call of
its own; this replaces Stata's `saveweights` and `loadweights`.

The model of untreated outcomes has unit and period fixed effects plus `controls`, unless
`fe`, `unitcontrols` or `timecontrols` say otherwise. It is fitted on untreated observations
and extrapolated to treated ones; each treated observation's effect is its outcome minus the
imputed value, and the estimands average those effects.

# What is estimated
- `horizons`: periods since treatment to report separately (`tau0`, `tau1`, ...), e.g. `0:5`.
  Without it a single average effect on the treated, `tau`, is reported.
- `allhorizons = false`: report every horizon present in the sample.
- `hbalance = false`: with horizons, use only the units observed at every horizon, so that
  the horizons average over the same units.
- `wtr`: one or more columns of weights on treated observations. One column gives `tau` (and
  can be combined with horizons); several give `tau_<column>` for each.
- `sum = false`: report weighted sums of effects instead of weighted averages. Needed for
  `wtr` weights of mixed sign, such as a difference between two groups.
- `hetby`: a column of groups (non-negative integers or strings, at most 30 values); every
  estimand is reported separately for each group, as `tau_<group>` or `tau0_<group>`.
- `project`: numeric columns; reports the coefficients of a regression of the treatment
  effects on a constant and these columns (`tau_cons`, `tau_<column>`), by horizon if
  horizons are given.
- `pretrends = 0`: number of leads `pre1, ..., prek` in a separate regression on untreated
  observations, with a joint test that they are zero.

# The model and the sample
- `fe = (i, t)`: the fixed effects. An element is a column or an interaction of columns,
  written `"state#t"` or `(:state, :t)`; for example `fe = (i, "state#t")` replaces the
  period effects by state-by-period effects. `fe = ()` leaves only a constant.
- `unitcontrols`: columns whose slope differs by unit, on top of unit effects; the period
  column gives unit-specific linear trends.
- `timecontrols`: columns whose slope differs by period, on top of period effects.
- `controls`: time-varying controls.
- `weights`: estimation weights; they weight the regression and the averages of effects.
- `autosample = false`: drop treated observations whose untreated outcome cannot be imputed,
  instead of throwing an [`ImputationError`](@ref).
- `delta`: the length of one period. For numeric periods a number, 1 by default. For dates a
  `Dates.Period`: `Month(1)`, `Quarter(1)` and `Year(1)` need dates on the first of the month,
  `Day(1)` and `Week(1)` take any. By default it is the smallest gap between two periods of
  the data.
- `shift = 0`: treat units as treated early, to allow for anticipation. With dates it counts
  periods; with numbers it is in units of `t`, as in Stata, which is the same when `delta` is 1.
- `minn = 30`: suppress estimands whose effective number of treated observations is smaller.
  A suppressed estimand is reported as `NaN`.

# Fixed effects with many levels
The fixed effect with the most levels, usually the unit, costs nothing extra however many
levels it has. The other fixed effects form a linear system with one unknown per level. A
small system is solved directly, and so is a large one that splits into small independent
parts: `fe = (i, "state#t")` gives one part per state when units stay in their state. A
large system that does not split, such as that of a firm effect next to unit and period
effects, is solved by conjugate gradients.
- `tol = 1e-10`: the tolerance of that iteration, relative to the size of each right-hand side.
- `maxit = 10_000`: the largest number of iterations, each a pass over the data.

# Standard errors
- `cluster = i`: cluster variable.
- `avgeffectsby = (ei, t)`: groups of treated observations whose average effect is removed
  when computing residuals.
- `leaveout = false`: leave the own cluster out of those averages.
- `se = true`: compute standard errors.
- `alpha = 0.05`: significance level of the reported confidence intervals.

# Per-observation output
- `saveestimates = false`: keep each treated observation's effect and every observation's
  imputed untreated outcome (fields `effects` and `imputed` of the result).
- `saveweights = false`: keep the weight of every observation in every estimand (`weights`).
- `saveresid = false`: keep the residuals behind the standard errors (`residuals`).

Estimates agree with Stata's. Standard errors are computed by a direct solve where Stata
iterates to a tolerance, so they agree to about six digits at Stata's default settings.
Where conjugate gradients are used, estimates and standard errors are accurate to about
eight digits at the default `tol`.

The event date must be the same in every row of a unit. Infinite values in the outcome,
the controls or the weights are an error (missing values and `NaN` drop the row), and rows
that repeat a unit and period draw a warning when the model has a unit effect.
"""
did_imputation(@nospecialize(table), y::Union{Symbol,AbstractString}, i, t, ei; kwargs...) =
    only(did_imputation(table, [y], i, t, ei; kwargs...))

Base.@nospecializeinfer function did_imputation(table, y, i, t, ei;
                        horizons = nothing, allhorizons::Bool = false, hbalance::Bool = false,
                        wtr = nothing, sum::Bool = false, hetby = nothing, project = nothing,
                        pretrends::Integer = 0, fe = (i, t), unitcontrols = nothing,
                        timecontrols = nothing, controls = Symbol[], weights = nothing,
                        cluster = i, avgeffectsby = (ei, t), leaveout::Bool = false,
                        minn::Real = 30, autosample::Bool = false, shift::Integer = 0,
                        delta = nothing, se::Bool = true, alpha::Real = 0.05,
                        tol::Real = 1e-10, maxit::Integer = 10_000,
                        saveestimates::Bool = false, saveweights::Bool = false,
                        saveresid::Bool = false)
    # One compiled method serves every type of table and every way of writing the options: the
    # work is done by the functions called from here, which get columns and options of known types.
    @nospecialize
    outcomes = Symbol[Symbol(v) for v in y]
    isempty(outcomes) && throw(ArgumentError("no outcome was given"))
    allunique(outcomes) || throw(ArgumentError("the outcomes must be distinct"))
    i, t, ei = Symbol(i), Symbol(t), Symbol(ei)
    controls = symbols(controls); wtr = symbols(wtr); project = symbols(project)
    hs = horizons === nothing ? nothing : horizons isa Real ? Int[horizons] : collect(Int, horizons)
    byhorizon = allhorizons || hs !== nothing
    if hs !== nothing
        allhorizons && throw(ArgumentError("`horizons` and `allhorizons` cannot be combined"))
        all(>=(0), hs) || throw(ArgumentError("horizons must be non-negative"))
        allunique(hs) || throw(ArgumentError("horizons must be distinct"))
    end
    byhorizon && length(wtr) > 1 &&
        throw(ArgumentError("horizons cannot be combined with more than one `wtr` column"))
    hbalance && !byhorizon && throw(ArgumentError("`hbalance` needs `horizons` or `allhorizons`"))
    for (flag, name) in ((sum, "sum"), (hbalance, "hbalance"), (!isempty(project), "project"))
        autosample && flag && throw(ArgumentError(
            "`autosample` cannot be combined with `$name`; restrict the sample explicitly"))
    end
    for (flag, name) in ((hetby !== nothing, "hetby"), (sum, "sum"), (!isempty(wtr), "wtr"))
        !isempty(project) && flag && throw(ArgumentError("`project` cannot be combined with `$name`"))
    end
    saveresid && !se && throw(ArgumentError("`saveresid` needs standard errors (`se = true`)"))
    pretrends >= 0 || throw(ArgumentError("`pretrends` must be non-negative"))
    minn >= 0 || throw(ArgumentError("`minn` must be non-negative"))
    0 < alpha < 1 || throw(ArgumentError("`alpha` must lie between 0 and 1"))
    tol > 0 || throw(ArgumentError("`tol` must be positive"))
    maxit > 0 || throw(ArgumentError("`maxit` must be positive"))

    cols = Tables.columns(table)
    terms = feterms(fe); unitcontrols = symbols(unitcontrols); timecontrols = symbols(timecontrols)
    used = vcat(outcomes, i, t, ei, controls, wtr, project, symbols(weights), Symbol(cluster), symbols(avgeffectsby),
                symbols(hetby), unitcontrols, timecontrols, terms...)
    absent = setdiff(used, Tables.columnnames(cols))
    isempty(absent) || throw(ArgumentError("not in the table: $(join(absent, ", "))"))
    results = Vector{DIDImputation}(undef, length(outcomes))
    # Outcomes that are missing in the same rows have the same sample, and with it the same
    # panel, estimands and weights. Each such group is estimated together.
    for members in outcome_groups(cols, outcomes)
        panel = Panel(cols, outcomes[members[1]], i, t, ei;
                      weights = weights === nothing ? nothing : Symbol(weights), controls,
                      cluster = Symbol(cluster), avgeffectsby = symbols(avgeffectsby),
                      shift = Int(shift), delta, rescale = !sum, fe = terms,
                      unitcontrols, timecontrols)
        rows = panel.rows
        unit, nunit = hbalance ? group(Tables.getcolumn(cols, i)[rows], fill(true, length(rows))) : (Int32[], 0)
        het, hetlabels = hetby === nothing ? (Int32[], String[]) :
                         hetby_groups(Tables.getcolumn(cols, Symbol(hetby)), rows, panel.K)
        proj = Matrix{Float64}(undef, length(project), length(rows))
        for (c, name) in enumerate(project)
            proj[c, :] = treated_values(cols, name, rows, panel.K)
        end
        wtrvalues = Vector{Float64}[]
        for name in wtr
            push!(wtrvalues, treated_values(cols, name, rows, panel.K))
        end
        spec = EstimandSpec(wtrvalues, length(wtr) == 1 ? ["tau"] : ["tau_$name" for name in wtr],
                            hs, allhorizons, unit, nunit, het, hetlabels, proj, string.(project))
        est = Estimands(panel, spec)
        panels = [panel]
        for o in @view members[2:end]
            push!(panels, withoutcome(panel, numeric(cols, outcomes[o]), outcomes[o]))
        end
        results[members] = estimate(panels, est, string.(outcomes[members]), string.(controls), Int(pretrends);
                                    minn, autosample, leaveout, se, alpha = Float64(alpha),
                                    normalise = !sum && isempty(project), saveestimates, saveweights,
                                    saveresid, tol = Float64(tol), maxit = Int(maxit))
    end
    return results
end

# Rows in which a column is missing or NaN, or nothing if there are none.
function absent_rows(col::AbstractVector)
    eltype(col) <: Union{Integer,AbstractString,Symbol} && return nothing
    first = findfirst(!present, col)
    first === nothing && return nothing
    out = falses(length(col))
    @inbounds for r in first:lastindex(col)
        out[r] = !present(col[r])
    end
    return out
end

# The outcomes grouped by the rows in which they are absent, each group in the order given.
function outcome_groups(@nospecialize(cols), outcomes::Vector{Symbol})
    length(outcomes) == 1 && return [[1]]
    patterns = Any[]; groups = Vector{Int}[]
    for (o, name) in enumerate(outcomes)
        pattern = absent_rows(numeric(cols, name))
        g = findfirst(isequal(pattern), patterns)
        if g === nothing
            push!(patterns, pattern); push!(groups, [o])
        else
            push!(groups[g], o)
        end
    end
    return groups
end

# A column of weights or projection variables in the panel's order, NaN where missing.
function treated_values(@nospecialize(cols), name::Symbol, @nospecialize(rows::AbstractVector{Int}), K::Vector{Int32})
    v = gather_nan(numeric(cols, name), rows)::Vector{Float64}
    @inbounds for j in eachindex(v)
        K[j] >= 0 && isinf(v[j]) && throw(ArgumentError(
            "column :$name is infinite in row $(rows[j]), a treated observation"))
    end
    return v
end

# Flagged observations that are treated from the first period of the data. Entries are ordered
# by observation, so an observation's entries are adjacent.
function treated_throughout(@nospecialize(p::Panel), est::Estimands, ok::Vector{Bool})
    K = p.K; elapsed = p.elapsed; time = p.time
    n = 0; last = 0
    @inbounds for e in eachindex(ok)
        j = est.obs[e]
        (ok[e] || j == last) && continue
        last = j
        n += K[j] >= elapsed[time[j]] - 1e-6        # `elapsed` is a quotient and may be off by rounding error
    end
    return n
end

# What the outcomes of one estimation share: the estimands and their sample, the coefficients of
# the weights, and the degrees of freedom of the two regressions.
struct Shared
    est::Estimands                  # the estimands that are reported, on the observations that enter them
    ea::Vector{Float64}             # each entry's weight times its observation's estimation weight
    uent::Vector{Int}
    coefnames::Vector{String}
    Nt::Vector{Int}
    Nc::Int
    cannot::BitVector
    esample::BitVector
    droplist::Vector{String}
    autosample_drop::Vector{String}
    autosample_trim::Vector{String}
    GT::Matrix{Float64}             # see `weight_coefficients`; empty unless needed
    GX::Matrix{Float64}
    weights::Union{Nothing,Matrix{Float64}}
    thetaT::Matrix{Float64}         # transpose of the first stage's theta; empty unless needed
    omitted::Vector{Int}            # coefficients that are not estimated, and are reported as NaN
    control::Float64                # small-sample factor of the control coefficients,
    pre::Float64                    # of the pre-trend coefficients,
    predf::Int                      # and the degrees of freedom of the pre-trend test
end

# The panels differ in the outcome alone. The first is estimated in full; the others reuse all
# of its work that does not involve the outcome.
#
# `estimate`, `prepare` and `finish` direct the work and do none of it, so they are compiled once
# and not for each kind of panel. Every step that loops over the observations is a function of
# its own, compiled for the panel at hand and reached from here by dynamic dispatch; the type of
# what it returns is stated where it is called.
Base.@nospecializeinfer function estimate(ps::Vector{<:Panel}, est::Estimands, ynames::Vector{String},
                                          controlnames::Vector{String}, h::Int; minn::Real, autosample::Bool,
                                          leaveout::Bool, se::Bool, alpha::Float64, normalise::Bool,
                                          saveestimates::Bool, saveweights::Bool, saveresid::Bool,
                                          tol::Float64 = 1e-10, maxit::Int = 10_000)
    @nospecialize
    p = ps[1]::Panel
    Nc = count(<(0), p.K)
    Nc > 0 || throw(ArgumentError(
        "there are no untreated observations (t < ei or missing ei); check the period and event-date columns"))
    Nc < length(p) || throw(ArgumentError(
        "there are no treated observations (t >= ei); check the period and event-date columns"))
    se && p.ncl < 2 && throw(ArgumentError(
        "standard errors need at least two clusters and the cluster column takes one value; " *
        "pass `se = false` for the estimates alone"))

    # Steps 1 and 2: fit the model on untreated observations and impute it for the treated.
    fs = FirstStage(p, h; tol, maxit)::FirstStage
    # Step 3: the estimands, over the treated observations whose untreated outcome is identified.
    shared = prepare(p, fs, est, controlnames, Nc; minn, autosample, normalise, se, saveweights)
    stages = length(ps) == 1 ? [fs] : vcat(fs, outcome_stages(fs, @view ps[2:end])::Vector{FirstStage})
    results = DIDImputation[]
    for o in eachindex(ps)
        push!(results, finish(ps[o], stages[o], shared, ynames[o]; leaveout, se, alpha, saveestimates, saveresid,
                              own = o > 1))
    end
    return results
end

Base.@nospecializeinfer function prepare(p::Panel, fs::FirstStage, est::Estimands, controlnames::Vector{String},
                                         Nc::Int; minn::Real, autosample::Bool, normalise::Bool, se::Bool,
                                         saveweights::Bool)
    @nospecialize
    k = fs.k; h = fs.h
    names = est.names
    KE = length(names)
    rows = p.rows; uptr = p.uptr; w = p.w       # read once: of a panel of unknown kind, a field is a lookup
    cannot = falses(p.nrows)
    autosample_drop = String[]; autosample_trim = String[]
    ok = imputable(p, fs, est, entries_by_unit(uptr, est))::Vector{Bool}
    if !all(ok)
        lost = falses(KE)
        for e in findall(!, ok)
            cannot[rows[est.obs[e]]] = true
            lost[est.idx[e]] = true
        end
        autosample || throw(ImputationError(count(cannot), cannot, treated_throughout(p, est, ok)))
        est = filter(ok, est)
        left = falses(KE)
        left[est.idx] .= true
        for e in findall(lost)
            push!(left[e] ? autosample_trim : autosample_drop, names[e])
        end
    end
    normalise && normalise!(est, w)
    esample = sample_rows(rows, p.K, est.obs, p.nrows)
    small = too_small(est, w, minn)::Vector{Bool}
    droplist = names[small]
    any(small) && (est = filter(.!small[est.idx], est))
    isempty(autosample_drop) || @warn "No treated observation could be imputed for: $(join(autosample_drop, " "))."
    isempty(autosample_trim) || @warn "Part of the sample was dropped because untreated outcomes could not be imputed for: $(join(autosample_trim, " "))."
    suppressed = setdiff(droplist, autosample_drop)
    isempty(suppressed) || @warn "Suppressed for insufficient effective sample size (see `minn`): $(join(suppressed, " "))."
    collinear = controlnames[findall(!, @view fs.keep[1:k])]
    isempty(collinear) || @warn "Controls dropped because of collinearity: $(join(collinear, " "))."

    ea = applied_weights(est, w)::Vector{Float64}
    Nt = zeros(Int, KE)
    @inbounds for e in eachindex(est.obs)
        Nt[est.idx[e]] += est.val[e] != 0
    end
    uent = entries_by_unit(uptr, est)
    GT = zeros(0, 0); GX = zeros(0, 0); weights = nothing
    if se || saveweights
        GT, GX = weight_coefficients(p, fs, est, ea, uent)::NTuple{2,Matrix{Float64}}
        saveweights && (weights = observation_weights(p, fs, est, ea, uent, GT, GX)::Matrix{Float64})
    end
    scored = se && (h > 0 || k > 0)
    dof = scored ? coefficient_dof(p, fs) : (; control = 1.0, pre = 1.0, predf = 0)
    # Not estimated: suppressed estimands, and pre-trend dummies and controls dropped as collinear.
    omitted = vcat(findall(small), [KE + l for l in 1:h if !fs.keep[k+l]], [KE + h + c for c in 1:k if !fs.keep[c]])
    return Shared(est, ea, uent, vcat(names, ["pre$l" for l in 1:h], controlnames), Nt, Nc, cannot, esample,
                  droplist, autosample_drop, autosample_trim, GT, GX, weights,
                  scored ? permutedims(fs.theta) : zeros(0, 0), omitted, dof.control, dof.pre, dof.predf)
end

# The estimates and standard errors of one outcome. `own` gives the result its own copies of
# what the outcomes share, so that changing one result leaves the others alone; the saved
# weights, which do not depend on the outcome, stay shared.
Base.@nospecializeinfer function finish(p::Panel, fs::FirstStage, s::Shared, yname::String; leaveout::Bool,
                                        se::Bool, alpha::Float64, saveestimates::Bool, saveresid::Bool, own::Bool)
    @nospecialize
    k = fs.k; h = fs.h; est = s.est; KE = length(s.Nt)
    effect = residuals(p, fs, fs.beta, fs.rho, 0)::Vector{Float64}
    tau = zeros(KE)
    @inbounds for e in eachindex(est.obs)
        tau[est.idx[e]] += s.ea[e] * effect[est.obs[e]]
    end
    b = vcat(tau, fs.betapre[k+1:end], fs.beta ./ p.xscale)       # controls in the units of the table
    V = fill(NaN, length(b), length(b))
    pre_F = NaN; pre_p = NaN; resid = nothing
    if se
        treated = saveresid ? zeros(length(est.obs)) : nothing
        Etau = estimand_scores(p, fs, effect, est, s.ea, s.uent, s.GT, s.GX, leaveout, treated)::Matrix{Float64}
        saveresid && (resid = observation_residuals(p, fs, effect, est, treated))
        V[1:KE, 1:KE] = Etau * Etau'
        if h > 0 || k > 0
            Epre, Ectrl = coefficient_scores(p, fs, effect, s.thetaT, s.control, s.pre)::NTuple{2,Matrix{Float64}}
            rest = vcat(Epre, Ectrl); across = Etau * rest'
            V[1:KE, KE+1:end] = across; V[KE+1:end, 1:KE] = across'; V[KE+1:end, KE+1:end] = rest * rest'
        end
        tested = [KE + l for l in 1:h if fs.keep[k+l]]
        if !isempty(tested) && s.predf > 0
            Vp = Symmetric(V[tested, tested])
            if isposdef(Vp)
                pre_F = dot(b[tested], Vp \ b[tested]) / length(tested)
                pre_p = fdistccdf(length(tested), s.predf, pre_F)
            end
        end
    end
    for c in s.omitted
        b[c] = NaN; V[c, :] .= NaN; V[:, c] .= NaN
    end
    effects, imputed = saveestimates ? observation_effects(p, fs, effect) : (nothing, nothing)
    mine(x) = own ? copy(x) : x
    return DIDImputation(b, V, mine(s.coefnames), yname, count(s.esample), s.Nc, mine(s.Nt), h, pre_F, pre_p,
                         s.predf, mine(s.droplist), mine(s.autosample_drop), mine(s.autosample_trim),
                         mine(s.esample), mine(s.cannot), alpha, effects, imputed, s.weights, resid)
end
