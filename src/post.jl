# What is done with a result: the event-study table, its plot and linear combinations of
# coefficients.

# A coefficient that was suppressed (see `minn`), lost to `autosample` or dropped as collinear is
# reported as NaN.
estimated(m::DIDImputation, c::Int) = !isnan(m.coef[c])

"""
    eventstudy(m; level = 1 - m.alpha)

The event-study coefficients of a [`did_imputation`](@ref) result as a column table: a
`NamedTuple` of vectors, which any Tables.jl consumer accepts (`DataFrame(eventstudy(m))`).

Each pre-trend coefficient `pre1, pre2, ...` is a row with `period` -1, -2, ..., and each
horizon `tau0, tau1, ...` a row with `period` 0, 1, .... The columns are `name`, `period`,
`group`, `estimate`, `se`, `lower` and `upper`, the last two being the bounds of the
confidence interval of the given `level`. `group` is the `hetby` group or the `project`
regressor of the coefficient and is empty otherwise; pre-trend coefficients are estimated once
for the whole sample and have an empty `group`. Rows are sorted by group, then period.

Coefficients that are not estimates are left out: estimands suppressed by `minn` or lost to
`autosample`, and pre-trend dummies dropped as collinear. So is an average effect that does
not belong to a horizon (`tau`, or `tau_<column>` with several `wtr` columns).

The pre-trend coefficients come from a separate regression on untreated observations, in which
the reference periods are those more than `pretrends` periods before treatment. They test the
identifying assumptions and are not on the scale of a conventional event study that omits one
period: see section 4.4 of Borusyak, Jaravel and Spiess (2024).
"""
function eventstudy(m::DIDImputation; level::Real = 1 - m.alpha)
    0 < level < 1 || throw(ArgumentError("`level` must lie between 0 and 1"))
    name = String[]; period = Int[]; group = String[]; rows = Int[]
    leads = pretrend_range(m)
    for (c, label) in enumerate(m.coefnames)
        estimated(m, c) || continue
        horizon = c <= length(m.Nt) ? match(r"^tau(\d+)(?:_(.+))?$", label) : nothing
        lead = c in leads ? match(r"^pre(\d+)$", label) : nothing
        if horizon !== nothing
            push!(period, parse(Int, horizon[1])); push!(group, String(something(horizon[2], "")))
        elseif lead !== nothing
            push!(period, -parse(Int, lead[1])); push!(group, "")
        else
            continue
        end
        push!(name, label); push!(rows, c)
    end
    order = sortperm(collect(zip(group, period)))
    rows = rows[order]
    ci = confint(m; level)
    return (; name = name[order], period = period[order], group = group[order], estimate = m.coef[rows],
            se = stderror(m)[rows], lower = ci[rows, 1], upper = ci[rows, 2])
end

"""
    lincom(m, "tau1" => 1, "tau0" => -1; level = 1 - m.alpha)
    lincom(m, weights; level = 1 - m.alpha)

A linear combination of the coefficients of `m` with its standard error, as Stata's `lincom`
gives after `did_imputation`. The combination is written as pairs of a coefficient's name and
its weight (several pairs, or a vector of them), or as a vector with one weight per
coefficient in the order of `coefnames(m)`.

Returns a `NamedTuple` with `estimate`, `se`, `z`, `p`, `lower` and `upper`. The standard error
uses the joint covariance matrix of the coefficients, so a difference between two horizons, or
between an effect and a pre-trend coefficient, is tested correctly.

```julia
lincom(m, "tau1" => 1, "tau0" => -1)                    # change in the effect from period 0 to 1
lincom(m, ["tau\$h" => 1 / 4 for h in 0:3])              # average effect over the first four periods
```

Combinations that involve a coefficient that was suppressed or dropped are an error.
"""
function lincom(m::DIDImputation, weights::AbstractVector{<:Real}; level::Real = 1 - m.alpha)
    length(weights) == length(m.coef) || throw(ArgumentError(
        "expected one weight for each of the $(length(m.coef)) coefficients and got $(length(weights))"))
    0 < level < 1 || throw(ArgumentError("`level` must lie between 0 and 1"))
    absent = [m.coefnames[c] for c in eachindex(m.coef) if weights[c] != 0 && !estimated(m, c)]
    isempty(absent) || throw(ArgumentError(
        "not estimated, because suppressed or dropped: $(join(absent, ", "))"))
    used = findall(!iszero, weights)        # the others may be NaN, which a weight of zero would spread
    estimate = dot(weights[used], m.coef[used])
    se = sqrt(max(dot(weights[used], m.vcov[used, used], weights[used]), 0.0))
    z = estimate / se
    half = norminvcdf(1 - (1 - level) / 2) * se
    return (; estimate, se, z, p = 2 * normccdf(abs(z)), lower = estimate - half, upper = estimate + half)
end

function lincom(m::DIDImputation, terms::AbstractVector{<:Pair}; level::Real = 1 - m.alpha)
    isempty(terms) && throw(ArgumentError("the combination is empty"))
    weights = zeros(length(m.coef))
    for (name, weight) in terms
        c = findfirst(==(string(name)), m.coefnames)
        c === nothing && throw(ArgumentError(
            "no coefficient is named $name; the coefficients are $(join(m.coefnames, ", "))"))
        weights[c] += weight
    end
    return lincom(m, weights; level)
end

lincom(m::DIDImputation, term::Pair, terms::Pair...; level::Real = 1 - m.alpha) =
    lincom(m, Pair[term, terms...]; level)

# `plot(m)` with Plots.jl: the table of `eventstudy(m)`, as points with confidence intervals,
# one series per group.
@recipe function f(m::DIDImputation)
    es = eventstudy(m)
    isempty(es.period) && throw(ArgumentError(
        "the result has neither horizons nor pre-trend coefficients to plot; estimate with " *
        "`horizons`, `allhorizons` or `pretrends`"))
    groups = unique(es.group)
    xguide --> "Periods since treatment"
    yguide --> "Effect on $(m.yname)"
    legend --> (length(groups) > 1)
    @series begin
        seriestype := :hline
        primary := false
        linecolor --> :grey
        label := ""
        [0.0]
    end
    for g in groups
        rows = findall(==(g), es.group)
        @series begin
            seriestype --> :scatter
            label --> (g != "" ? g : length(groups) > 1 ? "pre-trend" : "")
            yerror := (es.estimate[rows] .- es.lower[rows], es.upper[rows] .- es.estimate[rows])
            es.period[rows], es.estimate[rows]
        end
    end
end
