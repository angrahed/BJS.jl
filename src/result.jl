"""
    ImputationError

Thrown when the untreated outcome cannot be imputed for some treated observations that enter
an estimand: their unit is never observed untreated (or too rarely to fit its trend), no
untreated observation shares one of their fixed effects, or their fixed effects are not
connected to their unit through the untreated sample. `cannot_impute` flags the rows of the
input table, and `early` counts those of them that are treated from the first period of the
data onwards. Pass `autosample = true` to drop them instead.
"""
struct ImputationError <: Exception
    n::Int
    cannot_impute::BitVector
    early::Int
end

function Base.showerror(io::IO, e::ImputationError)
    print(io, "ImputationError: the untreated outcome cannot be imputed for ", e.n,
          " treated observations (flagged in the error's `cannot_impute` field). ")
    e.early > 0 && print(io, e.early, " of them are treated from the first period of the data, so their ",
                         "units are never observed untreated; if those units were in fact never ",
                         "treated, their event date should be missing. ")
    print(io, "Pass `autosample = true` to drop the flagged observations, or restrict the sample or the horizons.")
end

"""
    DIDImputation

Result of [`did_imputation`](@ref). Coefficients are ordered as estimands (`tau`, `tau0`, ...),
pre-trend coefficients (`pre1`, ...), then controls. Use `coef`, `vcov`, `stderror`,
`coefnames`, `confint`, `coeftable` and `nobs`.

Fields: `Nt` (treated observations behind each estimand), `Nc` (untreated observations),
`pre_F`, `pre_p`, `pre_df` (joint test of the pre-trend coefficients), `droplist`
(estimands suppressed by `minn`), `autosample_drop`, `autosample_trim`, `esample` and
`cannot_impute` (flags over the rows of the input table).

A coefficient that is not estimated is `NaN`, as are its row and column of the covariance
matrix: an estimand suppressed by `minn` or left without observations by `autosample`, and a
pre-trend dummy or control dropped as collinear. Stata reports these as zero.

Per-observation output, aligned with the rows of the input table and `nothing` unless requested:
`effects` and `imputed` (with `saveestimates`: each treated observation's estimated effect
and every observation's imputed untreated outcome), `weights` (with `saveweights`: one column
per estimand, such that the estimate is `sum(w .* weights[:, e] .* y)` for estimation weights
`w` scaled to mean one) and `residuals` (with `saveresid`: the residuals behind the standard
errors, one column per estimand).
"""
struct DIDImputation <: StatsAPI.StatisticalModel
    coef::Vector{Float64}
    vcov::Matrix{Float64}
    coefnames::Vector{String}
    yname::String
    nobs::Int
    Nc::Int
    Nt::Vector{Int}
    npre::Int
    pre_F::Float64
    pre_p::Float64
    pre_df::Int
    droplist::Vector{String}
    autosample_drop::Vector{String}
    autosample_trim::Vector{String}
    esample::BitVector
    cannot_impute::BitVector
    alpha::Float64
    effects::Union{Nothing,Vector{Union{Missing,Float64}}}
    imputed::Union{Nothing,Vector{Union{Missing,Float64}}}
    weights::Union{Nothing,Matrix{Float64}}
    residuals::Union{Nothing,Matrix{Union{Missing,Float64}}}
end

StatsAPI.coef(m::DIDImputation) = m.coef
StatsAPI.vcov(m::DIDImputation) = m.vcov
StatsAPI.coefnames(m::DIDImputation) = m.coefnames
StatsAPI.responsename(m::DIDImputation) = m.yname
StatsAPI.nobs(m::DIDImputation) = m.nobs
StatsAPI.stderror(m::DIDImputation) = sqrt.(diag(m.vcov))

function StatsAPI.confint(m::DIDImputation; level::Real = 1 - m.alpha)
    half = norminvcdf(1 - (1 - level) / 2) .* stderror(m)
    return hcat(m.coef .- half, m.coef .+ half)
end

function StatsAPI.coeftable(m::DIDImputation; level::Real = 1 - m.alpha)
    se = stderror(m)
    z = m.coef ./ se
    ci = confint(m; level)
    pct = round(100 * level; digits = 2)
    pct = isinteger(pct) ? Int(pct) : pct
    return CoefTable([m.coef, se, z, 2 .* normccdf.(abs.(z)), ci[:, 1], ci[:, 2]],
                     ["Coef.", "Std. Error", "z", "Pr(>|z|)", "Lower $pct%", "Upper $pct%"],
                     m.coefnames, 4, 3)
end

function Base.show(io::IO, m::DIDImputation)
    println(io, "Imputation estimator (Borusyak, Jaravel and Spiess)")
    println(io, "Outcome: ", m.yname)
    println(io, "Observations: ", m.nobs, " (", m.Nc, " untreated)")
    show(io, MIME("text/plain"), coeftable(m))
    if m.npre > 0 && !isnan(m.pre_F)
        @printf(io, "\nPre-trend test: F(%d, %d) = %.3f, p = %.4f", count(>(0), pretrend_se(m)),
                m.pre_df, m.pre_F, m.pre_p)
    end
    isempty(m.droplist) || print(io, "\nSuppressed (too few treated observations): ", join(m.droplist, " "))
    isempty(m.autosample_trim) || print(io, "\nSample trimmed where imputation failed: ", join(m.autosample_trim, " "))
    return nothing
end

pretrend_range(m::DIDImputation) = length(m.Nt) .+ (1:m.npre)
pretrend_se(m::DIDImputation) = stderror(m)[pretrend_range(m)]
