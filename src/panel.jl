# The estimation sample and the design of the model of untreated outcomes.
#
# The model is y = fixed effects (some with slopes that differ by level) + controls. The fixed
# effect with the most levels, usually the unit, is absorbed: observations are stored with each
# of its levels (a block) together, and the block's intercept and slopes are eliminated exactly,
# block by block. Every other fixed effect contributes columns to a system that solve.jl
# solves; an observation is non-zero in a few of them.

const NEVER = typemin(Int32)        # periods since treatment for a never-treated observation

"Estimation weights that are all one and take no memory."
struct Ones <: AbstractVector{Float64}
    n::Int
end
Base.size(o::Ones) = (o.n,)
Base.IndexStyle(::Type{Ones}) = IndexLinear()
@inline Base.getindex(::Ones, ::Int) = 1.0

# One fixed effect of the model, in the panel's order of observations.
struct FixedEffect
    name::String
    code::Vector{Int32}             # level of each observation, in 1:nlevels
    nlevels::Int
    slopes::Matrix{Float64}         # variables whose slope differs by level, centred and scaled:
                                    # one row per variable, one column per observation
    spread::Vector{Float64}         # the scale each of them was divided by
end

nslopes(f::FixedEffect) = size(f.slopes, 1)

# NZ is the number of non-zero columns per observation outside the absorbed effect, HV says
# whether their values differ from one, and M is the number of slopes of the absorbed effect.
# They are type parameters so that the loops over them unroll: for unit and period effects
# (NZ = 1, HV = false, M = 0) the code compiles to what one would write for that model alone.
# Every combination of the parameters is compiled afresh, so nothing else is one: the order of
# the rows is read outside those loops only.
struct Panel{W<:AbstractVector{Float64},NZ,HV,M}
    nrows::Int                      # rows of the input table
    rows::Union{UnitRange{Int},Vector{Int}}     # input row of each observation; 1:n if the table is used as it is
    uptr::Vector{Int}               # block u owns observations uptr[u]:uptr[u+1]-1
    y::Vector{Float64}              # the input column itself when no copy is needed; never written to
    w::W                            # estimation weights, scaled to mean one unless a sum is estimated
    zcol::Matrix{Int32}             # NZ x n: the observation's non-zero columns, in 1:P
    zval::Matrix{Float64}           # their values (empty unless HV)
    P::Int
    basis::Matrix{Float64}          # M x n: the absorbed effect's slope variables
    time::Vector{Int32}             # period code in 1:T
    T::Int
    K::Vector{Int32}                # periods since treatment (>= 0 when treated), NEVER if never treated
    elapsed::Vector{Float64}        # periods between each period code and the earliest period
    X::Matrix{Float64}              # controls, one column per observation, centred and scaled
    xscale::Vector{Float64}         # the scale each of them was divided by
    cl::Vector{Int32}               # cluster code in 1:ncl
    ncl::Int
    nested::Bool                    # every block lies within one cluster
    grp::Vector{Int32}              # id of a treated observation's avgeffectsby group, if not the default
    ngrp::Int                       # largest group id
    kspan::Int                      # default groups (event date x period): ids follow from time and K
    effects::Vector{FixedEffect}    # the model's fixed effects, in the order reghdfe would be given them
end

Base.length(p::Panel) = length(p.y)
nblocks(p::Panel) = length(p.uptr) - 1
@inline nnzrow(::Panel{W,NZ}) where {W,NZ} = NZ
@inline nbasis(::Panel{W,NZ,HV,M}) where {W,NZ,HV,M} = M + 1
@inline zvalue(p::Panel{W,NZ,true}, a::Int, j::Int) where {W,NZ} = @inbounds p.zval[a, j]
@inline zvalue(::Panel{W,NZ,false}, ::Int, ::Int) where {W,NZ} = 1.0
@inline basisvalue(p::Panel, l::Int, j::Int) = l == 1 ? 1.0 : @inbounds p.basis[l-1, j]

present(x) = !ismissing(x)
present(x::AbstractFloat) = !isnan(x)

infinite(x::AbstractFloat) = isinf(x)
infinite(x) = false

# Rows in which the column is missing or NaN leave the sample. Returns whether the column holds
# an infinite value anywhere; `checkfinite` then looks at the rows that are left.
function markout!(sel::Vector{Bool}, col::AbstractVector)
    length(col) == length(sel) || throw(DimensionMismatch("columns differ in length"))
    eltype(col) <: Union{Integer,AbstractString,Symbol} && return false     # cannot hold either
    found = false
    @inbounds for r in eachindex(sel, col)
        v = col[r]
        sel[r] &= present(v)
        found |= infinite(v)
    end
    return found
end

# Observations with zero weight leave the sample, as in Stata. The weights are marked out last,
# so an infinite weight met here is in the sample.
function markweights!(sel::Vector{Bool}, col::AbstractVector, name::Symbol)
    length(col) == length(sel) || throw(DimensionMismatch("columns differ in length"))
    @inbounds for r in eachindex(sel, col)
        sel[r] || continue
        v = col[r]
        if !present(v) || v == 0
            sel[r] = false
        elseif v < 0
            throw(ArgumentError("estimation weights must be non-negative"))
        elseif infinite(v)
            throw(ArgumentError("column :$name is infinite in row $r; drop such rows or set them to missing"))
        end
    end
    return sel
end

# Missing values and NaN have left the sample by now; an infinite value would not, and would
# turn every estimate into NaN.
function checkfinite(col::AbstractVector, sel::Vector{Bool}, name::Symbol)
    @inbounds for r in eachindex(col, sel)
        sel[r] && infinite(col[r]) && throw(ArgumentError(
            "column :$name is infinite in row $r; drop such rows or set them to missing"))
    end
    return nothing
end

# Rows in which the column is absent leave the sample, and a column that holds an infinite value
# somewhere is noted for `checkfinite`.
function mark!(sel::Vector{Bool}, suspects::Vector{Tuple{AbstractVector,Symbol}}, @nospecialize(col::AbstractVector),
               name::Symbol)
    markout!(sel, col) && push!(suspects, (col, name))
    return nothing
end

function numeric(@nospecialize(cols), name::Symbol)
    col = Tables.getcolumn(cols, name)
    V = nonmissingtype(eltype(col))
    V <: Real || V === Any || throw(ArgumentError("column :$name must be numeric, got eltype $(eltype(col))"))
    return col
end

# The column of a slope variable: a trend runs on the numeric axis of the periods.
slopecolumn(@nospecialize(cols), name::Symbol, t::Symbol, @nospecialize(tcol)) = name === t ? tcol : numeric(cols, name)

function gather(col::AbstractVector, rows::AbstractVector{Int})
    out = Vector{Float64}(undef, length(rows))
    @inbounds for j in eachindex(rows)
        out[j] = col[rows[j]]
    end
    return out
end

# The outcome is only read, so a table that needs no reordering lends its column.
outcome(col::Vector{Float64}, rows::UnitRange{Int}) = col
outcome(col::AbstractVector, rows::AbstractVector{Int}) = gather(col, rows)

# Missing values become NaN.
function gather_nan(col::AbstractVector, rows::AbstractVector{Int})
    out = Vector{Float64}(undef, length(rows))
    @inbounds for j in eachindex(rows)
        v = col[rows[j]]
        out[j] = ismissing(v) ? NaN : Float64(v)
    end
    return out
end

# Mean of a column over the selected rows and its spread about that mean (1 if it has none).
function centre_spread(col::AbstractVector, sel::Vector{Bool})
    n = 0; total = 0.0
    @inbounds for r in eachindex(col, sel)
        sel[r] || continue
        total += Float64(col[r]); n += 1
    end
    n == 0 && return 0.0, 1.0
    centre = total / n
    ss = 0.0
    @inbounds for r in eachindex(col, sel)
        sel[r] || continue
        ss += abs2(Float64(col[r]) - centre)
    end
    spread = sqrt(ss / n)
    return centre, spread > 0 ? spread : 1.0
end

function gather!(X::Matrix{Float64}, c::Int, col::AbstractVector, rows::AbstractVector{Int}, obs::UnitRange{Int},
                 centre::Float64, scale::Float64)
    @inbounds for j in obs
        X[c, j] = (Float64(col[rows[j]]) - centre) * scale
    end
    return X
end

const TILE = 2048                   # observations whose controls are gathered together

"""
The controls in the panel's order, one column per observation, with the scale of each.

Each control is centred on its mean and divided by its spread over the sample, as slope variables
are. Every model has a constant in the span of its absorbed effect, so the level of a control
does not change the fit, and its coefficient is divided by the scale again when it is reported.
In these units a control is collinear when little of its own variation is left, whatever its
mean and its unit of measurement: left as it comes, a control whose mean dwarfs its variation
would be taken for a constant. The matrix is filled a tile of observations at a time, so that
the tile stays in the cache while each control is copied into it.
"""
function control_matrix(columns::Vector, rows::AbstractVector{Int}, sel::Vector{Bool})
    k = length(columns); n = length(rows)
    X = Matrix{Float64}(undef, k, n)
    centre = zeros(k); spread = ones(k)
    for (c, col) in enumerate(columns)
        centre[c], spread[c] = centre_spread(col, sel)
    end
    for lo in 1:TILE:n
        obs = lo:min(lo + TILE - 1, n)
        for (c, col) in enumerate(columns)
            gather!(X, c, col, rows, obs, centre[c], 1 / spread[c])
        end
    end
    return X, spread
end

gather_codes(code::Vector{Int32}, rows::UnitRange{Int}) = code
gather_codes(code::Vector{Int32}, rows::Vector{Int}) = code[rows]

# The panel with another outcome in place of its own. The column must be present in every row
# of the panel's sample.
function withoutcome(p::Panel{W,NZ,HV,M}, col::AbstractVector, name::Symbol) where {W,NZ,HV,M}
    length(col) == p.nrows || throw(DimensionMismatch("columns differ in length"))
    y = outcome(col, p.rows)
    @inbounds for j in eachindex(p.rows)
        isinf(y[j]) && throw(ArgumentError(
            "column :$name is infinite in row $(p.rows[j]); drop such rows or set them to missing"))
    end
    return Panel{W,NZ,HV,M}(p.nrows, p.rows, p.uptr, y, p.w, p.zcol, p.zval, p.P, p.basis, p.time, p.T, p.K,
                            p.elapsed, p.X, p.xscale, p.cl, p.ncl, p.nested, p.grp, p.ngrp, p.kspan, p.effects)
end

# Stable ordering of the selected rows by level code. Codes follow first appearance, so a table
# that keeps each level's rows together is left in place, and if every row is selected as well
# the ordering is the range 1:n.
function block_order(code::Vector{Int32}, N::Int)
    uptr = zeros(Int, N + 1)
    grouped = true; prev = Int32(0); n = 0
    @inbounds for c in code
        c == 0 && continue
        uptr[c+1] += 1
        grouped &= c >= prev
        prev = c; n += 1
    end
    uptr[1] = 1
    @inbounds for u in 1:N
        uptr[u+1] += uptr[u]
    end
    grouped && n == length(code) && return 1:n, uptr
    rows = Vector{Int}(undef, n)
    if grouped
        j = 0
        @inbounds for r in eachindex(code)
            code[r] == 0 && continue
            rows[j+=1] = r
        end
    else
        next = uptr[1:N]
        @inbounds for r in eachindex(code)
            c = code[r]
            c == 0 && continue
            rows[next[c]] = r
            next[c] += 1
        end
    end
    return rows, uptr
end

function block_index(uptr::Vector{Int})
    block = Vector{Int32}(undef, uptr[end] - 1)
    @inbounds for u in 1:length(uptr)-1, j in uptr[u]:uptr[u+1]-1
        block[j] = u
    end
    return block
end

eventdate(e) = present(e) && isfinite(e) ? Float64(e) : NaN      # NaN: never treated

const MonthPeriod = Union{Dates.Month,Dates.Quarter,Dates.Year}
const DayPeriod = Union{Dates.Day,Dates.Week}
const ClockPeriod = Union{Dates.Week,Dates.Day,Dates.Hour,Dates.Minute,Dates.Second,Dates.Millisecond}

monthindex(d::Dates.Date) = 12 * Dates.year(d) + Dates.month(d)
firstofmonth(col::AbstractVector) = all(d -> ismissing(d) || Dates.day(d) == 1, col)

# `f` of each value as a whole number, missing where the value is.
function wholenumbers(f, col::AbstractVector)
    out = Vector{Union{Missing,Int}}(undef, length(col))
    @inbounds for r in eachindex(col)
        v = col[r]
        out[r] = ismissing(v) ? missing : Int(f(v))
    end
    return out
end

# The smallest gap between two of the periods in the data, or 1 if there is a single period.
function smallestgap(col::AbstractVector)
    periods = sort!(unique(skipmissing(col)))
    return length(periods) < 2 ? 1 : minimum(diff(periods))
end

"""
The period and event-date columns on one numeric axis, with the length of a period and of a
unit of `shift` on that axis.

Numbers are used as they are: `delta` is a number (1 by default) and `shift` is in units of the
period column, as in Stata. Dates become whole numbers the way Wrangle.jl's panels read them:
months, when every date is the first of its month and a period is a number of months; days
otherwise; milliseconds for a `DateTime`. `delta` is then a `Dates.Period` (by default the
smallest gap between two periods of the data) and `shift` counts periods.
"""
function period_axis(tcol::AbstractVector, ecol::AbstractVector, delta, t::Symbol, ei::Symbol)
    T = nonmissingtype(eltype(tcol)); E = nonmissingtype(eltype(ecol))
    E === Union{} && (E = T)                # a column of missing event dates: no unit is ever treated
    if !(T <: Dates.TimeType || E <: Dates.TimeType)
        T <: Real || T === Any || throw(ArgumentError("column :$t must hold numbers or dates, got eltype $(eltype(tcol))"))
        E <: Real || E === Any || throw(ArgumentError("column :$ei must hold numbers or dates, got eltype $(eltype(ecol))"))
        delta isa Union{Nothing,Real} || throw(ArgumentError(
            "`delta` is a number when the periods are numbers; a period such as Month(1) goes with dates"))
        step = delta === nothing ? 1.0 : Float64(delta)
        step > 0 || throw(ArgumentError("`delta` must be positive"))
        return tcol, ecol, step, 1.0
    end
    T === E || throw(ArgumentError(
        "columns :$t and :$ei must hold the same kind of date, got $T and $E"))
    delta isa Union{Nothing,Dates.Period} || throw(ArgumentError(
        "with dates, `delta` is a period such as Month(1), Quarter(1), Year(1) or Day(7)"))
    delta === nothing || Dates.value(delta) > 0 || throw(ArgumentError("`delta` must be positive"))
    if T === Dates.Date
        monthly = firstofmonth(tcol) && firstofmonth(ecol)
        if delta isa MonthPeriod || (delta === nothing && monthly)
            monthly || throw(ArgumentError(
                "a period of $delta needs every date in :$t and :$ei to be the first of its month"))
            tnum = wholenumbers(monthindex, tcol); enum = wholenumbers(monthindex, ecol)
            step = delta === nothing ? smallestgap(tnum) : Dates.value(Dates.Month(delta))
        elseif delta isa Union{Nothing,DayPeriod}
            tnum = wholenumbers(Dates.value, tcol); enum = wholenumbers(Dates.value, ecol)
            step = delta === nothing ? smallestgap(tnum) : Dates.days(delta)
        else
            throw(ArgumentError("a period of $delta does not go with dates; use days, weeks, months, quarters or years"))
        end
    elseif T === Dates.DateTime
        delta isa Union{Nothing,ClockPeriod} || throw(ArgumentError(
            "a period of $delta does not go with times; use a fixed length such as Hour(1) or Day(1)"))
        tnum = wholenumbers(Dates.value, tcol); enum = wholenumbers(Dates.value, ecol)
        step = delta === nothing ? smallestgap(tnum) : Dates.toms(delta)
    else
        throw(ArgumentError("column :$t must hold numbers, `Date`s or `DateTime`s, got $T"))
    end
    return tnum, enum, Float64(step), Float64(step)
end

# Periods since treatment and their maximum, and the number of periods between each period and
# the earliest one. A missing event date marks a never-treated unit.
function relative_time(tcol::AbstractVector, ecol::AbstractVector, rows::AbstractVector{Int},
                       time::Vector{Int32}, T::Int, shift::Float64, delta::Float64)
    K = Vector{Int32}(undef, length(rows))
    elapsed = zeros(T)
    kmax = Int32(-1)
    @inbounds for j in eachindex(rows)
        r = rows[j]
        s = Float64(tcol[r])
        elapsed[time[j]] = s
        K[j] = periods_since(s, eventdate(ecol[r]), shift, delta)
        kmax = max(kmax, K[j])
    end
    T > 0 && (elapsed .= (elapsed .- minimum(elapsed)) ./ delta)
    return K, kmax, elapsed
end

@inline function periods_since(s::Float64, e::Float64, shift::Float64, delta::Float64)
    isnan(e) && return NEVER
    # A step such as 0.1 is not exact in binary, so the quotient may miss a whole number by rounding error.
    q = (s - e + shift) / delta
    k = round(q)
    abs(q - k) <= 1e-6 && abs(k) < 2.0^30 || throw(ArgumentError(
        "the number of periods since treatment is not a whole number for some observations; " *
        "check the period and event-date columns, or set `delta`"))
    return Int32(k)
end

# The same when the blocks are units, with two checks that then need no pass of their own: that
# each unit has one event date, and how many rows repeat a period of their unit.
function relative_time(tcol::AbstractVector, ecol::AbstractVector, icol::AbstractVector, rows::AbstractVector{Int},
                       uptr::Vector{Int}, time::Vector{Int32}, T::Int, shift::Float64, delta::Float64,
                       i::Symbol, ei::Symbol)
    K = Vector{Int32}(undef, length(rows))
    elapsed = zeros(T)
    kmax = Int32(-1)
    seen = zeros(Int, T); repeats = 0
    bad = 0; example = 0
    @inbounds for u in 1:length(uptr)-1
        first = NaN; differs = false
        for j in uptr[u]:uptr[u+1]-1
            r = rows[j]
            s = Float64(tcol[r]); code = time[j]
            elapsed[code] = s
            seen[code] == u ? (repeats += 1) : (seen[code] = u)
            e = eventdate(ecol[r])
            if j == uptr[u]
                first = e
            elseif !differs && !isequal(e, first)
                differs = true; bad += 1
                example == 0 && (example = r)
            end
            K[j] = periods_since(s, e, shift, delta)
            kmax = max(kmax, K[j])
        end
    end
    bad == 0 || throw(event_date_error(bad, icol[example], i, ei))
    T > 0 && (elapsed .= (elapsed .- minimum(elapsed)) ./ delta)
    return K, kmax, elapsed, repeats
end

event_date_error(bad::Int, example, i::Symbol, ei::Symbol) = ArgumentError(
    "the event date :$ei takes more than one value within $bad unit$(bad == 1 ? "" : "s") " *
    "(for example :$i = $example); it is the period in which the unit is first " *
    "treated, the same in each of the unit's rows and missing if the unit is never treated")

# A unit is treated from one date onwards, so its event date is the same in all of its rows.
function check_event_dates(ecol::AbstractVector, icol::AbstractVector, ucode::Vector{Int32}, nu::Int,
                           i::Symbol, ei::Symbol)
    first = Vector{Float64}(undef, nu)
    state = zeros(UInt8, nu)                # 0: not met yet, 1: one event date so far, 2: several
    bad = 0; example = 0
    @inbounds for r in eachindex(ucode)
        u = ucode[r]
        u == 0 && continue
        e = eventdate(ecol[r])
        if state[u] == 0
            state[u] = 1; first[u] = e
        elseif state[u] == 1 && !isequal(e, first[u])
            state[u] = 2; bad += 1
            example == 0 && (example = r)
        end
    end
    bad == 0 || throw(event_date_error(bad, icol[example], i, ei))
    return nothing
end

function isnested(uptr::Vector{Int}, cl::Vector{Int32})
    @inbounds for u in 1:length(uptr)-1
        uptr[u] < uptr[u+1] || continue
        c = cl[uptr[u]]
        for j in uptr[u]+1:uptr[u+1]-1
            cl[j] == c || return false
        end
    end
    return true
end

# Id of a treated observation's avgeffectsby group. Treated observations share an event date
# and a period exactly when they share a period and a number of periods since treatment, so
# the default groups need no lookup and are not stored.
@inline function groupid(kspan::Int, time::Vector{Int32}, K::Vector{Int32}, grp::Vector{Int32}, j::Int)
    return kspan > 0 ? (Int(@inbounds time[j]) - 1) * kspan + @inbounds(K[j]) + 1 : Int(@inbounds grp[j])
end

function column_groups(@nospecialize(cols), names::Vector{Symbol}, ei::Symbol, t::Symbol, @nospecialize(ecol::AbstractVector),
                       rows::AbstractVector{Int}, time::Vector{Int32}, T::Int, K::Vector{Int32})
    treated = [k >= 0 for k in K]
    grp = Int32.(treated); ngrp = 1
    for (a, name) in enumerate(names)
        code, nc = name === t ? (Int32[treated[j] ? time[j] : 0 for j in eachindex(time)], T) :
                   group(name === ei ? gather_nan(ecol, rows) : Tables.getcolumn(cols, name)[rows], treated)
        grp, ngrp = a == 1 ? (code, nc) : combine(grp, code, nc)
    end
    return grp, ngrp
end

# Level codes over the rows of the input table for a fixed effect in one column or in the
# interaction of several.
function term_codes(@nospecialize(cols), term::Vector{Symbol}, sel::Vector{Bool})
    code, n = group(Tables.getcolumn(cols, term[1]), sel)
    for name in @view term[2:end]
        other, nother = group(Tables.getcolumn(cols, name), sel)
        code, n = combine(code, other, nother)
    end
    return code, n
end

# Slope variables in the panel's order, centred and scaled. A slope on x - c differs from a
# slope on x by a shift of the level's intercept, so the fit is the same and better conditioned.
function slope_matrix(columns::Vector, rows::AbstractVector{Int})
    S = Matrix{Float64}(undef, length(columns), length(rows))
    spread = ones(length(columns))
    for (l, column) in enumerate(columns)
        v = gather(column, rows)
        n = length(v)
        n == 0 && continue
        v .-= sum(v) / n
        s = sqrt(sum(abs2, v) / n)
        s > 0 && (spread[l] = s)
        S[l, :] .= v ./ spread[l]
    end
    return S, spread
end

Base.@nospecializeinfer function Panel(cols, y::Symbol, i::Symbol, t::Symbol, ei::Symbol;
               weights::Union{Symbol,Nothing}, controls::Vector{Symbol}, cluster::Symbol,
               avgeffectsby::Vector{Symbol}, shift::Int, delta, rescale::Bool = true,
               fe::Vector{Vector{Symbol}} = [[i], [t]], unitcontrols::Vector{Symbol} = Symbol[],
               timecontrols::Vector{Symbol} = Symbol[])
    # The table and the columns have types known only at run time. Nothing here is compiled for
    # them: the loops over the columns live in the functions called from here, and no closure
    # captures a column, since a closure is compiled anew for each type it captures.
    @nospecialize
    ycol = numeric(cols, y)
    tcol, ecol, step, shiftunit = period_axis(Tables.getcolumn(cols, t), Tables.getcolumn(cols, ei), delta, t, ei)
    icol = Tables.getcolumn(cols, i)
    xcols = AbstractVector[]
    for c in controls
        push!(xcols, numeric(cols, c))
    end
    nrows = length(ycol)

    # The fixed effects in the order Stata hands them to reghdfe: the unit with its slopes, the
    # period with its slopes, then the others. A plain unit or period effect is dropped when
    # the same effect appears with slopes.
    terms = Tuple{Vector{Symbol},Vector{Symbol}}[]
    isempty(unitcontrols) || push!(terms, ([i], unitcontrols))
    isempty(timecontrols) || push!(terms, ([t], timecontrols))
    for term in fe
        any(==(term), first.(terms)) || push!(terms, (term, Symbol[]))
    end

    sel = fill(true, nrows)
    suspects = Tuple{AbstractVector,Symbol}[]           # columns with an infinite value somewhere
    mark!(sel, suspects, ycol, y); mark!(sel, suspects, tcol, t); markout!(sel, icol)
    for (col, name) in zip(xcols, controls)
        mark!(sel, suspects, col, name)
    end
    for (term, slopes) in terms
        for name in term
            markout!(sel, Tables.getcolumn(cols, name))
        end
        for name in slopes
            mark!(sel, suspects, slopecolumn(cols, name, t, tcol), name)
        end
    end
    clcol = cluster === i ? icol : Tables.getcolumn(cols, cluster)
    cluster === i || markout!(sel, clcol)
    wcol = weights === nothing ? nothing : numeric(cols, weights)
    wcol === nothing || markweights!(sel, wcol, weights)
    for (col, name) in suspects
        checkfinite(col, sel, name)
    end

    tcode, T = group(tcol, sel)
    codes = Vector{Int32}[]; nlevels = Int[]
    for (term, _) in terms
        code, n = term == [t] ? (tcode, T) : term_codes(cols, term, sel)
        push!(codes, code); push!(nlevels, n)
    end
    if isempty(terms)                       # no fixed effects: a constant
        push!(terms, (Symbol[], Symbol[])); push!(codes, Int32.(sel)); push!(nlevels, 1)
    end
    unitterm = findfirst(term -> term[1] == [i], terms)
    ucode, nu = unitterm === nothing ? group(icol, sel) : (codes[unitterm], nlevels[unitterm])
    byunit = unitterm !== nothing && unitterm == argmax(nlevels)     # the blocks are the units
    byunit || check_event_dates(ecol, icol, ucode, nu, i, ei)
    absorbed = argmax(nlevels)
    N = nlevels[absorbed]
    rows, uptr = block_order(codes[absorbed], N)
    n = length(rows)

    yv = outcome(ycol, rows)
    wv = wcol === nothing ? Ones(n) : gather(wcol, rows)
    rescale && wcol !== nothing && n > 0 && (wv .*= n / sum(wv))
    time = gather_codes(tcode, rows)
    if byunit
        K, kmax, elapsed, nrep = relative_time(tcol, ecol, icol, rows, uptr, time, T, shift * shiftunit, step, i, ei)
    else
        K, kmax, elapsed = relative_time(tcol, ecol, rows, time, T, shift * shiftunit, step)
        nrep = unitterm === nothing ? 0 : n - combine(ucode, tcode, T)[2]
    end
    # With a unit effect in the model, two rows for one unit and period are most often a merge gone
    # wrong. The estimator is defined all the same, so this is a warning.
    nrep > 0 && @warn "$nrep row$(nrep == 1 ? " repeats" : "s repeat") a unit and period that an earlier row holds; each is kept as a separate observation."
    X, xscale = control_matrix(map(identity, xcols), rows, sel)     # typed by the columns, if they are of one type

    # Codes follow first appearance, so in a table that needed no reordering they are the blocks.
    block = rows isa UnitRange ? codes[absorbed] : block_index(uptr)
    effects = FixedEffect[]
    for (g, (term, slopes)) in enumerate(terms)
        code = g == absorbed ? block : term == [t] ? time : gather_codes(codes[g], rows)
        columns = Any[]
        for name in slopes
            push!(columns, slopecolumn(cols, name, t, tcol))
        end
        S, spread = slope_matrix(columns, rows)
        push!(effects, FixedEffect(isempty(term) ? "constant" : join(term, "#"), code, nlevels[g], S, spread))
    end

    # Columns of the effects that are not absorbed: for each, its levels' intercepts, then its
    # levels' slopes on each variable.
    others = [f for (g, f) in enumerate(effects) if g != absorbed]
    NZ = sum(f -> 1 + nslopes(f), others; init = 0)
    HV = any(f -> nslopes(f) > 0, others)
    P = sum(f -> f.nlevels * (1 + nslopes(f)), others; init = 0)
    if NZ == 1
        zcol = reshape(others[1].code, 1, n)
        zval = zeros(0, 0)
    else
        zcol = Matrix{Int32}(undef, NZ, n)
        zval = HV ? ones(NZ, n) : zeros(0, 0)
        a = 0; offset = 0
        for f in others
            zcol[a+=1, :] .= offset .+ f.code
            for l in 1:nslopes(f)
                zcol[a+=1, :] .= offset .+ l .* f.nlevels .+ f.code
                zval[a, :] .= @view f.slopes[l, :]
            end
            offset += f.nlevels * (1 + nslopes(f))
        end
    end
    basis = effects[absorbed].slopes

    if cluster === i && terms[absorbed][1] == [i]
        cl = block; ncl = N; nested = true
    else
        code, ncl = cluster === i ? (ucode, nu) : group(clcol, sel)
        cl = gather_codes(code, rows)
        nested = isnested(uptr, cl)
    end

    kspan = issetequal(avgeffectsby, (ei, t)) ? Int(kmax) + 1 : 0
    grp, ngrp = kspan > 0 ? (Int32[], T * kspan) :
                column_groups(cols, avgeffectsby, ei, t, ecol, rows, time, T, K)
    return Panel{typeof(wv),NZ,HV,size(basis, 1)}(
        nrows, rows, uptr, yv, wv, zcol, zval, P, basis, time, T, K, elapsed, X, xscale, cl, ncl, nested, grp,
        ngrp, kspan, effects)
end
