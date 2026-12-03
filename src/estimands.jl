# Estimands are weighted sums of treatment effects. Each entry gives one treated
# observation's weight in one estimand; entries are ordered by observation.

struct Estimands
    names::Vector{String}
    obs::Vector{Int}                # observation of each entry
    idx::Vector{Int32}              # estimand of each entry
    val::Vector{Float64}            # weight, before estimation weights are applied
end

nestimands(e::Estimands) = length(e.names)

# What to estimate. Columns are held in the panel's order of observations.
struct EstimandSpec
    wtr::Vector{Vector{Float64}}    # weights on treated observations, NaN where missing
    wtrnames::Vector{String}
    hs::Union{Nothing,Vector{Int}}  # periods since treatment to report; nothing for a single estimand
    allhorizons::Bool
    unit::Vector{Int32}             # unit of each observation, for hbalance; empty otherwise
    nunit::Int
    het::Vector{Int32}              # hetby group of each observation, 0 for none
    hetlabels::Vector{String}       # empty without hetby
    proj::Matrix{Float64}           # projection variables, one column per observation
    projnames::Vector{String}
end

# The estimands depend on the panel through its periods since treatment `K` and, for two of the
# options, its estimation weights. The functions that list them take those and not the panel, so
# they are compiled once and not for each kind of panel.
function Estimands(@nospecialize(p::Panel), s::EstimandSpec)
    K = p.K
    base = isempty(s.wtr) ? nothing : s.wtr[1]
    hs = s.allhorizons ? observed_horizons(K, base) : s.hs
    est = if hs === nothing
        base === nothing ? att_estimand(K) : weighted_estimands(K, s.wtr, s.wtrnames)
    elseif base === nothing && s.nunit == 0
        horizon_estimands(K, hs)
    else
        keep = s.nunit > 0 ? balanced_units(K, p.w, horizon_lookup(hs), length(hs), base, s.unit, s.nunit)::Vector{Bool} : Bool[]
        horizon_estimands(K, hs, base, s.unit, keep)
    end
    isempty(s.hetlabels) || (est = split_by(est, s.het, s.hetlabels))
    isempty(s.projnames) || (est = projection(p.w, est, s.proj, s.projnames)::Estimands)
    return est
end

"The overall average effect on the treated."
function att_estimand(K::Vector{Int32})
    obs = findall(>=(0), K)
    return Estimands(["tau"], obs, ones(Int32, length(obs)), ones(length(obs)))
end

"One estimand per column of weights. A zero or missing weight leaves the observation out."
function weighted_estimands(K::Vector{Int32}, wtr::Vector{Vector{Float64}}, names::Vector{String})
    most = count(>=(0), K) * length(wtr)
    obs = sizehint!(Int[], most); idx = sizehint!(Int32[], most); val = sizehint!(Float64[], most)
    @inbounds for j in eachindex(K)
        K[j] >= 0 || continue
        for (b, col) in enumerate(wtr)
            v = col[j]
            (isnan(v) || v == 0) && continue
            push!(obs, j); push!(idx, b); push!(val, v)
        end
    end
    return Estimands(names, obs, idx, val)
end

function horizon_lookup(hs::Vector{Int})
    lookup = zeros(Int32, maximum(hs; init = -1) + 1)
    for (e, h) in enumerate(hs)
        lookup[h+1] = e
    end
    return lookup
end

@inline horizon_index(lookup::Vector{Int32}, k::Int32) = 0 <= k < length(lookup) ? @inbounds(lookup[k+1]) : Int32(0)

"One average effect for each number of periods since treatment in `hs`."
function horizon_estimands(K::Vector{Int32}, hs::Vector{Int})
    lookup = horizon_lookup(hs)
    most = count(>=(0), K)                  # the vectors are given their room once, not as they grow
    obs = sizehint!(Int[], most); idx = sizehint!(Int32[], most)
    @inbounds for j in eachindex(K)
        e = horizon_index(lookup, K[j])
        e == 0 && continue
        push!(obs, j); push!(idx, e)
    end
    return Estimands(["tau$h" for h in hs], obs, idx, ones(length(obs)))
end

# The same with weights `base` on treated observations and, if `keep` flags units (`hbalance`),
# only the units it flags: those observed at every horizon, so that each horizon averages over
# the same units.
function horizon_estimands(K::Vector{Int32}, hs::Vector{Int}, base::Union{Nothing,Vector{Float64}},
                           unit::Vector{Int32}, keep::Vector{Bool})
    lookup = horizon_lookup(hs)
    most = count(>=(0), K)
    obs = sizehint!(Int[], most); idx = sizehint!(Int32[], most); val = sizehint!(Float64[], most)
    @inbounds for j in eachindex(K)
        e = horizon_index(lookup, K[j])
        e == 0 && continue
        isempty(keep) || keep[unit[j]] || continue
        v = base === nothing ? 1.0 : base[j]
        (isnan(v) || v == 0) && continue
        push!(obs, j); push!(idx, e); push!(val, v)
    end
    return Estimands(["tau$h" for h in hs], obs, idx, val)
end

# Units observed at each of the `nh` horizons. Such a unit's weight must be the same at each of
# them, or the horizons would still average over different mixes of units.
function balanced_units(K::Vector{Int32}, weights::AbstractVector{Float64}, lookup::Vector{Int32}, nh::Int,
                        base::Union{Nothing,Vector{Float64}}, unit::Vector{Int32}, nunit::Int)
    seen = zeros(Int, nunit); lo = fill(Inf, nunit); hi = fill(-Inf, nunit)
    @inbounds for j in eachindex(K)
        horizon_index(lookup, K[j]) == 0 && continue
        u = unit[j]
        seen[u] += 1
        v = base === nothing ? 1.0 : base[j]
        isnan(v) && continue
        a = v * weights[j]
        lo[u] = min(lo[u], a); hi[u] = max(hi[u], a)
    end
    keep = [seen[u] >= nh for u in 1:nunit]
    all(u -> !keep[u] || hi[u] <= 1.000001 * lo[u], 1:nunit) || throw(ArgumentError(
        "with `hbalance`, a unit's weights must be the same at every horizon of the balanced sample"))
    return keep
end

"Periods since treatment observed among treated observations with a non-zero weight."
function observed_horizons(K::Vector{Int32}, base::Union{Nothing,Vector{Float64}} = nothing)
    seen = falses(Int(maximum(K; init = Int32(-1))) + 1)
    @inbounds for j in eachindex(K)
        k = K[j]
        k >= 0 || continue
        if base !== nothing
            v = base[j]
            (isnan(v) || v == 0) && continue
        end
        seen[k+1] = true
    end
    return findall(seen) .- 1
end

# Codes in 1:G for the values of a hetby column among treated observations, numbered in sorted
# order, with the values' labels. Stata's rules apply: numbers must be non-negative integers
# and there can be at most 30 values.
function hetby_groups(col::AbstractVector, rows::AbstractVector{Int}, K::Vector{Int32})
    values = col[rows]
    treated = [K[j] >= 0 && present(values[j]) for j in eachindex(K)]
    code, ng = group(values, treated)
    ng > 0 || throw(ArgumentError("the `hetby` column is missing for every treated observation"))
    ng <= 30 || throw(ArgumentError("the `hetby` column takes more than 30 values"))
    level = Vector{Any}(undef, ng)
    for j in eachindex(code)
        code[j] == 0 || (level[code[j]] = values[j])
    end
    if all(v -> v isa Real, level)
        all(>=(0), level) || throw(ArgumentError("the `hetby` column cannot take negative values"))
        all(isinteger, level) || throw(ArgumentError("the `hetby` column cannot take non-integer values"))
        labels = [string(Int(v)) for v in level]
        order = sortperm(Float64.(level))
    else
        labels = [string(v) for v in level]
        order = sortperm(labels)
    end
    rank = invperm(order)
    return Int32[c == 0 ? 0 : rank[c] for c in code], labels[order]
end

"Split every estimand by group: estimand `a` and group `g` become estimand `(a - 1) G + g`."
function split_by(est::Estimands, het::Vector{Int32}, labels::Vector{String})
    G = length(labels)
    keep = [het[j] != 0 for j in est.obs]
    idx = Int32[(est.idx[e] - 1) * G + het[est.obs[e]] for e in findall(keep)]
    names = ["$(n)_$(l)" for n in est.names for l in labels]
    return Estimands(names, est.obs[keep], idx, est.val[keep])
end

"""
Replace each estimand by the coefficients of a regression of treatment effects on a constant
and the projection variables, run over the estimand's observations. By the Frisch-Waugh-Lovell
theorem each coefficient is a weighted sum of effects with weights `r / sum(w r^2)`, where `r`
is the residual of its regressor on the others. A regressor whose residual vanishes is dropped.

The residuals are worked out from the variables' cross-products about their means within the
estimand. Taken from the raw values, the cross-products of two variables that lie far from zero
could not tell either from the constant, and each would be left out of the regression of the
other. The constant's own residual, on the variables as they are, follows from the same
cross-products and the means.
"""
function projection(weights::AbstractVector{Float64}, est::Estimands, proj::Matrix{Float64}, projnames::Vector{String})
    A = nestimands(est); m = size(proj, 1); M = m + 1
    used = findall(e -> est.val[e] > 0 && !any(isnan, @view proj[:, est.obs[e]]), eachindex(est.obs))
    total = zeros(A); centre = zeros(m, A)          # the weight of each estimand and the variables' means in it
    @inbounds for e in used
        j = est.obs[e]; a = est.idx[e]; w = weights[j]
        total[a] += w
        for c in 1:m
            centre[c, a] += w * proj[c, j]
        end
    end
    @inbounds for a in 1:A
        total[a] > 0 && (centre[:, a] ./= total[a])
    end
    G = zeros(m, m, A)                              # cross-products about the means
    z = zeros(m)
    @inbounds for e in used
        j = est.obs[e]; a = est.idx[e]; w = weights[j]
        z .= @view(proj[:, j]) .- @view(centre[:, a])
        for c in 1:m, d in 1:m
            G[d, c, a] += w * z[d] * z[c]
        end
    end
    # Residual of regressor c, the constant being the first: C[1, c, a] + sum over d of C[1 + d, c, a] z[d].
    C = zeros(M, M, A)
    for a in 1:A
        total[a] > 0 || continue
        Ga = G[:, :, a]; scale = diag(Ga); mean = centre[:, a]
        # A variable on the constant and the other variables: its deviations on theirs.
        for c in 1:m
            others = setdiff(1:m, c)
            cols = others[independent_columns(Ga[others, others], scale[others])]
            C[1+c, 1+c, a] = 1.0
            isempty(cols) || (C[1 .+ cols, 1+c, a] = -(Symmetric(Ga[cols, cols]) \ Ga[cols, c]))
        end
        # The constant on the variables. A variable left out as a combination of the others' deviations
        # still spans the constant with them if its mean is not the same combination of their means.
        kept = findall(independent_columns(Ga, scale))
        inverse = inverse_on(Ga, kept)[kept, kept]
        spanned = false
        for d in setdiff(1:m, kept)
            alpha = inverse * Ga[kept, d]
            gap = mean[d] - dot(alpha, mean[kept])
            spanned |= abs(gap) > 1e-9 * (abs(mean[d]) + dot(abs.(alpha), abs.(mean[kept])) + sqrt(scale[d] / total[a]))
        end
        spanned && continue                         # the residual is zero
        slope = inverse * mean[kept]
        rho = 1 / total[a] + dot(mean[kept], slope)
        C[1, 1, a] = 1 / (total[a] * rho)
        C[1 .+ kept, 1, a] = -slope ./ rho
    end
    ne = length(used) * M
    obs = Vector{Int}(undef, ne); idx = Vector{Int32}(undef, ne); val = Vector{Float64}(undef, ne)
    ssr = zeros(M * A)
    i = 0
    @inbounds for e in used
        j = est.obs[e]; a = est.idx[e]; w = weights[j]
        z .= @view(proj[:, j]) .- @view(centre[:, a])
        for c in 1:M
            r = C[1, c, a]
            for d in 1:m
                r += C[1+d, c, a] * z[d]
            end
            k = (a - 1) * M + c
            ssr[k] += w * r^2
            obs[i+=1] = j; idx[i] = k; val[i] = r
        end
    end
    names = ["$(n)_$(l)" for n in est.names for l in vcat("cons", projnames)]
    kept = ssr .>= 1e-6                     # Stata's threshold
    all(kept) || @warn "Dropped because of collinearity: $(join(names[.!kept], " "))."
    any(kept) || throw(ArgumentError("projection is not possible, most likely because of collinearity"))
    renumber = cumsum(kept)
    entries = findall(i -> kept[idx[i]], eachindex(idx))
    return Estimands(names[kept], obs[entries], Int32[renumber[idx[i]] for i in entries],
                     [val[i] / ssr[idx[i]] for i in entries])
end

"""
Whether the untreated outcome of each entry's observation is identified by the model, that is,
whether its row of the design is a combination of the rows of untreated observations. Two things
can fail. The block's own untreated observations may not pin down its intercept and slopes at
the observation (no untreated observation at all, or a trend fitted on a single one). And the
fixed effects the observation needs may not be tied to its block through untreated data: its
row must be orthogonal to every null vector of the fixed-effect system, with the block's part
of the vector taken out.
"""
function imputable(p::Panel, fs::FirstStage, est::Estimands, uent::Vector{Int})
    ok = Vector{Bool}(undef, length(est.obs))
    chunks = unit_chunks(p.uptr)
    if length(chunks) == 1
        imputable!(ok, p, fs, est, uent, chunks[1])
    else
        Threads.@threads for c in eachindex(chunks)
            imputable!(ok, p, fs, est, uent, chunks[c])
        end
    end
    return ok
end

function imputable!(ok::Vector{Bool}, p::Panel, fs::FirstStage, est::Estimands, uent::Vector{Int},
                    units::UnitRange{Int}; tol::Float64 = 1e-6)
    nb = nbasis(p); NZ = nnzrow(p); r = size(fs.null, 2)
    null = fs.null; zcol = p.zcol
    s = zeros(nb, r); d = zeros(nb, r)
    @inbounds for u in units
        ents = uent[u]:uent[u+1]-1
        isempty(ents) && continue
        if !hasuntreated(fs, u)
            for e in ents
                ok[e] = false
            end
            continue
        end
        # The block's coefficients on its basis for each null vector's fixed-effect part.
        fill!(s, 0.0)
        for j in p.uptr[u]:p.uptr[u+1]-1
            p.K[j] < 0 || continue
            for c in 1:r
                v = 0.0
                for z in 1:NZ
                    v += zvalue(p, z, j) * null[zcol[z, j], c]
                end
                v *= p.w[j]
                for l in 1:nb
                    s[l, c] += v * basisvalue(p, l, j)
                end
            end
        end
        for c in 1:r, l in 1:nb
            t = 0.0
            for l2 in 1:nb
                t += fs.H[l, l2, u] * s[l2, c]
            end
            d[l, c] = t
        end
        for e in ents
            j = est.obs[e]
            good = true
            for l2 in 2:nb                  # the basis row against what the block fails to span
                t = 0.0
                for l in 1:nb
                    t += basisvalue(p, l, j) * fs.D[l, l2, u]
                end
                good &= abs(t) <= tol
            end
            for c in 1:r
                v = 0.0
                for z in 1:NZ
                    v += zvalue(p, z, j) * null[zcol[z, j], c]
                end
                for l in 1:nb
                    v -= basisvalue(p, l, j) * d[l, c]
                end
                good &= abs(v) <= tol
            end
            ok[e] = good
        end
    end
    return ok
end

function Base.filter(keep::AbstractVector{Bool}, est::Estimands)
    return Estimands(est.names, est.obs[keep], est.idx[keep], est.val[keep])
end

"Each entry's weight in its estimand times its observation's estimation weight. Read only: without estimation weights it is the vector of the entries' weights itself."
applied_weights(est::Estimands, ::Ones) = est.val

function applied_weights(est::Estimands, w::AbstractVector{Float64})
    ea = Vector{Float64}(undef, length(est.obs))
    @inbounds for e in eachindex(ea)
        ea[e] = w[est.obs[e]] * est.val[e]
    end
    return ea
end

# Rows of the input table in the estimation sample: the untreated observations and the treated
# observations that enter an estimand.
function sample_rows(rows::AbstractVector{Int}, K::Vector{Int32}, obs::Vector{Int}, nrows::Int)
    flags = fill(false, nrows)
    @inbounds for j in eachindex(K)
        K[j] < 0 && (flags[rows[j]] = true)
    end
    @inbounds for j in obs
        flags[rows[j]] = true
    end
    return BitVector(flags)
end

# Scale each estimand's weights so that, with estimation weights applied, they sum to one.
function normalise!(est::Estimands, w::AbstractVector{Float64})
    any(<(0), est.val) && throw(ArgumentError("negative `wtr` weights are only allowed with `sum = true`"))
    total = zeros(nestimands(est))
    @inbounds for e in eachindex(est.obs)
        total[est.idx[e]] += w[est.obs[e]] * est.val[e]
    end
    @inbounds for e in eachindex(est.obs)
        est.val[e] /= total[est.idx[e]]
    end
    return est
end

# Estimands resting on too few treated observations: the inverse Herfindahl index of their
# weights is below `minn`. Estimands without any observation are flagged as well.
function too_small(est::Estimands, w::AbstractVector{Float64}, minn::Real)
    K = nestimands(est)
    total = zeros(K); squares = zeros(K)
    @inbounds for e in eachindex(est.obs)
        a = w[est.obs[e]] * est.val[e]
        total[est.idx[e]] += abs(a)
        squares[est.idx[e]] += a^2
    end
    return [total[e] == 0 || (minn > 0 && squares[e] / total[e]^2 > 1 / minn) for e in 1:K]
end
