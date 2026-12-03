# Standard errors. Every coefficient is a weighted sum of outcomes, so its variance is the
# sum over clusters of squared (weight x residual) totals. The matrices built here hold one
# row per coefficient and one column per cluster; the covariance matrix is E * E'.

# Run `kernel!(target, units)` over chunks of blocks. The kernel adds to columns of a matrix
# with one column per cluster, so chunks may share a matrix only if no cluster spans two blocks.
function by_cluster!(kernel!, E::Matrix{Float64}, p::Panel)
    chunks = unit_chunks(p.uptr)
    if length(chunks) == 1
        kernel!(E, chunks[1])
    elseif p.nested && p.ncl == nblocks(p)
        Threads.@threads for c in eachindex(chunks)
            kernel!(E, chunks[c])
        end
    elseif length(E) * length(chunks) <= 1 << 25
        parts = [zeros(size(E)) for _ in chunks]
        Threads.@threads for c in eachindex(chunks)
            kernel!(parts[c], chunks[c])
        end
        foreach(part -> E .+= part, parts)
    else
        kernel!(E, 1:nblocks(p))
    end
    return E
end

"Index of each block's first entry; entries are ordered by observation and so by block."
function entries_by_unit(uptr::Vector{Int}, est::Estimands)
    N = length(uptr) - 1; ne = length(est.obs)
    uent = Vector{Int}(undef, N + 1)
    e = 1
    @inbounds for u in 1:N
        uent[u] = e
        while e <= ne && est.obs[e] < uptr[u+1]
            e += 1
        end
    end
    uent[N+1] = ne + 1
    return uent
end

# Right-hand sides of the weight systems, one row per estimand, with the blocks eliminated:
# minus the estimand's weighted sum of each regressor, net of what the block's basis explains.
function weight_rhs!(BT::Matrix{Float64}, BX::Matrix{Float64}, p::Panel, fs::FirstStage,
                     est::Estimands, ea::Vector{Float64}, uent::Vector{Int}, units::UnitRange{Int})
    k = fs.k; KE = size(BT, 1); nb = nbasis(p); NZ = nnzrow(p)
    X = p.X; w = p.w; K = p.K; uptr = p.uptr; zcol = p.zcol
    g = zeros(nb, KE)                   # the block's sum of weight x basis in each estimand it enters
    hg = zeros(nb, KE)
    seen = fill(false, KE); touched = Int32[]
    @inbounds for u in units
        ents = uent[u]:uent[u+1]-1
        isempty(ents) && continue
        for e in ents
            j = est.obs[e]; i = est.idx[e]; a = ea[e]
            for z in 1:NZ
                BT[i, zcol[z, j]] -= a * zvalue(p, z, j)
            end
            for c in 1:k
                x = X[c, j]
                for l in 1:nb
                    x -= basisvalue(p, l, j) * fs.qcoef[l, c, u]
                end
                BX[i, c] -= a * x
            end
            if !seen[i]
                seen[i] = true
                push!(touched, i)
            end
            for l in 1:nb
                g[l, i] += a * basisvalue(p, l, j)
            end
        end
        for i in touched, l in 1:nb
            t = 0.0
            for l2 in 1:nb
                t += fs.H[l, l2, u] * g[l2, i]
            end
            hg[l, i] = t
        end
        for j in uptr[u]:uptr[u+1]-1
            K[j] < 0 || continue
            wj = w[j]
            for i in touched
                f = 0.0
                for l in 1:nb
                    f += basisvalue(p, l, j) * hg[l, i]
                end
                f *= wj
                for z in 1:NZ
                    BT[i, zcol[z, j]] += f * zvalue(p, z, j)
                end
            end
        end
        for i in touched
            seen[i] = false
            for l in 1:nb
                g[l, i] = 0.0
            end
        end
        empty!(touched)
    end
    return nothing
end

"""
Coefficients of the weights on untreated observations. The weight of observation j in
estimand e is `s_j' gA + z_j' GT[e, :] + x_j' GX[e, :]`, where z_j holds the observation's
fixed-effect columns and s_j its block's basis; the block part `gA` is recovered where needed.
"""
function weight_coefficients(p::Panel, fs::FirstStage, est::Estimands, ea::Vector{Float64},
                             uent::Vector{Int})
    KE = nestimands(est); k = fs.k
    chunks = unit_chunks(p.uptr, min(default_chunks(p.uptr), max(1, 50_000_000 ÷ max(KE * p.P, 1))))
    BTs = [zeros(KE, p.P) for _ in chunks]; BXs = [zeros(KE, k) for _ in chunks]
    if length(chunks) == 1
        weight_rhs!(BTs[1], BXs[1], p, fs, est, ea, uent, chunks[1])
    else
        Threads.@threads for c in eachindex(chunks)
            weight_rhs!(BTs[c], BXs[c], p, fs, est, ea, uent, chunks[c])
        end
    end
    BT = sum(BTs); BX = sum(BXs)
    thX = fs.theta[:, 1:k]
    GX = (BX - BT * thX) * fs.GXinv             # KE x k
    GT = solve(fs.solver, p, BT) - GX * thX'    # KE x P
    return GT, GX
end

# row[e] = z_j' GT[e, :] + x_j' GX[e, :]: the weight of observation j before its block's part.
@inline function weight_row!(row::Vector{Float64}, p::Panel, GT::Matrix{Float64}, GX::Matrix{Float64}, j::Int)
    KE = length(row)
    fill!(row, 0.0)
    @inbounds for z in 1:nnzrow(p)
        col = p.zcol[z, j]; v = zvalue(p, z, j)
        @simd for e in 1:KE
            row[e] += v * GT[e, col]
        end
    end
    @inbounds for c in 1:size(GX, 2)
        x = p.X[c, j]
        @simd for e in 1:KE
            row[e] += x * GX[e, c]
        end
    end
    return row
end

# The block part of the weights: gA = -H (sum over untreated of w s_j row_j + sum over the
# block's entries of weight x s_j), which makes the weights orthogonal to the block's basis.
function block_weights!(gA::Matrix{Float64}, sA::Matrix{Float64}, row::Vector{Float64}, p::Panel,
                        fs::FirstStage, est::Estimands, ea::Vector{Float64}, uent::Vector{Int},
                        GT::Matrix{Float64}, GX::Matrix{Float64}, u::Int)
    KE = length(row); nb = nbasis(p)
    fill!(sA, 0.0)
    @inbounds for j in p.uptr[u]:p.uptr[u+1]-1
        p.K[j] < 0 || continue
        weight_row!(row, p, GT, GX, j)
        for l in 1:nb
            s = p.w[j] * basisvalue(p, l, j)
            @simd for e in 1:KE
                sA[l, e] += s * row[e]
            end
        end
    end
    @inbounds for e in uent[u]:uent[u+1]-1
        j = est.obs[e]
        for l in 1:nb
            sA[l, est.idx[e]] += ea[e] * basisvalue(p, l, j)
        end
    end
    @inbounds for e in 1:KE, l in 1:nb
        t = 0.0
        for l2 in 1:nb
            t -= fs.H[l, l2, u] * sA[l2, e]
        end
        gA[l, e] = t
    end
    return gA
end

# Untreated observations: weight times imputation residual, summed within clusters.
function untreated_part!(E::Matrix{Float64}, p::Panel, fs::FirstStage, resid::Vector{Float64},
                         est::Estimands, ea::Vector{Float64}, uent::Vector{Int},
                         GT::Matrix{Float64}, GX::Matrix{Float64}, units::UnitRange{Int})
    KE = size(GT, 1); k = fs.k; nb = nbasis(p); NZ = nnzrow(p)
    X = p.X; w = p.w; K = p.K; uptr = p.uptr; cl = p.cl; zcol = p.zcol
    nested = p.nested
    gA = zeros(nb, KE); sA = zeros(nb, KE); row = zeros(KE)
    @inbounds for u in units
        hasuntreated(fs, u) || continue
        # The block part multiplies the block's sums of residual x basis, which are zero within
        # a cluster when blocks are nested in clusters. Otherwise it has to be computed.
        nested || block_weights!(gA, sA, row, p, fs, est, ea, uent, GT, GX, u)
        for j in uptr[u]:uptr[u+1]-1
            K[j] < 0 || continue
            a = w[j] * resid[j]; g = cl[j]
            for z in 1:NZ
                col = zcol[z, j]; av = a * zvalue(p, z, j)
                @simd for e in 1:KE
                    E[e, g] += av * GT[e, col]
                end
            end
            for c in 1:k
                xa = a * X[c, j]
                @simd for e in 1:KE
                    E[e, g] += xa * GX[e, c]
                end
            end
            if !nested
                for l in 1:nb
                    s = a * basisvalue(p, l, j)
                    @simd for e in 1:KE
                        E[e, g] += s * gA[l, e]
                    end
                end
            end
        end
    end
    return nothing
end

"Entries ordered so that each cluster's entries are adjacent."
function cluster_order(cl::Vector{Int32}, ncl::Int, est::Estimands)
    ne = length(est.obs)
    sorted = true; prev = Int32(0)
    @inbounds for e in 1:ne
        c = cl[est.obs[e]]
        sorted &= c >= prev
        prev = c
    end
    sorted && return 1:ne
    next = zeros(Int, ncl + 1)
    @inbounds for e in 1:ne
        next[cl[est.obs[e]]+1] += 1
    end
    next[1] = 1
    @inbounds for c in 1:ncl
        next[c+1] += next[c]
    end
    order = Vector{Int}(undef, ne)
    @inbounds for e in 1:ne
        c = cl[est.obs[e]]
        order[next[c]] = e
        next[c] += 1
    end
    return order
end

# Treated observations: the residual is the estimated effect minus an average effect over the
# observation's avgeffectsby group. The average weights each cluster by its total weight in the
# group, which is the choice that minimises the variance estimate's bias (BJS 2024, section 4.3).
#
# This part reads the groups and the clusters of the panel and nothing else, so it is compiled
# once for every kind of panel. The fields are read before the loops: of a panel whose kind is
# not known when the code is compiled, each reading is a lookup.
function treated_part!(E::Matrix{Float64}, @nospecialize(p::Panel), effect::Vector{Float64}, est::Estimands,
                       ea::Vector{Float64}, leaveout::Bool, saved::Union{Nothing,Vector{Float64}})
    ne = length(est.obs); KE = nestimands(est)
    ne == 0 && return nothing
    kspan = p.kspan; time = p.time; K = p.K; grp = p.grp; cl = p.cl
    # Cells are avgeffectsby group x estimand. Their ids are used as they are unless that would
    # need tables much longer than the list of entries.
    ncell = p.ngrp * KE
    if tablefits(ncell, ne)
        cell = Vector{Int32}(undef, ne)
        @inbounds for e in 1:ne
            cell[e] = (groupid(kspan, time, K, grp, est.obs[e]) - 1) * KE + est.idx[e]
        end
    else
        key = Vector{Int}(undef, ne)
        @inbounds for e in 1:ne
            key[e] = (groupid(kspan, time, K, grp, est.obs[e]) - 1) * KE + est.idx[e]
        end
        cell, ncell = group_int(key, fill(true, ne))
    end
    return treated_part!(E, cl, effect, est, ea, leaveout, saved, cell, ncell, cluster_order(cl, p.ncl, est))
end

function treated_part!(E::Matrix{Float64}, cl::Vector{Int32}, effect::Vector{Float64}, est::Estimands,
                       ea::Vector{Float64}, leaveout::Bool, saved::Union{Nothing,Vector{Float64}},
                       cell::Vector{Int32}, ncell::Int, order::AbstractVector{Int})
    ne = length(est.obs)
    cw = zeros(ncell); ct = zeros(ncell)                # one cluster's weight and weighted effect in a cell
    den = zeros(ncell); num = zeros(ncell)
    stamp = zeros(Int, ncell)
    own = Vector{Float64}(undef, leaveout ? ne : 0)     # weight of the entry's cluster in its cell
    touched = Int32[]
    a = 1
    @inbounds while a <= ne
        c = cl[est.obs[order[a]]]
        b = a
        while b <= ne && cl[est.obs[order[b]]] == c
            e = order[b]; g = cell[e]
            if stamp[g] != a
                stamp[g] = a
                cw[g] = 0.0; ct[g] = 0.0
                push!(touched, g)
            end
            cw[g] += ea[e]
            ct[g] += ea[e] * effect[est.obs[e]]
            b += 1
        end
        for g in touched
            den[g] += cw[g]^2
            num[g] += cw[g] * ct[g]
        end
        if leaveout
            for i in a:b-1
                own[order[i]] = cw[cell[order[i]]]
            end
        end
        empty!(touched)
        a = b
    end
    alone = 0
    @inbounds for e in 1:ne
        j = est.obs[e]; g = cell[e]; d = den[g]
        r = effect[j] - (d > 0 ? num[g] / d : 0.0)
        if leaveout
            if d > 0
                if own[e]^2 / d > 0.99999
                    alone += 1
                    continue
                end
                r *= d / (d - own[e]^2)
            else
                r = 0.0
            end
        end
        E[est.idx[e], cl[j]] += ea[e] * r
        saved === nothing || (saved[e] = r)
    end
    alone > 0 && throw(ArgumentError(
        "leave-out standard errors cannot be computed for $alone treated observations, most likely " *
        "because some avgeffectsby groups hold a single unit or cluster. Use `avgeffectsby` with " *
        "broader groups; standard errors without `leaveout` would be biased downward for the same reason."))
    return nothing
end

"""
Cluster totals of weight x residual for each estimand: an `nestimands x nclusters` matrix.
`saved`, if given, receives the residual of each entry's treated observation.
"""
function estimand_scores(p::Panel, fs::FirstStage, effect::Vector{Float64}, est::Estimands,
                         ea::Vector{Float64}, uent::Vector{Int}, GT::Matrix{Float64},
                         GX::Matrix{Float64}, leaveout::Bool, saved::Union{Nothing,Vector{Float64}})
    E = zeros(nestimands(est), p.ncl)
    by_cluster!(E, p) do target, units
        untreated_part!(target, p, fs, effect, est, ea, uent, GT, GX, units)
    end
    treated_part!(E, p, effect, est, ea, leaveout, saved)
    return E
end

# The weight of every observation in every estimand, before estimation weights are applied:
# estimand e equals the sum over observations of w * W[:, e] * y. Rows follow the input table.
function observation_weights!(W::Matrix{Float64}, p::Panel, fs::FirstStage, est::Estimands,
                              ea::Vector{Float64}, uent::Vector{Int}, GT::Matrix{Float64},
                              GX::Matrix{Float64}, units::UnitRange{Int})
    KE = size(GT, 1); nb = nbasis(p)
    K = p.K; uptr = p.uptr; rows = p.rows
    gA = zeros(nb, KE); sA = zeros(nb, KE); row = zeros(KE)
    @inbounds for u in units
        hasuntreated(fs, u) || continue
        block_weights!(gA, sA, row, p, fs, est, ea, uent, GT, GX, u)
        for j in uptr[u]:uptr[u+1]-1
            K[j] < 0 || continue
            weight_row!(row, p, GT, GX, j)
            r = rows[j]
            for e in 1:KE
                a = row[e]
                for l in 1:nb
                    a += basisvalue(p, l, j) * gA[l, e]
                end
                W[r, e] = a
            end
        end
        for e in uent[u]:uent[u+1]-1
            W[rows[est.obs[e]], est.idx[e]] = est.val[e]
        end
    end
    return nothing
end

function observation_weights(p::Panel, fs::FirstStage, est::Estimands, ea::Vector{Float64},
                             uent::Vector{Int}, GT::Matrix{Float64}, GX::Matrix{Float64})
    W = zeros(p.nrows, nestimands(est))
    chunks = unit_chunks(p.uptr)
    if length(chunks) == 1
        observation_weights!(W, p, fs, est, ea, uent, GT, GX, chunks[1])
    else
        Threads.@threads for c in eachindex(chunks)
            observation_weights!(W, p, fs, est, ea, uent, GT, GX, chunks[c])
        end
    end
    return W
end

# Residuals behind the standard errors, by row of the input table and estimand: the imputation
# residual of an untreated observation, and for a treated observation with weight in the
# estimand its effect minus the average effect of its avgeffectsby group.
function observation_residuals(@nospecialize(p::Panel), fs::FirstStage, effect::Vector{Float64}, est::Estimands,
                               treated::Vector{Float64})
    uptr = p.uptr; K = p.K; rows = p.rows       # read before the loops, see `treated_part!`
    R = Matrix{Union{Missing,Float64}}(missing, p.nrows, nestimands(est))
    @inbounds for u in 1:length(uptr)-1
        hasuntreated(fs, u) || continue
        for j in uptr[u]:uptr[u+1]-1
            K[j] < 0 && (R[rows[j], :] .= effect[j])
        end
    end
    @inbounds for e in eachindex(est.obs)
        R[rows[est.obs[e]], est.idx[e]] = treated[e]
    end
    return R
end

# Estimated effects of treated observations and imputed untreated outcomes, by row of the
# input table; missing where the model does not identify the untreated outcome.
function observation_effects(p::Panel, fs::FirstStage, effect::Vector{Float64})
    effects = Vector{Union{Missing,Float64}}(missing, p.nrows)
    imputed = Vector{Union{Missing,Float64}}(missing, p.nrows)
    @inbounds for u in 1:nblocks(p)
        hasuntreated(fs, u) || continue
        for j in p.uptr[u]:p.uptr[u+1]-1
            p.K[j] < 0 && (imputed[p.rows[j]] = p.y[j] - effect[j])
        end
    end
    treated = att_estimand(p.K)
    ok = imputable(p, fs, treated, entries_by_unit(p.uptr, treated))
    @inbounds for (e, j) in enumerate(treated.obs)
        ok[e] || continue
        r = p.rows[j]
        effects[r] = effect[j]
        imputed[r] = p.y[j] - effect[j]
    end
    return effects, imputed
end

# Regressor x residual totals by cluster for the columns of Q, net of the block and the fixed
# effects: rows 1:k use the imputation residuals, the remaining rows the pre-trend residuals.
function regressor_scores!(Z::Matrix{Float64}, p::Panel, fs::FirstStage, res::Vector{Float64},
                           respre::Vector{Float64}, thetaT::Matrix{Float64}, units::UnitRange{Int})
    k = fs.k; h = fs.h; q = k + h; nb = nbasis(p); NZ = nnzrow(p)
    w = p.w; K = p.K; uptr = p.uptr; cl = p.cl; zcol = p.zcol
    sm = zeros(nb, q); m = zeros(nb, q)     # the block's coefficients for the fixed effects' part of Q
    zt = zeros(q); qr = zeros(q)
    @inbounds for u in units
        hasuntreated(fs, u) || continue
        obs = uptr[u]:uptr[u+1]-1
        fill!(sm, 0.0)
        for j in obs
            K[j] < 0 || continue
            fill!(zt, 0.0)
            for z in 1:NZ
                col = zcol[z, j]; v = zvalue(p, z, j)
                for c in 1:q
                    zt[c] += v * thetaT[c, col]
                end
            end
            for l in 1:nb
                s = w[j] * basisvalue(p, l, j)
                for c in 1:q
                    sm[l, c] += s * zt[c]
                end
            end
        end
        for c in 1:q, l in 1:nb
            t = 0.0
            for l2 in 1:nb
                t += fs.H[l, l2, u] * sm[l2, c]
            end
            m[l, c] = t
        end
        for j in obs
            K[j] < 0 || continue
            g = cl[j]
            fill!(zt, 0.0)
            for z in 1:NZ
                col = zcol[z, j]; v = zvalue(p, z, j)
                for c in 1:q
                    zt[c] += v * thetaT[c, col]
                end
            end
            for c in 1:q
                x = qvalue(p, k, c, j) - zt[c]
                for l in 1:nb
                    x -= basisvalue(p, l, j) * (fs.qcoef[l, c, u] - m[l, c])
                end
                qr[c] = x
            end
            a = w[j] * res[j]
            for c in 1:k
                Z[c, g] += a * qr[c]
            end
            if h > 0
                a = w[j] * respre[j]
                for c in 1:q
                    Z[k+c, g] += a * qr[c]
                end
            end
        end
    end
    return nothing
end

"""
reghdfe's small-sample factors for the variance of the control coefficients and of the pre-trend
coefficients, and the degrees of freedom of the pre-trend test. None depends on the outcome.
"""
function coefficient_dof(@nospecialize(p::Panel), fs::FirstStage)
    k = fs.k; h = fs.h
    # The pre-trend regression is run without singletons; without any, its sample is the other's.
    keep = h > 0 ? nonsingletons(p) : nothing
    whole = k > 0 || (h > 0 && keep === nothing) ? regression_dof(p, nothing) : nothing
    control = k > 0 ? dof_adjustment(whole, count(@view fs.keep[1:k])) : 1.0
    pre = 1.0; predf = 0
    if h > 0
        d = keep === nothing ? whole : regression_dof(p, keep)
        rank = count(fs.keep)
        pre = dof_adjustment(d, rank)
        predf = min(d.n - rank - d.absorbed, d.nclusters - 1)
    end
    return (; control, pre, predf)
end

"""
Cluster scores of the pre-trend coefficients and of the control coefficients, each scaled by
the square root of its small-sample factor; those of the controls are in the units of the table.
`thetaT` is the transpose of `fs.theta`.
"""
function coefficient_scores(p::Panel, fs::FirstStage, res::Vector{Float64}, thetaT::Matrix{Float64},
                            control::Float64, pre::Float64)
    k = fs.k; h = fs.h; q = k + h
    respre = h > 0 ? residuals(p, fs, fs.betapre, fs.rhopre, h) : res
    Z = zeros(k + (h > 0 ? q : 0), p.ncl)
    by_cluster!(Z, p) do target, units
        regressor_scores!(target, p, fs, res, respre, thetaT, units)
    end
    Ectrl = k > 0 ? rmul!(fs.GXinv * view(Z, 1:k, :), sqrt(control)) ./ p.xscale : zeros(0, p.ncl)
    Epre = h > 0 ? rmul!(view(fs.Ginv, k+1:q, :) * view(Z, k+1:k+q, :), sqrt(pre)) : zeros(0, p.ncl)
    return Epre, Ectrl
end
