# The model of untreated outcomes, fitted on untreated observations. Each block's intercept and
# slopes are eliminated exactly. What remains is a system in the columns of the other fixed
# effects and in Q = [controls | pre-trend dummies]. The fixed effects' part of it is solved as
# solve.jl describes, the rest directly.

# Column c of Q for observation j.
@inline function qvalue(p::Panel, k::Int, c::Int, j::Int)
    return c <= k ? @inbounds(p.X[c, j]) : (Int(@inbounds p.K[j]) == k - c ? 1.0 : 0.0)
end

# Cross-products of the untreated sample after eliminating the blocks.
mutable struct Accumulator
    const pairs::Matrix{Float64}    # cross-products of fixed-effect columns off the diagonal; a pair's
                                    # contributions may sit in either triangle. Empty unless the
                                    # system is solved as one dense matrix
    const diag::Vector{Float64}
    const raw::Vector{Float64}      # the diagonal before the blocks are eliminated
    const STQ::Matrix{Float64}
    const SQQ::Matrix{Float64}
    const rT::Vector{Float64}
    const rQ::Vector{Float64}
    const qsum::Vector{Float64}
    const qsq::Vector{Float64}
    wsum::Float64
    ysq::Float64                    # sum of squares of the outcome net of the blocks
end

Accumulator(P::Int, q::Int, dense::Bool) =
    Accumulator(dense ? zeros(P, P) : zeros(0, 0), zeros(P), zeros(P), zeros(P, q), zeros(q, q),
                zeros(P), zeros(q), zeros(q), zeros(q), 0.0, 0.0)

function Base.merge!(a::Accumulator, b::Accumulator)
    a.pairs .+= b.pairs; a.diag .+= b.diag; a.raw .+= b.raw; a.STQ .+= b.STQ; a.SQQ .+= b.SQQ
    a.rT .+= b.rT; a.rQ .+= b.rQ; a.qsum .+= b.qsum; a.qsq .+= b.qsq
    a.wsum += b.wsum; a.ysq += b.ysq
    return a
end

# Generalised inverse of the symmetric positive semi-definite matrix whose upper triangle is in
# `A`, written to H[:, :, u]. A pivot that has vanished relative to its size before elimination
# is skipped, which leaves its row and column zero; I - H*A then goes to D[:, :, u], and a row
# vector s lies in the row space of the block's basis exactly when s*D is zero.
function ginv!(H::Array{Float64,3}, D::Array{Float64,3}, u::Int, A::Matrix{Float64}, work::Matrix{Float64})
    nb = size(A, 1)
    @inbounds if nb == 1
        H[1, 1, u] = 1 / A[1, 1]
        return nothing
    end
    @inbounds begin
        for i in 1:nb, j in 1:nb
            work[i, j] = i <= j ? A[i, j] : A[j, i]
            work[i, nb+j] = i == j ? 1.0 : 0.0
        end
        used = 0
        for c in 1:nb
            d = work[c, c]
            A[c, c] > 0 && d > 1e-9 * A[c, c] || continue
            used |= 1 << c
            for j in 1:2nb
                work[c, j] /= d
            end
            for i in 1:nb
                i == c && continue
                f = work[i, c]
                f == 0 && continue
                for j in 1:2nb
                    work[i, j] -= f * work[c, j]
                end
            end
        end
        for i in 1:nb, j in 1:nb
            H[i, j, u] = (used >> i) & (used >> j) & 1 == 1 ? work[i, nb+j] : 0.0
        end
        used == (1 << (nb + 1)) - 2 && return nothing
        for i in 1:nb, j in 1:nb
            s = i == j ? 1.0 : 0.0
            for l in 1:nb
                s -= H[i, l, u] * (l <= j ? A[l, j] : A[j, l])
            end
            D[i, j, u] = s
        end
    end
    return nothing
end

function accumulate!(acc::Accumulator, p::Panel, h::Int, allobs::Bool, units::UnitRange{Int},
                     H::Array{Float64,3}, D::Array{Float64,3}, ycoef::Matrix{Float64},
                     qcoef::Array{Float64,3})
    k = size(p.X, 1); q = k + h; nb = nbasis(p); NZ = nnzrow(p)
    y = p.y; w = p.w; K = p.K; uptr = p.uptr; zcol = p.zcol
    pairs = acc.pairs; STQ = acc.STQ; SQQ = acc.SQQ
    dense = !isempty(pairs); ysq = 0.0
    A = zeros(nb, nb); work = zeros(nb, 2nb); sy = zeros(nb); sq = zeros(nb, q)
    qt = zeros(q); hb = zeros(nb)
    B = zeros(nb, p.P)                      # the block's sums of weight x basis x fixed-effect column
    stamp = zeros(Int, p.P); touched = Int32[]
    @inbounds for u in units
        obs = uptr[u]:uptr[u+1]-1
        # Cross-products of the block's basis with itself, the outcome and Q.
        fill!(A, 0.0); fill!(sy, 0.0); fill!(sq, 0.0)
        for j in obs
            (allobs || K[j] < 0) || continue
            wj = w[j]
            for l in 1:nb
                s = wj * basisvalue(p, l, j)
                sy[l] += s * y[j]
                for l2 in 1:l
                    A[l2, l] += s * basisvalue(p, l2, j)
                end
            end
            for c in 1:q
                x = qvalue(p, k, c, j)
                x == 0 && continue
                acc.qsum[c] += wj * x; acc.qsq[c] += wj * x * x
                for l in 1:nb
                    sq[l, c] += wj * basisvalue(p, l, j) * x
                end
            end
        end
        if !(A[1, 1] > 0)                   # no untreated observation: nothing in the block is identified
            for l in 1:nb
                D[l, l, u] = 1.0
            end
            continue
        end
        acc.wsum += A[1, 1]
        ginv!(H, D, u, A, work)
        for l in 1:nb
            t = 0.0
            for l2 in 1:nb
                t += H[l, l2, u] * sy[l2]
            end
            ycoef[l, u] = t
            for c in 1:q
                t = 0.0
                for l2 in 1:nb
                    t += H[l, l2, u] * sq[l2, c]
                end
                qcoef[l, c, u] = t
            end
        end
        # The outcome and Q net of the block, against the fixed-effect columns and each other.
        empty!(touched)
        for j in obs
            (allobs || K[j] < 0) || continue
            wj = w[j]
            yt = y[j]
            for l in 1:nb
                yt -= basisvalue(p, l, j) * ycoef[l, u]
            end
            ysq += wj * yt * yt
            for c in 1:q
                x = qvalue(p, k, c, j)
                for l in 1:nb
                    x -= basisvalue(p, l, j) * qcoef[l, c, u]
                end
                qt[c] = x
            end
            for a in 1:NZ
                col = zcol[a, j]; v = zvalue(p, a, j); wv = wj * v
                acc.rT[col] += wv * yt
                for c in 1:q
                    STQ[col, c] += wv * qt[c]
                end
                acc.diag[col] += wv * v
                acc.raw[col] += wv * v
                if dense
                    for a2 in 1:a-1
                        pairs[zcol[a2, j], col] += wv * zvalue(p, a2, j)
                    end
                end
                if stamp[col] != u
                    stamp[col] = u
                    push!(touched, col)
                    for l in 1:nb
                        B[l, col] = 0.0
                    end
                end
                for l in 1:nb
                    B[l, col] += wv * basisvalue(p, l, j)
                end
            end
            for c in 1:q
                a = wj * qt[c]
                acc.rQ[c] += a * yt
                for c2 in 1:c
                    SQQ[c2, c] += a * qt[c2]
                end
            end
        end
        # Eliminating the block takes B' H B off the cross-products of the columns it touches.
        for ia in eachindex(touched)
            ca = touched[ia]
            for l in 1:nb
                t = 0.0
                for l2 in 1:nb
                    t += H[l, l2, u] * B[l2, ca]
                end
                hb[l] = t
            end
            d = 0.0
            for l in 1:nb
                d += B[l, ca] * hb[l]
            end
            acc.diag[ca] -= d
            dense || continue
            for ib in 1:ia-1
                cb = touched[ib]
                d = 0.0
                for l in 1:nb
                    d += B[l, cb] * hb[l]
                end
                pairs[cb, ca] -= d
            end
        end
    end
    acc.ysq += ysq
    return acc
end

struct Moments
    H::Array{Float64,3}             # generalised inverse of each block's basis cross-product (zero if
                                    # the block has no untreated observation)
    D::Array{Float64,3}             # what the block's basis fails to span, see `ginv!`
    ycoef::Matrix{Float64}          # each block's coefficients on its basis for the outcome
    qcoef::Array{Float64,3}         # and for each column of Q
    STT::Matrix{Float64}            # empty unless the system is solved as one dense matrix
    diag::Vector{Float64}           # its diagonal
    STQ::Matrix{Float64}
    SQQ::Matrix{Float64}
    rT::Vector{Float64}
    rQ::Vector{Float64}
    raw::Vector{Float64}            # sum of squares of each fixed-effect column, the yardstick for rank
    scale::Vector{Float64}          # the same for each column of Q
    ysq::Float64                    # sum of squares of the outcome net of the blocks
end

function Moments(p::Panel, h::Int; allobs::Bool = false, dense::Bool = usedense(p.P))
    N = nblocks(p); P = p.P; q = size(p.X, 1) + h; nb = nbasis(p)
    H = zeros(nb, nb, N); D = zeros(nb, nb, N); ycoef = zeros(nb, N); qcoef = zeros(nb, q, N)
    # Each chunk of blocks accumulates into matrices of its own, so wide systems get fewer chunks.
    cells = dense ? P^2 : P * (q + nb + 5)
    chunks = unit_chunks(p.uptr, min(default_chunks(p.uptr), max(1, 50_000_000 ÷ max(cells, 1))))
    accs = [Accumulator(P, q, dense) for _ in chunks]
    if length(chunks) == 1
        accumulate!(accs[1], p, h, allobs, chunks[1], H, D, ycoef, qcoef)
    else
        Threads.@threads for c in eachindex(chunks)
            accumulate!(accs[c], p, h, allobs, chunks[c], H, D, ycoef, qcoef)
        end
    end
    acc = accs[1]
    for c in 2:length(accs)
        merge!(acc, accs[c])
    end
    STT = acc.pairs + acc.pairs'
    @inbounds for c in 1:size(STT, 1)
        STT[c, c] += acc.diag[c]
    end
    SQQ = Matrix(Symmetric(acc.SQQ, :U))
    # The yardstick for collinearity is each column's sum of squares about its mean in this sample.
    # For a column that is constant here that sum is rounding noise, so it is kept above a small
    # fraction of the raw sum of squares. The controls come centred and scaled over the whole
    # sample (see `control_matrix`), so the raw sum is itself taken about a mean, and the
    # yardstick does not depend on the level or the unit of measurement of a control.
    scale = acc.wsum > 0 ? max.(acc.qsq .- acc.qsum .^ 2 ./ acc.wsum, 1e-3 .* acc.qsq) : zeros(q)
    return Moments(H, D, ycoef, qcoef, STT, acc.diag, acc.STQ, SQQ, acc.rT, acc.rQ, acc.raw, scale, acc.ysq)
end

"""
A generalised inverse of a matrix of fixed-effect cross-products, held as the triangular factor
of a largest set of its independent columns: scaled to unit raw diagonal, the cross-products of
those columns are `U'U`. The inverse is that of the matrix on those columns and zero elsewhere;
it is applied by two triangular solves and never formed, which would cost twice the factorisation
again.
"""
struct Factor
    U::Matrix{Float64}              # upper triangle; what lies below the diagonal is not read
    used::Vector{Int}               # the independent columns, in the order of the factor
    d::Vector{Float64}              # the scale of each of them: one over the root of its raw diagonal
end

"""
The factor of the fixed-effect cross-products and a basis of their null space.

The matrix is singular by construction: adding a constant to every level of an effect within a
connected set of blocks changes nothing. Cholesky with pivoting, on the matrix scaled to unit
raw diagonal, finds a largest set of independent columns. Each dropped column gives one null
vector, and a treated observation can be imputed only if its row of the design is orthogonal to
all of them.
"""
function fixed_effect_factor(STT::Matrix{Float64}, raw::Vector{Float64}; tol::Float64 = 1e-9)
    P = length(raw)
    P == 0 && return Factor(zeros(0, 0), Int[], Float64[]), zeros(0, 0)
    d = [x > 0 ? 1 / sqrt(x) : 0.0 for x in raw]
    C = cholesky!(Symmetric(STT .* d .* d'), RowMaximum(); tol, check = false)
    r = C.rank
    used = C.p[1:r]; dropped = sort(C.p[r+1:end])
    factor = Factor(C.factors[1:r, 1:r], used, d[used])
    null = zeros(P, length(dropped))
    if r > 0 && !isempty(dropped)           # minus the inverse times the dropped columns, on the columns kept
        null[used, :] = -permutedims(solve!(permutedims(STT[used, dropped]), factor))
    end
    for (c, col) in enumerate(dropped)
        null[col, c] = 1.0
    end
    return factor, null
end

# The same in place: `Y` holds the right-hand sides in the factor's columns and receives the solutions.
function solve!(Y::Matrix{Float64}, f::Factor)
    U = UpperTriangular(f.U)
    Y .*= f.d'
    rdiv!(rdiv!(Y, U), U')
    Y .*= f.d'
    return Y
end

"""
Rows `x` with `x A = b` for each row `b` of `B`, where `A` is the matrix behind the factor; `x`
is zero in the columns that are not independent.
"""
function solve(f::Factor, B::AbstractMatrix{Float64})
    X = zeros(size(B))
    isempty(f.used) || (X[:, f.used] = solve!(B[:, f.used], f))
    return X
end

# The three ways of solving the fixed-effect system that solve.jl describes. They are defined
# here because the first stage holds one of them.
struct DenseInverse
    factor::Factor
end

struct ComponentInverse
    cols::Vector{Vector{Int32}}     # the connected sets of more than one column
    factors::Vector{Factor}         # the factor of each
    single::Vector{Float64}         # for a column connected to no other, the inverse of its diagonal
                                    # (0 if the diagonal vanishes); 0 for the columns of the sets
end

struct Iterative
    H::Array{Float64,3}             # per block, see `Moments`
    allobs::Bool                    # whether treated observations are part of the sample
    dinv::Vector{Float64}           # inverse of the diagonal of A, 0 where the diagonal vanishes
    tol::Float64
    maxit::Int
end

const Solver = Union{DenseInverse,ComponentInverse,Iterative}

# Columns of a cross-product matrix that are not linear combinations of earlier columns: a column
# is dropped when less than `tol` of its `scale` is left of it once the earlier ones are taken out.
function independent_columns(G::Matrix{Float64}, scale::Vector{Float64}; tol::Float64 = 1e-9)
    q = size(G, 1)
    A = copy(G)
    keep = fill(true, q)
    @inbounds for c in 1:q
        if !(A[c, c] > tol * scale[c])
            keep[c] = false
            A[c, :] .= 0.0; A[:, c] .= 0.0
            continue
        end
        for r in c+1:q
            f = A[r, c] / A[c, c]
            f == 0 && continue
            for s in c:q
                A[r, s] -= f * A[c, s]
            end
        end
    end
    return keep
end

function inverse_on(G::Matrix{Float64}, cols::Vector{Int})
    out = zeros(size(G))
    isempty(cols) || (out[cols, cols] = inv(Symmetric(G[cols, cols])))
    return out
end

# The way the fixed-effect system was solved is a field of a small union, not a type parameter:
# the functions that take a first stage are then compiled once for each kind of panel, not once
# more for each solver.
struct FirstStage
    k::Int                          # controls
    h::Int                          # pre-trend dummies
    H::Array{Float64,3}             # per block, see `Moments`
    D::Array{Float64,3}
    ycoef::Matrix{Float64}
    qcoef::Array{Float64,3}
    solver::Solver                  # generalised inverse of the fixed-effect system, see solve.jl
    null::Matrix{Float64}           # vectors of its null space, one per column
    theta::Matrix{Float64}          # the inverse times STQ: fixed effects in each column of Q
    keep::Vector{Bool}              # columns of Q that are not collinear
    GXinv::Matrix{Float64}          # inverse cross-product of the residualised controls
    Ginv::Matrix{Float64}           # the same for all of Q
    beta::Vector{Float64}           # control coefficients of the imputation regression
    rho::Vector{Float64}            # its fixed effects
    betapre::Vector{Float64}        # coefficients on Q in the pre-trend regression
    rhopre::Vector{Float64}
end

"Whether block `u` has any untreated observation."
@inline hasuntreated(fs::FirstStage, u::Int) = @inbounds(fs.H[1, 1, u]) != 0

function FirstStage(p::Panel, h::Int; tol::Float64 = 1e-10, maxit::Int = 10_000)
    k = size(p.X, 1); q = k + h
    m = Moments(p, h)
    solver, theta, frT, null = reduced_system(p, m, false, tol, maxit)
    G = m.SQQ - m.STQ' * theta
    keep = independent_columns(G, m.scale)
    if !all(@view keep[1:k])
        # A control that is collinear among untreated observations but not in the whole sample
        # has no coefficient to extrapolate with.
        full = Moments(p, 0; allobs = true)
        _, fulltheta, _, _ = reduced_system(p, full, true, tol, maxit; nullspace = false)
        fullkeep = independent_columns(full.SQQ - full.STQ' * fulltheta, full.scale)
        count(fullkeep) > count(@view keep[1:k]) && throw(ArgumentError(
            "some controls are collinear among untreated observations but not in the full sample, " *
            "so untreated outcomes cannot be imputed"))
    end
    kx = findall(@view keep[1:k])
    GXinv = inverse_on(G[1:k, 1:k], kx)
    Ginv = inverse_on(G, findall(keep))
    thX = theta[:, 1:k]
    beta = GXinv * (m.rQ[1:k] - thX' * m.rT)
    rho = frT - thX * beta
    betapre = Ginv * (m.rQ - theta' * m.rT)
    rhopre = frT - theta * betapre
    return FirstStage(k, h, m.H, m.D, m.ycoef, m.qcoef, solver, null, theta, keep, GXinv, Ginv,
                      beta, rho, betapre, rhopre)
end

# The outcome's part of `accumulate!`, for a further outcome on the same sample: each block's
# coefficients for the outcome, and the outcome net of the blocks against the fixed-effect
# columns and Q. Returns the sum of squares of the outcome net of the blocks.
function outcome_moments!(rT::Vector{Float64}, rQ::Vector{Float64}, ycoef::Matrix{Float64}, p::Panel,
                          fs::FirstStage, units::UnitRange{Int})
    k = fs.k; q = k + fs.h; nb = nbasis(p); NZ = nnzrow(p)
    y = p.y; w = p.w; K = p.K; uptr = p.uptr; zcol = p.zcol
    sy = zeros(nb); ysq = 0.0
    @inbounds for u in units
        hasuntreated(fs, u) || continue
        obs = uptr[u]:uptr[u+1]-1
        fill!(sy, 0.0)
        for j in obs
            K[j] < 0 || continue
            a = w[j] * y[j]
            for l in 1:nb
                sy[l] += a * basisvalue(p, l, j)
            end
        end
        for l in 1:nb
            t = 0.0
            for l2 in 1:nb
                t += fs.H[l, l2, u] * sy[l2]
            end
            ycoef[l, u] = t
        end
        for j in obs
            K[j] < 0 || continue
            yt = y[j]
            for l in 1:nb
                yt -= basisvalue(p, l, j) * ycoef[l, u]
            end
            a = w[j] * yt
            ysq += a * yt
            for z in 1:NZ
                rT[zcol[z, j]] += a * zvalue(p, z, j)
            end
            for c in 1:q
                x = qvalue(p, k, c, j)
                for l in 1:nb
                    x -= basisvalue(p, l, j) * fs.qcoef[l, c, u]
                end
                rQ[c] += a * x
            end
        end
    end
    return ysq
end

"""
The first stage of further outcomes on the sample of `fs`. Only the outcome's own coefficients
are computed; the blocks' inverses, the solver, the null space and everything else that involves
the regressors alone are those of `fs`.
"""
function outcome_stages(fs::FirstStage, ps::AbstractVector{<:Panel})
    p = first(ps); k = fs.k; q = k + fs.h; P = p.P; n = length(ps)
    chunks = unit_chunks(p.uptr, min(default_chunks(p.uptr), max(1, 50_000_000 ÷ max(P, 1))))
    ycoefs = [zeros(nbasis(p), nblocks(p)) for _ in ps]
    RT = zeros(n, P); RQ = zeros(q, n); ysq = zeros(n)
    for (o, py) in enumerate(ps)
        rTs = [zeros(P) for _ in chunks]; rQs = [zeros(q) for _ in chunks]; parts = zeros(length(chunks))
        if length(chunks) == 1
            parts[1] = outcome_moments!(rTs[1], rQs[1], ycoefs[o], py, fs, chunks[1])
        else
            Threads.@threads for c in eachindex(chunks)
                parts[c] = outcome_moments!(rTs[c], rQs[c], ycoefs[o], py, fs, chunks[c])
            end
        end
        RT[o, :] = sum(rTs); RQ[:, o] = sum(rQs); ysq[o] = sum(parts)
    end
    FRT = outcome_solve(fs.solver, p, RT, ysq)
    thX = fs.theta[:, 1:k]
    return map(1:n) do o
        rT = RT[o, :]; rQ = RQ[:, o]; frT = FRT[o, :]
        beta = fs.GXinv * (rQ[1:k] - thX' * rT)
        rho = frT - thX * beta
        betapre = fs.Ginv * (rQ - fs.theta' * rT)
        rhopre = frT - fs.theta * betapre
        FirstStage(k, fs.h, fs.H, fs.D, ycoefs[o], fs.qcoef, fs.solver, fs.null, fs.theta, fs.keep,
                   fs.GXinv, fs.Ginv, beta, rho, betapre, rhopre)
    end
end

"""
Residuals `y - fitted` for every observation, where the fit uses `h` pre-trend dummies
(`h = 0` for the imputation regression). For a treated observation with `h = 0` this is the
estimated treatment effect. Blocks without an untreated observation get `NaN`.
"""
function residuals(p::Panel, fs::FirstStage, beta::Vector{Float64}, rho::Vector{Float64}, h::Int)
    res = Vector{Float64}(undef, length(p))
    chunks = unit_chunks(p.uptr)
    if length(chunks) == 1
        residuals!(res, p, fs, beta, rho, h, chunks[1])
    else
        Threads.@threads for c in eachindex(chunks)
            residuals!(res, p, fs, beta, rho, h, chunks[c])
        end
    end
    return res
end

function residuals!(res::Vector{Float64}, p::Panel, fs::FirstStage, beta::Vector{Float64},
                    rho::Vector{Float64}, h::Int, units::UnitRange{Int})
    k = fs.k; nb = nbasis(p); NZ = nnzrow(p)
    X = p.X; y = p.y; w = p.w; K = p.K; uptr = p.uptr; zcol = p.zcol
    s = zeros(nb); coef = zeros(nb)
    @inbounds for u in units
        obs = uptr[u]:uptr[u+1]-1
        if !hasuntreated(fs, u)
            for j in obs
                res[j] = NaN
            end
            continue
        end
        # The block's coefficients: those for the outcome net of the fixed effects and controls.
        fill!(s, 0.0)
        for j in obs
            K[j] < 0 || continue
            z = 0.0
            for a in 1:NZ
                z += zvalue(p, a, j) * rho[zcol[a, j]]
            end
            z *= w[j]
            for l in 1:nb
                s[l] += z * basisvalue(p, l, j)
            end
        end
        for l in 1:nb
            t = fs.ycoef[l, u]
            for l2 in 1:nb
                t -= fs.H[l, l2, u] * s[l2]
            end
            for c in 1:k+h
                t -= fs.qcoef[l, c, u] * beta[c]
            end
            coef[l] = t
        end
        for j in obs
            f = 0.0
            for l in 1:nb
                f += basisvalue(p, l, j) * coef[l]
            end
            for a in 1:NZ
                f += zvalue(p, a, j) * rho[zcol[a, j]]
            end
            for c in 1:k
                f += X[c, j] * beta[c]
            end
            lead = -Int(K[j])
            1 <= lead <= h && (f += beta[k+lead])
            res[j] = y[j] - f
        end
    end
    return res
end

# Untreated observations flagged in `keep` (all of them if `keep` is nothing).
@inline insample(K::Vector{Int32}, keep::Union{Nothing,Vector{Bool}}, j::Int) =
    @inbounds(K[j]) < 0 && (keep === nothing || @inbounds(keep[j]))

# Connected components of the graph that joins a level of one effect to a level of the other
# when an observation of the sample has both.
function components(K::Vector{Int32}, fa::FixedEffect, fb::FixedEffect, keep::Union{Nothing,Vector{Bool}})
    na = fa.nlevels
    link = collect(Int32(1):Int32(na + fb.nlevels))
    seen = falses(na + fb.nlevels)
    @inbounds for j in eachindex(K)
        insample(K, keep, j) || continue
        a = fa.code[j]; b = Int32(na) + fb.code[j]
        seen[a] = true; seen[b] = true
        unite!(link, a, b)
    end
    return count(x -> seen[x] && findroot(link, Int32(x)) == x, 1:length(link))
end

# Levels of an effect within which slope variable `l` does not vary, so that its slope there
# costs no degree of freedom. The variable is judged on the scale of its own spread: in the units
# of the table the count, and with it the standard errors, would change with the unit of measurement.
function constant_levels(K::Vector{Int32}, f::FixedEffect, l::Int, keep::Union{Nothing,Vector{Bool}})
    lo = fill(Inf, f.nlevels); hi = fill(-Inf, f.nlevels)
    @inbounds for j in eachindex(K)
        insample(K, keep, j) || continue
        c = f.code[j]; x = f.slopes[l, j]
        lo[c] = min(lo[c], x); hi[c] = max(hi[c], x)
    end
    return count(c -> hi[c] >= lo[c] && hi[c] - lo[c] <= 1e-6, 1:f.nlevels)
end

"""
Sample size, clusters and absorbed degrees of freedom of a regression on the untreated
observations flagged in `keep`, counted as reghdfe 6 counts them (`estimate_dof` in
reghdfe.mata). An effect nested within clusters costs nothing. Of the others, each after the
first has one redundant level (the first too, if some effect is nested), or as many as the
largest number of connected components it forms with an earlier one. A slope costs one degree
of freedom per level in which its variable varies.

The count reads the panel's effects, clusters and periods since treatment and nothing else, so
it is compiled once for every kind of panel, with the fields read before the loops (see
`treated_part!`).
"""
function regression_dof(@nospecialize(p::Panel), keep::Union{Nothing,Vector{Bool}})
    effects = p.effects; K = p.K; clusters = p.cl
    G = length(effects)
    codes = [f.code for f in effects]
    owners = [zeros(Int32, f.nlevels) for f in effects]     # cluster of each level's observations, -1 once they differ
    incl = falses(p.ncl)
    n = 0
    @inbounds for j in eachindex(K)
        insample(K, keep, j) || continue
        n += 1
        cl = clusters[j]
        incl[cl] = true
        for g in 1:G
            owner = owners[g]; c = codes[g][j]
            owner[c] = owner[c] == 0 || owner[c] == cl ? cl : Int32(-1)
        end
    end
    levels = [count(!=(0), owner) for owner in owners]
    nested = [!any(==(Int32(-1)), owner) for owner in owners]
    free = findall(!, nested)
    redundant = [nested[g] ? levels[g] : 0 for g in 1:G]
    for (pos, g) in enumerate(free)
        (pos > 1 || any(nested)) && (redundant[g] = 1)
    end
    for a in eachindex(free), b in a+1:length(free)
        redundant[free[b]] = max(redundant[free[b]], components(K, effects[free[a]], effects[free[b]], keep))
    end
    absorbed = sum(levels) - sum(redundant)
    for (g, f) in enumerate(effects), l in 1:nslopes(f)
        absorbed += levels[g] - constant_levels(K, f, l, keep)
    end
    return (; n, nclusters = count(incl), absorbed)
end

# reghdfe drops observations that are alone in a level of some fixed effect, repeating until
# none remain. Returns the untreated observations that stay, or nothing if all of them do, which
# is the usual case and takes one pass to see.
function nonsingletons(@nospecialize(p::Panel))
    n = length(p); K = p.K
    codes = [f.code for f in p.effects]
    counts = [zeros(Int, f.nlevels) for f in p.effects]
    @inbounds for j in 1:n
        K[j] < 0 || continue
        for g in eachindex(codes)
            counts[g][codes[g][j]] += 1
        end
    end
    any(count -> any(==(1), count), counts) || return nothing
    keep = [K[j] < 0 for j in 1:n]
    while true
        dropped = false
        for (g, f) in enumerate(p.effects)
            count = counts[g]
            fill!(count, 0)
            @inbounds for j in 1:n
                keep[j] && (count[f.code[j]] += 1)
            end
            @inbounds for j in 1:n
                if keep[j] && count[f.code[j]] == 1
                    keep[j] = false
                    dropped = true
                end
            end
        end
        dropped || break
    end
    return keep
end

# Small-sample factor that reghdfe applies to a cluster-robust variance.
function dof_adjustment(d, rank::Int)
    return (d.n - 1) / (d.n - rank - d.absorbed) * d.nclusters / (d.nclusters - 1)
end
