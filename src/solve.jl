# The system in the fixed effects that are not absorbed. With Z their columns and M the
# projection off the blocks, it is A = Z'MZ, with a row and a column for each of their P levels
# and slopes. It is solved in one of three ways:
#
#   - as one dense matrix, when P is small (with unit and period effects P is the number of
#     periods);
#   - as one dense matrix for each connected set of columns. Two columns are connected when
#     some block has observations in both. With unit and state-by-period effects, units that
#     stay in their state connect only the periods of that state, so A falls apart into one
#     small matrix per state however many states there are;
#   - by conjugate gradients, when a connected set is too large for a dense matrix, as with a
#     firm effect next to unit and period effects. A is then never formed: the iteration needs
#     only products A x, and each takes one pass over the data.
#
# Each way gives a generalised inverse to solve with and vectors of the null space of A, against
# which `imputable` checks the treated observations.

const SOLVER = Ref(:auto)               # :dense, :components or :iterative force one way, for tests
const DENSE_COLUMNS = 300               # up to here, one dense matrix
const COMPONENT_COLUMNS = 1_000         # a connected set this large is always solved directly
const COMPONENT_CELLS = 150_000_000     # most cells the matrices of all connected sets may hold
const APPLY_CELLS = 1 << 27             # most cells of working memory for the threads of a product
const BATCH_CELLS = 1 << 24             # most cells of right-hand sides iterated on together
const NPROBES = 3                       # random null vectors when the null space is not listed
const PROBE_TOL = 1e-11                 # tolerance of the iteration that finds them,
const PROBE_ACCEPT = 1e-10              # and what is accepted of it if rounding stops it short
const ITERATIONS = Ref(0)               # passes over the data made by the last iterative solve

usedense(P::Int) = P == 0 || SOLVER[] === :dense || (SOLVER[] === :auto && P <= DENSE_COLUMNS)

"""
    solve(solver, p, B)

Rows `x` with `x A = b` for each row `b` of `B` (one row per right-hand side, one column per
fixed-effect column). A is singular, and any solution serves: what is computed from them does not
depend on the choice as long as `b` lies in the row space of A, which holds for every system
set up here.
"""
solve(s::DenseInverse, ::Panel, B::Matrix{Float64}) = solve(s.factor, B)

function solve(s::ComponentInverse, ::Panel, B::Matrix{Float64})
    X = B .* s.single'
    for (cols, factor) in zip(s.cols, s.factors)
        X[:, cols] = solve(factor, view(B, :, cols))
    end
    return X
end

solve(s::Iterative, p::Panel, B::Matrix{Float64}) =
    pcg(s, p, B, fill(s.tol, size(B, 1)), fill(s.tol, size(B, 1)), zeros(size(B, 1)))

# The same for the right-hand sides of further outcomes, whose sums of squares are `ysq`. The
# iteration judges a right-hand side that is rounding error as it does in `reduced_system`.
outcome_solve(s, p::Panel, RT::Matrix{Float64}, ::Vector{Float64}) = solve(s, p, RT)
outcome_solve(s::Iterative, p::Panel, RT::Matrix{Float64}, ysq::Vector{Float64}) =
    pcg(s, p, RT, fill(s.tol, size(RT, 1)), fill(s.tol, size(RT, 1)), 1e-24 * nnzrow(p) .* ysq)

# Whether the diagonal of A has vanished in a column, relative to its size before the blocks
# were eliminated. Such a column is constant within every block, or has no observation.
alive(diag::Float64, raw::Float64) = diag > 1e-9 * raw

"""
The generalised inverse of A, `theta = A⁻ STQ`, `A⁻ rT` and vectors of the null space of A
(none if `nullspace` is false). The dense inverse lists a basis of the null space; the other
two give `NPROBES` random vectors of it: a treated observation whose row is not orthogonal to
the null space is orthogonal to a random vector of it only by coincidence, and to three of them
to within the threshold of `imputable` with negligible probability.
"""
function reduced_system(p::Panel, m::Moments, allobs::Bool, tol::Float64, maxit::Int; nullspace::Bool = true)
    P = p.P; q = size(m.STQ, 2)
    if usedense(P)
        factor, null = fixed_effect_factor(m.STT, m.raw)
        solver = DenseInverse(factor)
        X = solve(solver, p, permutedims(hcat(m.STQ, m.rT)))
        return solver, permutedims(X[1:q, :]), X[q+1, :], null
    end
    rng = Xoshiro(P)                        # the same vectors from one call to the next
    if SOLVER[] !== :iterative
        cols, set, loc = column_sets(p, m.H, allobs)
        largest = maximum(length, cols; init = 1)
        cells = sum(c -> length(c)^2, cols; init = 0)
        # A larger set is still solved directly when the data are long enough: factorising m
        # columns takes about as long as iterating over m^3 / 20,000 rows.
        direct = cells <= COMPONENT_CELLS && (largest <= COMPONENT_COLUMNS || largest^3 <= 20_000 * length(p))
        if direct || SOLVER[] === :components
            solver, null = component_inverse(p, m, allobs, cols, set, loc, rng)
            X = solve(solver, p, permutedims(hcat(m.STQ, m.rT)))
            return solver, permutedims(X[1:q, :]), X[q+1, :], null
        end
    end
    solver = Iterative(m.H, allobs, [alive(m.diag[c], m.raw[c]) ? 1 / m.diag[c] : 0.0 for c in 1:P], tol, maxit)
    G = nullspace ? randn(rng, NPROBES, P) : zeros(0, P)
    B = vcat(permutedims(m.STQ), m.rT', apply(solver, p, G))
    # A right-hand side that is rounding error, such as that of a control that does not vary
    # within blocks, cannot be solved to a tolerance relative to itself. Its size is judged
    # against the largest it could be: the number of non-zero columns per observation times
    # the sum of squares of the variable.
    floor = vcat(1e-24 * nnzrow(p) .* m.scale, 1e-24 * nnzrow(p) * m.ysq, zeros(size(G, 1)))
    # The null vectors decide which treated observations can be imputed, to a fixed threshold,
    # so they are found to a fixed tolerance whatever `tol` is.
    X = pcg(solver, p, B, vcat(fill(tol, q + 1), fill(min(tol, PROBE_TOL), size(G, 1))),
            vcat(fill(tol, q + 1), fill(PROBE_ACCEPT, size(G, 1))), floor)
    return solver, permutedims(X[1:q, :]), X[q+1, :], permutedims(G .- @view X[q+2:end, :])
end

# Connected sets of columns: `cols` lists the columns of each set of more than one, and for a
# column in such a set `set` is the set and `loc` the column's place in it.
function column_sets(p::Panel, H::Array{Float64,3}, allobs::Bool)
    P = p.P; NZ = nnzrow(p); K = p.K; zcol = p.zcol
    link = collect(Int32(1):Int32(P))
    @inbounds for u in 1:nblocks(p)
        H[1, 1, u] == 0 && continue
        first = Int32(0)
        for j in p.uptr[u]:p.uptr[u+1]-1
            (allobs || K[j] < 0) || continue
            for a in 1:NZ
                col = zcol[a, j]
                first == 0 ? (first = col) : unite!(link, first, col)
            end
        end
    end
    count = zeros(Int32, P)
    @inbounds for c in 1:P
        count[findroot(link, Int32(c))] += Int32(1)
    end
    cols = Vector{Int32}[]
    set = zeros(Int32, P); loc = zeros(Int32, P)
    @inbounds for c in 1:P
        r = findroot(link, Int32(c))
        count[r] > 1 || continue
        if set[r] == 0
            push!(cols, sizehint!(Int32[], count[r]))
            set[r] = length(cols)
        end
        set[c] = set[r]
        push!(cols[set[c]], c)
        loc[c] = length(cols[set[c]])
    end
    return cols, set, loc
end

# Cross-products of the columns of each connected set off the diagonal, with the blocks
# eliminated, as `accumulate!` forms them for the whole system. A pair's contributions may sit
# in either triangle.
function set_products!(S::Vector{Matrix{Float64}}, p::Panel, H::Array{Float64,3}, allobs::Bool,
                       units::UnitRange{Int}, set::Vector{Int32}, loc::Vector{Int32})
    nb = nbasis(p); NZ = nnzrow(p)
    w = p.w; K = p.K; uptr = p.uptr; zcol = p.zcol
    B = zeros(nb, p.P); hb = zeros(nb)
    stamp = zeros(Int, p.P); touched = Int32[]
    @inbounds for u in units
        H[1, 1, u] == 0 && continue
        empty!(touched)
        for j in uptr[u]:uptr[u+1]-1
            (allobs || K[j] < 0) || continue
            wj = w[j]
            for a in 1:NZ
                col = zcol[a, j]
                set[col] == 0 && continue
                M = S[set[col]]
                wv = wj * zvalue(p, a, j)
                for a2 in 1:a-1
                    M[loc[zcol[a2, j]], loc[col]] += wv * zvalue(p, a2, j)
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
        end
        isempty(touched) && continue
        M = S[set[touched[1]]]
        for ia in eachindex(touched)
            ca = touched[ia]
            for l in 1:nb
                t = 0.0
                for l2 in 1:nb
                    t += H[l, l2, u] * B[l2, ca]
                end
                hb[l] = t
            end
            for ib in 1:ia-1
                cb = touched[ib]
                d = 0.0
                for l in 1:nb
                    d += B[l, cb] * hb[l]
                end
                M[loc[cb], loc[ca]] -= d
            end
        end
    end
    return S
end

function component_inverse(p::Panel, m::Moments, allobs::Bool, cols::Vector{Vector{Int32}},
                           set::Vector{Int32}, loc::Vector{Int32}, rng)
    P = p.P
    cells = sum(c -> length(c)^2, cols; init = 0)
    chunks = unit_chunks(p.uptr, min(default_chunks(p.uptr), max(1, 50_000_000 ÷ max(cells, 1))))
    parts = [[zeros(length(c), length(c)) for c in cols] for _ in chunks]
    if length(chunks) == 1
        set_products!(parts[1], p, m.H, allobs, chunks[1], set, loc)
    else
        Threads.@threads for c in eachindex(chunks)
            set_products!(parts[c], p, m.H, allobs, chunks[c], set, loc)
        end
    end
    single = zeros(P); null = zeros(P, NPROBES); found = false
    @inbounds for c in 1:P
        set[c] == 0 || continue
        if alive(m.diag[c], m.raw[c])
            single[c] = 1 / m.diag[c]
        else
            null[c, :] = randn(rng, NPROBES); found = true
        end
    end
    factors = Vector{Factor}(undef, length(cols))
    for (s, c) in enumerate(cols)
        A = parts[1][s]
        for part in @view parts[2:end]
            A .+= part[s]
        end
        A = A + A'
        @inbounds for (a, col) in enumerate(c)
            A[a, a] = m.diag[col]
        end
        factors[s], vectors = fixed_effect_factor(A, m.raw[c])
        if size(vectors, 2) > 0
            null[c, :] = vectors * randn(rng, size(vectors, 2), NPROBES); found = true
        end
    end
    return ComponentInverse(cols, factors, single), found ? null : zeros(P, 0)
end

# Working memory of the products A x: each thread adds into a matrix of its own.
struct Workspace
    chunks::Vector{UnitRange{Int}}
    Y::Vector{Matrix{Float64}}      # for every chunk but the first, which writes to the result
    V::Vector{Matrix{Float64}}      # a block's rows of Z x; the last column is a spare
    sv::Vector{Matrix{Float64}}
    cf::Vector{Matrix{Float64}}
end

function Workspace(p::Panel, m::Int)
    chunks = unit_chunks(p.uptr, clamp(APPLY_CELLS ÷ max(m * p.P, 1), 1, default_chunks(p.uptr)))
    longest = 0
    @inbounds for u in 1:nblocks(p)
        longest = max(longest, p.uptr[u+1] - p.uptr[u])
    end
    held = min(longest, 4096) + 1
    nb = nbasis(p)
    return Workspace(chunks, [zeros(m, p.P) for _ in 2:length(chunks)], [zeros(m, held) for _ in chunks],
                     [zeros(m, nb) for _ in chunks], [zeros(m, nb) for _ in chunks])
end

# Column `slot` of V becomes z_j' X: the fixed effects of observation j under each row of X.
@inline function rowvalues!(V::Matrix{Float64}, slot::Int, X::Matrix{Float64}, p::Panel, j::Int)
    @inbounds begin
        col = p.zcol[1, j]; v = zvalue(p, 1, j)
        @simd for c in axes(X, 1)
            V[c, slot] = v * X[c, col]
        end
        for a in 2:nnzrow(p)
            col = p.zcol[a, j]; v = zvalue(p, a, j)
            @simd for c in axes(X, 1)
                V[c, slot] += v * X[c, col]
            end
        end
    end
    return nothing
end

# Add X A to Y over the blocks in `units`, a row of X at a time and all rows in one pass: the
# observations' values Z x, less what the block's basis explains of them, summed by column.
function apply_blocks!(Y::Matrix{Float64}, X::Matrix{Float64}, s::Iterative, p::Panel,
                       units::UnitRange{Int}, V::Matrix{Float64}, sv::Matrix{Float64}, cf::Matrix{Float64})
    m = size(X, 1); nb = nbasis(p); NZ = nnzrow(p); held = size(V, 2) - 1
    H = s.H; allobs = s.allobs
    w = p.w; K = p.K; uptr = p.uptr; zcol = p.zcol
    @inbounds for u in units
        H[1, 1, u] == 0 && continue
        fill!(sv, 0.0)
        nj = 0
        for j in uptr[u]:uptr[u+1]-1
            (allobs || K[j] < 0) || continue
            nj += 1
            slot = min(nj, held + 1)
            rowvalues!(V, slot, X, p, j)
            for l in 1:nb
                a = w[j] * basisvalue(p, l, j)
                @simd for c in 1:m
                    sv[c, l] += a * V[c, slot]
                end
            end
        end
        fill!(cf, 0.0)
        for l in 1:nb, l2 in 1:nb
            h = H[l, l2, u]
            @simd for c in 1:m
                cf[c, l] += h * sv[c, l2]
            end
        end
        nj = 0
        for j in uptr[u]:uptr[u+1]-1
            (allobs || K[j] < 0) || continue
            nj += 1
            slot = min(nj, held + 1)
            slot > held && rowvalues!(V, slot, X, p, j)     # a block too long to hold: computed again
            for l in 1:nb
                a = basisvalue(p, l, j)
                @simd for c in 1:m
                    V[c, slot] -= a * cf[c, l]
                end
            end
            for a in 1:NZ
                col = zcol[a, j]; v = w[j] * zvalue(p, a, j)
                @simd for c in 1:m
                    Y[c, col] += v * V[c, slot]
                end
            end
        end
    end
    return nothing
end

function apply!(Y::Matrix{Float64}, X::Matrix{Float64}, s::Iterative, p::Panel, ws::Workspace)
    chunks = ws.chunks
    if length(chunks) == 1
        fill!(Y, 0.0)
        apply_blocks!(Y, X, s, p, chunks[1], ws.V[1], ws.sv[1], ws.cf[1])
    else
        Threads.@threads for c in eachindex(chunks)
            target = c == 1 ? Y : ws.Y[c-1]
            fill!(target, 0.0)
            apply_blocks!(target, X, s, p, chunks[c], ws.V[c], ws.sv[c], ws.cf[c])
        end
        for part in ws.Y
            Y .+= part
        end
    end
    return Y
end

apply(s::Iterative, p::Panel, X::Matrix{Float64}) =
    isempty(X) ? zeros(size(X)) : apply!(Matrix{Float64}(undef, size(X)), X, s, p, Workspace(p, size(X, 1)))

# Conjugate gradients, preconditioned by the diagonal of A, for every row of B at once: each
# row has its own step lengths, and all rows share the pass over the data that a product takes.
# A row stops when its residual, in the norm of the preconditioner, has fallen to the row's
# tolerance times that of its right-hand side, or to the row's `floor`.
#
# Rounding error sets a limit to how far a residual can fall, and an iteration pushed to that
# limit does not settle there: it loses its way and the residual climbs again. A row whose
# `accept` is looser than its tolerance is therefore allowed to stop short. The best solution it
# has met within `accept` is kept, and returned if the row then gets worse or stops improving.
function pcg(s::Iterative, p::Panel, B::Matrix{Float64}, tol::Vector{Float64}, accept::Vector{Float64},
             floor::Vector{Float64})
    m, P = size(B)
    X = zeros(m, P)
    ITERATIONS[] = 0
    batch = clamp(BATCH_CELLS ÷ max(P, 1), 1, max(m, 1))
    for lo in 1:batch:m
        rows = lo:min(lo + batch - 1, m)
        if length(rows) == m
            pcg!(X, copy(B), s, p, tol, accept, floor)
        else
            part = zeros(length(rows), P)
            pcg!(part, B[rows, :], s, p, tol[rows], accept[rows], floor[rows])
            X[rows, :] = part
        end
    end
    return X
end

const PATIENCE = 1_000                  # passes without a new smallest residual before a row is given up
const SETTLED = 25                      # the same for a row that is already within `accept`

function pcg!(X::Matrix{Float64}, R::Matrix{Float64}, s::Iterative, p::Panel, tol::Vector{Float64},
              accept::Vector{Float64}, floor::Vector{Float64})
    m, P = size(R); dinv = s.dinv
    D = similar(R); AD = similar(R)
    rz = zeros(m); next = zeros(m); dAd = zeros(m); alpha = zeros(m); beta = zeros(m)
    @inbounds for col in 1:P
        d = dinv[col]
        @simd for c in 1:m
            D[c, col] = d * R[c, col]
            rz[c] += d * R[c, col]^2
        end
    end
    start = copy(rz)
    goal = max.(tol .^ 2 .* start, floor)
    enough = max.(goal, accept .^ 2 .* start)
    active = rz .> goal
    low = copy(rz); lowpass = zeros(Int, m)     # each row's smallest residual so far, and when it was met
    slot = zeros(Int, m)                        # rows that may stop short, and where their best solution is kept
    slack = findall(c -> active[c] && enough[c] > goal[c], 1:m)
    slot[slack] = 1:length(slack)
    best = zeros(length(slack), P); kept = fill(Inf, m)
    ws = Workspace(p, m)
    it = 0
    while any(active) && it < s.maxit
        it += 1
        apply!(AD, D, s, p, ws)
        fill!(dAd, 0.0)
        @inbounds for col in 1:P
            @simd for c in 1:m
                dAd[c] += D[c, col] * AD[c, col]
            end
        end
        @inbounds for c in 1:m
            active[c] &= dAd[c] > 0             # a direction along which A vanishes leads nowhere
            alpha[c] = active[c] ? rz[c] / dAd[c] : 0.0
        end
        fill!(next, 0.0)
        @inbounds for col in 1:P
            d = dinv[col]
            @simd for c in 1:m
                X[c, col] += alpha[c] * D[c, col]
                r = R[c, col] - alpha[c] * AD[c, col]
                R[c, col] = r
                next[c] += d * r^2
            end
        end
        @inbounds for c in 1:m
            active[c] || continue
            beta[c] = next[c] / rz[c]
            rz[c] = next[c]
            active[c] = rz[c] > goal[c]
            if rz[c] < low[c]
                low[c] = rz[c]; lowpass[c] = it
                if active[c] && slot[c] > 0 && rz[c] <= enough[c]
                    kept[c] = rz[c]
                    for col in 1:P
                        best[slot[c], col] = X[c, col]
                    end
                end
            elseif it - lowpass[c] > (kept[c] < Inf ? SETTLED : PATIENCE) || rz[c] > 100 * kept[c]
                active[c] = false
            end
        end
        @inbounds for col in 1:P
            d = dinv[col]
            @simd for c in 1:m
                D[c, col] = active[c] ? d * R[c, col] + beta[c] * D[c, col] : 0.0
            end
        end
    end
    ITERATIONS[] += it
    @inbounds for c in slack
        rz[c] > goal[c] && kept[c] < Inf || continue
        rz[c] = kept[c]
        for col in 1:P
            X[c, col] = best[slot[c], col]
        end
    end
    short = [c for c in 1:m if rz[c] > enough[c]]
    if !isempty(short)
        reached = maximum(c -> sqrt(low[c] / start[c]), short)
        error("the iteration for the fixed effects ", any(active) ? "did not converge in $it passes" :
              "stopped improving after $it passes", "; the relative residual reached ", round(reached; sigdigits = 2),
              ". Raise `tol` (now $(s.tol))", any(active) ? " or `maxit` (now $(s.maxit))." : ".")
    end
    return X
end
