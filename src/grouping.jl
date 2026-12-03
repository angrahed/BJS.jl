# Integer codes for the distinct values of a column.

"""
    group(col, sel) -> (codes, ngroups)

Number the distinct values of `col` among the rows where `sel` is true, in order of first
appearance. `codes[r]` is 0 for rows that are not selected.
"""
function group(col::AbstractVector, sel::Vector{Bool})
    V = nonmissingtype(eltype(col))
    if V <: Real && !(Missing <: eltype(col) && anymissing(col, sel))
        return V <: Integer ? group_int(col, sel) : group_real(col, sel)
    end
    return group_hash(col, sel)
end

function anymissing(col, sel)
    @inbounds for r in eachindex(col, sel)
        sel[r] && ismissing(col[r]) && return true
    end
    return false
end

# A lookup table is faster than hashing when the values span a narrow range.
tablefits(span, n) = 0 < span <= max(4n, 65_536)

function group_int(col, sel)
    lo = typemax(Int); hi = typemin(Int); n = 0
    @inbounds for r in eachindex(col, sel)
        sel[r] || continue
        v = Int(col[r])
        lo = min(lo, v); hi = max(hi, v); n += 1
    end
    n == 0 && return zeros(Int32, length(col)), 0
    span = hi - lo + 1                       # overflows to a non-positive number for extreme ids
    tablefits(span, n) && hi - lo >= 0 && return group_table(col, sel, lo, span)
    return group_hash(col, sel)
end

function group_real(col, sel)
    lo = Inf; hi = -Inf; n = 0; whole = true
    @inbounds for r in eachindex(col, sel)
        sel[r] || continue
        v = Float64(col[r])
        whole &= isinteger(v)
        lo = min(lo, v); hi = max(hi, v); n += 1
    end
    n == 0 && return zeros(Int32, length(col)), 0
    if whole && abs(lo) < 2.0^52 && abs(hi) < 2.0^52 && tablefits(hi - lo + 1, n)
        return group_table(col, sel, Int(lo), Int(hi - lo + 1))
    end
    return group_hash(col, sel)
end

function group_table(col, sel, lo::Int, span::Int)
    codes = zeros(Int32, length(col))
    table = zeros(Int32, span)
    ng = Int32(0)
    @inbounds for r in eachindex(col, sel)
        sel[r] || continue
        slot = Int(col[r]) - lo + 1
        c = table[slot]
        if c == 0
            ng += Int32(1)
            table[slot] = c = ng
        end
        codes[r] = c
    end
    return codes, Int(ng)
end

function group_hash(col, sel)
    codes = zeros(Int32, length(col))
    seen = Dict{eltype(col),Int32}()
    @inbounds for r in eachindex(col, sel)
        sel[r] || continue
        codes[r] = get!(() -> Int32(length(seen) + 1), seen, col[r])
    end
    return codes, length(seen)
end

"Codes for the pairs `(c1[r], c2[r])`; a row is selected when both codes are non-zero."
function combine(c1::Vector{Int32}, c2::Vector{Int32}, n2::Int)
    key = Vector{Int}(undef, length(c1))
    sel = Vector{Bool}(undef, length(c1))
    @inbounds for r in eachindex(c1, c2)
        sel[r] = c1[r] != 0 && c2[r] != 0
        key[r] = (Int(c1[r]) - 1) * n2 + c2[r]
    end
    return group_int(key, sel)
end

# Disjoint sets over 1:n, used for the connected components that two fixed effects form.
@inline function findroot(link::Vector{Int32}, a::Int32)
    @inbounds while link[a] != a
        link[a] = link[link[a]]
        a = link[a]
    end
    return a
end

@inline function unite!(link::Vector{Int32}, a::Int32, b::Int32)
    ra = findroot(link, a); rb = findroot(link, b)
    ra == rb || @inbounds(link[max(ra, rb)] = min(ra, rb))
    return nothing
end

"Split blocks into at most `nchunks` contiguous ranges holding similar numbers of observations."
function unit_chunks(uptr::Vector{Int}, nchunks::Int = default_chunks(uptr))
    N = length(uptr) - 1
    n = uptr[end] - 1
    nchunks = clamp(nchunks, 1, max(N, 1))
    chunks = UnitRange{Int}[]
    first = 1
    for c in 1:nchunks
        first > N && break
        target = c == nchunks ? n + 1 : 1 + (n * c) ÷ nchunks
        last = searchsortedlast(uptr, target) - 1
        last = clamp(last, first, N)
        c == nchunks && (last = N)
        push!(chunks, first:last)
        first = last + 1
    end
    return chunks
end

# Number of chunks of blocks processed in parallel; 0 picks one per thread for large samples.
const NCHUNKS = Ref(0)

default_chunks(uptr) = NCHUNKS[] > 0 ? NCHUNKS[] : min(Threads.nthreads(), max(1, (uptr[end] - 1) ÷ 20_000))
