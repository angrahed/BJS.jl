# Read a numeric CSV written by Stata into a NamedTuple of columns; an empty field is missing.
function readcsv(path)
    lines = readlines(path)
    names = Symbol.(split(lines[1], ','))
    n = length(lines) - 1
    cols = [Vector{Union{Missing,Float64}}(undef, n) for _ in names]
    for r in 1:n, (c, field) in enumerate(eachsplit(lines[r+1], ','))
        cols[c][r] = isempty(field) ? missing : parse(Float64, field)
    end
    typed = map(cols) do v                          # whole-number columns as Int, like a data frame would hold them
        whole = all(x -> ismissing(x) || isinteger(x), v)
        any(ismissing, v) ? (whole ? Union{Missing,Int}[ismissing(x) ? missing : Int(x) for x in v] : v) :
                            (whole ? Int.(v) : Float64.(v))
    end
    return NamedTuple{Tuple(names)}(typed)
end
