# The event study as a chart of Charts.jl, loaded when both packages are.
module BJSChartsExt

using BJS, Charts

"""
    chart(m::DIDImputation, parts...; level = 1 - m.alpha, title, subtitle, source, size)

The event study of a `did_imputation` result as a Charts.jl chart: the coefficients of
[`eventstudy`](@ref) as points by period since treatment, with their confidence intervals, in
one colour per `hetby` group or `project` regressor. `parts` and the keywords are those of
Charts.jl's `chart`, so scales, themes and annotations attach as to any other chart:

```julia
chart(m, scale(:y; label = "Effect on log sales"); title = "Sales rose after the reform")
```

For another layout, build the chart from the table: `data(eventstudy(m)) * mapping(...)`.
"""
function Charts.chart(m::BJS.DIDImputation, parts::Charts.ChartPart...; level::Real = 1 - m.alpha, kwargs...)
    es = eventstudy(m; level)
    isempty(es.period) && throw(ArgumentError(
        "the result has neither horizons nor pre-trend coefficients to chart; estimate with " *
        "`horizons`, `allhorizons` or `pretrends`"))
    marks = mapping(:period, ymin = :lower, ymax = :upper) * errorbar() + mapping(:period, :estimate) * point()
    if any(!isempty, es.group)
        # Pre-trend coefficients belong to no group: they are estimated once, for the whole sample.
        table = merge(es, (; group = [g == "" ? "pre-trend" : g for g in es.group]))
        layers = data(table) * mapping(color = :group) * marks
    else
        layers = data(es) * marks
    end
    return chart(layers, scale(:x; label = "Periods since treatment"), scale(:y; label = "Effect on $(m.yname)"),
                 parts...; kwargs...)
end

end
