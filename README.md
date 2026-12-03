<p align="center">
  <img src="docs/src/assets/logo.svg" width="150" alt="BJS.jl logo: a panel of units and periods in which treatment starts at staggered dates">
</p>

# BJS.jl

The imputation estimator of Borusyak, Jaravel and Spiess (2024) for
difference-in-differences with staggered adoption, in Julia. `did_imputation`
follows the Stata command of the same name option for option and returns the
same numbers: the test suite checks 55 specifications against Stata's output to
seven digits. On the benchmarks below it runs between 230 and 6,000 times
faster than Stata.

The estimator fits a model of untreated outcomes (unit and period effects by
default) on untreated observations only, extrapolates it to treated
observations, and averages the differences between their outcomes and the
imputed values. Because no treated observation enters the fit, the estimates
stay unbiased when effects differ across units and over time. A two-way
fixed-effect regression can then give some treated observations negative
weights.

## Installation

The package is not registered. With a clone of the repository:

```julia
pkg> dev path/to/BJS.jl
```

It needs Julia 1.10 or later; the tests pass on 1.10 and 1.12.

## Quick start

`table` is any Tables.jl table, such as a `DataFrame` or a `NamedTuple` of
vectors. The four columns are the outcome, the unit, the period, and the
period in which the unit is first treated, missing for units never treated.
Periods are numbers or dates.

```julia
using BJS, Random

rng = Xoshiro(1)
N, T = 500, 12
i = repeat(1:N; inner = T)                      # unit
t = repeat(1:T; outer = N)                      # period
start = [rand(rng) < 0.2 ? missing : rand(rng, 5:10) for _ in 1:N]
ei = repeat(start; inner = T)                   # period of first treatment
k = coalesce.(t .- ei, -1)                      # periods since treatment
y = 0.01 .* i .+ 0.1 .* t .+ (k .>= 0) .* (1 .+ 0.2 .* k) .+ randn(rng, N * T)
panel = (; y, i, t, ei)

did_imputation(panel, :y, :i, :t, :ei)          # average effect on the treated
m = did_imputation(panel, :y, :i, :t, :ei; horizons = 0:4, pretrends = 3)
```

```
Imputation estimator (Borusyak, Jaravel and Spiess)
Outcome: y
Observations: 5620 (3792 untreated)
─────────────────────────────────────────────────────────────────────
             Coef.  Std. Error      z  Pr(>|z|)  Lower 95%  Upper 95%
─────────────────────────────────────────────────────────────────────
tau0   1.03057       0.0596535  17.28    <1e-66   0.913656  1.14749
tau1   1.2791        0.0648881  19.71    <1e-85   1.15192   1.40628
tau2   1.3936        0.0686027  20.31    <1e-91   1.25915   1.52806
tau3   1.52874       0.0797014  19.18    <1e-81   1.37252   1.68495
tau4   1.75577       0.0950773  18.47    <1e-75   1.56942   1.94212
pre1  -0.0134008     0.0782266  -0.17    0.8640  -0.166722  0.139921
pre2  -0.0967862     0.071545   -1.35    0.1761  -0.237012  0.0434395
pre3  -0.000481622   0.0656233  -0.01    0.9941  -0.129101  0.128138
─────────────────────────────────────────────────────────────────────
Pre-trend test: F(3, 499) = 0.884, p = 0.4490
```

The result supports `coef`, `vcov`, `stderror`, `confint`, `coeftable`,
`coefnames` and `nobs`. Its fields hold the rest of what Stata leaves in `e()`:
`Nt` and `Nc` (treated observations behind each estimand, untreated
observations), `pre_F`, `pre_p` and `pre_df`, `droplist`, `esample` and
`cannot_impute`. `?did_imputation` documents every keyword.

## From Stata to Julia

| Stata | BJS.jl |
|---|---|
| `did_imputation Y i t Ei` | `did_imputation(df, :Y, :i, :t, :Ei)` |
| `horizons(0/5)`, `allhorizons`, `hbalance` | `horizons = 0:5`, `allhorizons = true`, `hbalance = true` |
| `pretrends(3)` | `pretrends = 3` |
| `wtr(w1 w2)`, `sum` | `wtr = [:w1, :w2]`, `sum = true` |
| `hetby(g)`, `project(z)` | `hetby = :g`, `project = :z` |
| `fe(i state#t)`, `fe(.)` | `fe = (:i, "state#t")`, `fe = ()` |
| `controls(x)`, `unitcontrols(t)`, `timecontrols(z)` | `controls = :x`, `unitcontrols = :t`, `timecontrols = :z` |
| `[aw=w]` | `weights = :w` |
| `cluster(state)`, `avgeffectsby(K)`, `leaveout` | `cluster = :state`, `avgeffectsby = :K`, `leaveout = true` |
| `autosample`, `minn(0)`, `shift(2)`, `delta(2)`, `alpha(0.1)` | `autosample = true`, `minn = 0`, `shift = 2`, `delta = 2`, `alpha = 0.1` |
| `nose` | `se = false` |
| `saveestimates(v)`, `saveweights`, `saveresid(v)` | `saveestimates = true`, `saveweights = true`, `saveresid = true`; see the fields `effects`, `imputed`, `weights`, `residuals` |
| `loadweights(...)` | several outcomes in one call |
| `if`, `in` | filter the table first |
| `event_plot`, `lincom` | `eventstudy`, `chart` or `plot`, `lincom` |

Periods can be `Date`s (or `DateTime`s) in both columns. They are counted in
months when every date is the first of its month and in days otherwise, and
the length of a period is the smallest gap between two periods of the data
unless `delta` gives it: `delta = Quarter(1)`, `delta = Day(7)`.

## Several outcomes

A vector of outcomes estimates the same specification for each and returns the
results in the order given:

```julia
panel = merge(panel, (; y2 = y .+ randn(rng, N * T)))
ms = did_imputation(panel, [:y, :y2], :i, :t, :ei; horizons = 0:4, pretrends = 3)
```

Each result equals that of a separate call. Outcomes that are missing in the
same rows share their sample, the fit of the regressors and the weights of the
estimands, so only the outcome's own passes over the data are repeated. Ten
outcomes of the event-study specification benchmarked below take 0.14 seconds
together and 0.28 seconds as ten calls.

## Event-study table, plot and linear combinations

`eventstudy(m)` returns the coefficients by period as a column table, with
pre-trend coefficients at negative periods:

```julia
julia> DataFrame(eventstudy(m))
8×7 DataFrame
 Row │ name    period  group   estimate      se         lower      upper
     │ String  Int64   String  Float64       Float64    Float64    Float64
─────┼───────────────────────────────────────────────────────────────────────
   1 │ pre3        -3          -0.000481622  0.0656233  -0.129101  0.128138
   2 │ pre2        -2          -0.0967862    0.071545   -0.237012  0.0434395
   3 │ pre1        -1          -0.0134008    0.0782266  -0.166722  0.139921
   4 │ tau0         0           1.03057      0.0596535   0.913656  1.14749
   5 │ tau1         1           1.2791       0.0648881   1.15192   1.40628
   6 │ tau2         2           1.3936       0.0686027   1.25915   1.52806
   7 │ tau3         3           1.52874      0.0797014   1.37252   1.68495
   8 │ tau4         4           1.75577      0.0950773   1.56942   1.94212
```

`group` holds the `hetby` group or the `project` regressor. Coefficients that
are not estimated are left out.

Three plotting libraries draw it. With Charts.jl loaded, `chart(m)` gives the
event study as points with confidence intervals, one colour per group, and
takes the scales, themes and titles of any other chart. With Plots.jl loaded,
`plot(m)` does the same. With Makie, plot the table itself:

```julia
using CairoMakie, AlgebraOfGraphics
layers = mapping(:period, :estimate) * visual(Scatter) +
         mapping(:period, :lower, :upper) * visual(Rangebars)
draw(data(eventstudy(m)) * layers)
```

The pre-trend coefficients come from a separate regression on untreated
observations, as in Stata, and test the identifying assumptions; they are not
on the scale of an event study that omits one period (section 4.4 of the
paper).

`lincom` gives a linear combination of coefficients with its standard error,
from the joint covariance matrix:

```julia
lincom(m, "tau4" => 1, "tau0" => -1)            # (estimate = 0.725, se = 0.094, z = 7.74, ...)
lincom(m, ["tau$h" => 1 / 5 for h in 0:4])      # average effect over the first five periods
```

## With Wrangle.jl and Charts.jl

A table that a Wrangle.jl pipeline returns goes straight into
`did_imputation`, whatever its type, and the result goes straight into a
chart:

```julia
using BJS, Wrangle, Charts

panel = sales |> @pipeline begin
    join(reforms, on = :firm, expect = :many_to_one)    # each firm's month of reform
    panel(:firm, :month)
    derive(lsales = log(:sales))
end

m = did_imputation(panel, :lsales, :firm, :month, :reform; horizons = 0:5, pretrends = 3)
chart(m; title = "Sales rose by a third after the reform")
```

`month` and `reform` are `Date`s here, counted as Wrangle.jl's `panel` counts
them. `eventstudy(m)` is itself a table, so it can go through a pipeline or
into `data(...)` for a chart of another design. The three packages export no
name in common. `test/neighbours` runs them together.

## Fixed effects with many levels

The fixed effect with the most levels, usually the unit, is eliminated exactly
and costs nothing extra however many levels it has. The other fixed effects
form a linear system with one unknown per level, which is solved in one of
three ways, chosen automatically:

- as one dense matrix, up to 300 unknowns (unit and period effects have one per
  period);
- as one dense matrix for each part of the system that is independent of the
  rest. `fe = (:i, "state#t")` gives one small part per state when units stay
  in their state, however many states there are;
- by conjugate gradients when the system does not split, as with a firm effect
  next to unit and period effects. `tol` (default `1e-10`) and `maxit` govern
  the iteration.

A panel of 6 million rows with unit, period and 100,000 firm effects, in which
5% of workers change firm each period, takes 6.6 seconds with standard errors
and 3.3 seconds without.

## Differences from Stata

Estimates agree with Stata's. Standard errors are computed by a direct solve
where Stata iterates to a tolerance, so at Stata's default settings they agree
to about seven digits. The remaining differences are deliberate.

- A treated observation whose untreated outcome the model does not identify
  raises an `ImputationError` (its `cannot_impute` field flags the rows), or is
  dropped with `autosample = true`. The check is exact, so it also catches
  cases that Stata lets through: a unit-specific trend fitted on a single
  untreated observation, and fixed effects that every unit and period has data
  for but that are not connected through untreated observations.
- `wtr` values on untreated observations are ignored. In Stata they start the
  iteration for the weights and alter the standard errors.
- Inputs are checked. An event date that varies within a unit is an error, and
  so are infinite values. Rows that repeat a unit and period draw a warning
  when the model has a unit effect.
- A coefficient that is not estimated is `NaN`, with `NaN` in its row and
  column of the covariance matrix, where Stata reports zero: an estimand
  suppressed by `minn` or left empty by `autosample`, and a pre-trend dummy or
  control dropped as collinear. `eventstudy` leaves such coefficients out and
  `lincom` refuses them.
- Periods can be dates. With numbers `delta` defaults to 1; it is not read from
  `xtset`.
- `tol` and `maxit` govern the conjugate-gradient solve described above, not an
  iteration for the weights, which are always solved for directly.
- Per-observation output comes back as fields of the result, aligned with the
  rows of the input table, where Stata creates variables.

## Speed

Seconds for one call, after the first call in a session (which also compiles,
and took 0.4 seconds for the first row).

| Specification | Rows | Stata | BJS.jl | Ratio |
|---|---|---|---|---|
| Average effect on the treated | 570,000 | 4.5 | 0.015 | 289 |
| Event study: 25 horizons, 5 pre-trend coefficients, a control | 570,000 | 173 | 0.027 | 6,378 |
| The same without standard errors | 570,000 | 4.4 | 0.014 | 311 |
| Unit, period and 15,000 firm effects | 180,000 | 11.6 | 0.051 | 227 |
| Unit and 12,000 cell-by-period effects | 180,000 | 6.2 | 0.016 | 397 |

Measured on an Apple M5 with Julia 1.12 on four threads and Stata 19 MP,
`did_imputation` of 22 November 2023 and `reghdfe` 6.13.1, at Stata's default
settings. Stata's time is its fastest run and BJS.jl's the median of repeated
runs. `benchmark/` holds the scripts: `stata_bench.do` and `bench.jl` for the
first three rows, `stata_fe_bench.do` and `fe_bench.jl` for the last two.

## Tests

`test/stata/make_fixtures.do` runs Stata's `did_imputation` on three simulated
panels and writes its estimates and covariance matrices to `test/fixtures`. The suite compares 55 specifications with them, under each of
the three ways of solving for the fixed effects, and checks the estimator
against explicit dummy-variable regressions on small panels.

```julia
pkg> test BJS
```

Charts.jl and Wrangle.jl are not registered, so the tests that run BJS.jl with
them have an environment of their own, which expects the two packages in
`../Charts` and `../Data`:

```sh
julia --project=test/neighbours -e 'import Pkg; Pkg.instantiate()'
julia --project=test/neighbours -t 4 test/neighbours/runtests.jl
```

## Reference

Borusyak, Kirill, Xavier Jaravel and Jann Spiess (2024). "Revisiting Event-Study
Designs: Robust and Efficient Estimation." *Review of Economic Studies* 91(6):
3253–3285.

## Licence

MIT; see `LICENSE`.
