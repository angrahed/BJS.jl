* Reference results for the BJS.jl test suite, produced by Stata's did_imputation.
* Run from this directory:  stata-mp -b do make_fixtures.do
* Writes ../fixtures/panel_*.csv (data) and ../fixtures/stata_*.csv (results).
* Requires did_imputation, reghdfe and ftools from SSC.
clear all
set type double          // did_imputation otherwise stores effects and weights as floats
local tight "tol(1e-10) maxit(10000)"

cap program drop dumpres
program dumpres
    args spec
    tempname b V Nt
    matrix `b' = e(b)
    cap matrix `V' = e(V)
    local hasV = (_rc==0)
    matrix `Nt' = e(Nt)
    local names : colnames `b'
    local k = colsof(`b')
    forvalues j = 1/`k' {
        local nm : word `j' of `names'
        local se = .
        if (`hasV') local se = sqrt(`V'[`j',`j'])
        file write fh "`spec',b,`nm',," %21.15e (`b'[1,`j']) "," %21.15e (`se') _n
    }
    if (`hasV') {
        forvalues j = 1/`k' {
            forvalues l = 1/`k' {
                local nj : word `j' of `names'
                local nl : word `l' of `names'
                file write fh "`spec',V,`nj',`nl'," %21.15e (`V'[`j',`l']) ",." _n
            }
        }
    }
    local ntnames : colnames `Nt'
    local k = colsof(`Nt')
    forvalues j = 1/`k' {
        local nm : word `j' of `ntnames'
        file write fh "`spec',Nt,`nm',," %21.15e (`Nt'[1,`j']) ",." _n
    }
    foreach s in N Nc pre_F pre_p pre_df {
        if (e(`s') < .) file write fh "`spec',scalar,`s',," %21.15e (e(`s')) ",." _n
    }
    foreach m in droplist autosample_drop autosample_trim {
        foreach nm in `e(`m')' {
            file write fh "`spec',`m',`nm',,1,." _n
        }
    }
end

* ---------------------------------------------------------------- panel 1
* Unbalanced panel with never-treated units: every treated observation can be imputed.
set seed 12345
set obs 1000
gen long i = _n
gen int state = ceil(runiform()*40)
gen int Ei = 6 + floor(runiform()*12)
replace Ei = . if runiform() < 0.2
gen double alpha = rnormal()
expand 20
bysort i: gen int t = _n
gen int K = t - Ei
gen byte D = K>=0 & !mi(K)
gen int g = ceil(runiform()*50)
gen double x1 = rnormal() + 0.1*t + 0.3*alpha
gen double x2 = rnormal() + 0.5*D
gen double x3 = 2*x1
gen double w = 0.5 + runiform()
gen double Y = alpha + 0.05*t + 0.3*sin(t) + 0.5*x1 - 0.2*x2 + cond(D==1, 1 + 0.2*K, 0) + rnormal()
drop if runiform() < 0.05
drop alpha
* Columns for the estimand options: weights on treated observations, groups, projection variables
* and a weight that is constant within units. Drawn last so the columns above keep their values.
sort i t
gen double wt1 = 0.5 + runiform()
gen double wt2 = cond(runiform() < 0.1, 0, runiform())
replace wt2 = . if runiform() < 0.05
gen double wsigned = rnormal()
* Stata starts its weight iteration from the wtr values of untreated observations, and the
* standard errors it then reports depend on them (its saved weights no longer reproduce the
* estimate). The columns are therefore empty or zero there, as they should be in real use.
replace wt1 = . if D == 0
replace wt2 = 0 if D == 0
replace wsigned = 0 if D == 0
gen int het = mod(i, 3)
gen int het2 = mod(state, 4) + 1
replace het2 = . if state == 7
gen double z1 = rnormal() + 0.1*t
gen double z2 = runiform()
gen double z3 = 2*z1
by i: gen double wu = 0.5 + runiform() if _n == 1
by i: replace wu = wu[1]
export delimited using "../fixtures/panel_p1.csv", replace

local a01 "did_imputation Y i t Ei, `tight'"
local a02 "did_imputation Y i t Ei, horizons(0/5) pretrends(3) controls(x1 x2) `tight'"
local a03 "did_imputation Y i t Ei [aw=w], horizons(0/5) pretrends(3) controls(x1) cluster(state) leaveout `tight'"
local a04 "did_imputation Y i t Ei, allhorizons pretrends(5) controls(x1) minn(0) `tight'"
local a05 "did_imputation Y i t Ei, allhorizons minn(80) `tight'"
local a06 "did_imputation Y i t Ei, horizons(0/3) avgeffectsby(K) `tight'"
local a07 "did_imputation Y i t Ei, avgeffectsby(D) leaveout `tight'"
local a08 "did_imputation Y i t Ei, horizons(0/4) pretrends(2) controls(x1) cluster(g) `tight'"
local a09 "did_imputation Y i t Ei, horizons(0/4) shift(2) `tight'"
local a10 "did_imputation Y i t Ei, horizons(0/5) pretrends(2) controls(x1 x3 x2) `tight'"
local a11 "did_imputation Y i t Ei [aw=w], allhorizons pretrends(4) controls(x1 x2) leaveout minn(0) `tight'"
local a12 "did_imputation Y i t Ei, horizons(2 0 5) `tight'"
local a13 "did_imputation Y i t Ei, horizons(0/5) pretrends(3) controls(x1) nose"
local a14 "did_imputation Y i t Ei [aw=w], pretrends(2) cluster(g) leaveout avgeffectsby(K) `tight'"
local a15 "did_imputation Y i t Ei, horizons(0/3) pretrends(2) controls(x1) cluster(t) `tight'"
local a16 "did_imputation Y i t Ei, horizons(0/3) pretrends(2) controls(state x1 t) `tight'"
local a17 "did_imputation Y i t Ei, wtr(wt1) `tight'"
local a18 "did_imputation Y i t Ei, wtr(wt1 wt2) pretrends(2) controls(x1) `tight'"
local a19 "did_imputation Y i t Ei, wtr(wt2) horizons(0/4) `tight'"
local a20 "did_imputation Y i t Ei, wtr(wt2) allhorizons minn(0) `tight'"
local a21 "did_imputation Y i t Ei [aw=w], sum `tight'"
local a22 "did_imputation Y i t Ei [aw=w], wtr(wsigned wt1) sum cluster(state) `tight'"
local a23 "did_imputation Y i t Ei, horizons(0/3) hbalance `tight'"
local a24 "did_imputation Y i t Ei [aw=wu], horizons(0/5) hbalance pretrends(2) controls(x1) `tight'"
local a25 "did_imputation Y i t Ei, hetby(het) `tight'"
local a26 "did_imputation Y i t Ei [aw=w], horizons(0/2) hetby(het2) leaveout `tight'"
local a27 "did_imputation Y i t Ei, project(z1) `tight'"
local a28 "did_imputation Y i t Ei [aw=w], horizons(0/3) project(z1 z2) controls(x1) `tight'"
local a29 "did_imputation Y i t Ei, wtr(wt1) hetby(het) sum `tight'"
local a30 "did_imputation Y i t Ei, horizons(0/8) hbalance minn(0) pretrends(1) `tight'"
local a31 "did_imputation Y i t Ei, project(z1 z3) `tight'"
local a32 "did_imputation Y i t Ei, horizons(0/2) hbalance project(z1) cluster(state) `tight'"
local a33 "did_imputation Y i t Ei [aw=w], horizons(0/2) pretrends(1) controls(x1) cluster(state) leaveout saveestimates(tauhat) saveweights saveresid(res) `tight'"

file open fh using "../fixtures/stata_p1.csv", write replace
file write fh "spec,kind,name1,name2,value,se" _n
forvalues s = 1/33 {
    local id = "a" + string(`s', "%02.0f")
    ``id''
    dumpres `id'
}
* Per-observation output of the last specification, for one unit in eight.
preserve
keep if mod(i, 8) == 0
keep i t tauhat __w_tau0 __w_tau1 __w_tau2 res_tau0 res_tau1 res_tau2
export delimited using "../fixtures/obs_p1.csv", replace
restore
drop tauhat __w_* res_*

* Other models of the untreated outcome: fixed effects other than unit and period, none at all,
* unit-specific trends and slopes, period-specific slopes.
local m01 "did_imputation Y i t Ei, fe(i state#t) horizons(0/3) pretrends(2) controls(x1) autosample `tight'"
local m02 "did_imputation Y i t Ei, fe(.) horizons(0/2) controls(x1) `tight'"
local m03 "did_imputation Y i t Ei, fe(t) horizons(0/3) `tight'"
local m04 "did_imputation Y i t Ei, fe(i) horizons(0/3) pretrends(2) `tight'"
local m05 "did_imputation Y i t Ei [aw=w], fe(state t) cluster(state) horizons(0/4) pretrends(2) controls(x1) `tight'"
local m06 "did_imputation Y i t Ei, fe(i t g) horizons(0/3) pretrends(2) controls(x1) `tight'"
local m07 "did_imputation Y i t Ei, unitcontrols(t) horizons(0/3) `tight'"
local m08 "did_imputation Y i t Ei [aw=w], unitcontrols(t) horizons(0/4) pretrends(2) controls(x1) cluster(state) `tight'"
local m09 "did_imputation Y i t Ei, timecontrols(wu) horizons(0/3) pretrends(2) `tight'"
local m10 "did_imputation Y i t Ei, unitcontrols(t) timecontrols(wu) controls(x1) horizons(0/2) leaveout `tight'"
local m11 "did_imputation Y i t Ei, fe(i t#het) horizons(0/3) pretrends(1) `tight'"
local m12 "did_imputation Y i t Ei, unitcontrols(x2) horizons(0/2) `tight'"
local m13 "did_imputation Y i t Ei, fe(state#t) horizons(0/2) cluster(state) autosample `tight'"
local m14 "did_imputation Y i t Ei, fe(i state#t) wtr(wt1) hetby(het) autosample `tight'"
forvalues s = 1/14 {
    local id = "m" + string(`s', "%02.0f")
    cap noi ``id''
    if (_rc == 0) dumpres `id'
    else file write fh "`id',scalar,rc,," %21.15e (_rc) ",." _n
}
* Some state-by-period cells hold no untreated observation, so without autosample the command
* must fail; record how many observations it flags.
cap noi did_imputation Y i t Ei, fe(i state#t) horizons(0/3)
file write fh "m15,scalar,rc,," %21.15e (_rc) ",." _n
count if cannot_impute==1
file write fh "m15,scalar,cannot_impute,," %21.15e (r(N)) ",." _n
cap noi did_imputation Y i t Ei, fe(i state#t)
file write fh "m16,scalar,rc,," %21.15e (_rc) ",." _n
count if cannot_impute==1
file write fh "m16,scalar,cannot_impute,," %21.15e (r(N)) ",." _n
file close fh

* ---------------------------------------------------------------- panel 2
* No never-treated units, always-treated units, single pre-period units, missing values,
* zero weights, shuffled rows, non-consecutive ids: imputation fails for part of the sample.
clear
set seed 2024
set obs 600
gen long uid = _n*7 + 3
gen int state = ceil(runiform()*30)
gen int Ei = 2001 + floor(runiform()*13)
gen double alpha = rnormal()
expand 15
bysort uid: gen int t = 2000 + _n
gen int K = t - Ei
gen byte D = K>=0
gen double x1 = rnormal() + 0.3*alpha
gen double w = 0.5 + runiform()
replace w = 0 if runiform() < 0.01
gen double Y = alpha + 0.1*(t-2000) + 0.5*x1 + cond(D==1, 1 + 0.1*K, 0) + rnormal()
replace Y = . if runiform() < 0.01
replace x1 = . if runiform() < 0.01
drop if runiform() < 0.1
gen double shuffle = runiform()
sort shuffle
drop shuffle alpha
gen double wt = runiform()
gen int h = mod(uid, 2)
export delimited using "../fixtures/panel_p2.csv", replace

local b01 "did_imputation Y uid t Ei, allhorizons autosample pretrends(2) `tight'"
local b02 "did_imputation Y uid t Ei, autosample leaveout `tight'"
local b03 "did_imputation Y uid t Ei [aw=w], horizons(0/6) autosample controls(x1) cluster(state) `tight'"
local b04 "did_imputation Y uid t Ei, allhorizons autosample minn(0) pretrends(3) controls(x1) `tight'"
local b05 "did_imputation Y uid t Ei [aw=w], allhorizons autosample pretrends(3) controls(x1) leaveout avgeffectsby(K) `tight'"

file open fh using "../fixtures/stata_p2.csv", write replace
file write fh "spec,kind,name1,name2,value,se" _n
forvalues s = 1/5 {
    local id = "b" + string(`s', "%02.0f")
    ``id''
    dumpres `id'
}
did_imputation Y uid t Ei, wtr(wt) hetby(h) horizons(0/6) autosample `tight'
dumpres b07
cap noi did_imputation Y uid t Ei, fe(uid t#h) horizons(0/6) autosample `tight'
if (_rc == 0) dumpres b08
else file write fh "b08,scalar,rc,," %21.15e (_rc) ",." _n
* without autosample the command must fail; record how many observations it flags
cap noi did_imputation Y uid t Ei, horizons(0/6)
file write fh "b06,scalar,rc,," %21.15e (_rc) ",." _n
count if cannot_impute==1
file write fh "b06,scalar,cannot_impute,," %21.15e (r(N)) ",." _n
file close fh

* ---------------------------------------------------------------- panel 3
* Biennial data: one period is two steps of t.
clear
set seed 77
set obs 400
gen long i = _n
gen int Ei = 2000 + 2*(3 + floor(runiform()*8))
replace Ei = . if runiform() < 0.2
gen double alpha = rnormal()
expand 12
bysort i: gen int t = 2000 + 2*(_n-1)
gen int K = (t - Ei)/2
gen byte D = K>=0 & !mi(K)
gen double x1 = rnormal() + 0.3*alpha
gen double Y = alpha + 0.02*(t-2000) + 0.5*x1 + cond(D==1, 1 + 0.2*K, 0) + rnormal()
drop if runiform() < 0.05
drop alpha
export delimited using "../fixtures/panel_p3.csv", replace

local c01 "did_imputation Y i t Ei, delta(2) horizons(0/4) pretrends(2) controls(x1) `tight'"
file open fh using "../fixtures/stata_p3.csv", write replace
file write fh "spec,kind,name1,name2,value,se" _n
`c01'
dumpres c01
file close fh
