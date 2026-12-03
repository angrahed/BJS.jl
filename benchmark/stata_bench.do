* Timing and reference estimates from Stata's did_imputation, at its default settings.
* Run from this directory:  stata-mp -b do stata_bench.do <tag> <units> <periods>
* e.g. stata-mp -b do stata_bench.do medium 20000 30
* Writes data/panel_<tag>.csv, results/stata_time_<tag>.csv and results/stata_<tag>.csv.
args tag N T
clear all
set seed 12345
set obs `N'
gen long i = _n
gen int state = ceil(runiform()*40)
gen int Ei = 6 + floor(runiform()*(`T'-8))
replace Ei = . if runiform() < 0.2
gen double alpha = rnormal()
expand `T'
bysort i: gen int t = _n
gen int K = t - Ei
gen byte D = K>=0 & !mi(K)
gen double x1 = rnormal() + 0.1*t + 0.3*alpha
gen double w = 0.5 + runiform()
gen double Y = alpha + 0.05*t + 0.3*sin(t) + 0.5*x1 + cond(D==1, 1 + 0.2*K, 0) + rnormal()
drop if runiform() < 0.05
drop alpha
compress
cap mkdir data
cap mkdir results
export delimited using "data/panel_`tag'.csv", replace
count
local nobs = r(N)

file open fh using "results/stata_`tag'.csv", write replace
file write fh "spec,name,b,se" _n
file open ft using "results/stata_time_`tag'.csv", write replace
file write ft "spec,nobs,seconds" _n

local att      "did_imputation Y i t Ei"
local event    "did_imputation Y i t Ei, allhorizons pretrends(5) controls(x1) minn(0)"
local eventnose "did_imputation Y i t Ei, allhorizons pretrends(5) controls(x1) minn(0) nose"

* The two short specifications run three times each, because Stata's time for them varies
* from run to run; bench.jl compares against the fastest.
foreach s in att eventnose att eventnose att eventnose event {
    timer clear 1
    timer on 1
    ``s''
    timer off 1
    qui timer list 1
    file write ft "`s',`nobs'," %12.4f (r(t1)) _n
    if ("`done_`s''" == "") {
        tempname b V
        matrix `b' = e(b)
        local names : colnames `b'
        local k = colsof(`b')
        forvalues j = 1/`k' {
            local nm : word `j' of `names'
            local se = .
            if ("`s'" != "eventnose") local se = sqrt(el(e(V), `j', `j'))
            file write fh "`s',`nm'," %21.15e (`b'[1,`j']) "," %21.15e (`se') _n
        }
        local done_`s' 1
    }
}
file close fh
file close ft
