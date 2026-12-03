* Timing and reference estimates from Stata's did_imputation for two models with many fixed
* effects, on the panels written by fe_bench.jl. Run from this directory:
*   stata-mp -b do stata_fe_bench.do
* Writes results/stata_fe.csv. Each model runs at the default tolerance and at tol(1e-10).
clear all
set type double
cap mkdir results
file open fh using "results/stata_fe.csv", write replace
file write fh "case,name,b,se,seconds" _n
foreach tag in firm cell {
    import delimited using "data/panel_fe_`tag'.csv", clear case(preserve)
    if ("`tag'" == "firm") local fe "i t firm"
    else local fe "i cell#t"
    forvalues tight = 0/1 {
        local opt = cond(`tight', "tol(1e-10) maxit(10000)", "")
        timer clear 1
        timer on 1
        did_imputation y i t ei, fe(`fe') autosample horizons(0/2) pretrends(1) controls(x) `opt'
        timer off 1
        qui timer list 1
        local secs = r(t1)
        tempname b V
        matrix `b' = e(b)
        matrix `V' = e(V)
        local names : colnames `b'
        local k = colsof(`b')
        forvalues j = 1/`k' {
            local nm : word `j' of `names'
            file write fh "`tag'`tight',`nm'," %21.15e (`b'[1,`j']) "," %21.15e (sqrt(`V'[`j',`j'])) "," %9.3f (`secs') _n
        }
        file write fh "`tag'`tight',N," %21.15e (e(N)) ",.," %9.3f (`secs') _n
    }
}
file close fh
