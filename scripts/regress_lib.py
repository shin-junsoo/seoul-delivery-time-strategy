"""회귀 도우미: OLS + HAC(Newey-West) 표준오차."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

Z95 = 1.959963984540054


def fit(df: pd.DataFrame, formula: str, term: str = "vol10", maxlags: int = 7):
    """formula 로 OLS 를 적합하고 HAC 표준오차 기준의 term 계수와 95% 신뢰구간을 반환한다."""
    m = smf.ols(formula, data=df).fit()
    h = m.get_robustcov_results(cov_type="HAC", maxlags=maxlags, use_correction=True)
    names = list(m.params.index)
    i = names.index(term)
    ci = h.conf_int()[i]
    return dict(model=m, hac=h, coef=float(h.params[i]), se=float(h.bse[i]), lo=float(ci[0]), hi=float(ci[1]),
                p=float(h.pvalues[i]), n=int(m.nobs), r2=float(m.rsquared), adj_r2=float(m.rsquared_adj),
                se_ols=float(m.bse[term]), names=names)
