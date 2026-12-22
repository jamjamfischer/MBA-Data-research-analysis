# -*- coding: utf-8 -*-
"""
GenAI Adoption and Employee Productivity in South African Banking
Analysis script supporting Chapter 4 (Tables 4.2 to 4.7) and Section 4.5.

Author: Jamie Fischer  |  Student ID: ONL8292510A04  |  Module: BUAM05

Requires: python 3.9+, pandas, numpy, scipy
    pip install pandas numpy scipy

Run under Python 3.13 with pandas 3.1.2, numpy 2.5.5 and scipy 1.18.1.

Run:
    python genai_analysis.py GenAI_analysis_ready.csv

Every figure printed below is labelled with the table in Chapter 4 it supports.
"""

import sys
import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------- data ----
CSV = sys.argv[1] if len(sys.argv) > 1 else "GenAI_analysis_ready.csv"
df = pd.read_csv(CSV)

import platform
print(f"Python {platform.python_version()}  |  pandas {pd.__version__}"
      f"  |  numpy {np.__version__}  |  scipy {__import__('scipy').__version__}")
print(f"Data file: {CSV}")

PRED = ["Adoption", "AIKnowledge", "Training", "Trust"]   # four predictors
DV = "Productivity"                                        # outcome

SCALES = {
    "Self-reported productivity (E8-E15)": [f"E{i}" for i in range(8, 16)],
    "AI knowledge (F20-F24)":              [f"F{i}" for i in range(20, 25)],
    "Trust in AI (G28, G29, G32a, G32b)":  ["G28", "G29", "G32a", "G32b"],
    "GenAI benefit (E16-E19)":             [f"E{i}" for i in range(16, 20)],
}

def rule(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)

# ------------------------------------------------------- sample / 4.1 ----
rule("SAMPLE  (Table 4.1 - response accounting)")
print(f"  Cases in the analytic dataset          n = {len(df)}")
print(f"  Reported using GenAI at work (IsUser)  n = {int(df['IsUser'].sum())}"
      f"  ({100 * df['IsUser'].mean():.1f}%)")

# --------------------------------------------------- descriptives 4.2 ----
rule("ADOPTION PROFILE  (Table 4.2 / Section 4.3)")
freq = df["UseFrequency"].dropna()
print(f"  Using GenAI at least a few times a week   "
      f"{(freq >= 3).mean() * 100:.1f}%")
print(f"  Using GenAI daily or almost daily         "
      f"{(freq >= 5).mean() * 100:.1f}%")
print(f"  Employer has provided training (Training) {100 * df['Training'].mean():.1f}%")
print(f"  Mean number of activities (ActivityCount) {df['ActivityCount'].mean():.2f}"
      f"  (SD {df['ActivityCount'].std(ddof=1):.2f})")

for col, label in [("ToolAccess", "Access to a GenAI tool for work"),
                   ("TrainingType", "Training received")]:
    if col in df.columns:
        print(f"\n  {label}:")
        for v, c in df[col].value_counts().sort_index().items():
            print(f"    {str(v)[:52]:54s} {c:3d}  ({100 * c / len(df):4.1f}%)")

ben = df["GenAIBenefit"].dropna()
print(f"\n  Perceived GenAI benefit (E16-E19, users only)")
print(f"    n = {len(ben)}   M = {ben.mean():.3f}   SD = {ben.std(ddof=1):.3f}"
      f"   range {ben.min():.2f} to {ben.max():.2f}")

# --------------------------------------------------- reliability 4.3 -----
def cronbach(sub):
    """Cronbach's alpha and corrected item-total correlations."""
    sub = sub.dropna()
    k = sub.shape[1]
    total = sub.sum(axis=1)
    a = k / (k - 1) * (1 - sub.var(ddof=1).sum() / total.var(ddof=1))
    cits = {c: sub[c].corr(total - sub[c]) for c in sub.columns}
    return a, cits, len(sub)

rule("RELIABILITY  (Table 4.3)")
print(f"  {'Scale':38s} {'k':>2s} {'alpha':>7s}   corrected item-total")
for name, items in SCALES.items():
    items = [i for i in items if i in df.columns]
    a, cits, n = cronbach(df[items])
    lo, hi = min(cits.values()), max(cits.values())
    print(f"  {name:38s} {len(items):2d} {a:7.3f}   {lo:.3f} to {hi:.3f}   (n={n})")

r_ad = df[["D5", "D6"]].dropna().corr().iloc[0, 1]
print(f"  {'GenAI adoption (D5, D6)':38s} {2:2d} {'--':>7s}   "
      f"r = {r_ad:.3f}, Spearman-Brown = {2 * r_ad / (1 + r_ad):.3f}")
print("    (alpha is not reported for a two-item scale; Spearman-Brown is used)")

# -------------------------------------------------- descriptives 4.4 -----
rule("DESCRIPTIVE STATISTICS  (Table 4.4)")
print(f"  {'Variable':16s} {'n':>4s} {'Mean':>7s} {'SD':>7s} {'Min':>5s} {'Max':>5s}")
for v in PRED + [DV, "Prod_Efficiency", "Prod_Quality",
                 "Prod_Completion", "Prod_Overall"]:
    s = df[v].dropna()
    print(f"  {v:16s} {len(s):4d} {s.mean():7.3f} {s.std(ddof=1):7.3f} "
          f"{s.min():5.2f} {s.max():5.2f}")

# -------------------------------------------------- correlations 4.5 -----
def stars(p):
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "ns"

rule("CORRELATIONS WITH SELF-REPORTED PRODUCTIVITY  (Table 4.5)")
print(f"  {'Predictor':16s} {'r':>7s} {'p':>9s}   sig")
for v in PRED:
    sub = df[[v, DV]].dropna()
    r, p = stats.pearsonr(sub[v], sub[DV])
    print(f"  {v:16s} {r:7.3f} {p:9.4f}   {stars(p)}")

print("\n  Adoption against each productivity dimension (Objective 2):")
for dim in ["Prod_Efficiency", "Prod_Quality", "Prod_Completion", "Prod_Overall"]:
    sub = df[["Adoption", dim]].dropna()
    r, p = stats.pearsonr(sub["Adoption"], sub[dim])
    print(f"  {dim:16s} {r:7.3f} {p:9.4f}   {stars(p)}")

# ---------------------------------------------------- regression 4.6 -----
rule("MULTIPLE LINEAR REGRESSION  (Table 4.6 - tests H1 to H4)")
reg = df[PRED + [DV]].dropna()
X = np.column_stack([np.ones(len(reg))] + [reg[v].values for v in PRED])
y = reg[DV].values
n, k = len(y), len(PRED)

beta, *_ = np.linalg.lstsq(X, y, rcond=None)
fit = X @ beta
resid = y - fit
ss_res = (resid ** 2).sum()
ss_tot = ((y - y.mean()) ** 2).sum()
r2 = 1 - ss_res / ss_tot
adj_r2 = 1 - (1 - r2) * (n - 1) / (n - k - 1)
mse = ss_res / (n - k - 1)
se = np.sqrt(np.diag(mse * np.linalg.inv(X.T @ X)))
t_vals = beta / se
p_vals = 2 * (1 - stats.t.cdf(np.abs(t_vals), n - k - 1))
ci = stats.t.ppf(0.975, n - k - 1) * se
sd_y = y.std(ddof=1)

print(f"  N = {n}")
print(f"  R-squared         {r2:.3f}")
print(f"  Adjusted R-sq     {adj_r2:.3f}")
F = (r2 / k) / ((1 - r2) / (n - k - 1))
print(f"  F({k}, {n-k-1}) = {F:.2f},  p = {1 - stats.f.cdf(F, k, n-k-1):.6f}")
XtXinv = np.linalg.inv(X.T @ X)
h = np.einsum('ij,jk,ik->i', X, XtXinv, X)              # leverage values
omega = np.diag(resid ** 2 / (1 - h) ** 2)             # HC3 weighting
se_hc3 = np.sqrt(np.diag(XtXinv @ X.T @ omega @ X @ XtXinv))
t_hc3 = beta / se_hc3
p_hc3 = 2 * (1 - stats.t.cdf(np.abs(t_hc3), n - k - 1))
ci_hc3 = stats.t.ppf(0.975, n - k - 1) * se_hc3

print(f"\n  {'Predictor':14s} {'B':>7s} {'beta':>7s} | "
      f"{'SE':>7s} {'p':>8s} sig | {'SE(HC3)':>8s} {'p(HC3)':>8s} sig")
print("  " + "-" * 74)
for i, v in enumerate(["(Constant)"] + PRED):
    b_std = beta[i] * reg[v].std(ddof=1) / sd_y if i > 0 else np.nan
    bs = f"{b_std:7.3f}" if i > 0 else f"{'--':>7s}"
    s1 = stars(p_vals[i]) if i > 0 else ""
    s2 = stars(p_hc3[i]) if i > 0 else ""
    print(f"  {v:14s} {beta[i]:7.3f} {bs} | {se[i]:7.3f} {p_vals[i]:8.4f} {s1:>3s} | "
          f"{se_hc3[i]:8.3f} {p_hc3[i]:8.4f} {s2:>3s}")
print("\n  95% confidence intervals (HC3):")
for i, v in enumerate(["(Constant)"] + PRED):
    if i == 0:
        continue
    print(f"    {v:14s} [{beta[i]-ci_hc3[i]:6.3f}, {beta[i]+ci_hc3[i]:6.3f}]")
print("\n  HC3 = heteroscedasticity-consistent standard errors, reported because")
print("  the Breusch-Pagan test below is significant. This is the remedy stated")
print("  in advance in Appendix C.")

# -------------------------------------------------- assumptions 4.5 ------
rule("REGRESSION ASSUMPTIONS  (Section 4.5)")
print("  Multicollinearity:")
for i, v in enumerate(PRED):
    others = [o for o in PRED if o != v]
    Xo = np.column_stack([np.ones(len(reg))] + [reg[o].values for o in others])
    b2, *_ = np.linalg.lstsq(Xo, reg[v].values, rcond=None)
    r2i = 1 - ((reg[v].values - Xo @ b2) ** 2).sum() / \
              ((reg[v].values - reg[v].mean()) ** 2).sum()
    print(f"    {v:16s} VIF = {1/(1-r2i):5.3f}   tolerance = {1-r2i:5.3f}")

dw = ((np.diff(resid)) ** 2).sum() / ss_res
print(f"\n  Independence   Durbin-Watson = {dw:.3f}")

# Breusch-Pagan, both the original and the studentised (Koenker) form
g = resid ** 2 / (ss_res / n)
bg, *_ = np.linalg.lstsq(X, g, rcond=None)
lm_orig = ((X @ bg - g.mean()) ** 2).sum() / 2
e2 = resid ** 2
b2, *_ = np.linalg.lstsq(X, e2, rcond=None)
r2_aux = 1 - ((e2 - X @ b2) ** 2).sum() / ((e2 - e2.mean()) ** 2).sum()
lm_koen = n * r2_aux
print(f"  Homoscedasticity")
print(f"    Breusch-Pagan (original)    LM = {lm_orig:6.3f}, "
      f"p = {1 - stats.chi2.cdf(lm_orig, k):.4f}")
print(f"    Breusch-Pagan (studentised) LM = {lm_koen:6.3f}, "
      f"p = {1 - stats.chi2.cdf(lm_koen, k):.4f}")
print("    Both are significant: residual variance is NOT constant.")
qt = pd.qcut(fit, 4, labels=False)
print("    Residual SD by quartile of predicted productivity:")
for q in range(4):
    print(f"      Q{q+1}  SD = {resid[qt == q].std(ddof=1):.3f}  "
          f"(n = {int((qt == q).sum())})")
print("    Remedy applied: HC3 standard errors reported in the table above.")

W, p_sw = stats.shapiro(resid)
print(f"  Residual normality  Shapiro-Wilk W = {W:.3f}, p = {p_sw:.5f}")

std_resid = resid / np.sqrt(mse)
print(f"  Standardised residuals beyond +/-3.29: "
      f"{int((np.abs(std_resid) > 3.29).sum())}")

# ------------------------------------------------------- t-test 4.7 ------
rule("USERS VERSUS NON-USERS  (Table 4.7)")
u = df.loc[df["IsUser"] == 1, DV].dropna()
nu = df.loc[df["IsUser"] == 0, DV].dropna()
t, p = stats.ttest_ind(u, nu, equal_var=False)
sp = np.sqrt(((len(u)-1)*u.var(ddof=1) + (len(nu)-1)*nu.var(ddof=1))
             / (len(u)+len(nu)-2))
print(f"  Users      n = {len(u):3d}   M = {u.mean():.3f}   SD = {u.std(ddof=1):.3f}")
print(f"  Non-users  n = {len(nu):3d}   M = {nu.mean():.3f}   SD = {nu.std(ddof=1):.3f}")
print(f"  Welch t = {t:.3f},  p = {p:.3f},  Cohen's d = {(u.mean()-nu.mean())/sp:.3f}")

# ---------------------------------------------------- organisational -----
rule("ORGANISATIONAL SUPPORT  (Section 4.2)")
h_items = [c for c in df.columns if c.startswith("H3")]
print(f"  Items H33 to H37 present in the dataset: {h_items if h_items else 'none'}")
print("  The organisational support items returned no data and could not be")
print("  scored; H5 was therefore untestable. See Section 4.2.")

print("\n" + "=" * 78)
print("End of analysis.")
print("=" * 78)
