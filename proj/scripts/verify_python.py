"""Independent Python cross-check of the R analysis in index.qmd.

Run from the project root AFTER rendering index.qmd (which writes results/*.csv):
    pip install pandas numpy scipy scikit-learn
    python scripts/verify_python.py

Check 1: re-fit the baseline OLS and the at-risk logistic model with separate
         implementations (normal equations; unpenalized sklearn logistic regression)
         and compare coefficients/intervals with R's lm() and glm().
Check 2: re-run the bootstrap LASSO stability selection with a different
         implementation (sklearn LassoCV + a hand-coded 1-SE rule) and compare
         selection frequencies with the R/glmnet results.
"""
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Lasso, LassoCV, LogisticRegression
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore", category=FutureWarning)

por = pd.read_csv("data/student-por.csv", sep=";")
n = len(por)
y = por["G3"].to_numpy(float)

# ---------------------------------------------------------------- Check 1a: OLS
cols = ["studytime", "absences", "Medu", "Fedu", "failures"]
X = np.column_stack([np.ones(n), por[cols].to_numpy(float)])
beta = np.linalg.solve(X.T @ X, X.T @ y)                    # normal equations
resid = y - X @ beta
s2 = resid @ resid / (n - X.shape[1])
se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
tcrit = stats.t.ppf(0.975, n - X.shape[1])
py_ols = pd.DataFrame({"term": ["(Intercept)"] + cols, "est": beta,
                       "lo": beta - tcrit * se, "hi": beta + tcrit * se})
r_ols = pd.read_csv("results/baseline_ols_R.csv").rename(
    columns={"est": "est_R", "2.5 %": "lo_R", "97.5 %": "hi_R"})
m = py_ols.merge(r_ols, on="term")
print("Check 1a - baseline OLS (Python vs R)")
print(m.round(4).to_string(index=False))
print("max |difference| (est, lo, hi):",
      float(np.abs(m[["est", "lo", "hi"]].to_numpy() - m[["est_R", "lo_R", "hi_R"]].to_numpy()).max()))

# ----------------------------------------------------- Check 1b: logistic (at risk)
atrisk = (por["G3"] < 10).astype(int).to_numpy()
Z = pd.DataFrame({
    "studytime": por["studytime"], "failures": por["failures"],
    "absences": por["absences"], "Medu": por["Medu"],
    "higheryes": (por["higher"] == "yes").astype(int),
    "schoolMS": (por["school"] == "MS").astype(int),
    "Dalc": por["Dalc"]}).astype(float)
lr = LogisticRegression(penalty=None, max_iter=10000, tol=1e-10).fit(Z, atrisk)
py_or = pd.DataFrame({"term": Z.columns, "OR_py": np.exp(lr.coef_[0])})
r_or = pd.read_csv("results/logit_R.csv")[["term", "OR"]].rename(columns={"OR": "OR_R"})
m2 = py_or.merge(r_or, on="term")
print("\nCheck 1b - logistic odds ratios (Python vs R)")
print(m2.round(4).to_string(index=False))
print("max |difference| in OR:", float(np.abs(m2["OR_py"] - m2["OR_R"]).max()))

# -------------------------------------- Check 2: bootstrap LASSO stability selection
pred = por.drop(columns=["G1", "G2", "G3"])
parts = []
for c in pred.columns:
    if not pd.api.types.is_numeric_dtype(pred[c]):           # treatment coding, as in R
        levels = sorted(pred[c].unique())
        for lev in levels[1:]:
            parts.append(pd.Series((pred[c] == lev).astype(float), name=f"{c}{lev}"))
    else:
        parts.append(pred[c].astype(float).rename(c))
XD = pd.concat(parts, axis=1)
names = list(XD.columns)
XA = XD.to_numpy()


def lasso_1se_selected(Xb, yb, seed):
    """Standardize X (ddof=0, like glmnet), 10-fold LassoCV, hand-coded 1-SE rule."""
    mu, sd = Xb.mean(0), Xb.std(0)
    sd[sd == 0] = 1.0
    Xs = (Xb - mu) / sd
    a_max = np.max(np.abs(Xs.T @ (yb - yb.mean()))) / len(yb)
    grid = np.geomspace(a_max, a_max * 1e-4, 100)             # glmnet-like lambda path
    cv = LassoCV(alphas=grid, cv=KFold(10, shuffle=True, random_state=seed),
                 max_iter=20000, fit_intercept=True).fit(Xs, yb)
    mse = cv.mse_path_.mean(axis=1)
    se = cv.mse_path_.std(axis=1, ddof=1) / np.sqrt(cv.mse_path_.shape[1])
    i_min = int(np.argmin(mse))
    ok = np.where(mse <= mse[i_min] + se[i_min])[0]
    alpha_1se = cv.alphas_[ok].max()
    coef = Lasso(alpha=alpha_1se, max_iter=20000).fit(Xs, yb).coef_
    return coef != 0


rng = np.random.default_rng(2026)
B = 500
counts = np.zeros(len(names))
for b in range(B):
    idx = rng.integers(0, n, n)
    counts += lasso_1se_selected(XA[idx], y[idx], seed=b)
py_freq = pd.DataFrame({"predictor": names, "freq_py": counts / B})
r_freq = pd.read_csv("results/bootstrap_freq_R.csv").rename(columns={"freq": "freq_R"})
m3 = py_freq.merge(r_freq, on="predictor")
m3["abs_diff"] = (m3["freq_py"] - m3["freq_R"]).abs()
print("\nCheck 2 - bootstrap selection frequency (Python vs R), top 10 by R frequency")
print(m3.sort_values("freq_R", ascending=False).head(10).round(3).to_string(index=False))
print("max |difference| across all predictors:", round(float(m3["abs_diff"].max()), 3))
print("mean |difference| across all predictors:", round(float(m3["abs_diff"].mean()), 3))
stable_R = set(m3.loc[m3["freq_R"] >= 0.70, "predictor"])
stable_py = set(m3.loc[m3["freq_py"] >= 0.70, "predictor"])
print("Stable set (>= 70%) R:     ", sorted(stable_R))
print("Stable set (>= 70%) Python:", sorted(stable_py))
print("Stable sets identical:", stable_R == stable_py)
