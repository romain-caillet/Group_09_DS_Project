# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # 01 - Exploratory Data Analysis (AI4I 2020)
# **Owner: Romain CAILLET (Module 1 - data & preprocessing)**
#
# Goal: check data quality, describe each variable, quantify the class
# imbalance, study correlations / collinearity and outliers, and justify
# the preprocessing used in notebooks 02 and 03.
#
# Descriptive EDA uses all 10 000 rows, including the holdout.
# All fitted preprocessing and model experiments use the development
# rows only (notebooks 02 and 03).

# %%
import sys, json
from pathlib import Path
# Locate the project root whether run from the root or from notebooks/
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src").is_dir())
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from src.config import FIG_DIR, RES_DIR, TARGET, FAILURE_MODES, RAW_NUM_COLS
from src.data import load_raw
from src.features import PhysicsFeatures, PHYSICS_COLS

FIG_DIR.mkdir(parents=True, exist_ok=True); RES_DIR.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 9})
C0, C1 = "#4C72B0", "#C44E52"   # no failure / failure

df = load_raw()
df.head()

# %% [markdown]
# ## 1. Data quality

# %%
quality = {
    "rows": len(df), "columns": df.shape[1],
    "missing_values": int(df.isna().sum().sum()),
    "duplicated_rows": int(df.duplicated().sum()),
    "duplicated_feature_rows": int(df.drop(columns=["UDI", "Product ID"]).duplicated().sum()),
    "unique_product_id": int(df["Product ID"].nunique()),
}
print(quality)
print(df.dtypes)

# %%
desc = df[RAW_NUM_COLS].describe().T
desc["skew"] = df[RAW_NUM_COLS].skew()
desc["kurtosis"] = df[RAW_NUM_COLS].kurt()
desc.round(2).to_csv(RES_DIR / "eda_describe.csv")
desc.round(2)

# %% [markdown]
# ## 2. Target and class imbalance

# %%
counts = df[TARGET].value_counts().sort_index()
rate = df[TARGET].mean()
print(counts, f"failure rate = {rate:.4f}, imbalance ratio = 1:{counts[0]/counts[1]:.1f}")

type_rate = df.groupby("Type")[TARGET].agg(["count", "sum", "mean"]).loc[["L", "M", "H"]]
chi2, p_type, dof, _ = stats.chi2_contingency(pd.crosstab(df["Type"], df[TARGET]))
cramer_v = np.sqrt(chi2 / (len(df) * (min(2, 3) - 1)))
print(type_rate, f"\nchi2={chi2:.2f}, dof={dof}, p={p_type:.2e}, Cramer's V={cramer_v:.3f}")

# %% [markdown]
# ### Label consistency between `Machine failure` and the 5 failure modes

# %%
n_modes = df[FAILURE_MODES].sum(axis=1)
consistency = pd.crosstab(df[TARGET], n_modes, rownames=["Machine failure"],
                          colnames=["number of active modes"])
print(consistency)
fail_no_mode = df[(df[TARGET] == 1) & (n_modes == 0)]
mode_no_fail = df[(df[TARGET] == 0) & (n_modes > 0)]
print("failure without any mode:", len(fail_no_mode))
print("mode flag without failure:", len(mode_no_fail),
      mode_no_fail[FAILURE_MODES].sum().to_dict())

# %%
fig, axes = plt.subplots(1, 3, figsize=(10, 2.8))
axes[0].bar(["No failure", "Failure"], counts.values, color=[C0, C1])
for i, v in enumerate(counts.values):
    axes[0].text(i, v, f"{v}\n({v/len(df):.1%})", ha="center", va="bottom", fontsize=8)
axes[0].set_ylabel("Number of operations"); axes[0].set_ylim(0, 11500)
axes[0].set_title("(a) Target distribution")
m_counts = df.loc[df[TARGET] == 1, FAILURE_MODES].sum()
axes[1].bar(FAILURE_MODES, m_counts.values, color=C1)
for i, v in enumerate(m_counts.values):
    axes[1].text(i, v, str(v), ha="center", va="bottom", fontsize=8)
axes[1].set_ylabel("Failures with this mode"); axes[1].set_title("(b) Failure modes (failures only)")
axes[2].bar(type_rate.index, type_rate["mean"] * 100, color=C1)
for i, (v, n) in enumerate(zip(type_rate["mean"], type_rate["count"])):
    axes[2].text(i, v * 100, f"{v:.1%}\nn={n}", ha="center", va="bottom", fontsize=8)
axes[2].set_ylabel("Failure rate (%)"); axes[2].set_ylim(0, 5.5)
axes[2].set_title("(c) Failure rate by product type")
fig.tight_layout(); fig.savefig(FIG_DIR / "fig1_target_imbalance.png", bbox_inches="tight")

# %% [markdown]
# ## 3. Univariate distributions by class + statistical tests
# Normality is checked visually and with skewness; with n = 10 000, formal
# normality tests reject even negligible deviations, so we use the
# non-parametric Mann-Whitney U test (no normality or equal-variance
# assumption) and report the rank-biserial effect size, which is more
# informative than the p-value at this sample size.

# %%
dfe = PhysicsFeatures("physics").transform(df[["Type"] + RAW_NUM_COLS])
dfe["Process temperature [K]"] = df["Process temperature [K]"]
dfe[TARGET] = df[TARGET]
feat_cols = RAW_NUM_COLS + PHYSICS_COLS

rows = []
for c in feat_cols:
    a = dfe.loc[dfe[TARGET] == 1, c]; b = dfe.loc[dfe[TARGET] == 0, c]
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    r_rb = 2 * u / (len(a) * len(b)) - 1     # rank-biserial correlation
    rows.append({"feature": c, "median_fail": a.median(), "median_ok": b.median(),
                 "MWU_p": p, "rank_biserial": r_rb})
tests = pd.DataFrame(rows)
p_bonf = np.minimum(tests["MWU_p"] * len(tests), 1)
tests["p_bonferroni"] = p_bonf
tests.to_csv(RES_DIR / "eda_mannwhitney.csv", index=False)
tests.round(4)

# %%
fig, axes = plt.subplots(2, 4, figsize=(11, 4.8))
for ax, c in zip(axes.ravel(), feat_cols):
    lo, hi = dfe[c].quantile([0.001, 0.999])
    bins = np.linspace(lo, hi, 40)
    ax.hist(dfe.loc[dfe[TARGET] == 0, c], bins=bins, density=True, alpha=.55, color=C0, label="No failure")
    ax.hist(dfe.loc[dfe[TARGET] == 1, c], bins=bins, density=True, alpha=.55, color=C1, label="Failure")
    ax.set_xlabel(c); ax.set_ylabel("Density")
axes[0, 0].legend(fontsize=7)
fig.suptitle("Class-conditional distributions (normalised densities)", y=1.0)
fig.tight_layout(); fig.savefig(FIG_DIR / "fig2_distributions.png", bbox_inches="tight")

# %% [markdown]
# ## 4. Outliers (IQR rule)

# %%
def iqr_outliers(s):
    q1, q3 = s.quantile([.25, .75]); i = q3 - q1
    return ((s < q1 - 1.5 * i) | (s > q3 + 1.5 * i))
out = pd.DataFrame({c: iqr_outliers(dfe[c]) for c in feat_cols})
outliers = pd.DataFrame({"n_outliers": out.sum(),
                         "failure_rate_in_outliers": [dfe.loc[out[c], TARGET].mean() if out[c].any() else np.nan for c in feat_cols]})
outliers.to_csv(RES_DIR / "eda_outliers.csv")
outliers.round(3)

# %% [markdown]
# Rotational speed and torque outliers are physically consistent (high
# speed at low torque, constant-power design of the generator) and carry a
# much higher failure rate than average: they are signal, not noise. We
# therefore **keep all outliers** and do not clip them.

# %% [markdown]
# ## 5. Correlation and collinearity

# %%
corr = dfe[feat_cols].corr(method="spearman")
corr.round(2).to_csv(RES_DIR / "eda_spearman.csv")

def vif(frame):
    Xv = (frame - frame.mean()) / frame.std()
    out = {}
    for c in Xv.columns:
        others = Xv.drop(columns=c).values
        beta, *_ = np.linalg.lstsq(np.c_[np.ones(len(Xv)), others], Xv[c].values, rcond=None)
        resid = Xv[c].values - np.c_[np.ones(len(Xv)), others] @ beta
        r2 = 1 - resid.var() / Xv[c].var(ddof=0)
        out[c] = 1 / (1 - r2) if r2 < 1 else np.inf
    return pd.Series(out)

vif_raw = vif(df[RAW_NUM_COLS])
phys_set = [c for c in feat_cols if c != "Process temperature [K]"]
vif_phys = vif(dfe[phys_set])
vif_table = pd.concat({"raw set": vif_raw, "physics set": vif_phys}, axis=1)
vif_table.round(2).to_csv(RES_DIR / "eda_vif.csv")
vif_table.round(2)

# %%
fig, ax = plt.subplots(figsize=(6.2, 5))
im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
short = ["Air T", "Process T", "Speed", "Torque", "Tool wear", "Temp diff", "Power", "Strain"]
ax.set_xticks(range(len(short)), short, rotation=45, ha="right")
ax.set_yticks(range(len(short)), short)
for i in range(len(short)):
    for j in range(len(short)):
        ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=7,
                color="white" if abs(corr.values[i, j]) > .6 else "black")
fig.colorbar(im, ax=ax, label="Spearman correlation")
ax.set_title("Spearman correlation matrix (raw + engineered features)")
fig.tight_layout(); fig.savefig(FIG_DIR / "fig3_correlation.png", bbox_inches="tight")

# %% [markdown]
# ## 6. Physics of the failure modes (justification of the new features)
# The UCI documentation describes how each failure mode was generated. We
# check those rules on the data. They involve **combinations** of raw
# variables, which a linear model cannot build by itself: this justifies
# the three engineered features.

# %%
P = dfe["Power [W]"]; dT = dfe["Temp diff [K]"]; S = dfe["Strain [min.Nm]"]
thr = df["Type"].map({"L": 11000, "M": 12000, "H": 13000})
rules = {
    "PWF": (P < 3500) | (P > 9000),
    "HDF": (dT < 8.6) & (df["Rotational speed [rpm]"] < 1380),
    "OSF": S > thr,
}
rule_check = pd.DataFrame({m: {"flag=1 & rule": int((df[m] == 1)[r].sum()),
                               "flag=1 total": int(df[m].sum()),
                               "rule true total": int(r.sum())} for m, r in rules.items()}).T
print(rule_check)
f = df[df[TARGET] == 1]
deterministic = (f[["HDF", "PWF", "OSF"]].sum(axis=1) > 0)
ceiling = {"failures": len(f), "explained_by_deterministic_rules": int(deterministic.sum()),
           "TWF_only": int(((f.TWF == 1) & ~deterministic).sum()),
           "no_mode": int((f[FAILURE_MODES].sum(axis=1) == 0).sum())}
print(ceiling)

# %%
fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
ok, ko = dfe[TARGET] == 0, dfe[TARGET] == 1
axes[0].scatter(dfe.loc[ok, "Rotational speed [rpm]"], dfe.loc[ok, "Torque [Nm]"], s=2, c=C0, alpha=.25, label="No failure")
axes[0].scatter(dfe.loc[ko, "Rotational speed [rpm]"], dfe.loc[ko, "Torque [Nm]"], s=6, c=C1, label="Failure")
w = np.linspace(1150, 2900, 200)
for p_lim in (3500, 9000):
    axes[0].plot(w, p_lim / (w * 2 * np.pi / 60), "k--", lw=1)
axes[0].set_xlabel("Rotational speed [rpm]"); axes[0].set_ylabel("Torque [Nm]")
axes[0].set_title("(a) Power limits 3.5 kW / 9 kW (PWF)"); axes[0].legend(fontsize=7, markerscale=3)
axes[0].set_ylim(0, 80)
axes[1].scatter(dfe.loc[ok, "Rotational speed [rpm]"], dT[ok], s=2, c=C0, alpha=.25)
axes[1].scatter(dfe.loc[ko, "Rotational speed [rpm]"], dT[ko], s=6, c=C1)
axes[1].axhline(8.6, color="k", ls="--", lw=1); axes[1].axvline(1380, color="k", ls="--", lw=1)
axes[1].set_xlabel("Rotational speed [rpm]"); axes[1].set_ylabel("Process - air temperature [K]")
axes[1].set_title("(b) Heat dissipation (HDF)")
axes[2].scatter(dfe.loc[ok, "Tool wear [min]"], dfe.loc[ok, "Torque [Nm]"], s=2, c=C0, alpha=.25)
axes[2].scatter(dfe.loc[ko, "Tool wear [min]"], dfe.loc[ko, "Torque [Nm]"], s=6, c=C1)
wt = np.linspace(60, 255, 200)
for lim, ls in ((11000, "--"), (13000, ":")):
    axes[2].plot(wt, lim / wt, "k", ls=ls, lw=1, label=f"{lim} min.Nm")
axes[2].axvspan(200, 240, color="grey", alpha=.12, label="TWF window")
axes[2].set_xlabel("Tool wear [min]"); axes[2].set_ylabel("Torque [Nm]"); axes[2].set_ylim(0, 80)
axes[2].set_title("(c) Overstrain (OSF) and tool wear (TWF)"); axes[2].legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG_DIR / "fig4_failure_physics.png", bbox_inches="tight")

# %% [markdown]
# ## 7. Dimensionality reduction?
# Only 8 inputs (10 after engineering) for 8 000 training rows: the ratio
# samples/features is high, so reduction is not needed for variance
# control. PCA would also destroy the physical meaning we need for the
# interpretability objective. Collinearity is handled by dropping process
# temperature (replaced by the temperature difference) and by L2
# regularisation in linear models. Supervised feature selection is part of
# the AutoML search space (notebook 03), fitted inside CV folds.

# %%
summary = {"quality": quality, "failure_rate": rate, "type_chi2_p": p_type,
           "type_cramer_v": cramer_v, "fail_no_mode": len(fail_no_mode),
           "mode_no_fail": len(mode_no_fail), "ceiling": ceiling}
json.dump(summary, open(RES_DIR / "eda_summary.json", "w"), indent=2, default=float)
summary
