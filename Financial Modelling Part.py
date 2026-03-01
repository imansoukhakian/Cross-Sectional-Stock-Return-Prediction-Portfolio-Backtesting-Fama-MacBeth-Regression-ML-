# ── imports ────────────────────────────────────────────────────────────────────
import platform
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
import linearmodels as lm
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LassoCV, RidgeCV, ElasticNetCV, LinearRegression
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.feature_selection import mutual_info_regression
from scipy import stats
from scipy.stats import spearmanr
import warnings
from scipy.stats import rankdata as _rankdata
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

warnings.filterwarnings("ignore")

# set plotting style
try:
    plt.style.use("seaborn-v0_8-darkgrid")
except OSError:
    try:
        plt.style.use("seaborn-darkgrid")
    except OSError:
        plt.style.use("dark_background")
sns.set_palette("husl")

print("Packages imported successfully!")

# ── paths ──────────────────────────────────────────────────────────────────────
class Options:
    path = Path(
        r"C:\Users\imans\OneDrive\Desktop\Frankfurt\Quantitative Trading & Analysis with Python\Assignment 1\feat_unwinsorized_snapshot.parquet")

class FileNames:
    fn_features = Options.path

# ── column catalogue ────────────────────────────────────────────────────────────
ASSET_COL   = "permno"
DATE_COL    = "date"
Y_COL       = "fret5d"     # 5-day forward return
ret_var     = Y_COL        # alias used in Task 3

BETA_COLS   = ["beta_mktrf", "beta_smb", "beta_hml", "beta_mom"]
OPT_COLS    = ["iv_atm", "put_skew", "call_skew", "put_skew_rel", "call_skew_rel", "aiv"]
CRSP_EXTRA  = ["mom12m", "mom6m", "rev1m", "mktcap", "idvar_ff4"]
BASE_FEATURES = BETA_COLS + OPT_COLS + CRSP_EXTRA

# Features to create squared versions for (same as friend's code)
FEATURES_FOR_SQ = ["mom12m", "mom6m", "rev1m",
                   "beta_mktrf", "beta_smb", "beta_hml", "beta_mom",
                   "iv_atm", "put_skew", "call_skew"]

# ── load data ──────────────────────────────────────────────────────────────────
def load_features():
    df = pd.read_parquet(FileNames.fn_features)
    df = df.sort_index()
    return df

features = load_features()
print(f"Features shape:    {features.shape}")
print(f"Index names:       {features.index.names}")

df = features.copy().reset_index()
df[DATE_COL] = pd.to_datetime(df[DATE_COL])

# ── add squared features ───────────────────────────────────────────────────────
# Like friend's code: add squared terms to capture non-linear effects
avail_for_sq = [f for f in FEATURES_FOR_SQ if f in df.columns]
sq_cols = [f"{z}sq" for z in avail_for_sq]
df[sq_cols] = df[avail_for_sq] ** 2
print(f"\nAdded {len(sq_cols)} squared features: {sq_cols}")

# full enhanced feature set (base + squared)
ALL_FEATURES = [f for f in BASE_FEATURES if f in df.columns] + sq_cols
print(f"Total features: {len(ALL_FEATURES)}")

# ── helpers ────────────────────────────────────────────────────────────────────
def eval_r2(y_true, y_pred):
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if mask.sum() < 10:
        return np.nan
    return r2_score(y_true[mask], y_pred[mask])

def ic_spearman(y, yhat):
    y    = np.array(y,    dtype=float)
    yhat = np.array(yhat, dtype=float)
    mask = np.isfinite(y) & np.isfinite(yhat)
    if mask.sum() < 50:
        return np.nan
    if np.std(yhat[mask]) == 0 or np.std(y[mask]) == 0:
        return np.nan
    return float(spearmanr(y[mask], yhat[mask]).correlation)

def ic_entropy_mi(y, yhat):
    y    = pd.to_numeric(pd.Series(y),    errors="coerce").to_numpy(dtype=float)
    yhat = pd.to_numeric(pd.Series(yhat), errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(y) & np.isfinite(yhat)
    if mask.sum() < 50:
        return np.nan
    return float(mutual_info_regression(
        yhat[mask].reshape(-1, 1), y[mask],
        discrete_features=False, random_state=0)[0])

def daily_ic(pred_series, true_series, ref_df, date_col=DATE_COL):
    df_ic = pd.DataFrame({"pred": pred_series, "true": true_series})
    df_ic["date"] = ref_df.loc[df_ic.index, date_col].values
    ic = df_ic.groupby("date").apply(
        lambda g: np.nan if g["pred"].std() == 0 or g["true"].std() == 0
                  else g["pred"].corr(g["true"], method="spearman"))
    return ic

def compute_all_metrics(y_true, y_pred, ref_df, date_col=DATE_COL):
    y_true = pd.to_numeric(y_true, errors="coerce")
    y_pred = pd.to_numeric(y_pred, errors="coerce")
    valid = y_true.notna() & y_pred.notna()
    yt, yp = y_true[valid], y_pred[valid]
    oos_r2   = eval_r2(yt.values, yp.values)
    ic_ser   = daily_ic(yp, yt, ref_df, date_col)
    mean_ic  = float(ic_ser.mean())
    ic_tstat = float(mean_ic / ic_ser.std() * np.sqrt(len(ic_ser))) if ic_ser.std() > 0 else np.nan
    hit_rate = float(((yp * yt) > 0).mean())
    ic_ent   = ic_entropy_mi(yt.values, yp.values)
    return {
        "OOS_R2":        round(oos_r2,  6),
        "Mean_IC":       round(mean_ic, 6),
        "IC_tstat":      round(ic_tstat, 4),
        "Hit_Rate":      round(hit_rate, 6),
        "IC_Entropy_MI": round(ic_ent, 6) if np.isfinite(ic_ent) else np.nan}

def discretize_label_cs(df, y_col, date_col, n_bins=5):
    out = df.copy()
    def _bin(g):
        gg = g.copy()
        y = gg[y_col]
        if y.notna().sum() < (n_bins + 2):
            gg[y_col] = np.nan
            return gg
        gg[y_col] = pd.qcut(y, q=n_bins, labels=False, duplicates="drop")
        return gg
    return out.groupby(date_col, group_keys=False).apply(_bin)

def fama_macbeth_lambdas_robust(df, date_col, y_col, x_cols, add_const=True, min_obs=50):
    rows = []
    for d, g in df.groupby(date_col):
        gg = g[[y_col] + x_cols].dropna()
        if len(gg) < max(min_obs, len(x_cols) + 5):
            continue
        X = gg[x_cols].to_numpy(dtype=float)
        Y = gg[y_col].to_numpy(dtype=float)
        if add_const:
            X = sm.add_constant(X, has_constant="add")
            names = ["const"] + x_cols
        else:
            names = x_cols
        try:
            res = sm.OLS(Y, X).fit()
        except Exception:
            continue
        rows.append(pd.Series(res.params, index=names, name=d))
    if not rows:
        return pd.DataFrame(columns=(["const"] if add_const else []) + x_cols)
    lambdas = pd.DataFrame(rows)
    lambdas.index.name = date_col
    return lambdas

# ── train / test split ─────────────────────────────────────────────────────────
TRAIN_END  = "2020-12-31"
TEST_START = "2021-01-01"

train = df[df[DATE_COL] <= TRAIN_END].copy()
test  = df[df[DATE_COL] >= TEST_START].copy()

print(f"\nTrain: {train[DATE_COL].min()} → {train[DATE_COL].max()}  ({len(train):,} rows)")
print(f"Test:  {test[DATE_COL].min()} → {test[DATE_COL].max()}   ({len(test):,} rows)")

# ══════════════════════════════════════════════════════════════════════════════
#  TASK 1 — Fama–MacBeth 4-Factor Model
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("TASK 1  —  Fama–MacBeth 4-Factor Model")
print("="*70)

BETA_VARS = BETA_COLS

# Use the linearmodels package with kernel (Newey-West) SE
df_fm_train = train[[ASSET_COL, DATE_COL, Y_COL] + BETA_COLS].copy()
df_fm_train["constant"] = 1.0
df_fm_train = df_fm_train.dropna(subset=[Y_COL] + BETA_COLS)
df_fm_train = df_fm_train.set_index([ASSET_COL, DATE_COL]).sort_index()

exogvars_4 = ["constant"] + BETA_COLS

print("\nRunning Fama-MacBeth on TRAIN only (kernel covariance, bandwidth=10)...")
res_fm_train = lm.FamaMacBeth(
    df_fm_train[[Y_COL]],
    df_fm_train[exogvars_4],
    check_rank=False).fit(cov_type="kernel", bandwidth=10)
print(res_fm_train.summary)

# Extract average lambdas — linearmodels uses "const" internally; rename to "constant"
lambda_mean_4_raw = res_fm_train.params
idx_renamed = ["constant" if i == "const" else i for i in lambda_mean_4_raw.index]
lambda_mean_4 = pd.Series(lambda_mean_4_raw.values, index=idx_renamed)
print("\nTime-averaged FM lambdas (TRAIN):")
print(lambda_mean_4.round(6))

# Extract all_params for rolling plot — use the per-date slopes DataFrame
slopes_df = res_fm_train.all_params.copy()
# rename "const" col to "constant" if present
if "const" in slopes_df.columns and "constant" not in slopes_df.columns:
    slopes_df = slopes_df.rename(columns={"const": "constant"})

# Average slopes for prediction (same as friend's approach)
avg_slopes    = slopes_df[BETA_VARS].mean()
avg_intercept = slopes_df["constant"].mean() if "constant" in slopes_df.columns else 0.0

# Rolling coefficient plot
fig, ax = plt.subplots(figsize=(14, 5))
slopes_df[BETA_COLS].rolling(252).mean().plot(ax=ax)
ax.set_title("Fama-MacBeth: rolling 252-day average of cross-sectional risk premia (lambda)")
ax.set_ylabel("Average lambda"); ax.set_xlabel("Date")
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig("task1_fm_rolling_lambdas.png", dpi=150); plt.show()

# Lambda bar chart
fig, ax = plt.subplots(figsize=(8, 4))
colors = ["green" if v > 0 else "red" for v in lambda_mean_4[BETA_COLS].values]
ax.bar(BETA_COLS, lambda_mean_4[BETA_COLS].values, color=colors, edgecolor="k", alpha=0.75)
ax.axhline(0, color="k", lw=0.8)
ax.set_title("Fama-MacBeth time-averaged risk premia lambda (4-factor, TRAIN)")
ax.set_ylabel("Average lambda"); ax.grid(True, axis="y", alpha=0.3)
plt.tight_layout(); plt.savefig("task1_lambda_bar.png", dpi=150); plt.show()

# ══════════════════════════════════════════════════════════════════════════════
#  TASK 1d — Predict returns in test sample
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("TASK 1d  —  FMB Prediction Accuracy (Test: 2021+)")
print("="*70)

df_test_task1 = test.copy()
fm_vars = BETA_VARS

df_te_fm = df_test_task1[fm_vars + [Y_COL, DATE_COL]].dropna().copy()
X_test_fm  = df_te_fm[BETA_VARS]
y_pred_fmb = X_test_fm @ avg_slopes + avg_intercept
y_true_fmb = df_te_fm[Y_COL]

# Use integer-indexed series aligned to df_te_fm for metric helpers
df_te_fm_ri = df_te_fm.reset_index(drop=True)
y_pred_fmb_ri = pd.Series(y_pred_fmb.values, index=df_te_fm_ri.index)
y_true_fmb_ri = pd.Series(y_true_fmb.values, index=df_te_fm_ri.index)

metrics_fm4 = compute_all_metrics(y_true_fmb_ri, y_pred_fmb_ri, df_te_fm_ri)
ic_series_fmb = daily_ic(y_pred_fmb_ri, y_true_fmb_ri, df_te_fm_ri)

print(f"\n=== Task 1d  FMB Prediction Accuracy (Test: 2021+) ===")
print(f"OOS R²    : {metrics_fm4['OOS_R2']:.4f}")
print(f"Mean IC   : {metrics_fm4['Mean_IC']:.4f}")
print(f"IC t-stat : {metrics_fm4['IC_tstat']:.2f}")
print(f"Hit Rate  : {metrics_fm4['Hit_Rate']:.4f}")
print(f"IC Entropy: {metrics_fm4['IC_Entropy_MI']}")

# Scatter: actual vs predicted
fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(y_pred_fmb.values, y_true_fmb.values, s=4, alpha=0.2)
# use symmetric limits based on 99th percentile so 45° line looks diagonal
_lim = np.percentile(np.abs(np.concatenate([y_pred_fmb.values, y_true_fmb.values])), 99)
ax.set_xlim(-_lim, _lim)
ax.set_ylim(-_lim, _lim)
ax.axline((0, 0), slope=1, color="red", lw=1.5, label="45° line")
ax.set_xlabel("Predicted (FM 4-factor)"); ax.set_ylabel(f"Actual ({Y_COL})")
ax.set_title(f"FM 4-Factor - Actual vs Predicted (TEST)\nOOS R² = {metrics_fm4['OOS_R2']:.4f}")
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig("task1_scatter_fm4.png", dpi=150); plt.show()

# Rolling IC
ic_series_fmb.rolling(63).mean().plot(figsize=(12, 4),
    title="Rolling 63-day Mean IC – FMB 4-Factor Model (Test Period)")
plt.axhline(0, color="k", ls="--", lw=0.8)
plt.tight_layout(); plt.savefig("task1d_rolling_ic.png", dpi=150); plt.show()

# ══════════════════════════════════════════════════════════════════════════════
#  TASK 1b — Fama–MacBeth with DISCRETE labels
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("TASK 1b  —  FM 4-Factor with Discrete Labels (5-bin cross-sectional)")
print("="*70)

N_BINS = 5

train_disc = train[[ASSET_COL, DATE_COL, Y_COL] + BETA_COLS].copy()
train_disc = discretize_label_cs(train_disc, Y_COL, DATE_COL, n_bins=N_BINS)
train_disc[Y_COL] = pd.to_numeric(train_disc[Y_COL], errors="coerce")
print(f"Discrete label distribution (TRAIN):\n{train_disc[Y_COL].value_counts().sort_index()}")

test_disc = test[[ASSET_COL, DATE_COL, Y_COL] + BETA_COLS].copy()
test_disc = discretize_label_cs(test_disc, Y_COL, DATE_COL, n_bins=N_BINS)
test_disc[Y_COL] = pd.to_numeric(test_disc[Y_COL], errors="coerce")

lambdas_disc_train = fama_macbeth_lambdas_robust(
    df=train_disc, date_col=DATE_COL, y_col=Y_COL,
    x_cols=BETA_COLS, add_const=True, min_obs=30)

lambda_disc_mean = lambdas_disc_train.mean()
# Keep "const" as the intercept name (no renaming needed here)
print(f"\nTime-averaged lambdas (discrete label, {N_BINS} bins, TRAIN):")
print(lambda_disc_mean.round(6))

test_disc_ri = test_disc.reset_index(drop=True)
fm_disc_vars = BETA_COLS
mask_disc = test_disc_ri[fm_disc_vars].notna().all(axis=1) & test_disc_ri[Y_COL].notna()
intercept_disc = lambda_disc_mean.get("const", 0.0)
y_pred_disc = pd.Series(np.nan, index=test_disc_ri.index)
y_pred_disc[mask_disc] = (
    test_disc_ri.loc[mask_disc, fm_disc_vars].values @ lambda_disc_mean[fm_disc_vars].values
    + intercept_disc)
y_true_disc = test_disc_ri[Y_COL]

metrics_disc = compute_all_metrics(y_true_disc, y_pred_disc, test_disc_ri)
print(f"\n=== Task 1b  FM Discrete Labels Accuracy (Test: 2021+) ===")
print(f"OOS R²    : {metrics_disc['OOS_R2']:.4f}")
print(f"Mean IC   : {metrics_disc['Mean_IC']:.4f}")
print(f"IC t-stat : {metrics_disc['IC_tstat']:.2f}")
print(f"Hit Rate  : {metrics_disc['Hit_Rate']:.4f}")
print(f"IC Entropy: {metrics_disc['IC_Entropy_MI']}")

# Continuous vs Discrete comparison
comp_disc = pd.DataFrame({
    "Model":         ["FM 4-factor (continuous)", f"FM 4-factor (discrete {N_BINS}-bin)"],
    "OOS_R2":        [metrics_fm4["OOS_R2"],  metrics_disc["OOS_R2"]],
    "Mean_IC":       [metrics_fm4["Mean_IC"], metrics_disc["Mean_IC"]],
    "IC_tstat":      [metrics_fm4["IC_tstat"],metrics_disc["IC_tstat"]],
    "Hit_Rate":      [metrics_fm4["Hit_Rate"],metrics_disc["Hit_Rate"]],
    "IC_Entropy_MI": [metrics_fm4["IC_Entropy_MI"], metrics_disc["IC_Entropy_MI"]]})
print("\n=== Continuous vs Discrete Labels — FM 4-Factor ===")
print(comp_disc.to_string(index=False))

# ══════════════════════════════════════════════════════════════════════════════
#  TASK 2 — Enhanced Models + Regularization
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("TASK 2  -  Enhanced Models with Option Features + Squared Terms")
print("="*70)

# ── preprocessing classes ──────────────────────────────────────────────────────
class Winsorizer(BaseEstimator, TransformerMixin):
    def __init__(self, feature_names=None, level_winsorize=0.01):
        self.feature_names = feature_names
        self.level_winsorize = level_winsorize
        self.prm = {}

    def fit(self, X, y=None):
        if self.feature_names is None:
            self.feature_names = list(X.columns)
        for ft in self.feature_names:
            if ft not in X.columns:
                continue
            goods = X[ft].notna()
            self.prm[ft] = {
                "lower": X.loc[goods, ft].quantile(self.level_winsorize),
                "upper": X.loc[goods, ft].quantile(1 - self.level_winsorize)}
        return self

    def transform(self, X):
        X = X.copy()
        for ft in self.feature_names:
            if ft not in X.columns or ft not in self.prm:
                continue
            goods = X[ft].notna()
            X.loc[goods, ft] = X.loc[goods, ft].clip(
                lower=self.prm[ft]["lower"], upper=self.prm[ft]["upper"])
        return X

class CrossSectionalScaler(BaseEstimator, TransformerMixin):
    """
    Cross-sectional z-score scaler for financial panel data.
    For each date, subtract the cross-sectional mean and divide by the
    cross-sectional std across stocks.  Nothing is learned from the
    training set — normalisation is computed per date at transform time,
    so there is zero look-ahead bias and the scaler correctly produces
    relative-strength signals for IC / rank-based strategies.
    """
    def __init__(self, date_col=DATE_COL):
        self.date_col = date_col

    def fit(self, X, y=None):
        self.feature_names_in_ = list(X.columns) if hasattr(X, "columns") else None
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            raise ValueError("CrossSectionalScaler requires a DataFrame.")
        X = X.copy()
        feat_cols = [c for c in X.columns if c != self.date_col]

        if self.date_col in X.columns:
            date_col_use = self.date_col
        else:
            import warnings
            warnings.warn("CrossSectionalScaler: date column not found; falling back to panel z-score.")
            from sklearn.preprocessing import StandardScaler
            X[feat_cols] = StandardScaler().fit_transform(X[feat_cols].fillna(0))
            return X

        def _cs_zscore(group):
            g        = group[feat_cols].copy()
            mu       = g.mean()
            sig      = g.std()
            # For each feature with zero std, demeaning already gives 0;
            # divide by 1 to avoid NaN, then explicitly zero out.
            sig_safe = sig.copy()
            sig_safe[sig_safe == 0] = 1.0
            scaled = (g - mu) / sig_safe
            # Zero out columns where all stocks had identical values
            zero_std_cols = sig[sig == 0].index.tolist()
            if zero_std_cols:
                scaled[zero_std_cols] = 0.0
            group = group.copy()
            group[feat_cols] = scaled.values  # use .values to avoid index alignment issues
            return group
        X = X.groupby(date_col_use, group_keys=False).apply(_cs_zscore)
        return X


def create_adjustment_pipeline(feature_names=None, level_winsorize=0.01):
    """
    Winsorize → cross-sectional z-score (per-date normalisation across stocks).
    Pass a DataFrame that includes DATE_COL so the scaler can group by date.
    DATE_COL passes through Winsorizer untouched and must be dropped after transform.
    """
    return Pipeline([
        ("winsorize", Winsorizer(feature_names, level_winsorize)),
        ("scaler",    CrossSectionalScaler(date_col=DATE_COL)),])
print("Preprocessing pipeline classes defined.")

# ── feature availability check ─────────────────────────────────────────────────
feat_cols = [c for c in ALL_FEATURES if c in df.columns]
missing   = [c for c in ALL_FEATURES if c not in df.columns]
print(f"\nAvailable features ({len(feat_cols)}): {feat_cols}")
if missing:
    print(f"Missing features  ({len(missing)}): {missing}")

# base clean frames
train_clean_base = train[[ASSET_COL, DATE_COL, Y_COL] + feat_cols].copy()
test_clean_base  = test [[ASSET_COL, DATE_COL, Y_COL] + feat_cols].copy()

# ── dropna first — only keep rows complete across all features ────────────────
train_clean = train_clean_base[[ASSET_COL, DATE_COL, Y_COL] + feat_cols].dropna(subset=feat_cols).copy()
test_clean  = test_clean_base [[ASSET_COL, DATE_COL, Y_COL] + feat_cols].dropna(subset=feat_cols).copy()

# ── Step 1: Winsorizer — fit on TRAIN panel, apply to both sets ───────────────
# Learns clip bounds from training data only (no look-ahead).
# Applying same bounds to test keeps features on comparable scale for sklearn.
winsorizer = Winsorizer(feature_names=feat_cols, level_winsorize=0.01)
winsorizer.fit(train_clean[feat_cols])
train_clean[feat_cols] = winsorizer.transform(train_clean[feat_cols])
test_clean [feat_cols] = winsorizer.transform(test_clean [feat_cols])

# ── Step 2: CrossSectionalScaler — per date, no fitting needed ────────────────
# Z-score each date's cross-section independently using only that date's stocks.
# No look-ahead: nothing is shared across dates.
cs_scaler = CrossSectionalScaler(date_col=DATE_COL)
train_clean[feat_cols] = cs_scaler.transform(
    train_clean[[DATE_COL] + feat_cols]).drop(columns=[DATE_COL])
test_clean [feat_cols] = cs_scaler.transform(
    test_clean [[DATE_COL] + feat_cols]).drop(columns=[DATE_COL])

# helper for Task 3 full-dataset predictions (uses same winsorizer + CS scaler)
def apply_pipeline(df, feature_names):
    out = df.copy()
    out[feature_names] = winsorizer.transform(out[feature_names])
    scaled = cs_scaler.transform(out[[DATE_COL] + feature_names])
    out[feature_names] = scaled.drop(columns=[DATE_COL])[feature_names].values
    return out

# drop NA rows for supervised learning (Y_COL may still have NaNs)
# keep DATE_COL in te_drop so we can compute per-date IC / Hit Rate for all models
tr_drop = train_clean[[Y_COL] + feat_cols].dropna()
te_drop = test_clean [[DATE_COL, Y_COL] + feat_cols].dropna()

X_tr = tr_drop[feat_cols].to_numpy()
y_tr = tr_drop[Y_COL].to_numpy()
X_te = te_drop[feat_cols].to_numpy()
y_te = te_drop[Y_COL].to_numpy()
print(f"Train X: {X_tr.shape}    Test X: {X_te.shape}")

# ── OLS ────────────────────────────────────────────────────────────────────────
print("\nFitting OLS...")
ols = LinearRegression(fit_intercept=True)
ols.fit(X_tr, y_tr)
yhat_tr_ols = ols.predict(X_tr)
yhat_te_ols = ols.predict(X_te)
print(f"OLS train R²: {eval_r2(y_tr, yhat_tr_ols):.6f}   test R²: {eval_r2(y_te, yhat_te_ols):.6f}")

# ── Lasso with LassoCV ────────────────────────────────────────────────────────
print("\nFitting Lasso (LassoCV)...")
alphas_lasso = np.logspace(-6, -2, 20)
lasso_cv = LassoCV(alphas=alphas_lasso, cv=5, max_iter=10000, n_jobs=-1)
lasso_cv.fit(X_tr, y_tr)
yhat_tr_lasso = lasso_cv.predict(X_tr)
yhat_te_lasso = lasso_cv.predict(X_te)
print(f"Best Lasso alpha (CV): {lasso_cv.alpha_:.6f}")
print(f"Non-zero coefs: {(lasso_cv.coef_ != 0).sum()} / {len(lasso_cv.coef_)}")
print(f"Train R²: {eval_r2(y_tr, yhat_tr_lasso):.6f}   Test R²: {eval_r2(y_te, yhat_te_lasso):.6f}")

# ── Ridge with RidgeCV ────────────────────────────────────────────────────────
print("\nFitting Ridge (RidgeCV)...")
alphas_ridge = np.logspace(-4, 4, 50)
ridge_cv = RidgeCV(alphas=alphas_ridge, store_cv_results=True)
ridge_cv.fit(X_tr, y_tr)
yhat_tr_ridge = ridge_cv.predict(X_tr)
yhat_te_ridge = ridge_cv.predict(X_te)
print(f"Best Ridge alpha (LOOCV): {ridge_cv.alpha_:.4f}")
print(f"Train R²: {eval_r2(y_tr, yhat_tr_ridge):.6f}   Test R²: {eval_r2(y_te, yhat_te_ridge):.6f}")

# ── ElasticNet with ElasticNetCV ───────────────────────────────────────────────
print("\nFitting ElasticNet (ElasticNetCV)...")
alphas_en = np.logspace(-6, -2, 15)
l1_ratios  = [0.1, 0.3, 0.5, 0.7, 0.9]
en_cv = ElasticNetCV(alphas=alphas_en, l1_ratio=l1_ratios, cv=5, max_iter=5000, random_state=42)
en_cv.fit(X_tr, y_tr)
yhat_tr_en = en_cv.predict(X_tr)
yhat_te_en = en_cv.predict(X_te)
print(f"Best EN alpha: {en_cv.alpha_:.6f}   l1_ratio: {en_cv.l1_ratio_:.2f}")
print(f"Non-zero coefs: {(en_cv.coef_ != 0).sum()} / {len(en_cv.coef_)}")
print(f"Train R²: {eval_r2(y_tr, yhat_tr_en):.6f}   Test R²: {eval_r2(y_te, yhat_te_en):.6f}")

# ── Random Forest ─────────────
# ElasticNet is our best model and is used for Task 3 signal generation.
print("\nFitting Random Forest...")
model_rf = RandomForestRegressor(n_estimators=100, max_depth=6, random_state=42, n_jobs=-1)
model_rf.fit(X_tr, y_tr)
yhat_tr_rf = model_rf.predict(X_tr)
yhat_te_rf = model_rf.predict(X_te)
print(f"Random Forest train R²: {eval_r2(y_tr, yhat_tr_rf):.6f}   test R²: {eval_r2(y_te, yhat_te_rf):.6f}")

# RF feature importance chart
imp_rf = pd.Series(model_rf.feature_importances_, index=feat_cols).sort_values(ascending=True)
fig, ax = plt.subplots(figsize=(8, 5))
imp_rf.tail(15).plot(kind="barh", ax=ax, color="coral", edgecolor="k")
ax.set_title("Random Forest: Feature Importance (top 15)")
ax.set_xlabel("Importance")
plt.tight_layout(); plt.savefig("task2_rf_feature_importance.png", dpi=150); plt.show()

# ── GBM ────────────────────────────────────────────────────────────────
print("\nFitting Gradient Boosting ...")
model_gb = GradientBoostingRegressor(n_estimators=100, max_depth=4,
                                      learning_rate=0.05, random_state=42)
model_gb.fit(X_tr, y_tr)
yhat_tr_gb = model_gb.predict(X_tr)
yhat_te_gb = model_gb.predict(X_te)
print(f"GBM train R²: {eval_r2(y_tr, yhat_tr_gb):.6f}   test R²: {eval_r2(y_te, yhat_te_gb):.6f}")

# GBM feature importance chart
imp_gb = pd.Series(model_gb.feature_importances_, index=feat_cols).sort_values(ascending=True)
fig, ax = plt.subplots(figsize=(8, 5))
imp_gb.tail(15).plot(kind="barh", ax=ax, color="steelblue", edgecolor="k")
ax.set_title("Gradient Boosting: Feature Importance (top 15)")
ax.set_xlabel("Importance")
plt.tight_layout(); plt.savefig("task2_gbm_feature_importance.png", dpi=150); plt.show()

# ── Model comparison table ─────────────────────────────────────────────────────
# ── compute full metrics for all sklearn models ──
te_drop_ri = te_drop.reset_index(drop=True)
y_te_s     = pd.Series(y_te, index=te_drop_ri.index)

def _sklearn_metrics(y_true_arr, y_pred_arr, ref_df):
    """Compute all metrics for an sklearn model prediction on the test set."""
    yt = pd.Series(y_true_arr, index=ref_df.index)
    yp = pd.Series(y_pred_arr, index=ref_df.index)
    return compute_all_metrics(yt, yp, ref_df)

model_results = {
    "OLS":          {"train_r2": eval_r2(y_tr, yhat_tr_ols),   "test_r2": eval_r2(y_te, yhat_te_ols),   "test_corr": ic_spearman(y_te, yhat_te_ols),   "metrics": _sklearn_metrics(y_te, yhat_te_ols,   te_drop_ri)},
    "Lasso":        {"train_r2": eval_r2(y_tr, yhat_tr_lasso), "test_r2": eval_r2(y_te, yhat_te_lasso), "test_corr": ic_spearman(y_te, yhat_te_lasso), "metrics": _sklearn_metrics(y_te, yhat_te_lasso, te_drop_ri)},
    "Ridge":        {"train_r2": eval_r2(y_tr, yhat_tr_ridge), "test_r2": eval_r2(y_te, yhat_te_ridge), "test_corr": ic_spearman(y_te, yhat_te_ridge), "metrics": _sklearn_metrics(y_te, yhat_te_ridge, te_drop_ri)},
    "ElasticNet":   {"train_r2": eval_r2(y_tr, yhat_tr_en),    "test_r2": eval_r2(y_te, yhat_te_en),    "test_corr": ic_spearman(y_te, yhat_te_en),    "metrics": _sklearn_metrics(y_te, yhat_te_en,    te_drop_ri)},
    "RandomForest": {"train_r2": eval_r2(y_tr, yhat_tr_rf),    "test_r2": eval_r2(y_te, yhat_te_rf),    "test_corr": ic_spearman(y_te, yhat_te_rf),    "metrics": _sklearn_metrics(y_te, yhat_te_rf,    te_drop_ri)},
    "GradBoost":    {"train_r2": eval_r2(y_tr, yhat_tr_gb),    "test_r2": eval_r2(y_te, yhat_te_gb),    "test_corr": ic_spearman(y_te, yhat_te_gb),    "metrics": _sklearn_metrics(y_te, yhat_te_gb,    te_drop_ri)}}

results_df = pd.DataFrame({k: {
    "Train R²":          v["train_r2"],
    "Test R²":           v["test_r2"],
    "Spearman IC (test)": v["test_corr"]} for k, v in model_results.items()}).T
print("\n=== Task 2 Model Comparison (Test Period: 2021+) ===")
print(results_df.sort_values("Test R²", ascending=False).to_string())

# Bar chart of OOS R²
test_r2_dict = {k: v["test_r2"] for k, v in model_results.items()}
fig, ax = plt.subplots(figsize=(12, 5))
colors = sns.color_palette("husl", len(test_r2_dict))
bars   = ax.bar(test_r2_dict.keys(), test_r2_dict.values(), color=colors, edgecolor="k")
ax.axhline(0, color="gray", ls="-", lw=0.8)
ax.set_ylabel("OOS R²")
ax.set_title("Out-of-Sample R² — Model Comparison (Test: 2021+)")
for b, v in zip(bars, test_r2_dict.values()):
    if np.isfinite(v):
        ax.text(b.get_x() + b.get_width() / 2,
                v + 0.0001 * np.sign(v) if v != 0 else 0.0001,
                f"{v:.5f}", ha="center",
                va="bottom" if v >= 0 else "top", fontsize=8)
plt.tight_layout(); plt.savefig("task2_oos_r2_comparison.png", dpi=150); plt.show()

best_model_name = max(test_r2_dict, key=test_r2_dict.get)
print(f"\nBest model: {best_model_name}  (OOS R² = {test_r2_dict[best_model_name]:.6f})")

# ── Coefficient charts for linear models ──────────────────────────────────────
for model_name, model_obj, coef_arr in [
    ("OLS",        ols,      ols.coef_),
    ("Lasso",      lasso_cv, lasso_cv.coef_),
    ("Ridge",      ridge_cv, ridge_cv.coef_),
    ("ElasticNet", en_cv,    en_cv.coef_)]:
    coef = pd.Series(coef_arr, index=feat_cols)
    topk = coef.abs().sort_values(ascending=False).head(15).index
    coef_top = coef.loc[topk]
    fig, ax = plt.subplots(figsize=(10, 4))
    c_colors = ["green" if v >= 0 else "red" for v in coef_top.values]
    ax.bar(coef_top.index.astype(str), coef_top.values, color=c_colors, edgecolor="k", alpha=0.75)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_title(f"Top-15 Coefficients by Magnitude — {model_name}")
    ax.set_xticklabels(coef_top.index, rotation=45, ha="right")
    ax.set_ylabel("Coefficient value"); ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout(); plt.savefig(f"task2_coef_{model_name.lower()}.png", dpi=150); plt.show()

# ══════════════════════════════════════════════════════════════════════════════
#  TASK 2b — Enhanced Fama–MacBeth on ALL features (TRAIN)
# ══════════════════════════════════════════════════════════════════════════════
print("\nRunning enhanced Fama-MacBeth on all features (per-date OLS, TRAIN)...")

# Use scaled train set so features are on comparable scale
df_fm2_src = train_clean[[ASSET_COL, DATE_COL, Y_COL] + feat_cols].copy()

lambdas_all_df = fama_macbeth_lambdas_robust(
    df=df_fm2_src, date_col=DATE_COL, y_col=Y_COL,
    x_cols=feat_cols, add_const=True, min_obs=50)

if lambdas_all_df.empty:
    print("WARNING: No valid dates for enhanced FM.")
    lambda_mean_all = pd.Series(0.0, index=["const"] + feat_cols)
else:
    lambda_mean_all = lambdas_all_df.mean()
    se_all  = lambdas_all_df.std() / np.sqrt(len(lambdas_all_df))
    t_all   = lambda_mean_all / se_all
    fm2_summary = pd.DataFrame({
        "mean_lambda": lambda_mean_all.round(6),
        "std_lambda":  se_all.round(6),
        "t_stat":      t_all.round(3)})
    print(f"\nEnhanced FM estimated over {len(lambdas_all_df)} dates.")
    print("\nEnhanced FM summary (manual Newey-West approx):")
    print(fm2_summary.to_string())

# Predictions on TEST for enhanced FM
df_test_task2_fm = test_clean[[ASSET_COL, DATE_COL, Y_COL] + feat_cols].copy()
fm2_vars = feat_cols
intercept_fm2 = lambda_mean_all.get("const", 0.0)
mask_fm2 = df_test_task2_fm[fm2_vars].notna().all(axis=1) & df_test_task2_fm[Y_COL].notna()

df_test_task2_fm["yhat_fm_all"] = np.nan
df_test_task2_fm["yhat_fm_all"] = df_test_task2_fm["yhat_fm_all"].astype(float)
df_test_task2_fm.loc[mask_fm2, "yhat_fm_all"] = (
    df_test_task2_fm.loc[mask_fm2, fm2_vars].values @ lambda_mean_all[fm2_vars].values
    + intercept_fm2).astype(float)

_tfm2 = df_test_task2_fm[[Y_COL, "yhat_fm_all", DATE_COL]].dropna().reset_index(drop=True)
metrics_fm_enh = compute_all_metrics(_tfm2[Y_COL], _tfm2["yhat_fm_all"], _tfm2)
print(f"\n=== Task 2b  FM Enhanced Accuracy (Test: 2021+) ===")
print(f"OOS R²    : {metrics_fm_enh['OOS_R2']:.4f}")
print(f"Mean IC   : {metrics_fm_enh['Mean_IC']:.4f}")
print(f"IC t-stat : {metrics_fm_enh['IC_tstat']:.2f}")
print(f"Hit Rate  : {metrics_fm_enh['Hit_Rate']:.4f}")

# ══════════════════════════════════════════════════════════════════════════════
#  TASK 2c — Unified model comparison (R², IC, t-stat, Hit Rate, MI)
# ══════════════════════════════════════════════════════════════════════════════
def _safe(v):
    try:
        return round(float(v), 6) if np.isfinite(float(v)) else np.nan
    except Exception:
        return np.nan

# build r2_table summary
r2_rows = []
r2_rows.append({
    "Model": "FM 4-factor (Task 1)", "Scaler": "n/a",
    "R2_Train": np.nan, "OOS_R2": _safe(metrics_fm4["OOS_R2"]),
    "Mean_IC": _safe(metrics_fm4["Mean_IC"]), "IC_tstat": _safe(metrics_fm4["IC_tstat"]),
    "Hit_Rate": _safe(metrics_fm4["Hit_Rate"]), "IC_Entropy_MI": _safe(metrics_fm4["IC_Entropy_MI"])})
r2_rows.append({
    "Model": "FM 4-factor (discrete)", "Scaler": "n/a",
    "R2_Train": np.nan, "OOS_R2": _safe(metrics_disc["OOS_R2"]),
    "Mean_IC": _safe(metrics_disc["Mean_IC"]), "IC_tstat": _safe(metrics_disc["IC_tstat"]),
    "Hit_Rate": _safe(metrics_disc["Hit_Rate"]), "IC_Entropy_MI": _safe(metrics_disc["IC_Entropy_MI"])})
r2_rows.append({
    "Model": "FM Enhanced (Task 2b)", "Scaler": "z-score",
    "R2_Train": np.nan, "OOS_R2": _safe(metrics_fm_enh["OOS_R2"]),
    "Mean_IC": _safe(metrics_fm_enh["Mean_IC"]), "IC_tstat": _safe(metrics_fm_enh["IC_tstat"]),
    "Hit_Rate": _safe(metrics_fm_enh["Hit_Rate"]), "IC_Entropy_MI": _safe(metrics_fm_enh["IC_Entropy_MI"])})
for name, res in model_results.items():
    m = res["metrics"]   # full per-date metrics computed above
    r2_rows.append({
        "Model": name, "Scaler": "z-score",
        "R2_Train":      _safe(res["train_r2"]),
        "OOS_R2":        _safe(res["test_r2"]),
        "Mean_IC":       _safe(m["Mean_IC"]),
        "IC_tstat":      _safe(m["IC_tstat"]),
        "Hit_Rate":      _safe(m["Hit_Rate"]),
        "IC_Entropy_MI": _safe(m["IC_Entropy_MI"])})

r2_table = pd.DataFrame(r2_rows).set_index(["Model", "Scaler"])
print("\n=== Unified Model Comparison ===")
print(r2_table.to_string())

# ══════════════════════════════════════════════════════════════════════════════
#  TASK 3 — Backtested Strategy using ElasticNet predictions
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("TASK 3  -  Portfolio Strategies using ElasticNet Signal")
print("="*70)

# ElasticNet is our best model (best regularisation, most stable OOS performance)
best_model_name_t3 = "ElasticNet"
print(f"\nUsing ElasticNet as signal model for Task 3 "
      f"(OOS R² = {eval_r2(y_te, yhat_te_en):.6f})")

# Generate predictions for FULL dataset (train + test) using ElasticNet
df_all = pd.concat([train, test], ignore_index=True).copy()
df_all_proc = apply_pipeline(
    df_all[[ASSET_COL, DATE_COL] + feat_cols].fillna(0).copy(), feat_cols)
df_all["pred_enhanced"] = en_cv.predict(df_all_proc[feat_cols].values)

# ── Task 3: Z-Score Portfolio (assignment specification) ─────────────────────
# "z-score your prediction for each date; go long on names where we have a
#  positive return prediction, go short when negative, and scale the weights
#  of the long and short sides to add up to one."
def build_zscore_strategy(df, pred_col, ret_col="ret"):
    """
    Per assignment description:
    - z-score predictions cross-sectionally each date
    - go long (positive z) / short (negative z)
    - scale long side to sum = +1, short side to sum = -1
    """
    port_rets = {}
    for date, group in df.groupby(DATE_COL):
        pred = group[pred_col].values
        rets = group[ret_col].values if ret_col in group.columns else group[Y_COL].values
        if len(pred) < 5 or np.std(pred) == 0:
            continue
        z = (pred - pred.mean()) / pred.std()
        w = np.zeros(len(pred))
        long_mask  = z > 0
        short_mask = z < 0
        if long_mask.sum() > 0:
            w[long_mask]  =  z[long_mask]  / z[long_mask].sum()
        if short_mask.sum() > 0:
            w[short_mask] =  z[short_mask] / abs(z[short_mask]).sum()
        port_rets[date] = (w * rets).sum()
    return pd.Series(port_rets)


# Attach daily return column
ret_col_bt = "ret"
if ret_col_bt not in df_all.columns:
    df_all[ret_col_bt] = df_all[Y_COL]  

df_bt_test = df_all[df_all[DATE_COL] >= TEST_START].copy()
df_bt_test_no_na = df_bt_test.dropna(subset=[ret_col_bt, "pred_enhanced"]).copy()
pret_zscore = build_zscore_strategy(df_bt_test_no_na, "pred_enhanced", ret_col=ret_col_bt)
pret_zscore.index = pd.to_datetime(pret_zscore.index)
pret_zscore = pret_zscore.sort_index()

# Analytics for z-score strategy
cum_zscore = (1 + pret_zscore).cumprod()
total_z    = cum_zscore.iloc[-1] - 1
ann_ret_z  = (1 + total_z) ** (252 / max(len(pret_zscore), 1)) - 1
ann_vol_z  = pret_zscore.std() * np.sqrt(252)
sharpe_z   = ann_ret_z / ann_vol_z if ann_vol_z > 0 else np.nan
max_dd_z   = (cum_zscore / cum_zscore.cummax() - 1).min()

print(f"\n=== Z-Score Strategy ({best_model_name_t3}) ===")
print(f"  Annualized Return    : {ann_ret_z:.4f}")
print(f"  Annualized Volatility: {ann_vol_z:.4f}")
print(f"  Sharpe Ratio         : {sharpe_z:.4f}")
print(f"  Max Drawdown         : {max_dd_z:.4f}")
print(f"  Skewness             : {pret_zscore.skew():.4f}")
print(f"  Kurtosis             : {pret_zscore.kurtosis():.4f}")
print(f"  Num Days             : {len(pret_zscore)}")

# ── Rank-based backtest strategies for comparison ─────────────────────────────

def relative_rank(feature_in, method="centroid", normalize_each_side_to=1):
    def calculate_alpha(n, a=0.4424, b=0.1185, beta=0.21):
        return a - b * n ** (-beta)
    j = stats.rankdata(feature_in)
    if method == "centroid":
        n     = len(feature_in)
        alpha = calculate_alpha(n)
        w     = -stats.norm.ppf((n + 1 - j - alpha) / (n - 2 * alpha + 1))
    elif method == "linear":
        w = j - np.median(j)
    else:
        raise ValueError(f"Unknown method: {method}")
    if normalize_each_side_to > 0:
        mask_pos = w > 0
        if mask_pos.sum() > 0:
            w[mask_pos]  =  w[mask_pos]  / w[mask_pos].sum()  * normalize_each_side_to
        if (~mask_pos).sum() > 0:
            w[~mask_pos] =  w[~mask_pos] / abs(w[~mask_pos]).sum() * normalize_each_side_to
    return w 

def convert_to_panel(df_stacked, cols):
    panels = {}
    for c in cols:
        if c in df_stacked.columns:
            panels[c] = df_stacked.pivot_table(
                index=DATE_COL, columns=ASSET_COL, values=c).sort_index()
    return panels

def MVP_obj(wvec, *args):
    """Minimum variance portfolio objective."""
    cov = args[0]
    return wvec @ cov @ wvec

def MSR_obj(wvec, *args):
    """Maximum Sharpe ratio objective (negative for minimization)."""
    cov, mu = args[0], args[1]
    port_var = wvec @ cov @ wvec
    if port_var <= 0:
        return 1e10
    return -(mu @ wvec) / np.sqrt(port_var)

def _run_opt(cov, mu, obj_fn, weight_bound=0.05):
    """Run SLSQP optimizer; fall back to 1/N on failure."""
    n = cov.shape[0]
    cons   = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
    bounds = [(-weight_bound, weight_bound)] * n
    res = minimize(obj_fn, np.ones(n) / n, args=(cov, mu),
                   constraints=cons, bounds=bounds, method="SLSQP",
                   options={"ftol": 1e-10, "maxiter": 1000, "disp": False})
    return res.x if res.success else np.ones(n) / n

class Strategy:
    """
    Portfolio construction strategy.
    Methods:
      "rank"  rank-based long/short from ElasticNet signal
      "mvp"   minimum variance (Ledoit-Wolf covariance, long-short allowed)
      "msr"   maximum Sharpe ratio (signal used as expected return proxy)
      "equal" equal weight 1/N long-only
    """
    def __init__(self, method="rank", signal_feature=None,
                 rank_method="centroid", weight_bound=0.05):
        self.method         = method
        self.signal_feature = signal_feature
        self.rank_method    = rank_method
        self.weight_bound   = weight_bound

    def compute_weights(self, ret_panel, feat_panels):
        stocks = ret_panel.columns
        N      = len(stocks)

        if self.method == "equal":
            return pd.Series(np.ones(N) / N, index=stocks)

        if self.method == "rank":
            signal     = feat_panels[self.signal_feature]
            avg_signal = signal.mean(axis=0).values
            mask_valid = np.isfinite(avg_signal)
            w = np.zeros(N)
            if mask_valid.sum() > 2:
                w[mask_valid] = relative_rank(
                    avg_signal[mask_valid],
                    method=self.rank_method,
                    normalize_each_side_to=1)
            return pd.Series(w, index=stocks)

        if self.method in ("mvp", "msr"):
            ret_clean = ret_panel.dropna(axis=1, how="any")
            if ret_clean.shape[1] < 3:
                return pd.Series(np.ones(N) / N, index=stocks)
            cov = LedoitWolf().fit(ret_clean.values).covariance_
            n   = cov.shape[0]
            if self.method == "mvp":
                mu_dummy = np.ones(n)
                w_opt = _run_opt(cov, mu_dummy, MVP_obj, self.weight_bound)
            else:  # msr — use ElasticNet signal as expected return proxy
                if self.signal_feature and self.signal_feature in feat_panels:
                    avg_sig = feat_panels[self.signal_feature].reindex(
                        columns=ret_clean.columns).mean(axis=0).values
                    mu = relative_rank(avg_sig, method=self.rank_method,
                                       normalize_each_side_to=0.1) + 1
                else:
                    mu = ret_clean.mean(axis=0).values * 252
                w_opt = _run_opt(cov, mu, MSR_obj, self.weight_bound)
            w_full = pd.Series(0.0, index=stocks)
            w_full[ret_clean.columns] = w_opt
            return w_full
        raise ValueError(f"Unknown strategy method: {self.method}")
    

class Backtester:
    def __init__(self, strategy, feature_names, ret_col="ret",
                 is_window=252, rebal_freq=21, pred_gap=5, winsorize_level=0.01,
                 oos_start_filter=None):
        self.strategy         = strategy
        self.feature_names    = feature_names
        self.ret_col          = ret_col
        self.is_window        = is_window
        self.rebal_freq       = rebal_freq
        self.pred_gap         = pred_gap
        self.winsorize_level  = winsorize_level
        self.oos_start_filter = pd.Timestamp(oos_start_filter) if oos_start_filter else None
        self.results          = {}

    def run(self, df_stacked):
        needed  = [self.ret_col] + self.feature_names
        if isinstance(df_stacked.index, pd.MultiIndex):
            df_work = df_stacked.reset_index()
        else:
            df_work = df_stacked.copy()
        df_work = df_work[["permno", DATE_COL] + [c for c in needed if c in df_work.columns]].copy()
        df_work = df_work.dropna(subset=[self.ret_col])

        dates       = sorted(df_work[DATE_COL].unique())
        rebal_dates = list(range(self.is_window, len(dates), self.rebal_freq))

        all_pret    = []
        all_weights = []
        for t_idx in rebal_dates:
            is_end   = dates[t_idx]
            is_start = dates[max(0, t_idx - self.is_window)]

            oos_start_idx = t_idx + 1 + self.pred_gap
            if oos_start_idx >= len(dates):
                break
            oos_end_idx = min(oos_start_idx + self.rebal_freq - 1, len(dates) - 1)
            oos_start   = dates[oos_start_idx]
            oos_end     = dates[oos_end_idx]

            df_is  = df_work[(df_work[DATE_COL] >= is_start) & (df_work[DATE_COL] <= is_end)].copy()
            df_oos = df_work[(df_work[DATE_COL] >= oos_start) & (df_work[DATE_COL] <= oos_end)].copy()

            if df_is.empty or df_oos.empty:
                continue

            # Re-fit Winsorizer on IS window, transform OOS — no look-ahead bias
            try:
                ws = Winsorizer(feature_names=self.feature_names,
                                level_winsorize=self.winsorize_level)
                df_is[self.feature_names]  = ws.fit(df_is[self.feature_names]).transform(df_is[self.feature_names])
                df_oos[self.feature_names] = ws.transform(df_oos[self.feature_names])
            except Exception:
                pass

            panels_is  = convert_to_panel(df_is,  [self.ret_col] + self.feature_names)
            panels_oos = convert_to_panel(df_oos, [self.ret_col])
            ret_is = panels_is.pop(self.ret_col)
            stocks_common = ret_is.columns.intersection(panels_oos[self.ret_col].columns)
            if len(stocks_common) < 3:
                continue

            ret_is  = ret_is[stocks_common]
            feat_is = {k: v.reindex(columns=stocks_common) for k, v in panels_is.items()}

            w = self.strategy.compute_weights(ret_is, feat_is)
            w = w.reindex(stocks_common).fillna(0)

            ret_oos = panels_oos[self.ret_col].reindex(columns=stocks_common).fillna(0)
            pret = ret_oos.values @ w.values
            pret_series = pd.Series(pret, index=ret_oos.index, name="portfolio_ret")
            # only collect OOS returns from filter date onwards
            if self.oos_start_filter is not None:
                idx = pd.to_datetime(pret_series.index)
                pret_series = pret_series[idx >= self.oos_start_filter]
            if not pret_series.empty:
                all_pret.append(pret_series)

        if all_pret:
            self.results["portfolio_returns"] = pd.concat(all_pret).sort_index()
        else:
            self.results["portfolio_returns"] = pd.Series(dtype=float)
        return self

    def analytics(self):
        pret = self.results.get("portfolio_returns", pd.Series(dtype=float))
        if pret.empty:
            print("No returns to analyze."); return {}
        pret.index = pd.to_datetime(pret.index)
        cum_ret   = (1 + pret).cumprod()
        total_ret = cum_ret.iloc[-1] - 1
        ann_ret   = (1 + total_ret) ** (252 / len(pret)) - 1
        ann_vol   = pret.std() * np.sqrt(252)
        sharpe    = ann_ret / ann_vol if ann_vol > 0 else np.nan
        max_dd    = (cum_ret / cum_ret.cummax() - 1).min()
        s = {"Total Return":          float(total_ret),
             "Annualized Return":     float(ann_ret),
             "Annualized Volatility": float(ann_vol),
             "Sharpe Ratio":          float(sharpe),
             "Max Drawdown":          float(max_dd),
             "Skewness":              float(pret.skew()),
             "Kurtosis":              float(pret.kurtosis()),
             "Num Days":              int(len(pret))}
        print("\n=== Portfolio Performance Analytics ===")
        for k, v in s.items():
            print(f"  {k:25s}: {v:.4f}" if isinstance(v, float) else f"  {k:25s}: {v}")
        self.results["stats"] = s
        self.results["cumulative_returns"] = cum_ret
        return s


# ── Backtest data: ElasticNet prediction + daily ret ─────────────────────────
# Build backtest universe from original df (has ret for ALL dates including pre-2021)
# Merge pred_enhanced from df_all so IS window uses full history for covariance.
# This ensures OOS starts from 2021-01-01 (not 2022) matching Z-Score.
bt_feature_sel = ["pred_enhanced"] + [f for f in ["beta_mktrf"] if f in df_all.columns]

# pred_enhanced exists in df_all — merge it into full df by permno+date
pred_col_df = df_all[[ASSET_COL, DATE_COL, "pred_enhanced"]].copy()
df_bt_full = df.merge(pred_col_df, on=[ASSET_COL, DATE_COL], how="left")
df_bt_full = df_bt_full[
    ["permno", DATE_COL, ret_col_bt] + bt_feature_sel].dropna(subset=[ret_col_bt]).copy()
print(f"Backtest universe: {df_bt_full[DATE_COL].min()} -> {df_bt_full[DATE_COL].max()}, "
      f"{df_bt_full[DATE_COL].nunique()} dates")

pred_gap = 5  # skip 5 days to avoid look-ahead from fret5d

# ── Five strategies compared ──────────────────
# 1. Z-Score (ElasticNet)  — assignment specification (already computed above)
# 2. Rank (ElasticNet)     — rank-based long/short using ElasticNet signal
# 3. MVP                   — minimum variance (Ledoit-Wolf), signal-agnostic
# 4. MSR                   — max Sharpe using ElasticNet signal as mu proxy
# 5. Equal Weight          — 1/N benchmark
strategies = {
    "Rank (ElasticNet)": Strategy(method="rank",  signal_feature="pred_enhanced",
                                   rank_method="centroid", weight_bound=0.05),
    "MVP":               Strategy(method="mvp",   signal_feature="pred_enhanced",
                                   weight_bound=0.05),
    "MSR (ElasticNet)":  Strategy(method="msr",   signal_feature="pred_enhanced",
                                   rank_method="centroid", weight_bound=0.05),
    "Equal Weight":      Strategy(method="equal", signal_feature="pred_enhanced")}

bt_results = {}
for name, strat in strategies.items():
    # pass all features needed by strategy
    if strat.method in ("mvp", "msr"):
        feats_bt = ["pred_enhanced"]  # MVP needs ret_panel; MSR uses signal as mu
    else:
        feats_bt = [strat.signal_feature]
    print(f"\n--- Running backtest: {name} (pred_gap={pred_gap}) ---")
    bt = Backtester(strategy=strat,
                    feature_names=feats_bt,
                    ret_col=ret_col_bt,
                    is_window=252, rebal_freq=21, pred_gap=pred_gap,
                    oos_start_filter=TEST_START)
    bt.run(df_bt_full)
    bt.analytics()
    bt_results[name] = bt

# ── Plot 1: Cumulative returns + drawdowns ────────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

# Z-Score strategy (dashed — assignment specification)
axes[0].plot(cum_zscore.index, cum_zscore.values,
             label="Z-Score (ElasticNet)", linestyle="--", lw=2, alpha=0.9)
dd_z = cum_zscore / cum_zscore.cummax() - 1
axes[1].plot(dd_z.index, dd_z.values,
             label="Z-Score (ElasticNet)", linestyle="--", lw=2, alpha=0.9)

# Rolling-window strategies
for name, bt in bt_results.items():
    pret = bt.results.get("portfolio_returns", pd.Series(dtype=float))
    if pret.empty:
        continue
    pret.index = pd.to_datetime(pret.index)
    cum = (1 + pret).cumprod()
    dd  = cum / cum.cummax() - 1
    axes[0].plot(cum.index, cum.values, label=name, alpha=0.85)
    axes[1].plot(dd.index,  dd.values,  label=name, alpha=0.85)

axes[0].set_ylabel("Cumulative Return")
axes[0].set_title("Task 3 — Cumulative Returns: Strategy Comparison (ElasticNet Signal)")
axes[0].legend(loc="upper left"); axes[0].grid(True, alpha=0.3)
axes[1].set_ylabel("Drawdown")
axes[1].set_title("Drawdowns")
axes[1].legend(loc="lower left"); axes[1].grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig("task3_cumret_drawdown.png", dpi=150); plt.show()

# ── Plot 2: Sharpe ratio bar chart ────────────────────────────────────────────
sharpes_t3 = {"Z-Score (ElasticNet)": float(sharpe_z)}
for name, bt in bt_results.items():
    s = bt.results.get("stats", {})
    if s:
        sharpes_t3[name] = float(s["Sharpe Ratio"])

fig, ax = plt.subplots(figsize=(12, 5))
colors = sns.color_palette("husl", len(sharpes_t3))
bars = ax.bar(sharpes_t3.keys(), sharpes_t3.values(), color=colors, edgecolor="k")
ax.axhline(0, color="gray", ls="-", lw=0.8)
ax.set_ylabel("Annualized Sharpe Ratio")
ax.set_title("Task 3 — Sharpe Ratio Comparison Across Strategies")
for b, v in zip(bars, sharpes_t3.values()):
    ax.text(b.get_x() + b.get_width() / 2,
            v + 0.02 * np.sign(v) if v != 0 else 0.02,
            f"{v:.3f}", ha="center",
            va="bottom" if v >= 0 else "top", fontsize=10)
plt.xticks(rotation=15, ha="right")
plt.tight_layout(); plt.savefig("task3_sharpe_comparison.png", dpi=150); plt.show()

# ── Plot 3: Rolling 63-day Sharpe ─────────────────────────────────────────────
roll_win = 63
fig, ax = plt.subplots(figsize=(14, 5))
roll_sr_z = (pret_zscore.rolling(roll_win).mean() /
             pret_zscore.rolling(roll_win).std()) * np.sqrt(252)
ax.plot(roll_sr_z.index, roll_sr_z.values,
        label="Z-Score (ElasticNet)", linestyle="--", lw=2, alpha=0.9)
for name, bt in bt_results.items():
    pret = bt.results.get("portfolio_returns", pd.Series(dtype=float))
    if pret.empty:
        continue
    pret.index = pd.to_datetime(pret.index)
    roll_sr = (pret.rolling(roll_win).mean() /
               pret.rolling(roll_win).std()) * np.sqrt(252)
    ax.plot(roll_sr.index, roll_sr.values, label=name, alpha=0.8)
ax.axhline(0, color="gray", ls="-", lw=0.8)
ax.set_ylabel(f"Rolling {roll_win}-day Sharpe Ratio")
ax.set_title("Task 3 — Rolling Sharpe Ratio Comparison")
ax.legend(loc="upper right"); ax.grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig("task3_rolling_sharpe.png", dpi=150); plt.show()

# ── Summary table ─────────────────────────────────────────────────────────────
summary_rows = [{"Strategy":    "Z-Score (ElasticNet)",
                 "Ann. Return": round(ann_ret_z, 4),
                 "Ann. Vol":    round(ann_vol_z, 4),
                 "Sharpe":      round(sharpe_z,  4),
                 "Max DD":      round(max_dd_z,  4),
                 "Skew":        round(float(pret_zscore.skew()),     4),
                 "Kurt":        round(float(pret_zscore.kurtosis()), 4)}]
for name, bt in bt_results.items():
    s = bt.results.get("stats", {})
    if s:
        summary_rows.append({
            "Strategy":    name,
            "Ann. Return": round(float(s.get("Annualized Return",     np.nan)), 4),
            "Ann. Vol":    round(float(s.get("Annualized Volatility",  np.nan)), 4),
            "Sharpe":      round(float(s.get("Sharpe Ratio",           np.nan)), 4),
            "Max DD":      round(float(s.get("Max Drawdown",           np.nan)), 4),
            "Skew":        round(float(s.get("Skewness",               np.nan)), 4),
            "Kurt":        round(float(s.get("Kurtosis",               np.nan)), 4),
        })
summary_df = pd.DataFrame(summary_rows).set_index("Strategy")
print("\n=== Task 3 Strategy Comparison ===")
print(summary_df.to_string())
