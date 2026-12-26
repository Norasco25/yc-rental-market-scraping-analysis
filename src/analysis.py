"""Analysis: how much do NYC rents differ across places, holding size fixed?

Core question: after controlling for bedrooms (and bathrooms), how much do
rents differ across boroughs / neighbourhoods, and which listings look
underpriced relative to the model?

Method: OLS on log(rent) implemented with numpy (no statsmodels/sklearn
needed), so coefficients read as approximate percentage differences:
% effect = exp(beta) - 1. Square footage is not in Craigslist search-page
data (only 6 of 1,001 cleaned listings state it in the title), so the size controls are bedrooms
and bathrooms; that limitation is discussed in the README rather than
papered over by visiting ~1,000 detail pages.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean" / "nyc_rentals_clean.csv"
FIGURES = ROOT / "figures"
UNDERPRICED = ROOT / "data" / "clean" / "underpriced_listings.csv"
MIN_NEIGHBORHOOD_N = 8  # larger cut-offs pool pricey small-n areas into 'Other'


def load() -> pd.DataFrame:
    return pd.read_csv(CLEAN)


def ols(X: np.ndarray, y: np.ndarray, names: list[str]) -> pd.DataFrame:
    """OLS with HC1 heteroskedasticity-robust standard errors."""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    n, k = X.shape
    if np.linalg.matrix_rank(X) < X.shape[1]:
        raise ValueError("design matrix is rank deficient")
    xtx_inv = np.linalg.inv(X.T @ X)
    cov = (n / (n - X.shape[1])) * xtx_inv @ (X.T @ ((resid ** 2)[:, None] * X)) @ xtx_inv
    se = np.sqrt(np.diag(cov))
    ss_tot = ((y - y.mean()) ** 2).sum()
    r2 = 1 - (resid @ resid) / ss_tot
    table = pd.DataFrame(
        {"term": names, "coef": beta, "se": se, "t": beta / se,
         "pct_effect": np.exp(beta) - 1}
    )
    table.attrs["r2"] = r2
    table.attrs["n"] = n
    table.attrs["resid"] = resid
    table.attrs["fitted"] = X @ beta
    return table


def design(df: pd.DataFrame, group_col: str, reference: str,
           keep_groups: list[str] | None = None):
    """Intercept + bedrooms + bathrooms + group dummies (reference omitted)."""
    d = df.dropna(subset=["bathrooms"]).copy()
    if keep_groups is not None:
        d[group_col] = np.where(d[group_col].isin(keep_groups),
                                 d[group_col], "Other neighborhoods")
    groups = sorted(g for g in d[group_col].unique() if g != reference)
    X = [np.ones(len(d)), d["bedrooms"].to_numpy(float),
         d["bathrooms"].to_numpy(float)]
    names = ["intercept", "bedrooms", "bathrooms"]
    for g in groups:
        X.append((d[group_col] == g).to_numpy(float))
        names.append(g)
    return d, np.column_stack(X), names


def neighbourhood_groups(df: pd.DataFrame) -> list[str]:
    counts = df["neighborhood"].value_counts()
    return sorted(counts[counts >= MIN_NEIGHBORHOOD_N].index)


def fit_models(df: pd.DataFrame):
    """Model A: borough fixed effects. Model B: neighbourhood fixed effects."""
    d_a, X_a, names_a = design(df, "borough", reference="Queens")
    model_a = ols(X_a, d_a["log_price"].to_numpy(), names_a)

    keep = neighbourhood_groups(df)
    d_b, X_b, names_b = design(df, "neighborhood",
                               reference="Other neighborhoods", keep_groups=keep)
    model_b = ols(X_b, d_b["log_price"].to_numpy(), names_b)
    return (d_a, model_a), (d_b, model_b)


def underpriced(d_b: pd.DataFrame, model_b: pd.DataFrame, top: int = 15) -> pd.DataFrame:
    out = d_b.copy()
    out["predicted_price"] = np.exp(model_b.attrs["fitted"])
    out["residual_log"] = model_b.attrs["resid"]
    out["pct_below_predicted"] = 1 - out["price"] / out["predicted_price"]
    cols = ["title", "neighborhood", "borough", "bedrooms", "bathrooms",
            "price", "predicted_price", "pct_below_predicted", "url"]
    return (out.nsmallest(top, "residual_log")[cols]
            .assign(predicted_price=lambda x: x["predicted_price"].round(0))
            .reset_index(drop=True))


def make_figures(df, d_b, model_b) -> list[Path]:
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})
    paths = []

    # 1) Rent distribution (levels + log): right-skew motivates log model.
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    axes[0].hist(df["price"], bins=40, color="#4C72B0")
    axes[0].axvline(df["price"].median(), color="#C44E52", ls="--",
                    label=f"median ${df['price'].median():,.0f}")
    axes[0].set_xlabel("Monthly rent ($)")
    axes[0].set_ylabel("Listings")
    axes[0].set_title("Rent distribution")
    axes[0].legend(frameon=False)
    axes[1].hist(df["log_price"], bins=40, color="#55A868")
    axes[1].set_xlabel("log(monthly rent)")
    axes[1].set_title("Log rent (model outcome)")
    fig.tight_layout()
    p = FIGURES / "fig1_rent_distribution.svg"; fig.savefig(p); plt.close(fig); paths.append(p)

    # 2) Median rent by borough and by largest named neighbourhoods.
    borough_med = df.groupby("borough")["price"].median().sort_values()
    named = df[~df["neighborhood"].str.contains(r"\(unspecified\)")]
    counts = named["neighborhood"].value_counts()
    top = counts[counts >= MIN_NEIGHBORHOOD_N].index
    neigh_med = (named[named["neighborhood"].isin(top)]
                 .groupby("neighborhood")["price"].median().sort_values())
    fig, axes = plt.subplots(1, 2, figsize=(10, 6.5),
                             gridspec_kw={"width_ratios": [1, 1.6]})
    axes[0].barh(borough_med.index, borough_med.values, color="#4C72B0")
    axes[0].set_xlabel("Median monthly rent ($)")
    axes[0].set_title("By borough")
    axes[1].barh(neigh_med.index, neigh_med.values, color="#DD8452")
    axes[1].set_xlabel("Median monthly rent ($)")
    axes[1].set_title(f"By neighbourhood (n >= {MIN_NEIGHBORHOOD_N})")
    fig.tight_layout()
    p = FIGURES / "fig2_median_rent_by_place.svg"; fig.savefig(p); plt.close(fig); paths.append(p)

    # 3) Predicted vs actual (log) for the neighbourhood model.
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.scatter(model_b.attrs["fitted"], d_b["log_price"], s=10, alpha=0.45,
               color="#4C72B0")
    lo = min(model_b.attrs["fitted"].min(), d_b["log_price"].min()) - 0.1
    hi = max(model_b.attrs["fitted"].max(), d_b["log_price"].max()) + 0.1
    ax.plot([lo, hi], [lo, hi], color="#C44E52", ls="--", label="actual = predicted")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("Predicted log rent (bedrooms, bathrooms, neighbourhood)")
    ax.set_ylabel("Actual log rent")
    ax.set_title(f"Model fit (in-sample R² = {model_b.attrs['r2']:.2f}, "
                 f"n = {model_b.attrs['n']})")
    ax.legend(frameon=False)
    fig.tight_layout()
    p = FIGURES / "fig3_predicted_vs_actual.svg"; fig.savefig(p); plt.close(fig); paths.append(p)
    return paths


def main() -> None:
    df = load()
    print(f"Clean listings: n={len(df)}, scrape date {df['scrape_date'].iloc[0]}")
    print(f"Median rent ${df['price'].median():,.0f} | IQR "
          f"${df['price'].quantile(.25):,.0f}-${df['price'].quantile(.75):,.0f} | "
          f"mean ${df['price'].mean():,.0f}")
    print("\nMedian rent by borough:")
    print(df.groupby("borough")["price"].agg(["count", "median"]).round(0).to_string())
    print("\nMedian rent by bedrooms:")
    print(df.groupby("bedrooms")["price"].agg(["count", "median"]).round(0).to_string())
    print(f"\nSqft present for {df['sqft'].notna().sum()} listings "
          f"(median ${df['price_per_sqft'].median():.2f}/sqft among those) - "
          "too sparse to use as a control.")

    (d_a, model_a), (d_b, model_b) = fit_models(df)
    for label, model in [("A: borough FE (ref=Queens)", model_a),
                         ("B: neighbourhood FE (ref=Other neighborhoods)", model_b)]:
        print(f"\nModel {label}: n={model.attrs['n']}, R2={model.attrs['r2']:.3f}")
        show = model.copy()
        show["pct_effect"] = (show["pct_effect"] * 100).round(1)
        show.loc[show["term"] == "intercept", "pct_effect"] = np.nan
        print(show.round(3).to_string(index=False))

    under = underpriced(d_b, model_b)
    under.to_csv(UNDERPRICED, index=False)
    print("\nMost underpriced vs model (largest negative residuals):")
    print(under[["neighborhood", "bedrooms", "price", "predicted_price",
                 "pct_below_predicted"]].round(2).to_string(index=False))
    print(f"\nSaved {UNDERPRICED}")
    for p in make_figures(df, d_b, model_b):
        print(f"Saved {p}")


if __name__ == "__main__":
    main()
