"""Clean the raw Craigslist scrape into an analysis-ready dataset.

Every rule is documented here and in the README, and the script prints an
audit trail (rows dropped at each step) so the cleaning is reproducible
rather than a black box.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# Most recent local raw scrape; raw files are git-ignored and regenerated.
_raw_files = sorted((ROOT / "data" / "raw").glob("nyc_rentals_raw_*.csv"))
RAW = _raw_files[-1] if _raw_files else ROOT / "data" / "raw" / "nyc_rentals_raw_2026-12-22.csv"
CLEAN = ROOT / "data" / "clean" / "nyc_rentals_clean.csv"

ALIASES = {
    "Bed-Stuy": "Bedford-Stuyvesant",
    "Bedford Stuyvesant": "Bedford-Stuyvesant",
    "Elmhurt": "Elmhurst",
    "Brookl;Yn": "Brooklyn",
    "Bed Stuy": "Bedford-Stuyvesant",
    "Bedstuy": "Bedford-Stuyvesant",
    "Fidi": "Financial District",
    "Soho": "SoHo",
    "Harlem / Morningside": "Harlem",
    "Prospect Heights": "Prospect Heights",
    "Uws": "Upper West Side",
    "Ues": "Upper East Side",
    "Lic": "Long Island City",
}
BOROUGH_LABELS = {"Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island",
                  "New York", "Nyc", ""}
# Clearly non-residential / not a whole home. Deliberately narrow phrases:
# "parking" or "storage" alone usually advertise an amenity, not the unit.
NON_RESIDENTIAL = re.compile(
    r"office space|commercial space|store for rent|retail space|warehouse|"
    r"parking (?:space|spot) for rent|garage for rent|room for rent|"
    r"roommate|shared room|room in (?:a|my)|furnished room|private room|"
    r"rooms? available|room rental|rent a room|cuarto para|short-term rental only|"
    r"rooms?\s*(?:4|for)\s*rent|^\s*room\b|\broom w/|mega room",
    re.I,
)


def bedrooms_from_title(title: str):
    t = title.lower()
    m = re.search(r"(\d+)\s*(?:br|bd|bed(?:room)?s?)\b", t)
    if m:
        return float(m.group(1))
    if re.search(r"\bstudio\b", t):
        return 0.0
    return np.nan


def sqft_from_title(title: str):
    m = re.search(r"([\d,]{3,6})\s*(?:sq\.?\s*ft|sqft|ft²|square feet)", title, re.I)
    if not m:
        return np.nan
    val = float(m.group(1).replace(",", ""))
    return val if 200 <= val <= 10000 else np.nan


def normalise_neighbourhood(location: str, borough: str) -> str:
    loc = re.sub(r"\s+", " ", str(location)).strip(" -~,")
    # Poster strings like "Financial District / soho / downtown": keep first.
    if " / " in loc:
        loc = loc.split(" / ")[0].strip()
    loc = loc.title()
    loc = ALIASES.get(loc, loc)
    # Borough/city labels, directions ("near J train", "10mins to Midtown")
    # and over-long free text carry no neighbourhood information.
    if (
        loc in BOROUGH_LABELS
        or len(loc) > 32
        or re.search(r"train|mins|near |st,|blvd|ave,|street", loc, re.I)
    ):
        return f"{borough} (unspecified)"
    return loc


def clean(raw_path: Path = RAW) -> pd.DataFrame:
    df = pd.read_csv(raw_path)
    audit = [("raw listings scraped", len(df))]

    # 1) Exact duplicates by listing id, then reposts: same normalised
    #    title + price + location under a fresh id (common on Craigslist).
    df = df.drop_duplicates("listing_id")
    audit.append(("after dedup by listing_id", len(df)))
    df["price"] = (
        df["price_text"].astype(str).str.replace(r"[^0-9.]", "", regex=True)
        .replace("", np.nan).astype(float)
    )
    df["_key"] = (
        df["title"].str.lower().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip()
        + "|" + df["price"].astype(str)
        + "|" + df["latitude"].astype(str) + "|" + df["longitude"].astype(str)
    )
    df = df.drop_duplicates("_key").drop(columns="_key")
    audit.append(("after dedup of reposts (title+price+coordinates)", len(df)))

    # 2) Price plausibility for a whole NYC home per month. Below $1,000 the
    #    listings are $0/$1/$2 bait prices (real rent hidden in the title,
    #    sometimes with letter 'o' for zero), rooms, or weekly rates. Above
    #    $15,000 is a thin ultra-luxury tail (3 reposts of one $22,000 condo
    #    in this snapshot) that would dominate a small sample.
    df = df[df["price"].between(1000, 15000)]
    audit.append(("after price filter $1,000-$15,000/month", len(df)))

    # 3) Drop clearly non-residential / room-share listings.
    df = df[~df["title"].str.contains(NON_RESIDENTIAL)]
    audit.append(("after dropping non-residential / room-share titles", len(df)))

    # 4) Bedrooms: structured JSON-LD first, title extraction as fallback
    #    ("2BR", "1 bed", "studio" -> 0). Source is recorded per row.
    df["bedrooms_source"] = np.where(df["bedrooms"].notna(), "json_ld", "title")
    missing = df["bedrooms"].isna()
    df.loc[missing, "bedrooms"] = df.loc[missing, "title"].map(bedrooms_from_title)
    df.loc[df["bedrooms"].isna(), "bedrooms_source"] = "missing"
    df = df[df["bedrooms"].between(0, 6)]  # scope: whole homes up to 6BR
    audit.append(("after requiring bedrooms 0-6 (title fallback applied)", len(df)))

    # 5) Bathrooms: keep missing as missing (dropped only inside the model);
    #    cap implausible values.
    df.loc[~df["bathrooms"].between(0.5, 6), "bathrooms"] = np.nan

    # 6) Geography and derived fields.
    df["borough"] = df["borough_searched"]
    df["neighborhood"] = [
        normalise_neighbourhood(loc, b)
        for loc, b in zip(df["location"], df["borough"])
    ]
    df["sqft"] = df["title"].map(sqft_from_title)
    df["price_per_sqft"] = df["price"] / df["sqft"]
    df["log_price"] = np.log(df["price"])
    # Round poster-set coordinates to ~100 m; exact pins are not needed.
    df["latitude"] = df["latitude"].round(3)
    df["longitude"] = df["longitude"].round(3)

    cols = ["listing_id", "title", "price", "log_price", "bedrooms",
            "bedrooms_source", "bathrooms", "neighborhood", "borough",
            "sqft", "price_per_sqft", "latitude", "longitude", "url",
            "scrape_date"]
    df = df[cols].sort_values(["borough", "neighborhood", "price"]).reset_index(drop=True)
    audit.append(("final clean listings", len(df)))
    for label, n in audit:
        print(f"{label:58s} n={n}")
    return df


if __name__ == "__main__":
    clean_df = clean()
    CLEAN.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(CLEAN, index=False)
    print(f"\nSaved {len(clean_df)} rows to {CLEAN}")
    print(clean_df.groupby("borough")["price"].agg(["count", "median"]))
