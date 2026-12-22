# NYC Rental Market: Web Scraping + Original Dataset Analysis

**Question:** In New York City, after controlling for bedrooms and bathrooms,
how much do rents differ across boroughs and neighbourhoods — and which
listings look underpriced relative to the model?

I scraped this dataset myself from public Craigslist apartment search pages
(one page per borough, 2026-12-22), cleaned it, and estimated hedonic
log-rent regressions. No ready-made Kaggle dataset: the point of the project
is the end-to-end pipeline — acquisition, cleaning decisions, modelling, and
honest limitations.

## Headline findings (clean n = 1,002; median asking rent $3,298/month)

- **Location dominates size.** Each extra bedroom adds ≈ **+20%** to rent and
  each extra bathroom ≈ **+16–20%**, holding place fixed. By comparison, the
  same-sized home costs **+82% in Manhattan** and **+40% in Brooklyn**
  relative to Queens (borough model, R² = 0.636); Staten Island is −9% and
  the Bronx +4% (not statistically significant).
- **Neighbourhood spread is roughly 3×.** In the neighbourhood model
  (R² = 0.685), West Village (+142%), SoHo (+103%) and Chelsea (+93%) sit at
  the top versus pooled smaller neighbourhoods, while Flushing (−19%),
  Sunnyside (−19%) and Elmhurst (−18%) sit at the bottom. An identical home
  in the West Village rents for about **three times** its Flushing
  counterpart (exp(0.882 − (−0.215)) ≈ 3.0).
- **Raw medians tell the same story:** Manhattan $4,600, Brooklyn $3,500,
  Bronx $2,974, Queens $2,550, Staten Island $2,500. By size: studio $2,349,
  1BR $2,785, 2BR $3,275, 3BR $3,600, 4BR $4,395.
- **"Underpriced" listings need suspicion, not excitement.** 143 listings
  (14%) price >20% below model prediction and 39 price >30% below. The
  extremes (e.g. a $1,700 1BR on the Upper West Side predicted at $4,010, or
  a $3,999 4BR/4BA in Crown Heights predicted at $8,331) most plausibly
  reflect unobserved condition, rent-stabilised/income-restricted units,
  room-shares that slipped the title filters, or bait/scam posts.
  `data/clean/underpriced_listings.csv` is a screening list for manual
  verification, not a bargain guarantee.

![Median rent by borough and neighbourhood](figures/fig2_median_rent_by_place.svg)

![Rent distribution](figures/fig1_rent_distribution.svg)

![Predicted vs actual log rent](figures/fig3_predicted_vs_actual.svg)

## Data source and scraping method

- **Source:** public Craigslist apartment search pages for the five NYC
  borough subareas (`/search/mnh/apa`, `brk`, `que`, `brx`, `stn`) on
  newyork.craigslist.org, scraped **2026-12-22**. Raw total: **1,184
  listings** (Manhattan 325, Brooklyn 320, Queens 285, Bronx 187, Staten
  Island 67).
- **Key technical insight:** each search page embeds structured JSON-LD in
  `<script id="ld_searchpage_results">` (bedrooms, bathrooms, locality,
  approximate coordinates), and static HTML cards
  (`li.cl-static-search-result`) carry title, price, neighbourhood label and
  listing URL in the same order. The scraper merges the two instead of
  parsing detail pages. Square footage and posting date are **not** in
  search-page data — sqft appears in only 6 of 1,002 cleaned titles
  (median $4.20/sqft among those) — so bedrooms/bathrooms proxy for size.
  Visiting ~1,000 detail pages for sqft would be a far heavier load on the
  site for a marginal gain, so I deliberately did not.
- **Stack:** Python `requests` + BeautifulSoup when available, with a
  standard-library fallback parser so the scraper runs anywhere; `pandas`,
  `numpy` (OLS implemented directly — no statsmodels/sklearn needed) and
  `matplotlib` for analysis. Figures are SVG.

## Scraping ethics and compliance

- **robots.txt checked first** (2026-12-22, and programmatically on every
  run). It disallows `/reply`, `/fb/`, `/suggest`, `/flag`, `/mf`,
  `/mailflag`, `/eaf` and `/sitemap/`; public search pages are not
  disallowed. The scraper only requests search pages and aborts if
  robots.txt ever disallows them.
- **Rate limiting:** 5 search-page requests total (one per borough), with a
  random **3–6 second pause** between requests and an identifiable
  User-Agent. The scraper stops immediately on HTTP 403/429; no proxies, no
  CAPTCHA solving, no circumvention of any block.
- **Public data only:** listing titles, asking prices, neighbourhood labels
  and URLs. No contact details, no reply pages, no personal data.
  Coordinates are rounded to ~100 m.
- **This data is for academic analysis purposes only and will not be used
  for commercial purposes.** Listing content remains the posters' /
  Craigslist's; this repo shares a small derived snapshot for
  reproducibility of the analysis.

## Cleaning decisions (audit trail from `src/clean.py`)

| Step | n |
|---|---:|
| Raw listings scraped | 1,184 |
| After de-duplication by listing ID | 1,184 |
| After de-duplicating reposts (same title + price + location, new ID) | 1,112 |
| After price filter $1,000–$15,000/month | 1,071 |
| After dropping non-residential / room-share titles | 1,037 |
| After requiring bedrooms 0–6 (title fallback applied) | **1,002** |

- **Price parsing:** strip `$`/commas. Below $1,000 the listings are
  $0/$1/$2 bait prices (real rent hidden in the title, sometimes written
  with the letter "o" for zero), rooms, or weekly rates; above $15,000 was
  a thin ultra-luxury tail (three reposts of one $22,000 SoHo condo).
- **Non-residential / room-share titles:** narrow phrase filters ("office
  space", "store for rent", "furnished room", "rooms 4 rent", "cuarto
  para…", etc.). Deliberately narrow: "parking" or "storage" alone usually
  advertise an amenity. Inspecting the most "underpriced" residuals caught
  several room listings the first filter missed — a good reminder that
  residual diagnostics are also a data-quality tool.
- **Bedrooms:** structured JSON-LD first (901 listings); title extraction
  fallback ("2BR", "1 bed", "studio" → 0) for 101 listings, recorded in
  `bedrooms_source`. Bathrooms missing for 6 listings (dropped only inside
  the regression, n = 996).
- **Neighbourhood normalisation:** title-casing, alias mapping
  (Bed-Stuy/Bedstuy → Bedford-Stuyvesant, FiDi → Financial District, …),
  first segment of "A / B / C" labels, and borough-only or directions-only
  labels ("near J train") grouped as `<Borough> (unspecified)`.
- **Derived fields:** `log_price`, `price_per_sqft` (where sqft exists).
  See [`docs/data_dictionary.md`](docs/data_dictionary.md).

## Model

OLS of log(rent) on bedrooms, bathrooms and place fixed effects; percentage
effects are exp(β) − 1. Model A: borough effects (reference Queens),
R² = 0.636. Model B: neighbourhood effects for neighbourhoods with n ≥ 8,
smaller ones pooled as "Other neighborhoods" (the reference), R² = 0.685.
A stricter n ≥ 12 cut-off pooled expensive small-n areas (West Village,
Long Island City) into the reference group and fit worse (R² = 0.50) — the
cut-off choice is documented in `src/analysis.py`. Full coefficient tables
are printed by `src/analysis.py` and shown in the notebook.

## Limitations

- Asking rents from a single December snapshot, not signed leases; December
  is a seasonally soft NYC rental month.
- Craigslist selection: over-represents broker/no-fee and outer-borough
  stock, under-represents large managed buildings that list elsewhere.
  Borough counts reflect search-page supply, not the housing stock.
- No sqft, condition, floor, amenities or rent-stabilisation status;
  bedrooms proxy for size and the rest loads into residuals and partly into
  neighbourhood effects.
- Neighbourhood labels are poster-supplied and sometimes aspirational.
- Coefficients are descriptive hedonic associations, not causal effects.

## Reproduce

```bash
pip install -r requirements.txt
python src/scrape_craigslist.py   # polite re-scrape -> data/raw/ (gitignored)
python src/clean.py               # -> data/clean/nyc_rentals_clean.csv
python src/analysis.py            # tables, figures/, underpriced list
```

Or open `notebooks/01_nyc_rental_analysis.ipynb` — it loads the committed
cleaned CSV and runs in seconds without re-scraping. Note that a fresh
scrape returns a different snapshot, so exact numbers will move.

## Repository structure

```
src/scrape_craigslist.py   # robots-aware, rate-limited scraper (JSON-LD + cards)
src/clean.py               # documented cleaning pipeline with audit trail
src/analysis.py            # descriptives, OLS models, figures, underpriced list
notebooks/01_nyc_rental_analysis.ipynb
data/clean/                # cleaned dataset + underpriced listings (CSV)
data/raw/                  # raw scrapes (gitignored, regenerated)
figures/                   # SVG figures
docs/data_dictionary.md
```
