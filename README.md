# NYC Rental Market: Web Scraping + Original Dataset Analysis

**Question:** In a one-day Craigslist snapshot, after controlling for
bedrooms and bathrooms, how much do asking rents differ across boroughs and
neighbourhoods — and which listings look underpriced relative to the model?

I scraped this dataset from public Craigslist apartment search pages (one
page per borough, 2026-12-22), cleaned it, and estimated hedonic log-rent
regressions. The point of the project is the end-to-end pipeline —
acquisition, cleaning decisions, modelling, and honest limitations. One
search page per borough is a snapshot of visible listings, not a census of
NYC rentals.

## Headline findings (clean n = 1,001; median asking rent $3,295/month)

- **Place differences are larger than the bedroom coefficient.** Each extra
  bedroom is associated with ≈ **+20%** asking rent and each extra bathroom
  with ≈ **+16–19%**, holding the other observed variables fixed. By
  comparison, the model-implied asking rent for the same observed size is
  **+81% in Manhattan** and **+40% in Brooklyn** relative to Queens
  (borough model, in-sample R² = 0.634); Staten Island is −9% and the Bronx
  +4% (HC1 robust t ≈ 2.2 for the Bronx). These are descriptive
  associations in this snapshot, not causal effects of location.
- **Neighbourhood coefficients span roughly 3×.** In the neighbourhood
  model (in-sample R² = 0.692), West Village (+144%, n = 10), SoHo (+104%,
  n = 8) and Chelsea (+94%, n = 15) sit at the top versus pooled smaller
  neighbourhoods, while Flushing (−19%), Sunnyside (−18%) and Elmhurst
  (−18%) sit at the bottom. Holding bedrooms and bathrooms fixed, the
  model-implied West Village asking rent is about **three times** the
  Flushing value (exp(0.890 − (−0.207)) ≈ 3.0); unobserved size, condition,
  and amenities could account for part of that gap.
- **Raw asking-rent medians in the cleaned snapshot:** Manhattan $4,600
  (n = 271), Brooklyn $3,500 (n = 289),
  Bronx $2,974 (n = 164), Queens $2,550 (n = 217), Staten Island $2,500
  (n = 60). By size: studio $2,349,
  1BR $2,785, 2BR $3,275, 3BR $3,600, 4BR $4,395.
- **"Underpriced" listings need suspicion, not excitement.** 139 listings
  (14%) price >20% below model prediction and 36 price >30% below. The
  extremes (e.g. a $1,700 1BR on the Upper West Side with a model-implied
  value of $4,014, or a $3,999 4BR/4BA in Crown Heights at $8,136) could
  reflect unobserved condition, rent-stabilised/income-restricted units,
  room-shares that slipped the title filters, data errors, or bait/scam
  posts. The model does not identify which.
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
  search-page data — sqft appears in only 6 of 1,001 cleaned titles
  (median $4.20/sqft among those) — so bedrooms/bathrooms proxy for size.
  Visiting ~1,000 detail pages for sqft would be a far heavier load on the
  site for a marginal gain, so I deliberately did not.
- **Stack:** Python `requests` + BeautifulSoup when available, with a
  standard-library fallback parser so the scraper runs anywhere; `pandas`,
  `numpy` (OLS implemented directly — no statsmodels/sklearn needed) and
  `matplotlib` for analysis. Figures are SVG.

## Scraping ethics and robots.txt

- **robots.txt checked first** (2026-12-22, and programmatically on every
  run). The paths observed as disallowed included `/reply`, `/fb/`,
  `/suggest`, `/flag`, `/mf`, `/mailflag`, `/eaf` and `/sitemap/`; the
  search paths used were not disallowed for this user-agent. The scraper
  only requests search pages and aborts if robots.txt disallows them.
  A robots.txt check is not legal permission and does not replace checking
  Craigslist's current terms before any reuse or re-scrape.
- **Rate limiting:** 5 search-page requests total (one per borough), with a
  random **3–6 second pause** between requests and an identifiable
  User-Agent. The scraper stops immediately on HTTP 403/429; no proxies, no
  CAPTCHA solving, no circumvention of any block.
- **Public data only:** listing titles, asking prices, neighbourhood labels
  and URLs. No contact details, no reply pages, no personal data.
  Coordinates are rounded to ~100 m.
- **Use and licensing:** this snapshot was collected for academic/portfolio
  analysis, not commercial use. That intention does not grant rights in
  listing content, which remains the posters' / Craigslist's. The MIT
  license covers this repository's code and documentation, not the listing
  titles, URLs, or other third-party content in the CSVs.

## Cleaning decisions (audit trail from `src/clean.py`)

| Step | n |
|---|---:|
| Raw listings scraped | 1,184 |
| After de-duplication by listing URL segment | 1,184 |
| After de-duplicating reposts (same title + price + coordinates, new ID) | 1,111 |
| After price filter $1,000–$15,000/month | 1,070 |
| After dropping non-residential / room-share titles | 1,036 |
| After requiring bedrooms 0–6 (title fallback applied) | **1,001** |

- **Price parsing:** strip `$`/commas. Below $1,000 the listings are
  $0/$1/$2 bait prices (real rent hidden in the title, sometimes written
  with the letter "o" for zero), rooms, or weekly rates; above $15,000 was
  a thin high-price tail (three reposts of one $22,000 SoHo condo in this
  snapshot). Excluding it means results do not describe the ultra-luxury
  segment.
- **Non-residential / room-share titles:** narrow phrase filters ("office
  space", "store for rent", "furnished room", "rooms 4 rent", "cuarto
  para…", etc.). Deliberately narrow: "parking" or "storage" alone usually
  advertise an amenity. Inspecting the most "underpriced" residuals caught
  several room listings the first filter missed — a good reminder that
  residual diagnostics are also a data-quality tool.
- **Bedrooms:** structured JSON-LD first (900 listings); title extraction
  fallback ("2BR", "1 bed", "studio" → 0) for 101 listings, recorded in
  `bedrooms_source`. Bathrooms missing for 6 listings (dropped only inside
  the regression, n = 995).
- **Neighbourhood normalisation:** title-casing, alias mapping
  (Bed-Stuy/Bedstuy → Bedford-Stuyvesant, FiDi → Financial District, …),
  first segment of "A / B / C" labels, and borough-only or directions-only
  labels ("near J train") grouped as `<Borough> (unspecified)`.
- **Derived fields:** `log_price`, `price_per_sqft` (where sqft exists).
  See [`docs/data_dictionary.md`](docs/data_dictionary.md).

## Model

OLS of log(asking rent) on bedrooms, bathrooms and place fixed effects;
percentage effects are exp(β) − 1 and standard errors are HC1 robust.
Model A: borough effects (reference Queens), in-sample R² = 0.634.
Model B: neighbourhood effects for neighbourhoods with n ≥ 8, smaller ones
pooled as "Other neighborhoods" (the reference), in-sample R² = 0.692.
R² is in-sample fit, not out-of-sample predictive accuracy. A stricter
n ≥ 12 cut-off pooled some expensive small-n areas (West Village, Long
Island City) into the reference group and fit worse in-sample
(R² = 0.535), so the n ≥ 8 choice is retained and documented in
`src/analysis.py`. Full coefficient tables are printed by
`src/analysis.py` and shown in the notebook.

## Limitations

- Asking rents from a single December snapshot, not signed leases; they may
  not represent other months or the full rental market.
- Craigslist selection: listings are self-selected and may over- or
  under-represent particular brokers, building types, and neighbourhoods.
  Borough counts reflect one search page per borough, not the housing stock
  or all Craigslist supply.
- No sqft, condition, floor, amenities or rent-stabilisation status;
  bedrooms proxy for size and the rest loads into residuals and partly into
  neighbourhood effects.
- Neighbourhood labels are poster-supplied and sometimes aspirational.
- Coefficients are descriptive hedonic associations, not causal effects.
- Search-page ordering/caps and the assumed alignment between HTML cards
  and JSON-LD entries can introduce coverage or measurement error; the
  scraper now refuses to merge structured fields if their counts differ.

## Reproduce

```bash
pip install -r requirements.txt
python src/scrape_craigslist.py   # polite re-scrape -> data/raw/ (gitignored)
python src/clean.py               # -> data/clean/nyc_rentals_clean.csv
python src/analysis.py            # tables, figures/, underpriced list
python -m unittest discover tests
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
tests/test_clean.py        # parsing tests for src/clean.py
```

## Tests

```bash
python -m unittest discover tests
```

Tests for the bedroom and square-footage title parsing and the
neighbourhood normalisation in `src/clean.py`.

## Acknowledgment

This project was built with guidance from my two mentors; I am grateful for
their feedback on research design.
