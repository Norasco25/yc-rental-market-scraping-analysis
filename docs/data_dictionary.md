# Data dictionary — `data/clean/nyc_rentals_clean.csv`

One row per cleaned Craigslist apartment listing, scraped 2026-12-22.

| Column | Type | Description |
|---|---|---|
| `listing_id` | string | Last URL segment from the listing link; used as the de-duplication key (not verified as Craigslist's internal numeric ID) |
| `title` | string | Public listing title as posted |
| `price` | float | Asking monthly rent in USD, parsed from the search-page price |
| `log_price` | float | Natural log of `price` (regression outcome) |
| `bedrooms` | float | Bedroom count; 0 = studio |
| `bedrooms_source` | string | `json_ld` (structured data) or `title` (extracted fallback) |
| `bathrooms` | float | Bathroom count; missing for 6 listings |
| `neighborhood` | string | Normalised poster location label (column name uses US spelling); `<Borough> (unspecified)` when only a borough/directions were given |
| `borough` | string | Borough subarea searched: Manhattan, Brooklyn, Queens, Bronx, Staten Island |
| `sqft` | float | Floor area only when stated in the title (6 listings; usually missing) |
| `price_per_sqft` | float | `price / sqft` where available |
| `latitude`, `longitude` | float | Poster-set approximate coordinates, rounded to 3 decimals (~100 m) |
| `url` | string | Public listing URL (no contact details collected) |
| `scrape_date` | date | Date of the scrape snapshot |

`data/clean/underpriced_listings.csv` holds the 15 listings with the largest
negative residuals from the neighbourhood model, with `residual_log`,
`predicted_price` (exp of fitted log rent, not a valuation), and
`pct_below_predicted` added. See the README for why these need manual
verification before being treated as bargains.
