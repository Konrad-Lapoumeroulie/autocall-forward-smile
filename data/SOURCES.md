# Data sources

## S&P 500 option chains (the study)

- **Source:** [HistoricalData.net](https://historicaldata.net), free options sample, July to December 2022, end of day, bid and ask.
- **How to get it:** `python scripts/get_data.py` saves it in `data/private/`, which git ignores. `run_all.py` does it for you.
- **Licence** ([terms](https://historicaldata.net/terms.html#license)): research, charts and model outputs may be published with credit and a link. **The data files may not be shared, in whole or in part.** This repository holds only aggregates: prices of model notes, a few vols per date, fit errors.
- **Version:** file downloaded on 29 December 2026. `get_data.py` compares its checksum and warns if the vendor has changed it.

## Test fixtures (not used in any result)

| File | Content | Source |
|---|---|---|
| `sx5e_2010-03-01.csv` | 155 vols, Euro Stoxx 50, 1 March 2010 | Andreasen & Huge (2010), via QuantLib v1.40 |
| `dax_2002-07-05.csv` | 104 vols, DAX, 5 July 2002 | A. Sepp, via QuantLib v1.40 |

They let the tests run without the download. Licence: modified BSD, copy in `LICENSE-QuantLib.txt`. `scripts/fetch_public_surfaces.py` checks them against the source.
