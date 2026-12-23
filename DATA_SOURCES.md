# Data sources and retrieval metadata

The archive contains the raw public files used for the analysis in `01_raw_data/`. The files are retained for exact reruns. The source pages and indicator identifiers are listed below.

| Input | Source | Retrieval identifier |
|---|---|---|
| Depression DALY and risk-factor estimates | IHME GBD 2023 Results Tool | https://ghdx.healthdata.org/gbd-results-tool |
| Socio-demographic Index | IHME GBD 2023 SDI | https://ghdx.healthdata.org/record/ihme-data/gbd-2023-socio-demographic-index-sdi-1950-2023 |
| Public education expenditure (% GDP) | World Bank WDI | `SE.XPD.TOTL.GD.ZS` |
| Internet users (% population) | World Bank WDI | `IT.NET.USER.ZS` |
| Youth unemployment rate | World Bank WDI | `SL.UEM.1524.NE.ZS` |
| Country centroids for spatial diagnostics | Natural Earth 5.1.2 | https://www.naturalearthdata.com/ |

GBD outcome and risk-factor exports are filtered in `06_code/core_pipeline/prepare_data.py`. The retained GBD selections use the sex, age, year, measure, and metric identifiers recorded in that script. The analysis uses country/territory-year-age aggregated observations. No person-level records are included.

The GBD export used for PM2.5 does not provide a physical concentration unit in the retained table. The manuscript therefore describes this field using the GBD exposure or SEV-style wording documented in the data dictionary rather than assigning a concentration unit that is absent from the export.

World Bank files are converted from wide to long format. Missing-value and training-split rules are implemented in the model scripts and summarized in `REPRODUCTION_CHECKLIST.md`.
