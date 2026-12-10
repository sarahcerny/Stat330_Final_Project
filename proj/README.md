# Does Study Time Matter? Final Grades in Portuguese Secondary Schools

STAT 330 Portfolio Project — Alyssa Bair, Daniel Ornelas, Sarah Cerny

## Contents

| Path | Purpose |
|---|---|
| `index.qmd` | Case study (all analysis code, runs from a fresh R session) |
| `ai-use.qmd` | AI-use disclosure, prompts, decisions, verification checks, limitation |
| `_quarto.yml`, `styles.css` | Website configuration and styling |
| `data/student-por.csv` | Portuguese-language course data (CC BY 4.0) |
| `scripts/get_data.R` | Re-downloads the data from UCI if the CSV is missing |
| `scripts/verify_python.py` | Independent Python cross-check of the R results |
| `results/` | R results written by `index.qmd` and read by the Python check |
| `docs/` | Rendered website (served by GitHub Pages) |

## Reproduce

R packages: `tidyverse`, `glmnet`, `car`, `pROC`, `knitr`. Then, from the project folder:

```r
install.packages(c("tidyverse", "glmnet", "car", "pROC", "knitr"))
```

```bash
quarto render          # writes the site to docs/ (about 1 minute)
python scripts/verify_python.py   # optional; needs pandas numpy scipy scikit-learn
```

Random seeds are fixed, so the numbers in the case study reproduce exactly.

## Publish with GitHub Pages

Push the project to GitHub, then Settings > Pages > Source: "Deploy from a branch",
branch `main`, folder `/docs`.

## Data source

Cortez, P. (2008). *Student Performance* [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5TG7T (CC BY 4.0)
