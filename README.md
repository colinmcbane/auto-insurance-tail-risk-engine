# Auto Insurance Pricing and Tail Risk Engine

**How much capital does a car insurer need to survive a 1-in-200 year, and how far can that number be trusted?**

I priced claims on 678,013 real French motor policies, simulated 10 million years of losses, and tested which assumptions the answer depends on.

[![Tableau story: capital for a 1-in-200 year](https://public.tableau.com/static/images/ta/tail_risk_story/Tailriskstory/1.png)](https://public.tableau.com/views/tail_risk_story/Tailriskstory)

**[Open the interactive Tableau story](https://public.tableau.com/views/tail_risk_story/Tailriskstory)** | [One-page summary](docs/executive_summary.md) | [Model risk document](docs/model_risk.md)

## Key results

| Question | Answer |
|---|---|
| Average yearly loss | EUR 313M |
| Capital for a 1-in-200 year, base model | EUR 63.3M |
| Capital once parameter uncertainty is included | **EUR 124.9M** (standard error 1.4M) |
| How often losses pass the base 1-in-200 level once uncertainty is included | About 1 year in 17 |
| Largest driver of capital | The size limit on a single claim |
| Recommended reinsurance | Cover above EUR 5M per claim, with a yearly limit of at least EUR 45M |

Capital here means the 1-in-200 yearly loss (99.5% VaR) minus the average yearly loss. Amounts are in December 2025 prices.

**Main finding:** the tail of the model is fitted to only 212 large claims. Treating that fit as exact understates capital by about half.

## Why this project

Many auto insurance projects stop at predicting the average claim. An average does not tell an insurer how much money it needs in a very bad year. I wanted to build both parts and measure how uncertain the second one is.

I used the public French freMTPL2 data because I wanted real policies, and detailed US policy and claim data is rarely public.

## How it fits together

```mermaid
flowchart TB
    A[Public policy and claim data] --> B[SQL cleaning and 80/20 split]
    B --> C[Pricing models for claim frequency and cost]
    B --> D[Tail model for large claims]
    B -->|Overall claim rate| F[Simulation of 10 million years]
    E[French repair prices] --> D
    D --> F
    F --> G[Capital, scenarios and uncertainty]
    G --> H[Reinsurance and hail tests]
    H --> I[Tableau story and model risk document]
    C --> I
```

## What I built

### 1. Data and pricing models

- Cleaned and joined the policy and claim tables with SQL in DuckDB.
- Split the data 80/20 by risk group, so policies with identical rating factors cannot appear in both train and test.
- Built a Poisson model for how often claims happen and a Gamma model for how much they cost.
- Recorded every cleaning rule in the [data quality log](docs/data_quality_log.md).

### 2. Champion against challenger

| Frequency model | Test deviance explained | Spread, riskiest to safest tenth |
|---|---|---|
| Poisson GLM | 5.16% | 6.5x |
| LightGBM | 7.75% | 9.0x |

LightGBM ranks drivers better. I kept the GLM as the pricing model because each factor is a multiplier that can be explained to a regulator, and kept LightGBM as a comparison model. Both under-predict the riskiest tenth of drivers by about 5 to 7%.

When I shuffled the claim results, the model explained almost nothing (-0.04%), so I found no sign of data leakage. See the [full comparison](docs/champion_challenger.md).

I also fitted a seasonal ARIMA model to French vehicle repair prices. It beat a simple trend in backtests (error of 2.28% against 2.91%), but its 95% range held only about 80% of the time. I used it for the central trend only and took the inflation stresses from history.

### 3. Tail risk and capital

- **Tail model:** a generalized Pareto distribution fitted to the largest 1% of claims, which make up 38% of total cost.
- **Simulation:** 10 million simulated years, from 10 runs of 1 million years with fixed seeds.
- **Parameter uncertainty:** the 212 large claims are resampled and the tail refitted 10,000 times inside the simulation.
- **Independent check:** an FFT calculation, which uses no random numbers, matched the simulated results within 0.03%.

![Base model results settle as more years are simulated](outputs/figures/base_convergence.png)

The 1-in-200 loss (VaR) and the average loss in years at least that bad (TVaR) barely move after 1 million simulated years.

## What drives capital

![Capital under each scenario](outputs/figures/scenario_capital.png)

In the chart, *cap* is the size limit on a single claim (EUR 20M in the base model) and *xi* is how heavy the tail is (0.82 in the base model).

| Change to one assumption | Change in capital |
|---|---|
| Limit a single claim to EUR 1M instead of 20M | -74% |
| Raise that limit to EUR 50M | +61% |
| Lighter or heavier tail | -28% / +30% |
| Severe repair inflation (99th percentile) | +4% |
| Count only claims with a recorded cost | -12% |

Simulation noise is about 0.1% of capital. The assumptions matter hundreds of times more than the randomness.

**Pricing and capital are different problems.** In the base model, claims between EUR 5M and 20M are 7.5% of expected cost but 88.5% of capital. Claims under EUR 34,000 are 60% of cost and almost none of the capital.

## Reinsurance

Capital with parameter uncertainty, averaged over 10 runs. With no reinsurance it is EUR 124.7M, slightly different from the headline because these runs are averaged, not pooled.

| Reinsurance covers each claim above | No yearly limit | With a yearly limit |
|---|---|---|
| EUR 10M | EUR 93.1M | EUR 102.6M (limit 30M) |
| **EUR 5M** | EUR 69.2M | **EUR 93.5M (limit 45M)** |
| EUR 2M | EUR 46.0M | EUR 94.2M (limit 54M) |

Each yearly limit equals three times the most the reinsurer would pay on one claim.

**Recommendation:** buy cover above EUR 5M per claim, with a yearly limit of at least EUR 45M. That cuts capital by about 25%, and the limit is used up in 5.8% of simulated years. With no yearly limit the cut would be about 45%, so the limit is worth negotiating as hard as the starting point.

## Hail stress test

I wrote down the [method and pass rule](docs/hail_preregistration.md) before running the test.

- **The first model failed.** It rated the 2022 French hail season as a 1-in-291 year, beyond my 1-in-200 limit.
- **The verdict is sensitive.** The model would have passed if I had treated 2014 as a 1-in-15 year instead of 1-in-20.
- **The updated model passed a check against 2023,** but its accepted range was wide, so this is weak evidence.
- **Clustering matters.** Hail that hits many cars at once adds EUR 7.5M of capital. The same average cost spread over independent claims adds EUR 0.01M.

The policies cover liability only, so hail cover is an assumption added for this test.

## What I learned

- **The assumptions mattered more than the computing.** The simulation was accurate early on, so I changed my plan and spent the time testing the claim limit, the tail and the parameter uncertainty instead.
- **One run is not enough.** My first result with parameter uncertainty was EUR 116M from a single run. Ten runs gave EUR 124.9M. My reinsurance limit test had the same problem, so I reran that too.
- **My first calibration was wrong.** It tried to fix LightGBM's gap on risky drivers but distorted the effect of policy length instead. Once I corrected the method, the adjustment was too small to be meaningful, so I left the model alone.
- **A model can fail a test and still be useful.** The first hail model and the ARIMA range both fell short. Reporting that is more honest than tuning until they pass.

## Limitations

- **Few large claims.** The tail rests on 212 claims, and the fitted shape is heavier at lower thresholds. The parameter uncertainty result does not include the choice of threshold.
- **The EUR 20M claim limit is a modeling choice.** French motor injury cover is unlimited by law. The evidence is in the [cap justification](docs/cap_justification.md).
- **Missing costs.** About 27% of reported claims have no recorded cost. The base case treats them as typical claims, which is the cautious choice.
- **Undated data.** The source does not document the claim year, so I assumed 2005 and adjusted costs to December 2025 with a repair price index. That index may not track injury costs.
- **Full-year cover.** The simulation assumes every policy is insured for a full year, and uses the overall claim rate, not each policy's GLM price.
- **Reinsurance is simplified.** Reinsurer default is not modeled and no market prices were available.

The [model risk document](docs/model_risk.md) covers assumptions, validation and monitoring.

## How a US version would differ

- US auto policies have liability limits, so the policy limit would replace much of the EUR 20M assumption.
- Rates are regulated state by state, so pricing factors would need to be checked against each state's rules.
- Hail is normally covered under comprehensive, so it would belong in the main model.
- A US insurer would compare results with risk-based capital rules. The 1-in-200 measure used here follows the European Solvency II standard.

## Standards I used as a guide

- **ASOP 56**, the US actuarial standard on modeling
- **SR 26-2**, US banking guidance on model risk management

This is a student project. It has not had the independent review these standards would call for.

## Project layout

| Stage | Main files |
|---|---|
| Download and load data | `src/download_data.py`, `src/load_duckdb.py`, `sql/` |
| Pricing models | `src/fit_freq_glm.py`, `src/fit_sev_glm.py`, `src/fit_freq_gbm.py` |
| Repair inflation | `src/download_repair_index.py`, `src/fit_repair_arima.py`, `src/onlevel_severity.py` |
| Tail model and checks | `src/fit_tail_gpd.py`, `src/fit_severity_splice.py`, `src/validate_tail.py` |
| Simulation and checks | `src/simulate_losses.py`, `src/pool_base_runs.py`, `src/fft_crosscheck.py` |
| Scenarios and uncertainty | `scripts/`, `src/compare_scenarios.py`, `src/param_risk.py`, `src/pool_param_runs.py` |
| Reinsurance and allocation | `src/reinsurance.py`, `src/pool_reinsurance.py`, `src/reinsurance_limits.py`, `src/capital_allocation.py` |
| Hail | `src/hail_stress.py` |
| Tableau files | `src/export_tableau.py` |

## How to run it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Use Python 3.9, which `requirements.txt` is pinned for. The base and scenario simulations were run on Linux with Python 3.13 and newer package versions.

Run every command from the project root. Steps marked **(long)** take several minutes or more.

```bash
# 1. Download and load the data
python src/download_data.py
python src/load_duckdb.py
python src/run_sql.py sql/01_reconcile.sql
python src/run_sql.py sql/02_clean_split.sql
python src/run_sql.py sql/03_features.sql

# 2. Pricing models and checks
python src/fit_freq_glm.py
python src/plot_freq_fit.py
python src/fit_sev_glm.py
python src/fit_freq_gbm.py
python src/calibrate_freq.py
python src/check_leakage_psi.py
python src/plot_freq_compare.py
python src/check_missing_costs.py

# 3. Repair inflation
python src/download_repair_index.py
python src/fit_repair_arima.py
python src/onlevel_severity.py

# 4. Tail model and checks
python src/fit_tail_gpd.py
python src/check_tail_sensitivity.py
python src/fit_severity_splice.py
python src/validate_tail.py

# 5. Base simulation: 10 seeds x 1 million years, 2 at a time (long)
#    The script uses nproc and sha256sum, so it is written for Linux.
bash scripts/run_base.sh
python src/pool_base_runs.py
python src/fft_crosscheck.py

# 6. Scenarios, all with seed 2027, plus 10 uncapped batches (long)
bash scripts/run_scenarios.sh
python src/compare_scenarios.py

# 7. Parameter uncertainty: 10 seeds x 1 million years (long)
for seed in 2027 2037 2047 2057 2067 2077 2087 2097 2107 2117; do
    python src/param_risk.py --years 1000000 --seed $seed --tag param_s$seed \
        > outputs/logs/param_s$seed.txt
done
python src/pool_param_runs.py

# 8. Reinsurance: 10 seeds x 1 million years (long)
#    reinsurance.py always writes reinsurance_summary.parquet, so copy it
#    to a per-seed name after each run for pool_reinsurance.py.
for seed in 2027 2037 2047 2057 2067 2077 2087 2097 2107 2117; do
    python src/reinsurance.py --seed $seed > outputs/logs/reins_s$seed.txt
    cp data/processed/reinsurance_summary.parquet data/processed/reinsurance_s$seed.parquet
done
python src/pool_reinsurance.py
python src/reinsurance_limits.py > outputs/logs/reinsurance_limits.txt   # (long)

# 9. Capital allocation and hail
python src/capital_allocation.py > outputs/logs/capital_allocation.txt
python src/hail_stress.py > outputs/logs/hail_stress.txt

# 10. Summary files for Tableau
python src/export_tableau.py
```

Run logs are in `outputs/logs/`. The data is not stored in this repository. The scripts download it.

The 10 base runs were done on a small Linux server with about 1.5 GB of free memory. The simulation works in chunks, so each 1-million-year run peaked at about 550 MB and took about 2.5 minutes. A test run gave the same results on my Mac and the server.

## Data

- **Policies and claims:** freMTPL2freq and freMTPL2sev, from OpenML (datasets 41214 and 41215)
- **Repair prices:** Eurostat consumer price index for vehicle maintenance and repair in France (CP0723)
