# Model risk document

**Purpose.** Estimate the 1-in-200 yearly loss of a motor liability
portfolio, the capital it needs, and how far reinsurance reduces it. This
is a portfolio project on public French data. It is not suitable for
setting real premiums, reserves or regulatory capital.

**Framework.** The structure follows the Federal Reserve's model risk
guidance (SR 26-2, which replaced SR 11-7 in April 2026) and the US
insurance modelling standard for actuaries (ASOP 56). SR 26-2 is written
for large banks, so it is used here as good practice, not as a compliance
claim.

## Results (EUR, December 2025 prices)

| Measure | Value |
|---|---|
| Average yearly loss | 313.4M |
| Capital, fitted parameters | 63.3M |
| **Capital, with tail parameter risk** | **124.9M (+/- 1.4M)** |
| With 5M retention, no yearly limit | 69.2M |

Capital is VaR 99.5% minus the average loss. The +/- covers simulation
noise only. The reinsurance figure includes tail parameter risk. It is an
average of 10 seeds, which gives 124.7M without reinsurance.

## How the model works

1. All 678,013 policies are treated as insured for a full year. That gives
   68,039 expected claims, against about 36,000 in the data, which covers
   about 358,000 policy-years.
2. Claim counts follow a Poisson distribution at the portfolio's overall
   claim rate. The pricing models (GLM and LightGBM) are not used here.
3. Claims above EUR 34,057 follow a generalized Pareto distribution (GPD).
   That is the 17,263 threshold in the data quality log, raised to December
   2025 prices. The total of smaller claims is close to normal, using the
   average and spread of the actual claims.
4. The two headline capital figures use 10 million simulated years. Most
   other tests use 1 million, and the uncapped runs use 100,000 per batch.

## Assumption log

| Assumption | Basis | Effect on capital |
|---|---|---|
| Single claims capped at 20M | Court award and reinsurer study (cap_justification.md) | 10M cap: -29%. 50M cap: +61% |
| Tail shape xi = 0.823 | Fitted to 212 large claims | xi 0.69: -28%. xi 0.95: +30%. Tail parameter uncertainty: +97% |
| Large-claim threshold at p99 | Steadier xi above it, passes fit tests | Not tested on capital |
| Every policy lasts a full year | Sizes the book at full strength | Not tested on capital |
| Claims without a cost are real, and cost the same as others | Prudent, cause unknown | Leaving them out: -12% |
| Repair index used for all claim inflation | Best public index found | One-year p99 inflation shock: +4% |
| Claims date from about 2005 | Data has no dates | Not tested on capital. 2003 or 2007 would move prices by about 8% |
| Claims are independent | No dates to test it | Hail add-on tests one exception: +7.5M |

## Validation

| Check | Result | Evidence |
|---|---|---|
| Simulated mean against exact formula | Matches | base_s*.txt |
| Separate FFT calculation | VaR, TVaR and capital within 0.03% | fft_crosscheck.txt |
| Simulation noise, 10 seeds | 0.1% of base capital | base_s*.txt |
| Same seed on Mac and Linux server | Same results as printed | mac_s2027.txt, base_s2027.txt |
| Tail fit (Anderson-Darling) | p = 0.455, no evidence against the fit | validate_tail.txt |
| QQ plot | 1 of 212 points outside the 95% band | validate_tail.txt |
| Data leakage | No shared policies between train and test | champion_challenger.md |
| Hail backtest, rules set beforehand | **Pre-2022 model failed.** Recalibrated with 2022 | hail_stress.txt |

**Not independent.** I built and checked this model myself. SR 26-2 expects
challenge from people independent enough to stay objective, which this
project does not have.

## Known limitations

**Tail and capital**
- **Few large claims.** 212 claims cannot pin down the tail. Dropping the
  largest one moves xi from 0.823 to 0.744, and dropping two gives 0.688.
- **Threshold choice.** xi is 0.90 to 1.12 at lower thresholds. The
  parameter-risk figure does not include this uncertainty.
- **Parameter risk covers the tail only.** Uncertainty in claim frequency,
  small claims and the price level is left out.
- **Cap.** EUR 20M is a modelling ceiling. French injury cover is unlimited,
  so losses above it are outside the model. About 7.7% of refits have an
  infinite average claim without it, so the 124.9M depends on the cap too.
  It also stays fixed in the inflation tests, which understates them.
- **No good or bad years for frequency.** The claim rate is the same every
  year, and accidents with several victims are not modelled separately.

**Data**
- **Injury and property damage are not separated,** and a repair index is a
  weak guide to injury costs.
- **No reserve risk.** The data has no claim dates or payment history.
- **French data.** Results do not carry over to US motor insurance, where
  liability limits and claim costs differ.

**Add-on tests**
- **Reinsurance.** Reinsurer default is not modelled, and no market prices
  were available. A yearly limit on recoveries greatly reduces the benefit.
  That test is an average of 10 seeds. The recommendation is a EUR 5M
  retention with a yearly limit of at least EUR 45M. With parameter risk,
  this limit gives capital of EUR 93.5M (+/- 1.4M), keeps 56% of the saving
  from unlimited cover, and is used up in 5.8% of simulated years.
- **Regional capital** reflects claim frequency only. There are too few
  large claims to compare severity by region.
- **Hail** uses assumed cover, national average exposure and very few years
  of data. The failed backtest would pass if 2014 were a 1-in-15 year, and
  the 2023 check has a range too wide to prove much.

## Appropriate use

- **Suitable for:** comparing assumptions, treaties and sources of risk.
- **Not suitable for:** quoting a single capital figure without its range.
- **Refit if:** new large claims arrive, the cap evidence changes, or a
  year exceeds the modelled 1-in-200 loss.

## References

- SR 26-2: https://www.federalreserve.gov/supervisionreg/srletters/sr2602.htm
- ASOP 56: https://www.actuarialstandardsboard.org/?p=20987
- Related documents: data_quality_log.md, champion_challenger.md,
  cap_justification.md, hail_preregistration.md