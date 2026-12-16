# Data Quality Log

Source: freMTPL2freq and freMTPL2sev (CASdatasets, Dutang & Charpentier),
retrieved from OpenML (ids 41214, 41215). French motor third-party
liability, one insurer, about one year of exposure.

## Raw table checks

| Check | Result | Action |
|---|---|---|
| Policy rows (freq) | 678,013 | — |
| Claim rows (sev) | 26,639 | — |
| Duplicate IDpol in freq | 0 | IDpol used as the join key |
| Sev rows with no matching policy | 195 | Dropped from severity |
| Policies with exposure > 1 year | 1,224 | Capped at 1.0 |
| Total ClaimNb vs claim rows | 36,102 vs 26,639 | Reconciled below |

## ClaimNb vs claim amount reconciliation

| Bucket | Policies | Claims (freq) | Amounts (sev) |
|---|---|---|---|
| No claims, no amounts | 643,953 | 0 | 0 |
| Counts match | 24,943 | 26,443 | 26,443 |
| Claims but no amounts | 9,116 | 9,657 | 0 |
| Fewer amounts than claims | 1 | 2 | 1 |

Buckets sum to 678,013, so every policy is accounted for.

Decision: all claim counts stay in the frequency model, because the claims
happened. Severity is fitted only on "counts match" policies. Dropping the
9,657 uncosted claims would understate frequency by about 27%.

Assumption: uncosted claims would have a similar size distribution to
costed ones.

## Train/test split

Grouped 80/20 split on a hash of the rating factors, so likely renewals of
the same risk never appear on both sides. Frozen before any feature work.

| Split | Policies | Exposure years | Claims | Claims per year | Severity policies |
|---|---|---|---|---|---|
| Train | 542,600 | 286,576 | 28,797 | 0.1005 | 19,903 |
| Test | 135,413 | 71,784 | 7,305 | 0.1018 | 5,040 |

## Feature caps

Fixed by hand from actuarial convention (Noll, Salzmann & Wüthrich case
study), not fitted to the data.

| Factor | Cap | Share affected |
|---|---|---|
| ClaimNb | 4 (frequency only) | 8 train policies with 5+ costed claims; their real amounts stay in severity |
| DrivAge | 90 | 0.08% |
| BonusMalus | 150 | 0.03% |
| VehAge | 20 | 1.7% |
| VehPower | 12 | — |
| Density | log transform | — |

## Severity large-claim split

Threshold: 99th percentile of train claims, 17,263 EUR (train only).
212 train claims above it carry 38.4% of train claim cost. They are
excluded from the Gamma GLM and modelled separately in the tail phase.
Zero-euro claims are excluded (Gamma needs positive amounts).

## Known quirks

- Brand-new vehicles (age 0) show about 3x the claim frequency of older
  ones, a known feature of this dataset, likely linked to mid-year
  purchases and short exposure.
- Minimum driver age is 18 (French licensing age); US books start at 16.

## Validation rule

Test data is used only for scoring. Every benchmark (flat rate, flat mean)
and every threshold comes from train.