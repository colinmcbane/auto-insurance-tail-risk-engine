# Frequency model: champion vs challenger

## Models
- **Champion:** Poisson GLM with banded rating factors and a log(exposure) offset (`src/fit_freq_glm.py`)
- **Challenger:** LightGBM Poisson (314 trees), log(exposure) as init_score, monotone in BonusMalus (`src/fit_freq_gbm.py`)

Both were trained on the same grouped 80/20 split (`sql/02_clean_split.sql`), frozen before any feature work.

## Test-set results (135,413 policies, never seen in training)
| Metric | GLM | LightGBM |
|---|---|---|
| Deviance explained (vs flat train rate) | 5.16% | 7.75% |
| Actual claim rate, bottom to top predicted decile (claims/year) | 0.051 to 0.335 | 0.040 to 0.358 |
| Predicted claim rate, top decile | 0.318 | 0.336 |
| Lift (top / bottom decile, actual) | 6.5x | 9.0x |

Rates are rounded to 3 decimals; lift is computed from unrounded values. Both models get the total claim count about right, so LightGBM's gain comes from ranking risk better, not from the overall level.

**Why the challenger wins on accuracy:**
- **Interactions.** The GLM multiplies each factor separately. LightGBM can learn that a young driver in a dense area is riskier than the two effects combined.
- **Finer detail.** The GLM sees age in 8 bands and density as one straight-line effect. LightGBM uses exact values and finds its own cut points.
- **Flexible shapes.** Curved effects, like the U-shaped age curve, come naturally to trees.

## Calibration
LightGBM under-predicts its riskiest tenth: top-decile actual/predicted is 1.066 (95% CI 1.017 to 1.115), so the gap is beyond noise.

A two-parameter calibration was fitted on the validation slice only, on the predicted claim rate with log(exposure) as an offset. The slope was 1.029 (95% CI 0.987 to 1.072). The interval includes 1, so **no calibration was applied**: the evidence isn't strong enough to say the model under-stretches at the extremes. Applying it anyway would move the top decile to 1.017 and deviance explained only from 7.75% to 7.77%. Part of the shortfall reflects a modest overall train-to-test level gap, and the rest is small relative to sampling noise and missing features.

Note: a first version calibrated the predicted count instead of the rate. It gave a slope of 0.663 and made the top decile far worse (1.652), because exposure was pulled into the slope. Calibrating the rate fixed this.

## Stability and leakage
Results from `src/check_leakage_psi.py`:

| Check | Result | Meaning |
|---|---|---|
| Policies in both splits | 0 | No policy appears in train and test |
| Risk groups in both splits | 0 | No renewal cluster crosses the split |
| Shuffled-label placebo, deviance explained | -0.04% | Model learns nothing from scrambled answers, so no leakage |
| PSI, model score | 0.0002 | Stable |
| PSI, driv_age | 0.0002 | Stable |
| PSI, bonus_malus | 0.0000 | Stable |
| PSI, veh_age | 0.0003 | Stable |
| PSI, log_density | 0.0001 | Stable |

PSI below 0.10 means stable, 0.10 to 0.25 is worth watching, and above 0.25 is a major shift. Every value here is far below 0.10.

**Finding:** exposure length correlates with policy risk in this data. A first placebo that shuffled claims but kept exposure fixed still explained 2.33%, because the trees could predict exposure length from the rating factors. Shuffling claims and exposure together removed it.

## Known weaknesses
The confirmed weakness is the riskiest decile: both models under-predict it (actual/predicted 1.053 for the GLM, 1.066 for LightGBM), and the LightGBM gap is beyond noise. The densest area (F) points the same way: actual/predicted is 1.089 for the GLM and 1.134 for LightGBM, while every other area is within a few percent. Area F is thin (3,663 test policies, 244 claims), so its 95% range of about 0.99 to 1.27 still includes 1.00, but LightGBM does not fix it. For pricing, this means:
- **Rate inadequacy:** premiums fall short of expected claims exactly where frequency is highest.
- **Adverse selection:** under-priced high-risk drivers stay and renew, while over-charged safe drivers leave for sharper competitors.
- **Likely missing data, not wrong model form:** a more flexible model doesn't close the gap, so it probably comes from factors the data doesn't have, such as annual mileage. Fixing it needs richer data (telematics, mileage bands) or an explicit loading, not a different algorithm.

## Decision
**Keep the Poisson GLM as the production rating plan and the frequency model for Phase 3. Run LightGBM in shadow mode as a challenger.**

LightGBM is the stronger statistical model: about 50% more deviance explained and a wider 9.0x lift, with no leakage and stable populations. But personal auto rates must be filed with regulators, and every factor has to be explainable. A GLM turns directly into a base rate and relativity tables; 314 trees do not without extra explainability work and governance cost.

Using the GLM in Phase 3 keeps capital consistent with the production rates. The tradeoff is that LightGBM's sharper risk separation isn't in the simulation, which matters mainly for capital by segment rather than for the portfolio total.

How the two work together:
1. **GLM in production:** the filed, transparent rating plan with simple change control.
2. **LightGBM in shadow:** score business in parallel, track where the models disagree, watch for adverse-selection pockets, and move the strongest interactions it finds back into the GLM as fileable terms. Direct GBM deployment can be revisited once the business gain is proven and governance documentation (such as SHAP) is in place.