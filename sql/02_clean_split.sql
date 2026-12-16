-- Build the cleaned policy table and freeze the train/test split.
-- The split is assigned BEFORE any feature engineering so nothing about
-- the test set can leak into how features are built.

CREATE OR REPLACE TABLE policies AS
WITH sev_per_policy AS (
    SELECT IDpol, COUNT(*) AS n_sev_rows, SUM(ClaimAmount) AS total_amount
    FROM raw_sev
    GROUP BY IDpol
),
base AS (
    SELECT
        f.*,
        -- A policy cannot be exposed for more than one year.
        LEAST(f.Exposure, 1.0)            AS exposure_capped,
        COALESCE(s.n_sev_rows, 0)         AS n_sev_rows,
        COALESCE(s.total_amount, 0)       AS total_amount,
        -- Only policies whose counts match feed the severity model.
        (f.ClaimNb > 0 AND f.ClaimNb = COALESCE(s.n_sev_rows, 0))
                                          AS sev_usable,
        -- Renewals of the same driver/vehicle appear as separate rows with
        -- identical risk features. Hashing those features gives one group
        -- id per "likely same risk", so all its rows land on one side.
        hash(f.Area, f.VehPower, f.VehAge, f.DrivAge, f.BonusMalus,
             f.VehBrand, f.VehGas, f.Density, f.Region)
                                          AS risk_group
    FROM raw_freq f
    LEFT JOIN sev_per_policy s USING (IDpol)
)
SELECT
    *,
    -- Deterministic 80/20 split by group: same data, same split, every run.
    CASE WHEN risk_group % 10 < 8 THEN 'train' ELSE 'test' END AS split
FROM base;

-- Summary: check the split is close to 80/20 and claims are balanced.
SELECT
    split,
    COUNT(*)                                    AS policies,
    COUNT(DISTINCT risk_group)                  AS groups,
    ROUND(SUM(exposure_capped), 0)              AS exposure_years,
    SUM(ClaimNb)                                AS claims,
    ROUND(SUM(ClaimNb) / SUM(exposure_capped), 4) AS claim_frequency,
    SUM(CASE WHEN sev_usable THEN 1 ELSE 0 END) AS sev_policies
FROM policies
GROUP BY split
ORDER BY split;