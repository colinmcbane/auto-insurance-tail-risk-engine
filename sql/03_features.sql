-- Build the modelling table used by the frequency and severity GLMs.
-- Caps and bands are fixed by hand from actuarial convention, not fitted
-- to the data, so the test set cannot influence them.

CREATE OR REPLACE TABLE model_frame AS
SELECT
    IDpol,
    split,
    risk_group,
    exposure_capped                          AS exposure,
    -- A handful of policies show 5+ claims in under a year, which is far
    -- more likely a data error than real risk. Cap at 4 for the frequency fit.
    LEAST(ClaimNb, 4)                        AS claim_nb,
    sev_usable,
    n_sev_rows,
    total_amount,

    -- Driver age: very old ages are thin, so pool everything above 90.
    LEAST(DrivAge, 90)                       AS driv_age,
    -- Bonus-malus above 150 is rare and noisy; pool it.
    LEAST(BonusMalus, 150)                   AS bonus_malus,
    -- Cars older than 20 years behave alike; pool them.
    LEAST(VehAge, 20)                        AS veh_age,
    -- Vehicle power above 12 is thin; pool it.
    LEAST(VehPower, 12)                      AS veh_power,
    -- Density is extremely right-skewed, so the model sees its log.
    LN(Density)                              AS log_density,

    -- Categorical rating factors, kept as text for one-hot encoding later.
    CAST(Area     AS VARCHAR)                AS area,
    CAST(VehBrand AS VARCHAR)                AS veh_brand,
    CAST(VehGas   AS VARCHAR)                AS veh_gas,
    CAST(Region   AS VARCHAR)                AS region
FROM policies;

-- Check: row counts by split should match the previous step exactly,
-- and the caps should only touch a small share of policies.
SELECT
    split,
    COUNT(*)                                         AS policies,
    SUM(CASE WHEN claim_nb < n_sev_rows OR claim_nb < 0 THEN 1 ELSE 0 END)
                                                     AS claim_cap_conflicts,
    ROUND(AVG(CASE WHEN driv_age = 90 THEN 1 ELSE 0 END), 4)    AS share_age_capped,
    ROUND(AVG(CASE WHEN bonus_malus = 150 THEN 1 ELSE 0 END), 4) AS share_bm_capped,
    ROUND(AVG(CASE WHEN veh_age = 20 THEN 1 ELSE 0 END), 4)     AS share_vehage_capped,
    ROUND(MIN(log_density), 2)                       AS min_log_density,
    ROUND(MAX(log_density), 2)                       AS max_log_density
FROM model_frame
GROUP BY split
ORDER BY split;