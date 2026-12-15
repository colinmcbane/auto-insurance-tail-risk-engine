-- Reconcile ClaimNb (freq table) against the claim rows in the sev table.
-- Each policy falls into exactly one bucket, so the buckets add up to
-- the total policy count and nothing gets silently lost.

WITH sev_per_policy AS (
    -- One row per policy: how many claim amounts it has, and their total.
    SELECT
        IDpol,
        COUNT(*)          AS n_sev_rows,
        SUM(ClaimAmount)  AS total_amount
    FROM raw_sev
    GROUP BY IDpol
),
joined AS (
    SELECT
        f.IDpol,
        f.ClaimNb,
        COALESCE(s.n_sev_rows, 0) AS n_sev_rows
    FROM raw_freq f
    LEFT JOIN sev_per_policy s USING (IDpol)
)
SELECT
    CASE
        WHEN ClaimNb = 0 AND n_sev_rows = 0 THEN '1 no claims, no amounts'
        WHEN ClaimNb = n_sev_rows           THEN '2 counts match'
        WHEN n_sev_rows = 0                 THEN '3 claims but no amounts'
        WHEN ClaimNb > n_sev_rows           THEN '4 fewer amounts than claims'
        ELSE                                     '5 more amounts than claims'
    END                       AS bucket,
    COUNT(*)                  AS policies,
    SUM(ClaimNb)              AS claims_in_freq,
    SUM(n_sev_rows)           AS amounts_in_sev
FROM joined
GROUP BY bucket
ORDER BY bucket;