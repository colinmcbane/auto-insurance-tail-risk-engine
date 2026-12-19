"""
Diagnose claims that appear in the frequency table but have no cost
in the severity table, before choosing how the simulation treats them.

If the missing share is flat across segments, one paid-claim ratio
applied to frequency is enough. If it clusters, a flat ratio would
leave segment bias.

Uses train policies only, so the test set stays untouched.

Run from the repo root:
    python src/check_missing_costs.py
"""

import duckdb

from fit_freq_glm import DB_PATH

TRAIN_IDS = "(SELECT DISTINCT IDpol FROM model_frame WHERE split = 'train')"

# Per-policy view: reported claims, severity rows, rows with a positive
# amount (capped at the reported count), and the main rating factors.
# Zero or negative amounts are not counted as paid.
BASE = f"""
WITH sev AS (
    SELECT IDpol,
           COUNT(*) AS n_sev,
           SUM(CASE WHEN ClaimAmount > 0 THEN 1 ELSE 0 END) AS n_pos
    FROM raw_sev GROUP BY IDpol
),
pol AS (
    SELECT f.IDpol, f.ClaimNb, f.Exposure, f.Area, f.Region, f.DrivAge,
           f.BonusMalus, f.VehPower, f.VehAge,
           COALESCE(s.n_sev, 0) AS n_sev,
           LEAST(COALESCE(s.n_pos, 0), f.ClaimNb) AS n_paid
    FROM raw_freq f
    LEFT JOIN sev s USING (IDpol)
    JOIN {TRAIN_IDS} t USING (IDpol)
    WHERE f.ClaimNb > 0
)
"""


def by_segment(con, label: str, expr: str) -> None:
    """Print the claim-weighted paid ratio for each value of a segment.

    paid_ratio = claims with a positive amount / reported claims.
    Segments far from the overall ratio mean missingness is not random;
    with about 1,000 claims, gaps under 0.03 can be noise.
    """
    rows = con.execute(BASE + f"""
        SELECT {expr} AS seg, SUM(ClaimNb) AS claims,
               SUM(n_paid) * 1.0 / SUM(ClaimNb) AS paid_ratio
        FROM pol GROUP BY seg ORDER BY seg
    """).fetchall()
    print(f"\n{label}")
    for seg, claims, ratio in rows:
        print(f"  {str(seg):<24}{claims:>8,}  {ratio:.3f}")


def main() -> None:
    """Overall ratio, ratio by segment, row mismatches, and small amounts."""
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        claims, paid = con.execute(
            BASE + "SELECT SUM(ClaimNb), SUM(n_paid) FROM pol").fetchone()
        print(f"train reported claims   {claims:>8,}")
        print(f"train claims with cost  {paid:>8,}")
        print(f"paid ratio              {paid / claims:>8.3f}")

        by_segment(con, "by claim count",
                   "CASE WHEN ClaimNb >= 4 THEN '4+' ELSE CAST(ClaimNb AS VARCHAR) END")
        by_segment(con, "by area", "Area")
        by_segment(con, "by region", "Region")
        # Bands keep each row big enough that the ratio isn't noise.
        by_segment(con, "by driver age",
                   "CASE WHEN DrivAge < 26 THEN '18-25' "
                   "WHEN DrivAge < 41 THEN '26-40' "
                   "WHEN DrivAge < 61 THEN '41-60' ELSE '61+' END")
        by_segment(con, "by bonus-malus",
                   "CASE WHEN BonusMalus = 50 THEN '50' "
                   "WHEN BonusMalus < 100 THEN '51-99' ELSE '100+' END")
        by_segment(con, "by vehicle power",
                   "CASE WHEN VehPower >= 10 THEN '10+' ELSE CAST(VehPower AS VARCHAR) END")
        by_segment(con, "by vehicle age",
                   "CASE WHEN VehAge < 2 THEN '0-1' WHEN VehAge < 6 THEN '2-5' "
                   "WHEN VehAge < 11 THEN '6-10' ELSE '11+' END")
        # Claims late in a policy year may not be valued yet; short
        # exposure would then show a lower paid ratio.
        by_segment(con, "by exposure",
                   "CASE WHEN Exposure < 0.25 THEN '<0.25' "
                   "WHEN Exposure < 0.5 THEN '0.25-0.5' "
                   "WHEN Exposure < 1 THEN '0.5-1' ELSE '1+' END")
        # Tests whether new cars and short policies are one cohort, and
        # whether careful drivers stay low outside it.
        by_segment(con, "vehicle age x exposure x bonus-malus",
                   "(CASE WHEN VehAge < 2 THEN 'new' ELSE 'old' END) || ' | ' || "
                   "(CASE WHEN Exposure < 0.25 THEN 'short' ELSE 'long' END) || ' | ' || "
                   "(CASE WHEN BonusMalus = 50 THEN 'BM50' ELSE 'BM>50' END)")
        by_segment(con, "driver age, old cars and long policies only",
                   "CASE WHEN VehAge < 2 OR Exposure < 0.25 THEN 'excluded' "
                   "WHEN DrivAge < 26 THEN '18-25' WHEN DrivAge < 41 THEN '26-40' "
                   "WHEN DrivAge < 61 THEN '41-60' ELSE '61+' END")

        n_excess_pol, excess_rows = con.execute(BASE + """
            SELECT SUM(CASE WHEN n_sev > ClaimNb THEN 1 ELSE 0 END),
                   SUM(GREATEST(n_sev - ClaimNb, 0))
            FROM pol
        """).fetchone()
        print(f"\npolicies with sev rows > ClaimNb  {n_excess_pol:,}"
              f" ({excess_rows:,} extra rows)")

        # Zero-cost closures would usually show as zero or tiny amounts.
        n_zero, smallest, p01, p05, n_small = con.execute(f"""
            SELECT SUM(CASE WHEN s.ClaimAmount <= 0 THEN 1 ELSE 0 END),
                   MIN(s.ClaimAmount),
                   QUANTILE_CONT(s.ClaimAmount, 0.01),
                   QUANTILE_CONT(s.ClaimAmount, 0.05),
                   SUM(CASE WHEN s.ClaimAmount <= 50 THEN 1 ELSE 0 END)
            FROM raw_sev s
            JOIN {TRAIN_IDS} t USING (IDpol)
        """).fetchone()
        print(f"train sev rows <= 0               {n_zero:,}")
        print(f"train sev rows <= 50 EUR          {n_small:,}")
        print(f"smallest amount (train)           {smallest:,.2f}")
        print(f"p01 / p05 amount (train)          {p01:,.2f} / {p05:,.2f}")


if __name__ == "__main__":
    main()