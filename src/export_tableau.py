"""Write small summary CSV files for the Tableau story.

Only totals and averages leave this script. No single policy or claim is
exported, so the files are safe to publish.
"""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
DB_PATH = ROOT / "data" / "insurance.duckdb"
OUT_DIR = ROOT / "outputs" / "tableau"

BASE_SEEDS = range(2027, 2037)
PARAM_SEEDS = range(2027, 2118, 10)
MILLION = 1e6

# Headline capital in EUR millions, as published in docs/model_risk.md.
# The export stops if the files on disk no longer reproduce it.
EXPECTED_CAPITAL = {"Base model": 63.3, "With parameter uncertainty": 124.9}

SCENARIOS = {
    "cap_1m": ("Claim cap", "Cap EUR 1M"),
    "cap_5m": ("Claim cap", "Cap EUR 5M"),
    "cap_10m": ("Claim cap", "Cap EUR 10M"),
    "cap_50m": ("Claim cap", "Cap EUR 50M"),
    "xi_low": ("Tail shape", "Lighter tail (xi 0.69)"),
    "xi_high": ("Tail shape", "Heavier tail (xi 0.95)"),
    "infl_arima": ("Repair inflation", "Forecast inflation"),
    "infl_p95": ("Repair inflation", "High inflation (95th pct)"),
    "infl_p99": ("Repair inflation", "Extreme inflation (99th pct)"),
    "paid_only": ("Claim count", "Paid claims only"),
}

# Region codes in the data are the French regions used before 2016.
REGION_NAMES = {
    "R11": "Ile-de-France", "R21": "Champagne-Ardenne", "R22": "Picardie",
    "R23": "Haute-Normandie", "R24": "Centre", "R25": "Basse-Normandie",
    "R26": "Bourgogne", "R31": "Nord-Pas-de-Calais", "R41": "Lorraine",
    "R42": "Alsace", "R43": "Franche-Comte", "R52": "Pays de la Loire",
    "R53": "Bretagne", "R54": "Poitou-Charentes", "R72": "Aquitaine",
    "R73": "Midi-Pyrenees", "R74": "Limousin", "R82": "Rhone-Alpes",
    "R83": "Auvergne", "R91": "Languedoc-Roussillon",
    "R93": "Provence-Alpes-Cote d'Azur", "R94": "Corse",
}


def load_losses(tag):
    """Return one run's yearly losses in EUR millions."""
    return np.load(PROCESSED / f"sim_losses_{tag}.npy").astype(np.float64) / MILLION


def risk_summary(losses):
    """Return mean, 1-in-200 VaR, TVaR and capital for a set of years."""
    mean = losses.mean()
    var = np.quantile(losses, 0.995)
    tvar = losses[losses >= var].mean()
    return {"mean": mean, "var": var, "tvar": tvar, "capital": var - mean}


def save(table, name):
    """Write a table to the Tableau folder and report its size."""
    table.to_csv(OUT_DIR / f"{name}.csv", index=False)
    print(f"  {name}.csv  {len(table)} rows")


def export_tail():
    """Write the headline numbers, loss histogram and return-period curve."""
    views = {
        "Base model": [f"base_s{s}" for s in BASE_SEEDS],
        "With parameter uncertainty": [f"param_s{s}" for s in PARAM_SEEDS],
    }
    edges = np.arange(240, 605, 5)
    periods = np.unique(np.round(np.geomspace(2, 1000, 60)))
    periods = np.union1d(periods, [10, 20, 50, 100, 200, 500])
    headline, bars, curve = [], [], []

    for view, tags in views.items():
        losses = np.concatenate([load_losses(tag) for tag in tags])
        summary = risk_summary(losses)
        if abs(summary["capital"] - EXPECTED_CAPITAL[view]) > 0.2:
            raise ValueError(f"{view}: capital {summary['capital']:.1f}M does not "
                             f"match the published {EXPECTED_CAPITAL[view]}M")
        headline.append({"view": view, "years": len(losses), **summary})

        # Extreme years go in the end bars so the shares still add to 100%
        counts, _ = np.histogram(np.clip(losses, edges[0], edges[-1] - 1e-6), edges)
        bars.append(pd.DataFrame({"view": view, "loss_eur_m": edges[:-1],
                                  "share_of_years": counts / len(losses)}))
        curve.append(pd.DataFrame({
            "view": view, "return_period_years": periods.astype(int),
            "loss_eur_m": np.quantile(losses, 1 - 1 / periods)}))

    headline = pd.DataFrame(headline)
    save(headline, "headline")
    save(pd.concat(bars), "loss_histogram")
    save(pd.concat(curve), "return_period_curve")
    return headline


def export_drivers():
    """Write how far each assumption moves capital away from the base case."""
    # Scenarios share seed 2027, so compare them with that seed only
    base = risk_summary(load_losses("base_s2027"))["capital"]
    rows = []
    for tag, (group, label) in SCENARIOS.items():
        capital = risk_summary(load_losses(tag))["capital"]
        rows.append({"group": group, "scenario": label, "capital_eur_m": capital,
                     "base_capital_eur_m": base, "change_eur_m": capital - base,
                     "change_share": capital / base - 1})
    drivers = pd.DataFrame(rows)
    save(drivers, "capital_drivers")
    return drivers


def export_results():
    """Write the reinsurance, capital allocation and hail results."""
    reinsurance = pd.read_parquet(PROCESSED / "reinsurance_pooled.parquet")
    if not {"view", "treaty"} <= set(reinsurance.columns):
        reinsurance = reinsurance.reset_index()
    save(reinsurance, "reinsurance")

    # Average of 10 seeds, parameter risk view, from src/reinsurance_limits.py
    limits = pd.read_parquet(PROCESSED / "reinsurance_limits.parquet")
    limits = limits[limits["view"] == "parameter risk"]
    limits = pd.DataFrame({
        "retention": "EUR " + limits["retention"],
        "yearly_limit": limits["yearly_limit"]
        .str.replace(r" x = .*", "x layer", regex=True)
        .replace("none", "No yearly limit"),
        "capital_eur_m": limits["capital"]})
    save(limits, "reinsurance_limits")

    save(pd.read_parquet(PROCESSED / "allocation_bands.parquet"), "capital_by_claim_size")
    regions = pd.read_parquet(PROCESSED / "allocation_regions.parquet")
    regions.insert(1, "region_name", regions["region"].map(REGION_NAMES))
    save(regions, "capital_by_region")

    # Source: outputs/logs/hail_stress.txt
    hail = pd.DataFrame(
        [("Hail independent of location", 0.01),
         ("Clustered, fitted before 2022", 1.36),
         ("Clustered, refitted after 2022", 7.51),
         ("Repeat of 2022", 29.3)],
        columns=["case", "eur_m"])
    hail["measure"] = ["Added capital"] * 3 + ["Cost of the event"]
    save(hail, "hail")
    return reinsurance


def export_pricing():
    """Write observed claim frequency by driver age and bonus-malus band."""
    query = """
        SELECT factor, band, MIN(value) AS sort_order,
               SUM(exposure) AS policy_years,
               SUM(claim_nb) / SUM(exposure) AS claims_per_year
        FROM (
            SELECT 'Driver age' AS factor, driv_age AS value, exposure, claim_nb,
                   CASE WHEN driv_age < 21 THEN '18-20' WHEN driv_age < 26 THEN '21-25'
                        WHEN driv_age < 31 THEN '26-30' WHEN driv_age < 41 THEN '31-40'
                        WHEN driv_age < 51 THEN '41-50' WHEN driv_age < 71 THEN '51-70'
                        ELSE '71+' END AS band
            FROM model_frame
            UNION ALL
            SELECT 'Bonus-malus', bonus_malus, exposure, claim_nb,
                   CASE WHEN bonus_malus <= 50 THEN '50 (best)'
                        WHEN bonus_malus <= 60 THEN '51-60'
                        WHEN bonus_malus <= 80 THEN '61-80'
                        WHEN bonus_malus <= 100 THEN '81-100'
                        ELSE 'Over 100' END
            FROM model_frame
        )
        GROUP BY factor, band
        ORDER BY factor, sort_order
    """
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        pricing = con.execute(query).df()
    save(pricing, "claim_frequency")
    return pricing


def main():
    """Export every table used by the Tableau story."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Files written to outputs/tableau:")
    headline = export_tail()
    drivers = export_drivers()
    reinsurance = export_results()
    pricing = export_pricing()
    for table in (headline, drivers[["scenario", "capital_eur_m", "change_share"]],
                  reinsurance, pricing):
        print("\n" + table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()