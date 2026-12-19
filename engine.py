"""Portfolio simulation engine — compounding, Monte Carlo, independent fund selection.

All numbers are planning aids, not forecasts. Fee drag is applied by subtracting
the fund TER from the gross expected return; entry loads reduce the invested lump.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
import numpy as np


# ---------------------------------------------------------------- core math

def monthly_rate(net_annual: float) -> float:
    """Monthly equivalent of a net annual return (e.g. 0.065 -> ~0.00526)."""
    return (1.0 + net_annual) ** (1.0 / 12.0) - 1.0


def deterministic_fv(lump: float, monthly: float, net_annual: float, years: float) -> float:
    """Closed-form future value: lump grown + monthly contributions at month-end."""
    rm = monthly_rate(net_annual)
    n = round(years * 12)
    fv_lump = lump * (1.0 + rm) ** n
    fv_sip = monthly * (((1.0 + rm) ** n - 1.0) / rm) if rm != 0 else monthly * n
    return fv_lump + fv_sip * (1.0 + rm)


def simulate(lump: float, monthly: float, years: float, mu: float, sigma: float,
             fee: float, n_paths: int = 2000, seed: int = 42) -> np.ndarray:
    """Monte Carlo wealth paths. Returns array (n_paths, months+1); column 0 = lump.

    Model: monthly i.i.d. normal returns with mean mu - fee, sd sigma (both annual),
    contributions added at the start of each month. Deliberately simple and
    explainable -- this is a teaching tool, not a risk model.
    """
    net = mu - fee
    rm, sm = monthly_rate(net), sigma / np.sqrt(12.0)
    n = round(years * 12)
    rng = np.random.default_rng(seed)
    rets = rng.normal(rm, sm, size=(n_paths, n))
    wealth = np.empty((n_paths, n + 1))
    wealth[:, 0] = lump
    for t in range(n):
        wealth[:, t + 1] = (wealth[:, t] + monthly) * (1.0 + rets[:, t])
    return wealth


def summarize(wealth: np.ndarray, lump: float, monthly: float, years: float) -> dict:
    finals = wealth[:, -1]
    contributed = lump + monthly * 12.0 * years
    pct = {p: float(np.percentile(finals, p)) for p in (5, 10, 25, 50, 75, 90, 95)}
    return {
        "contributed": contributed,
        "percentiles": pct,
        "prob_below_contributed": float(np.mean(finals < contributed)),
        "prob_loss_vs_lump": float(np.mean(finals < lump)),
        "worst_5pct": pct[5],
        "median": pct[50],
    }


def milestone_table(wealth: np.ndarray, lump: float, monthly: float,
                    mu: float, fee: float, years: float) -> list[dict]:
    """Rows for 5/10/15/20/25/30-year marks inside the horizon (MC + closed form)."""
    rows = []
    for y in (5, 10, 15, 20, 25, 30):
        if y > years:
            continue
        col = wealth[:, round(y * 12)]
        rows.append({
            "year": y,
            "contributed": lump + monthly * 12.0 * y,
            "p10": float(np.percentile(col, 10)),
            "median": float(np.percentile(col, 50)),
            "p90": float(np.percentile(col, 90)),
            "deterministic": deterministic_fv(lump, monthly, mu - fee, y),
        })
    return rows


# ------------------------------------------------------- independent selection

@dataclass(frozen=True)
class Fund:
    name: str
    isin: str
    wkn: str
    index_name: str
    n_stocks: int
    ter: float                      # fraction per year, e.g. 0.0007
    launch: tuple[int, int]         # (year, month)
    aum_eur_bn: float
    covers_em: bool
    physical: bool
    accumulating: bool
    note: str = ""

    @property
    def age_years(self) -> float:
        today = date.today()
        return (today.year - self.launch[0]) + (today.month - self.launch[1]) / 12.0

    @property
    def robustness(self) -> float:
        """0-1 score: half age (10y scale), half scale (EUR 10bn scale)."""
        return 0.5 * min(self.age_years / 10.0, 1.0) + 0.5 * min(self.aum_eur_bn / 10.0, 1.0)


FUNDS: list[Fund] = [
    Fund("Amundi Prime All Country World Acc (WEBN)", "IE0003XJA0J9", "ETF151",
         "Solactive Global Markets Large & Mid Cap", 3800, 0.0007, (2024, 6), 3.8,
         True, True, True,
         "Cheapest all-world with 2.5y live history and real scale."),
    Fund("SPDR MSCI ACWI IMI (SPYI)", "IE00B3YLTY66", "A1JYCV",
         "MSCI ACWI IMI (incl. small caps)", 9000, 0.0017, (2011, 7), 12.0,
         True, True, True,
         "The veteran: 15 years of tracking, widest index."),
    Fund("Vanguard FTSE All-World (VWCE)", "IE00BK5BQT80", "A2JAHZ",
         "FTSE All-World", 4200, 0.0022, (2019, 7), 20.0,
         True, True, True,
         "Community standard; very large and proven."),
    Fund("iShares Core MSCI World (EUN8/IWDA)", "IE00B4L5Y983", "A0RPWH",
         "MSCI World (developed only)", 1400, 0.0020, (2009, 9), 70.0,
         False, True, True,
         "Developed markets only - needs a separate EM fund."),
    Fund("Xtrackers FTSE All-World 1C", "IE000L6ZMMC4", "DBX0YG",
         "FTSE All-World", 4200, 0.0007, (2026, 4), 0.3,
         True, True, True,
         "Cheap and broad, but months old."),
    Fund("Vanguard FTSE Global All-Cap", "IE000VAHT5T0", "-",
         "FTSE Global All-Cap (incl. small caps)", 7200, 0.0007, (2026, 8), 0.1,
         True, True, True,
         "Widest index, youngest fund."),
    Fund("Scalable MSCI AC World Xtrackers 1C", "LU2903252349", "DBX1SC",
         "MSCI ACWI", 2600, 0.0015, (2026, 1), 0.05,
         True, True, True,
         "Competitor broker house brand; dominated."),
]

# Gates: (key, human criterion, predicate). A fund that fails a gate is out of the
# core slot unless the user explicitly overrides (tab shows which gate and why).
GATES: list[tuple[str, str, object]] = [
    ("cost",   "TER <= 0.25% p.a.",              lambda f: f.ter <= 0.0025),
    ("age",    "Fund live >= 2 years",           lambda f: f.age_years >= 2.0),
    ("aum",    "Assets >= EUR 1 bn",             lambda f: f.aum_eur_bn >= 1.0),
    ("breadth","Developed + EM in one fund",     lambda f: f.covers_em),
    ("repl",   "Physical replication",           lambda f: f.physical),
    ("class",  "Accumulating share class",       lambda f: f.accumulating),
]


def gate_results(fund: Fund) -> list[dict]:
    return [{"key": k, "criterion": c, "passed": bool(p(fund))} for k, c, p in GATES]


def score(fund: Fund) -> dict:
    res = gate_results(fund)
    passed = sum(r["passed"] for r in res)
    # dominated = some other all-gate-passing fund is at most as expensive
    # AND materially more robust (same-cost ties broken by robustness).
    others = [f for f in FUNDS if f is not fund]
    dominators = []
    for o in others:
        if all(p(o) for _, _, p in GATES) and o.ter <= fund.ter and o.robustness > fund.robustness * 1.25:
            dominators.append(o)
    return {"gates_passed": passed, "gates_total": len(GATES),
            "robustness": fund.robustness, "dominated_by": dominators}


def recommend() -> Fund:
    """Highest-robustness fund passing ALL gates; cheapest breaks ties."""
    full = [f for f in FUNDS if all(p(f) for _, _, p in GATES)]
    return sorted(full, key=lambda f: (-f.robustness, f.ter))[0]


# ------------------------------------------------------------ cost comparison

def wealth_after_costs(lump: float, monthly: float, years: float,
                       gross_mu: float, ter: float, entry_load: float = 0.0) -> float:
    """Terminal wealth net of TER (annual drag) and one-off entry load."""
    return deterministic_fv(lump * (1.0 - entry_load), monthly, gross_mu - ter, years)


# Crises: approximate peak-to-trough drawdowns of global developed equities.
CRISES = [
    ("Dot-com crash, 2000-2003", -0.51),
    ("Global financial crisis, 2008-2009", -0.55),
    ("COVID-19 crash, 2020", -0.34),
    ("Inflation-shock bear market, 2022", -0.25),
]


# ------------------------------------------------- trade-level funded stress

def simulate_trades(account: float, risk_pct: float, n_trades: int,
                    edge_r: float, sigma_r: float, n_paths: int = 1000,
                    seed: int = 7, trades_per_day: int = 3) -> dict:
    """Trade-by-trade Monte Carlo for a funded account.

    Each trade returns risk_pct * R_i on equity, R_i ~ Normal(edge_r, sigma_r).
    Returns wealth paths (n_paths, n_trades+1) plus breach diagnostics:
      - max-drawdown breach: equity dips (1 - max_dd) below the RUNNING PEAK
        (conservative trailing reading of prop-firm 'max drawdown');
      - daily breach: any trading day (trades_per_day trades) with a loss
        beyond daily_dd of the day-START equity.
    """
    rng = np.random.default_rng(seed)
    r = risk_pct
    rets = rng.normal(edge_r, sigma_r, size=(n_paths, n_trades))
    wealth = np.empty((n_paths, n_trades + 1))
    wealth[:, 0] = account
    for t in range(n_trades):
        wealth[:, t + 1] = wealth[:, t] * (1.0 + r * rets[:, t])

    days = n_trades // max(trades_per_day, 1)
    day_paths = wealth[:, 1: 1 + days * trades_per_day].reshape(n_paths, days, trades_per_day)
    day_start = np.concatenate(
        [wealth[:, :1], day_paths[:, :-1, -1]], axis=1)          # equity at each day start
    day_loss = 1.0 - day_paths.min(axis=2) / day_start           # worst intra-day dip, per day

    peak = np.maximum.accumulate(wealth, axis=1)
    dd_from_peak = 1.0 - wealth / peak
    return {
        "wealth": wealth,
        "breach_max": np.max(dd_from_peak, axis=1),
        "breach_daily": np.max(day_loss, axis=1),
    }
