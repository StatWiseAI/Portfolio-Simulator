"""Portfolio Simulator v0 - Streamlit decision-support app.

Tab 1  Projection        Monte Carlo fan chart + milestone table
Tab 2  Instrument select independent gate checklist over the global-ETF universe
Tab 3  Cost engine       terminal-wealth comparison, any fund vs the cheapest core
Tab 4  Drawdown coach    what historical crises would have done to this portfolio

Decision support, not auto-execution. Not investment advice.
"""
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from engine import (CRISES, FUNDS, GATES, deterministic_fv, gate_results, recommend,
                    score, simulate, simulate_trades, summarize, milestone_table,
                    wealth_after_costs)

BERLIN = ZoneInfo("Europe/Berlin")
GREEN, RED, NAVY = "#16A34A", "#DC2626", "#0F5E3C"
EUR = lambda v: f"EUR {v:,.0f}"

st.set_page_config(page_title="Portfolio Simulator v0", layout="wide")

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Assumptions")
    lump = st.number_input("Lump sum today (EUR)", 0.0, 1_000_000.0, 25_000.0, 500.0)
    monthly = st.number_input("Monthly contribution (EUR)", 0.0, 10_000.0, 100.0, 25.0)
    years = st.slider("Horizon (years)", 1, 40, 20)
    mu = st.slider("Expected gross return p.a. (%)", 3.0, 10.0, 6.5, 0.5) / 100
    sigma = st.slider("Expected volatility p.a. (%)", 5.0, 25.0, 15.0, 1.0) / 100
    fee = st.slider("Fund cost / TER (% p.a.)", 0.05, 2.0, 0.07, 0.01) / 100
    n_paths = st.slider("Monte Carlo paths", 500, 5_000, 2_000, 250)
    seed = st.number_input("Random seed (reproducibility)", 0, 10_000, 42)
    st.caption("Defaults match the playbook: EUR 25k lump, EUR 100/mo, "
               "6.5% gross, 15% vol, WEBN core at 0.07%.")
    st.caption(f"Berlin time {datetime.now(BERLIN).strftime('%H:%M:%S %Z')}")

mu_net = mu - fee
wealth = simulate(lump, monthly, years, mu, sigma, fee, n_paths, seed)
stats = summarize(wealth, lump, monthly, years)

st.title("Portfolio Simulator v0")
st.markdown("**Monte Carlo projection, independent instrument selection and cost "
            "engine for a long-horizon ETF investor.** Decision support - not "
            "auto-execution, not investment advice.")

tab_proj, tab_sel, tab_cost, tab_dd, tab_stress = st.tabs(
    ["1 · Projection", "2 · Instrument selection", "3 · Cost engine",
     "4 · Drawdown coach", "5 · Funded stress (Fig. 5 live)"])

# ------------------------------------------------------------- tab 1: projection
with tab_proj:
    months = np.arange(wealth.shape[1]) / 12.0
    pct = lambda q: np.percentile(wealth, q, axis=0)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=months, y=pct(90), mode="lines", line=dict(width=0),
                             name="p90", legendgroup="band80",
                             hovertemplate="p90: %{y:,.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=months, y=pct(10), mode="lines", line=dict(width=0),
                             fill="tonexty", fillcolor="rgba(22,163,74,0.10)",
                             name="p10-p90", legendgroup="band80"))
    fig.add_trace(go.Scatter(x=months, y=pct(75), mode="lines", line=dict(width=0),
                             name="p75", legendgroup="band50"))
    fig.add_trace(go.Scatter(x=months, y=pct(25), mode="lines", line=dict(width=0),
                             fill="tonexty", fillcolor="rgba(22,163,74,0.28)",
                             name="p25-p75", legendgroup="band50"))
    fig.add_trace(go.Scatter(x=months, y=pct(50), mode="lines",
                             line=dict(color=GREEN, width=3), name="Median path"))
    fig.add_trace(go.Scatter(x=months, y=[deterministic_fv(lump, monthly, mu_net, m / 12)
                             for m in np.arange(wealth.shape[1])],
                             mode="lines", line=dict(color=NAVY, dash="dash"),
                             name="Deterministic (closed form)"))
    fig.add_hline(y=stats["contributed"], line=dict(color=RED, dash="dot"),
                  annotation_text="Total contributed", annotation_position="left")
    fig.update_layout(template="plotly_white", height=460,
                      xaxis_title="Years", yaxis_title="Portfolio value (EUR)",
                      yaxis_tickformat=",.0f",
                      title=f"Simulated outcomes, {years}y horizon · "
                            f"{n_paths} paths · net {mu_net*100:.2f}% p.a. expected")
    st.plotly_chart(fig, use_container_width=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Median outcome", EUR(stats["median"]),
              f"contributed {EUR(stats['contributed'])}")
    c2.metric("Worst 5% of paths", EUR(stats["worst_5pct"]))
    c3.metric("P(ends below contributed)", f"{stats['prob_below_contributed']*100:.1f}%")
    c4.metric("P(ends below starting lump)", f"{stats['prob_loss_vs_lump']*100:.1f}%")

    st.subheader("Milestones")
    rows = milestone_table(wealth, lump, monthly, mu, fee, years)
    df = pd.DataFrame([{
        "Year": r["year"], "Contributed": EUR(r["contributed"]),
        "P10 (unlucky)": EUR(r["p10"]), "Median": EUR(r["median"]),
        "P90 (lucky)": EUR(r["p90"]), "Closed-form": EUR(r["deterministic"]),
    } for r in rows])
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.caption("MC percentiles over {n} paths; closed form compounds the expected "
               "return exactly. Real markets are lumpy - the fan, not the dashed "
               "line, is the honest picture.".format(n=n_paths))

# ------------------------------------------------- tab 2: instrument selection
with tab_sel:
    rec = recommend()
    rec_sc = score(rec)
    st.markdown(
        f"""
        <div style="background:linear-gradient(90deg,{GREEN},{NAVY});border-radius:8px;
             padding:16px 20px;color:#fff;margin-bottom:8px;">
          <span style="font-size:12px;letter-spacing:2px;">INDEPENDENT CHECKLIST VERDICT</span><br>
          <span style="font-size:22px;font-weight:700;">CORE: {rec.name}</span><br>
          <span style="font-size:14px;">{rec_sc['gates_passed']}/{rec_sc['gates_total']} gates
          passed · TER {rec.ter*100:.2f}% · {rec.age_years:.1f}y live ·
          EUR {rec.aum_eur_bn:.1f}bn · robustness {rec_sc['robustness']:.2f}</span>
        </div>""",
        unsafe_allow_html=True)
    st.caption(f"{rec.index_name} · ISIN {rec.isin} · WKN {rec.wkn} - {rec.note}")

    pick = st.radio("Inspect any candidate against the same gates:",
                    [f.name for f in FUNDS],
                    index=[f.isin for f in FUNDS].index(rec.isin),
                    horizontal=False)
    fund = next(f for f in FUNDS if f.name == pick)
    sc = score(fund)

    st.markdown(f"**Gate checklist - {fund.name}: {sc['gates_passed']}/{sc['gates_total']} passed**")
    gr = gate_results(fund)
    st.dataframe(pd.DataFrame([{
        "Gate": r["criterion"],
        "Result": "PASS" if r["passed"] else "FAIL",
        "Actual": {"cost": f"{fund.ter*100:.2f}%", "age": f"{fund.age_years:.1f}y",
                   "aum": f"EUR {fund.aum_eur_bn:.2f}bn", "breadth": "yes" if fund.covers_em else "no",
                   "repl": "physical" if fund.physical else "synthetic",
                   "class": "accumulating" if fund.accumulating else "distributing"}[r["key"]],
    } for r in gr]), use_container_width=True, hide_index=True)

    if sc["dominated_by"]:
        d = sc["dominated_by"][0]
        st.warning(f"DOMINATED: {d.name} passes all gates, costs no more "
                   f"({d.ter*100:.2f}% vs {fund.ter*100:.2f}%) and is materially more "
                   f"robust (score {d.robustness:.2f} vs {sc['robustness']:.2f}). "
                   f"Selection logic removes it from the core slot.")
    elif sc["gates_passed"] == sc["gates_total"]:
        st.success("Passes all gates. Among all-gate funds, ranking is by robustness "
                   "first, then cost - this fund is on that frontier.")
    else:
        st.error("Fails one or more gates for the CORE slot. A thematic or "
                 "single-region fund may still serve as a small satellite (<=5-10%).")

    st.subheader("Full universe")
    st.dataframe(pd.DataFrame([{
        "Fund": f.name, "ISIN": f.isin, "TER %": round(f.ter * 100, 2),
        "Live (y)": round(f.age_years, 1), "AUM EUR bn": f.aum_eur_bn,
        "Stocks": f.n_stocks,
        "Gates": f"{score(f)['gates_passed']}/{len(GATES)}",
        "Robustness": round(score(f)["robustness"], 2),
    } for f in FUNDS]).sort_values(["Gates", "TER %"], ascending=[False, True]),
        use_container_width=True, hide_index=True)
    st.caption("Gate thresholds: TER <= 0.25% - age >= 2y - AUM >= EUR 1bn - "
               "developed+EM in one fund - physical replication - accumulating. "
               "Data verified Dec 2026 from issuer/exchange sources; re-verify "
               "ISIN to instrument mapping in your broker before ordering.")

# ------------------------------------------------------------- tab 3: cost engine
with tab_cost:
    st.markdown("**Terminal wealth net of costs** - the same market, the only "
                "difference is what the wrapper charges. Gross return kept at "
                f"{mu*100:.1f}% for every row.")
    st.subheader("Compare any wrapper")
    cc1, cc2, cc3 = st.columns(3)
    cname = cc1.text_input("Candidate fund", "Deutsche Bank Growth SAA (recommended by DB)")
    cter = cc2.number_input("Its TER (% p.a.)", 0.0, 3.0, 1.59, 0.01)
    cload = cc3.number_input("Its entry load (%)", 0.0, 6.0, 4.0, 0.5) / 100

    candidates = [
        (f"{rec.name} (0.07%)", rec.ter, 0.0),
        ("Vanguard VWCE (0.22%)", 0.0022, 0.0),
        ("SPDR MSCI ACWI IMI (0.17%)", 0.0017, 0.0),
        (f"{cname} ({cter:.2f}% + {cload*100:.1f}% load)", cter / 100, cload),
        ("Bank savings account (~1.5%)", -0.015, 0.0),
    ]
    data = []
    base_w = None
    for label, ter, load in candidates:
        w = wealth_after_costs(lump, monthly, years, mu, ter, load)
        if base_w is None:
            base_w = w
        data.append({"Wrapper": label, "Terminal wealth": w,
                     "vs cheapest core": w - base_w})
    cdf = pd.DataFrame(data)
    fig2 = go.Figure(go.Bar(
        x=cdf["Terminal wealth"], y=cdf["Wrapper"], orientation="h",
        marker_color=[GREEN if d > -1 else RED for d in cdf["vs cheapest core"]],
        text=[EUR(v) for v in cdf["Terminal wealth"]], textposition="outside"))
    fig2.update_layout(template="plotly_white", height=300,
                       xaxis_title=f"Terminal wealth after {years}y (EUR)",
                       yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig2, use_container_width=True)
    worst = cdf.iloc[-2]
    st.error(f"Cost verdict: the {cname} wrapper ends {EUR(base_w - worst['Terminal wealth'])} "
             f"behind the cheapest core over {years} years on identical markets - "
             f"roughly {(base_w - worst['Terminal wealth']) / base_w * 100:.0f}% of "
             f"terminal wealth lost to fees and load.")
    st.caption("Entry load reduces the invested lump once; TER drags every year. "
               "Cash row models 1.5% credit interest as a negative-equity TER.")

# ------------------------------------------------------------ tab 4: drawdown coach
with tab_dd:
    st.markdown("**Behavioral inoculation.** Approximate peak-to-trough drawdowns of "
                f"global developed equities, applied to a EUR {lump:,.0f} portfolio. "
                "Historical recovery took 3-6 years each time; sellers in the trough "
                "never collected the recovery.")
    st.dataframe(pd.DataFrame([{
        "Crisis": name,
        "Drawdown": f"{dd*100:.0f}%",
        "EUR 25k becomes": EUR(lump * (1 + dd)),
        "Required belief": f"Hold through -{abs(dd)*100:.0f}% and keep the EUR {monthly:,.0f}/mo running",
    } for name, dd in CRISES]), use_container_width=True, hide_index=True)
    p10_end = stats["worst_5pct"]
    st.info(f"Across {n_paths} simulated paths, 1 in 20 ends below {EUR(p10_end)} "
            f"after {years} years - and the path there routinely dips 20-30% below "
            "contributed capital. If that ride would force a sale, stage your entry "
            "in 3 monthly tranches instead of one lump sum. That is the single most "
            "important judgment in this tool.")


# --------------------------------------------------- tab 5: funded stress test
with tab_stress:
    st.markdown("**Figure 5, made interactive.** Trade-by-trade Monte Carlo of the "
                "$100k GetLeveraged account: every trade risks your chosen fraction of "
                "*current* equity, outcomes drawn per trade, breach lines computed from "
                "the firm's own drawdown rules. Move the sliders - see what breaks you.")
    s1, s2, s3, s4 = st.columns(4)
    acct = s1.number_input("Account size (USD)", 10_000.0, 500_000.0, 100_000.0, 10_000.0)
    risk_t = s2.slider("Risk per trade (%)", 0.05, 1.0, 0.15, 0.05) / 100
    trades_y = s3.slider("Trades per year", 24, 300, 120, 12)
    tpd = s4.slider("Trades per day (for daily-DD test)", 1, 8, 3)
    s5, s6, s7 = st.columns(3)
    edge = s5.slider("Expectancy per trade (R)", -0.20, 0.20, 0.05, 0.01,
                     help="Your plan gate: >= +0.10R after costs. Below +0.05 the account bleeds.")
    vol_r = s6.slider("Per-trade R volatility", 0.3, 2.0, 1.0, 0.1)
    dd_daily, dd_max = s7.slider("Daily DD limit (%)", 1.0, 6.0, 3.0, 0.5),                        st.slider("Max total DD (%)", 2.0, 12.0, 6.0, 0.5)

    st_res = simulate_trades(acct, risk_t, trades_y, edge, vol_r,
                             n_paths=n_paths, seed=seed, trades_per_day=tpd)
    wS, mS = st_res["wealth"], np.arange(st_res["wealth"].shape[1])
    pS = lambda q: np.percentile(wS, q, axis=0)
    p_daily = float(np.mean(st_res["breach_daily"] > dd_daily / 100))
    p_max = float(np.mean(st_res["breach_max"] > dd_max / 100))

    figS = go.Figure()
    figS.add_trace(go.Scatter(x=mS, y=pS(90), mode="lines", line=dict(width=0),
                              name="p90", legendgroup="b"))
    figS.add_trace(go.Scatter(x=mS, y=pS(10), mode="lines", line=dict(width=0),
                              fill="tonexty", fillcolor="rgba(22,163,74,0.12)",
                              name="p10-p90", legendgroup="b"))
    figS.add_trace(go.Scatter(x=mS, y=pS(50), mode="lines",
                              line=dict(color=GREEN, width=2.5), name="Median"))
    figS.add_hline(y=acct * (1 - dd_max / 100), line=dict(color=RED, width=1.6),
                   annotation_text=f"Max DD breach ({dd_max:.1f}%)",
                   annotation_position="left")
    figS.update_layout(template="plotly_white", height=430,
                       xaxis_title="Trades", yaxis_title="Account equity (USD)",
                       yaxis_tickformat=",.0f",
                       title=f"Trade-level Monte Carlo · {n_paths} paths · "
                             f"{risk_t*100:.2f}% risk/trade · edge {edge:+.2f}R · "
                             f"sigma {vol_r:.1f}R")
    st.plotly_chart(figS, use_container_width=True)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("P(daily DD breached ≥ once/yr)", f"{p_daily*100:.0f}%",
              "3-loss day is the usual cause" if p_daily > 0.3 else None)
    m2.metric("P(max DD breached)", f"{p_max*100:.0f}%",
              "account gone" if p_max > 0.05 else "6% beaten by construction")
    m3.metric("Final equity p10 / median",
              f"{EUR(pS(10)[-1])} / {EUR(pS(50)[-1])}")
    m4.metric("Median worst drawdown", f"{float(np.median(st_res['breach_max']))*100:.1f}%")

    if p_max > 0.05 or p_daily > 0.50:
        st.error("This configuration breaches with realistic probability. At plan risk "
                 "(0.15%, edge ≥ +0.05R) a streak of 8 - your documented worst - costs "
                 "~1.2%. If the fan touches the red line, the sliders, not the market, "
                 "are the problem.")
    else:
        st.success("Survivor configuration: breach risk dominated by arithmetic, "
                   "not luck. Lock these sliders in your journal and trade only this.")
    st.caption("Model: per-trade return = risk × R, R ~ Normal(edge, sigma) - simple, "
               "explainable, conservative (ignores fat tails; keep sigma realistic). "
               "Max-DD read as trailing from equity peak; daily DD tested within trading "
               "days of trades_per_day trades. Rebuild any assumption in engine.py.")
