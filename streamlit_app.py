"""
Streamlit demo for the competitive intelligence agent.

  streamlit run streamlit_app.py
"""

import os
import re

import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Competitive intelligence agent", page_icon=":material/travel_explore:", layout="wide")


def _load_secrets_into_env() -> None:
    """Locally the keys come from .env; on Streamlit Cloud from st.secrets."""
    for key in ("OPENAI_API_KEY", "TAVILY_API_KEY", "LANGCHAIN_API_KEY", "LANGCHAIN_TRACING_V2",
                "LANGCHAIN_PROJECT", "USE_RERANKER"):
        if os.getenv(key):
            continue
        try:
            if key in st.secrets:
                os.environ[key] = str(st.secrets[key])
        except Exception:  # no secrets.toml - fine, .env is used instead
            pass


_load_secrets_into_env()

from ci_agent import config  # noqa: E402  (after secrets are in the environment)
from ci_agent.graph import NODE_LABELS, stream_pipeline  # noqa: E402
from ci_agent.tracking import BudgetExceededError, RunTracker  # noqa: E402

EXAMPLES = {
    "Notion vs Monday.com": ("Compare Notion and Monday.com pricing and positioning for small teams", "Notion, Monday.com"),
    "Slack vs Teams": ("Compare Slack and Microsoft Teams pricing for a 10-person startup", "Slack, Microsoft Teams"),
    "Asana vs ClickUp": ("Compare Asana and ClickUp plans and pricing for growing teams", "Asana, ClickUp"),
    "Shopify vs BigCommerce": ("Compare Shopify and BigCommerce pricing for a new online store", "Shopify, BigCommerce"),
    "Notion vs Confluence (security)": ("Compare Notion and Confluence on security and compliance: SOC 2, HIPAA, GDPR",
                                        "Notion, Confluence"),
}
MAX_RUNS_PER_SESSION = 3
TAG_COLORS = {"VERIFIED": "green", "LIKELY": "orange", "UNCERTAIN": "red"}
TAG_RE = re.compile(r"\[(VERIFIED|LIKELY|UNCERTAIN)\b:?\s*([^\]]*)\]")


def pretty(text: str) -> str:
    """Escape $ (otherwise Streamlit renders it as LaTeX) and turn tags into colored badges."""
    text = text.replace("$", r"\$")

    def badge(m: re.Match) -> str:
        detail = m.group(2).strip().replace("[", "(").replace("]", ")")
        label = f"{m.group(1)}: {detail}" if detail else m.group(1)
        return f":{TAG_COLORS[m.group(1)]}-badge[{label}]"

    return TAG_RE.sub(badge, text)


def use_example() -> None:
    choice = st.session_state.get("example")
    if choice:
        st.session_state.goal, st.session_state.companies = EXAMPLES[choice]


# ---------------------------------------------------------------- state
st.session_state.setdefault("goal", EXAMPLES["Notion vs Monday.com"][0])
st.session_state.setdefault("companies", EXAMPLES["Notion vs Monday.com"][1])
st.session_state.setdefault("result", None)
st.session_state.setdefault("runs", 0)
runs_left = MAX_RUNS_PER_SESSION - st.session_state.runs

# -------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    budget = st.slider("LLM budget per run (USD)", 0.05, 1.0, config.MAX_BUDGET_USD, 0.05,
                       help="The run stops before it spends more than this.")
    billing = st.segmented_control("Billing period", ["annual", "monthly"], default="annual", required=True,
                                   format_func=str.capitalize)
    st.divider()
    st.caption(f"Model: `{config.LLM_MODEL}`  \nReranker: {'on' if config.USE_RERANKER else 'off'}")
    missing = [k for k in ("OPENAI_API_KEY", "TAVILY_API_KEY") if not os.getenv(k)]
    if missing:
        st.error(f"Missing {', '.join(missing)}. Add them to `.env` or `.streamlit/secrets.toml`.",
                 icon=":material/key_off:")
    else:
        st.success("API keys loaded", icon=":material/key:")

# ---------------------------------------------------------------- input
st.title(":material/travel_explore: Competitive intelligence agent")
st.caption("Six agents research, verify and price-compare companies. Every claim is tagged "
           "VERIFIED (official site), LIKELY (third-party) or UNCERTAIN, and cost math is done in code.")

st.pills("Examples", list(EXAMPLES), key="example", on_change=use_example)

with st.form("research"):
    st.text_area("Research goal", key="goal", height=80, max_chars=300)
    left, right = st.columns([3, 2], vertical_alignment="bottom")
    left.text_input("Companies (optional, comma-separated)", key="companies",
                    help="Leave empty to let the agent extract them from the goal.")
    team_sizes = right.pills("Team sizes to price", [1, 3, 5, 10, 25, 50, 100], selection_mode="multi",
                             default=config.DEFAULT_TEAM_SIZES, format_func=lambda n: f"{n} seats")
    submitted = st.form_submit_button("Run research", type="primary", icon=":material/play_arrow:",
                                      disabled=bool(missing) or runs_left <= 0)
st.caption(f"{runs_left} of {MAX_RUNS_PER_SESSION} runs left in this session.")

# ------------------------------------------------------------------ run
if submitted:
    goal = st.session_state.goal.strip()
    companies = [c.strip() for c in st.session_state.companies.split(",") if c.strip()] or None
    if len(goal) < 10:
        st.warning("Please write a goal of at least 10 characters.")
        st.stop()
    st.session_state.runs += 1
    tracker = RunTracker(budget_usd=budget)
    st.session_state.result = None
    with st.status(":shimmer[Agents at work]", expanded=True) as status:
        try:
            for node, update in stream_pipeline(goal, companies=companies, team_sizes=team_sizes or None,
                                                billing=billing, tracker=tracker):
                if node == "__done__":
                    st.session_state.result = update
                    break
                with st.status(NODE_LABELS.get(node, node), type="step", state="complete"):
                    if node == "resolver":
                        for c in update.get("companies", []):
                            st.write(f"**{c['name']}** → `{c['domain'] or 'not found'}`")
                    elif node == "planner":
                        for q in update.get("sub_questions", []):
                            st.write(f"- {q}")
                    elif node == "researcher":
                        refs = [r for f in update.get("findings", []) for r in f["refs"]]
                        official = sum(r["label"] == "PRIMARY" for r in refs)
                        st.write(f"{len(refs)} sources read, {official} from official sites")
                    elif node == "pricing":
                        st.write(f"{len(update.get('plans', []))} pricing plans extracted")
                    elif node == "verifier":
                        st.write(f"{len(update.get('verified', []))} findings tagged")
                    elif node == "writer":
                        st.write("Report ready")
            result = st.session_state.result
            status.update(label=f"Done in {result['elapsed_seconds']}s", state="complete", expanded=False)
        except BudgetExceededError as exc:
            status.update(label="Stopped: budget reached", state="error")
            st.error(str(exc), icon=":material/savings:")
        except Exception as exc:
            status.update(label="Run failed", state="error")
            st.exception(exc)

# -------------------------------------------------------------- results
result = st.session_state.result
if not result:
    st.stop()

stats = result.get("tag_stats", {})
usage = result.get("usage", {})
plans = result.get("plans", [])
plan_conf = stats.get("pricing_plans", {})

with st.container(horizontal=True):
    st.metric("Claims verified on official sites", f"{stats.get('verified_ratio', 0):.0%}",
              help=f"{stats.get('VERIFIED', 0)} verified, {stats.get('LIKELY', 0)} likely, "
                   f"{stats.get('UNCERTAIN', 0)} uncertain", border=True)
    st.metric("Pricing plans from official pages", f"{plan_conf.get('VERIFIED', 0)}/{len(plans)}", border=True)
    st.metric("LLM cost", f"${usage.get('llm_cost_usd', 0):.4f}", help=f"{usage.get('llm_calls', 0)} calls", border=True)
    st.metric("Tavily credits", usage.get("tavily_credits", 0),
              help=f"≈ ${usage.get('tavily_payg_cost_usd', 0):.3f} on pay-as-you-go", border=True)
    st.metric("Run time", f"{result.get('elapsed_seconds', 0)}s", border=True)

report_tab, cost_tab, sources_tab = st.tabs([":material/description: Report", ":material/payments: Cost comparison",
                                             ":material/fact_check: Sources & claims"])

with report_tab:
    st.markdown(pretty(result.get("report", "")))
    st.download_button("Download report (.md)", result.get("report", ""), file_name="competitive_report.md",
                       mime="text/markdown", icon=":material/download:")

with cost_tab:
    rows = result.get("cost_comparison", [])
    if not rows or not plans:
        st.info("No pricing could be extracted for these companies.", icon=":material/info:")
    else:
        with st.container(horizontal=True):
            for row in rows:
                if row["cheapest"]:
                    st.metric(f"{row['team_size']} seats: cheaper option", row["cheapest"],
                              f"saves ${row['monthly_saving']:,.2f}/mo ({row['saving_pct']}%)", border=True)
                else:
                    st.metric(f"{row['team_size']} seats", "No clear winner", border=True)

        long = pd.DataFrame([
            {"Team size": f"{row['team_size']} seats", "Company": company, "Monthly cost": e["monthly_cost"],
             "Annual cost": e["annual_cost"], "Plan": e["plan"], "Per seat / month": e["per_seat_monthly"],
             "Confidence": e.get("confidence"), "Source": e.get("source_domain")}
            for row in rows for company, e in row["companies"].items()
        ])
        order = [f"{r['team_size']} seats" for r in rows]
        chart = (
            alt.Chart(long.dropna(subset=["Monthly cost"]))
            .mark_bar()
            .encode(
                x=alt.X("Team size:N", sort=order, title=None),
                xOffset="Company:N",
                y=alt.Y("Monthly cost:Q", title="Monthly cost (USD)"),
                color=alt.Color("Company:N"),
                tooltip=["Company", "Plan", "Team size", alt.Tooltip("Monthly cost:Q", format="$,.2f"),
                         alt.Tooltip("Per seat / month:Q", format="$,.2f"), "Confidence"],
            )
        )
        st.altair_chart(chart, alt=f"Monthly cost of the cheapest paid plan per company, {billing} billing")
        money = st.column_config.NumberColumn(format="dollar")
        st.dataframe(long, hide_index=True, column_config={"Monthly cost": money, "Annual cost": money,
                                                            "Per seat / month": money},
                     alt="Cheapest paid plan per company and team size")

        st.subheader("All extracted plans")
        plans_df = pd.DataFrame(plans)[["company", "plan_name", "pricing_model", "price_monthly_billing",
                                        "price_annual_billing", "min_seats", "max_seats", "confidence",
                                        "source_domain", "notes"]]
        st.dataframe(
            plans_df, hide_index=True,
            column_config={
                "company": "Company", "plan_name": "Plan", "pricing_model": "Model",
                "price_monthly_billing": st.column_config.NumberColumn("Billed monthly", format="dollar"),
                "price_annual_billing": st.column_config.NumberColumn("Billed annually (per month)", format="dollar"),
                "min_seats": "Min seats", "max_seats": "Max seats", "confidence": "Confidence",
                "source_domain": "Source", "notes": "Notes",
            },
            alt="Every pricing plan extracted, with its source and confidence",
        )
        st.caption("Cheapest *paid* plan that fits each team size. List prices only: taxes, discounts and add-ons excluded.")

with sources_tab:
    st.write("Official domains used for this run: " +
             (", ".join(f"`{d}`" for d in result.get("official_domains", [])) or "none found"))
    for finding, verified in zip(result.get("findings", []), result.get("verified", [])):
        with st.container(border=True):
            st.markdown(f"**{finding['question']}**")
            st.markdown(pretty(verified))
            if finding["refs"]:
                st.dataframe(pd.DataFrame(finding["refs"]), hide_index=True,
                             column_config={"n": "Ref", "url": st.column_config.LinkColumn("URL"),
                                            "domain": "Domain", "label": "Trust"},
                             alt=f"Sources for: {finding['question']}")
