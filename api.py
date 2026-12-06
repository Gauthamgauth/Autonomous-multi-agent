"""
FastAPI wrapper around the pipeline.

  uvicorn api:app --reload
  open http://127.0.0.1:8000/docs

Every request gets its own RunTracker, so concurrent requests never share or
reset each other's budget.
"""

from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ci_agent import config
from ci_agent.graph import run_pipeline
from ci_agent.tracking import BudgetExceededError, RunTracker

app = FastAPI(
    title="Autonomous Competitive Intelligence Agent",
    description="Give it a research goal, get back a sourced, confidence-tagged comparison report "
                "with a cost-efficiency table calculated in code.",
    version="1.0.0",
)


class ResearchRequest(BaseModel):
    goal: str = Field(..., min_length=10, max_length=300,
                      examples=["Compare Notion's and Monday.com's pricing and positioning for small teams"])
    companies: list[str] | None = Field(
        default=None, max_length=config.MAX_COMPANIES,
        description="Optional. If omitted, companies are extracted from the goal.",
        examples=[["Notion", "Monday.com"]],
    )
    team_sizes: list[int] = Field(default_factory=lambda: list(config.DEFAULT_TEAM_SIZES), max_length=8)
    billing: Literal["annual", "monthly"] = "annual"
    budget_usd: float = Field(default=config.MAX_BUDGET_USD, gt=0, le=2.0)


class ResearchResponse(BaseModel):
    report: str
    companies: list[dict]
    official_domains: list[str]
    plans: list[dict]
    cost_comparison: list[dict]
    tag_stats: dict
    usage: dict
    elapsed_seconds: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/research", response_model=ResearchResponse)
def research(req: ResearchRequest):
    # Sync endpoint -> FastAPI runs it in a worker thread; the tracker is local to this request.
    tracker = RunTracker(budget_usd=req.budget_usd)
    try:
        result = run_pipeline(req.goal, companies=req.companies, team_sizes=req.team_sizes,
                              billing=req.billing, tracker=tracker)
    except BudgetExceededError as exc:
        raise HTTPException(status_code=402, detail=str(exc))  # "would cost too much to finish"
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Pipeline failed: {exc}")

    return ResearchResponse(
        report=result.get("report", ""),
        companies=result.get("companies", []),
        official_domains=result.get("official_domains", []),
        plans=result.get("plans", []),
        cost_comparison=result.get("cost_comparison", []),
        tag_stats=result.get("tag_stats", {}),
        usage=result.get("usage", tracker.summary()),
        elapsed_seconds=result.get("elapsed_seconds", 0.0),
    )
