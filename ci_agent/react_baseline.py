"""
Baseline: a single ReAct agent with one search tool.

Kept on purpose as a comparison point: it answers fast, but nothing checks its
sources or its numbers. The multi-agent pipeline exists to fix exactly that.

Run:  python -m ci_agent.react_baseline "Compare Slack and Microsoft Teams pricing for small teams"
"""

import sys

from langchain_tavily import TavilySearch
from langgraph.prebuilt import create_react_agent

from .llm import get_llm


def build_agent():
    return create_react_agent(get_llm(), tools=[TavilySearch(max_results=5)])


def ask(question: str) -> str:
    result = build_agent().invoke({"messages": [{"role": "user", "content": question}]})
    return result["messages"][-1].content


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Compare Slack and Microsoft Teams pricing for small teams."
    print(ask(q))
