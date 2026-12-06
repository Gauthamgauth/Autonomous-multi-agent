import os
import sys
from pathlib import Path

# Unit tests never talk to real services: no LangSmith traces of fake runs,
# no reranker model download. Set before ci_agent loads .env (which won't override).
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGSMITH_TRACING"] = "false"
os.environ.setdefault("USE_RERANKER", "false")

# Make `import ci_agent` work when running `pytest` from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
