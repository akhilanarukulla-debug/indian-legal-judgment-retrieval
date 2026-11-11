"""Run OpenNyAI directly on the included synthetic judgment."""
import sys
from pathlib import Path

# When invoked as ``python scripts/demo.py``, Python adds ``scripts/`` rather
# than the project root to sys.path. Add the root so the local backend package
# is importable without requiring an editable install.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.services.opennyai_service import OpenNyAIService

sample = PROJECT_ROOT / "data" / "sample" / "synthetic_judgment.txt"
print(OpenNyAIService().analyze(sample.read_text(encoding="utf-8")))
