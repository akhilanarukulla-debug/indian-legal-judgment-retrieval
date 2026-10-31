"""Run OpenNyAI directly on the included synthetic judgment."""
from pathlib import Path
from backend.services.opennyai_service import OpenNyAIService

sample = Path(__file__).parents[1] / "data" / "sample" / "synthetic_judgment.txt"
print(OpenNyAIService().analyze(sample.read_text(encoding="utf-8")))
