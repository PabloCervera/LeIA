from typing import TypedDict

from src.agents.extractor import ExtractionResult
from src.agents.rigor import EvaluationResult
from src.agents.summarizer import SummaryResult


class GraphState(TypedDict):
    paper_id: str
    extraction: ExtractionResult | None
    evaluation: EvaluationResult | None
    summary: SummaryResult | None