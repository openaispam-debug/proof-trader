"""
backend/agent/scorer.py

Simple, tunable scorer for planner outputs.

This module exposes Scorer class with evaluate(plan_output, last_plan, fragments) returning component scores and aggregate.
"""
from typing import Dict, Any
import math
import difflib

def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, v))

class Scorer:
    DEFAULT_WEIGHTS = {"clarity": 0.4, "novelty": 0.3, "consistency": 0.3}

    def __init__(self, scoring_weights: Dict[str, float] = None):
        self.weights = scoring_weights or self.DEFAULT_WEIGHTS.copy()

    def evaluate(self, plan_output: Dict[str, Any], last_plan: str = "", fragments: Dict[str, Any] = None) -> Dict[str, Any]:
        plan = (plan_output.get("plan") or "") if isinstance(plan_output.get("plan"), str) else " ".join(plan_output.get("plan", []))
        rationale = plan_output.get("rationale", "") or ""
        # clarity
        length = len(plan.strip())
        if length == 0:
            clarity = 0.0
        else:
            ideal = 30.0
            clarity = _clamp01(1.0 - abs(length - ideal) / (ideal + 50.0))
        # novelty
        if not last_plan:
            novelty = 1.0
        else:
            seq = difflib.SequenceMatcher(None, last_plan, plan)
            similarity = seq.ratio()
            novelty = _clamp01(1.0 - similarity)
        # consistency
        consistency = 0.5
        if fragments:
            mw = fragments.get("macro_weight", 0.5)
            if "refactor" in plan.lower() or "modular" in plan.lower():
                consistency = _clamp01(0.2 + 0.8 * mw)
            else:
                consistency = _clamp01(0.8 * (1.0 - mw))
        weights = self.weights
        score = _clamp01(
            clarity * weights.get("clarity", 0.0) + novelty * weights.get("novelty", 0.0) + consistency * weights.get("consistency", 0.0)
        )
        return {
            "clarity": round(clarity, 4),
            "novelty": round(novelty, 4),
            "consistency": round(consistency, 4),
            "weights": weights,
            "score": round(score, 4),
        }

"""