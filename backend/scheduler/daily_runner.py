# backend/scheduler/daily_runner.py
import logging
from typing import Any, Dict, List
from backend.agent.copilot_agent import CopilotAgent
from backend.logs.journal_writer import write_journal, read_recent
from backend.memory.fragment_memory import FragmentMemory
from backend.agent.scorer import Scorer
from backend.agent.prompt_hash import hash_prompt

logger = logging.getLogger(__name__)

class DailyRunner:
    def __init__(self, copilot: CopilotAgent, fragment_memory: FragmentMemory, dry_run: bool = True, max_iterations: int = 1):
        self.copilot = copilot
        self.fragment_memory = fragment_memory
        self.dry_run = dry_run
        self.max_iterations = max_iterations
        self.scorer = Scorer()

    def gather_context(self, task: str = "abstract_cognition") -> Dict[str, Any]:
        fragments = self.fragment_memory.get_all() if hasattr(self.fragment_memory, "get_all") else self.fragment_memory.get()
        context = {
            "task": task,
            "instructions": "Propose an improvement to the reasoning pipeline or a small experiment to test.",
            "fragments_snapshot": fragments,
        }
        return context

    def execute_cognition(self, plan_output: Dict[str, Any]) -> Dict[str, Any]:
        if not plan_output.get("plan"):
            return {"executed": [], "note": "empty plan, nothing executed"}
        executed = [{"plan": plan_output.get("plan"), "status": "simulated" if self.dry_run else "applied"}]
        return {"executed": executed}

    def run_once(self, task: str = "abstract_cognition") -> Dict[str, Any]:
        context = self.gather_context(task)
        plan_resp = self.copilot.generate_plan(context)
        plan_payload = {
            "plan": plan_resp.get("plan"),
            "rationale": plan_resp.get("rationale"),
            "journal_entry": plan_resp.get("journal_entry"),
            "parse_meta": plan_resp.get("parse_meta", {}),
        }
        fragments = self.fragment_memory.get_all() if hasattr(self.fragment_memory, "get_all") else self.fragment_memory.get()
        try:
            score_obj = self.scorer.evaluate(plan_payload, last_plan="", fragments=fragments)
            score_value = score_obj.get("score", 0.0)
        except Exception as e:
            logger.exception("Scoring failed, defaulting to 0.0: %s", e)
            score_value = 0.0
        plan_payload["score"] = round(float(score_value), 4)
        plan_payload["tags"] = ["scored"]
        try:
            plan_payload["prompt_hash"] = hash_prompt(plan_resp.get("journal_entry", "") or "")
        except Exception:
            plan_payload["prompt_hash"] = ""
        execution = self.execute_cognition(plan_payload)
        journal = {
            "type": "cognition_run",
            "payload": {
                "context": context,
                "plan": plan_payload,
                "score": plan_payload["score"],
                "execution": execution,
            },
        }
        write_journal(journal)
        logger.info("Cognition run logged with score=%s", plan_payload["score"])
        recent = read_recent(50)
        scored_entries = []
        for entry in recent:
            payload = entry.get("payload") or {}
            plan_block = payload.get("plan") or {}
            tags = plan_block.get("tags") if isinstance(plan_block, dict) else None
            if tags and "scored" in tags:
                scored_entries.append(entry)
        review_out = self.copilot.review(scored_entries, apply_updates=True)
        write_journal({"type": "cognition_review", "payload": review_out})
        return {"journal": journal, "review": review_out}