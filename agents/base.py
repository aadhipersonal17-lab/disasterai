"""Shared agent base class. Agents are DETERMINISTIC Python components
(OpenCV / pretrained YOLO / rule-based scoring). They are NOT autonomous LLM agents."""
from __future__ import annotations

import time
import traceback


class BaseAgent:
    name = "Agent"
    role = ""
    method = "Deterministic rules"

    def describe_inputs(self, ctx: dict) -> dict:
        return {}

    def run(self, ctx: dict) -> tuple[dict, dict, str]:
        """Return (full_output, output_summary, explanation). Must not mutate ctx."""
        raise NotImplementedError

    def execute(self, ctx: dict) -> dict:
        rec = {"agent": self.name, "role": self.role, "method": self.method,
               "status": "running", "inputs": {}, "outputs": {}, "explanation": "", "duration_ms": 0}
        t0 = time.perf_counter()
        try:
            rec["inputs"] = self.describe_inputs(ctx)
            full, summary, expl = self.run(ctx)
            rec.update(status="completed", outputs=summary, explanation=expl)
            rec["_full"] = full
        except Exception as e:
            rec.update(status="failed", explanation=f"{type(e).__name__}: {e}",
                       traceback=traceback.format_exc())
        rec["duration_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return rec
