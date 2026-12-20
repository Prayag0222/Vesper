"""Conservative, review-gated analysis of verified experience traces."""

import hashlib
import json

from app.memory.database import get_connection


class LearningEngine:
    """Find repeated tool patterns associated with explicit outcomes.

    This first learning pass does not read unknown outcomes or raw conversation
    text. Candidates are evidence-linked suggestions and never execute tools.
    """

    MIN_SUCCESS_TRACES = 2
    MIN_CONFIDENCE = 0.67

    def analyze(self):
        with get_connection() as connection:
            rows = connection.execute("""
                SELECT id, tool_names, task_outcome, outcome_evidence,
                       execution_evidence, strategy_name
                FROM experience_traces
                WHERE task_outcome IN ('succeeded', 'failed')
                  AND outcome_evidence IS NOT NULL
                ORDER BY id
            """).fetchall()

            groups = {}
            for row in rows:
                try:
                    evidence = json.loads(row["outcome_evidence"])
                    legacy_tools = json.loads(row["tool_names"])
                    steps = json.loads(row["execution_evidence"] or "[]")
                except (TypeError, ValueError):
                    continue
                if evidence.get("verified") is not True or not evidence.get("source"):
                    continue
                # Empty tool selections do not describe a reusable strategy.
                ordered_tools = []
                for step in steps:
                    if step.get("status") == "succeeded" and step.get("tool_name"):
                        ordered_tools.append(step["tool_name"])
                tools = ordered_tools or sorted(set(legacy_tools))
                if not tools:
                    continue
                strategy_name = str(row["strategy_name"] or "unspecified")
                key = (json.dumps(tools, ensure_ascii=False, separators=(",", ":"))
                       if strategy_name == "unspecified" and not steps else
                       json.dumps({"strategy": strategy_name, "tools": tools},
                                  ensure_ascii=False, sort_keys=True, separators=(",", ":")))
                groups.setdefault(key, {"tools": tools, "strategy": strategy_name,
                                        "success": [], "failure": []})[
                    "success" if row["task_outcome"] == "succeeded" else "failure"
                ].append(row["id"])

            candidates = []
            for key, group in groups.items():
                total = len(group["success"]) + len(group["failure"])
                success_confidence = len(group["success"]) / total if total else 0.0
                if len(group["success"]) >= self.MIN_SUCCESS_TRACES and success_confidence >= self.MIN_CONFIDENCE:
                    candidate_type = "successful_strategy"
                    confidence = success_confidence
                    supporting, contradictory = group["success"], group["failure"]
                    strategy_key = hashlib.sha256(key.encode("utf-8")).hexdigest()
                elif len(group["failure"]) >= 2 and (1.0 - success_confidence) >= self.MIN_CONFIDENCE:
                    candidate_type = "repeated_failure_pattern"
                    confidence = 1.0 - success_confidence
                    supporting, contradictory = group["failure"], group["success"]
                    strategy_key = hashlib.sha256(("failure:" + key).encode("utf-8")).hexdigest()
                else:
                    continue
                candidate_id = connection.execute("""
                    SELECT id FROM learning_candidates WHERE strategy_key = ?
                """, (strategy_key,)).fetchone()
                if candidate_id is None:
                    if (
                        (candidate_type == "successful_strategy" and len(group["success"]) < self.MIN_SUCCESS_TRACES)
                        or (candidate_type == "repeated_failure_pattern" and len(group["failure"]) < 2)
                        or confidence < self.MIN_CONFIDENCE
                    ):
                        continue
                    cursor = connection.execute("""
                        INSERT INTO learning_candidates (
                            strategy_key, candidate_type, tool_names, confidence
                        ) VALUES (?, ?, ?, ?)
                    """, (strategy_key, candidate_type,
                          json.dumps(group["tools"], ensure_ascii=False), confidence))
                    candidate_id = cursor.lastrowid
                else:
                    candidate_id = candidate_id["id"]
                    connection.execute("""
                        UPDATE learning_candidates
                        SET confidence = ?, candidate_type = ?, updated_at = CURRENT_TIMESTAMP
                        WHERE id = ? AND status = 'candidate'
                    """, (confidence, candidate_type, candidate_id))
                for trace_id in supporting:
                    connection.execute("""
                        INSERT OR IGNORE INTO learning_candidate_evidence
                            (candidate_id, trace_id, evidence_role)
                        VALUES (?, ?, 'supporting')
                    """, (candidate_id, trace_id))
                for trace_id in contradictory:
                    connection.execute("""
                        INSERT OR IGNORE INTO learning_candidate_evidence
                            (candidate_id, trace_id, evidence_role)
                        VALUES (?, ?, 'contradictory')
                    """, (candidate_id, trace_id))
                candidates.append(self._get(connection, candidate_id))
            return candidates

    def list_candidates(self, status=None):
        with get_connection() as connection:
            if status is None:
                rows = connection.execute(
                    "SELECT id FROM learning_candidates ORDER BY id"
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT id FROM learning_candidates WHERE status = ? ORDER BY id",
                    (status,),
                ).fetchall()
            return [self._get(connection, row["id"]) for row in rows]

    def review(self, candidate_id, decision):
        if decision not in {"accepted", "rejected"}:
            raise ValueError("decision must be accepted or rejected")
        with get_connection() as connection:
            cursor = connection.execute("""
                UPDATE learning_candidates
                SET status = ?, reviewed_at = CURRENT_TIMESTAMP,
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = ? AND status = 'candidate'
            """, (decision, candidate_id))
            if cursor.rowcount != 1:
                raise ValueError("Unknown or already reviewed learning candidate")
            return self._get(connection, candidate_id)

    @staticmethod
    def _get(connection, candidate_id):
        row = connection.execute(
            "SELECT * FROM learning_candidates WHERE id = ?", (candidate_id,)
        ).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["tool_names"] = json.loads(result["tool_names"])
        result["supporting_trace_ids"] = []
        result["contradictory_trace_ids"] = []
        links = connection.execute("""
            SELECT trace_id, evidence_role FROM learning_candidate_evidence
            WHERE candidate_id = ? ORDER BY trace_id
        """, (candidate_id,)).fetchall()
        for link in links:
            field = "supporting_trace_ids" if link["evidence_role"] == "supporting" else "contradictory_trace_ids"
            result[field].append(link["trace_id"])
        return result

    def optimize_skill_from_traces(self, capability: str, current_instructions: str = "") -> dict:
        """Synthesize a reviewable prompt/skill optimization proposal from verified traces."""
        self.analyze()
        candidates = self.list_candidates()
        successes = [c for c in candidates if c.get("candidate_type") == "successful_strategy"]
        failures = [c for c in candidates if c.get("candidate_type") == "repeated_failure_pattern"]
        successes.sort(key=lambda c: (-float(c.get("confidence", 0.0)), -len(c.get("supporting_trace_ids", []))))
        failures.sort(key=lambda c: (-float(c.get("confidence", 0.0)), -len(c.get("supporting_trace_ids", []))))

        recommended_tools = successes[0]["tool_names"] if successes else []
        top_confidence = float(successes[0]["confidence"]) if successes else 0.0
        avoid_tools = [f["tool_names"] for f in failures[:3]]

        lines = [current_instructions.strip()] if str(current_instructions or "").strip() else []
        lines.append(f"Capability: {str(capability or 'general').strip()}")
        if recommended_tools:
            lines.append(f"Preferred verified tool sequence: {' -> '.join(recommended_tools)} (confidence {top_confidence:.2f}).")
        if avoid_tools:
            lines.append(f"Avoid known failure patterns: {avoid_tools}.")

        return {
            "ok": True,
            "capability": str(capability or "general").strip(),
            "recommended_tool_order": recommended_tools,
            "avoid_patterns": avoid_tools,
            "confidence": top_confidence,
            "supporting_candidates": len(successes),
            "failure_warnings": len(failures),
            "optimized_instructions": "\n".join(lines),
            "auto_activated": False,
        }
