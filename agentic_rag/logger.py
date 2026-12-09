"""Interaction logging for reasoning traceability.

Every meaningful step (question received, routing decision, tool call,
tool result, final answer) is recorded as an event. Events are:
  * printed to the console in a readable form (so the notebook shows the trace)
  * appended to a JSON-Lines file (so runs can be audited afterwards)
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Event:
    run_id: str
    step: int
    timestamp: str
    agent: str          # "System", "Router Agent" or "Retriever Agent"
    event: str          # e.g. question, routing_decision, tool_call, tool_result, final_answer
    content: Any


@dataclass
class InteractionLogger:
    log_dir: str = "logs"
    echo: bool = True                      # print events as they happen
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    events: list[Event] = field(default_factory=list)

    def __post_init__(self) -> None:
        Path(self.log_dir).mkdir(parents=True, exist_ok=True)
        self.path = Path(self.log_dir) / "interactions.jsonl"

    def new_run(self) -> str:
        """Start a new traceable run (one per user question)."""
        self.run_id = uuid.uuid4().hex[:8]
        self.events = []
        return self.run_id

    def log(self, agent: str, event: str, content: Any) -> Event:
        ev = Event(
            run_id=self.run_id,
            step=len(self.events) + 1,
            timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
            agent=agent,
            event=event,
            content=content,
        )
        self.events.append(ev)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(ev), ensure_ascii=False, default=str) + "\n")
        if self.echo:
            text = str(content).strip().replace("\n", "\n      ")
            if len(text) > 600:
                text = text[:600] + " ...[truncated]"
            print(f"[{ev.step:02d}] {agent:<16} | {event:<17} | {text}")
        return ev

    def callback_for(self, agent_name: str):
        """Build a CrewAI ``step_callback`` that logs an agent's thoughts and tool use."""

        def _cb(step: Any) -> None:
            # AgentAction -> has .tool ; AgentFinish -> has .output
            thought = getattr(step, "thought", None)
            if thought:
                self.log(agent_name, "thought", thought)
            tool = getattr(step, "tool", None)
            if tool:
                self.log(agent_name, "tool_call",
                         {"tool": tool, "input": getattr(step, "tool_input", None)})
                result = getattr(step, "result", None)
                if result:
                    self.log(agent_name, "tool_result", result)
            elif hasattr(step, "output") and not tool:
                self.log(agent_name, "agent_finish", getattr(step, "output", step))

        return _cb

    def trace(self) -> list[dict]:
        """Events of the current run as plain dicts (handy for a DataFrame in the notebook)."""
        return [asdict(e) for e in self.events]
