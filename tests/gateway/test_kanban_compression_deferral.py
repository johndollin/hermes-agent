"""A compression-deferred kanban turn is a soft stop, never a crash (t_57745014).

Diagnosis t_207b8c92: a prepared compaction pass defers the main turn's next API
request; the soft result (partial=True, failed=False) used to map to exit 1, the
dispatcher booked a crash and retried on the same bloated session until gave_up.
The contract now: the worker bounded-waits for the prepared pass and re-prompts
in-run, and a deferral that survives is booked as the transient requeue exit —
never as a crash."""
import json
import os

from gateway import session_kanban
from hermes_cli import kanban_db as kb
from hermes_cli.kanban_db_connect import connect_closing
from hermes_cli.turn_exit import turn_exit_code

DEFERRED_COPY = ("Context compression is already running for this session. Please retry "
                 "in a moment — your next message will be processed once the concurrent "
                 "compression finishes.")


def _deferred_result():
    """The soft result ``_compression_deferred_result`` produces (lock-contention reason)."""
    return {"final_response": DEFERRED_COPY, "messages": [{"role": "user", "content": "work"}],
            "completed": False, "api_calls": 3, "error": DEFERRED_COPY, "partial": True,
            "failed": False, "compression_deferred": True, "session_id": "s1",
            "compression_deferred_reason": "lock"}


class _Agent:
    session_id = "s1"

    def __init__(self, results):
        self.results, self.calls = list(results), []
        self._session_db = self

    def get_messages_as_conversation(self, _sid, **_kwargs):
        return [{"role": "user", "content": "from-store"}]

    def run_conversation(self, message, conversation_history=None, turn_author=None):
        self.calls.append((message, conversation_history))
        return self.results.pop(0)


def _claimed_frame(tmp_path, monkeypatch, *, expired=False):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    kb.init_db()
    path = kb.kanban_db_path()
    with connect_closing(path) as conn:
        task_id = kb.create_task(conn, title="deferral", assignee="default")
        task = kb.claim_task(conn, task_id, claimer="private-host:owner")
        assert task is not None
        with kb.write_txn(conn):
            kb._append_event(conn, task_id, "worker_bound",
                             {"pid": os.getpid(), "claim_lock": task.claim_lock},
                             run_id=task.current_run_id)
            if expired:  # lease lapsed but not yet reaped: the deferral retry must not run under it
                conn.execute("UPDATE tasks SET claim_expires = 1 WHERE id = ?", (task_id,))
                conn.execute("UPDATE task_runs SET claim_expires = 1 WHERE id = ?",
                             (task.current_run_id,))
    context = {"db": str(path), "task_id": task_id, "run_id": task.current_run_id,
               "claim_lock": task.claim_lock, "skills": [], "context": "",
               "goal_mode": False, "goal_text": "", "goal_max_turns": None}
    monkeypatch.setattr("agent.skill_commands.build_preloaded_skills_prompt",
                        lambda *a, **k: ("", [], []))
    # The deferral wait must never sleep for real in tests.
    monkeypatch.setattr(session_kanban, "COMPRESSION_DEFERRAL_POLL_S", 0.0)
    return path, context, {"text": "work", "policy": {"kanban_json": json.dumps(context)}}


def test_deferred_result_never_maps_to_crash_exit():
    """The exit policy's deferral exemption: a soft compression stop is the transient
    requeue exit for a kanban worker, never 1. The one-shot CLI's honest
    incomplete-turn booking (1) and every other mapping are unchanged."""
    deferred = _deferred_result()
    assert turn_exit_code(deferred, kanban_worker=True) == kb.KANBAN_RATE_LIMIT_EXIT_CODE
    assert turn_exit_code(deferred, kanban_worker=False) == 1
    # A plain partial (no deferral flag) still books a crash: the exemption is typed.
    assert turn_exit_code({"partial": True, "completed": False}, kanban_worker=True) == 1
    assert turn_exit_code({"interrupted": True}, kanban_worker=True) == 130
    assert turn_exit_code({"completed": True}, kanban_worker=True) == 0


def test_deferred_turn_reprompts_in_run_and_books_clean(tmp_path, monkeypatch):
    """The contract's happy path: turn 1 defers, the pass settles, the worker
    re-prompts in-run on the same session and the run books clean — no crash."""
    path, context, frame = _claimed_frame(tmp_path, monkeypatch)
    monkeypatch.setattr(session_kanban, "_compression_pass_running", lambda agent: False)
    deferred = _deferred_result()
    agent = _Agent([deferred, {"completed": True, "final_response": "done", "messages": []}])

    result = session_kanban.run_worker_turns(agent, frame, [])

    assert result["completed"] is True and len(agent.calls) == 2
    nudge, history = agent.calls[1]
    assert "[System:" in nudge and "compression" in nudge
    # Same session context, not a cold restart: the deferred turn's messages carry over.
    assert history == deferred["messages"]
    assert session_kanban.worker_exit_code(path, context) == 0


def test_deferral_that_never_settles_books_transient_requeue(tmp_path, monkeypatch):
    """Budget exhausted with the pass still running: the deferred result stands and
    books the transient requeue exit (75) with an honest reason — never a crash,
    and the failure budget is not charged."""
    path, context, frame = _claimed_frame(tmp_path, monkeypatch)
    monkeypatch.setattr(session_kanban, "_compression_pass_running", lambda agent: True)
    monkeypatch.setattr(session_kanban, "COMPRESSION_DEFERRAL_WAIT_BUDGET_S", 0.05)
    agent = _Agent([_deferred_result()])

    result = session_kanban.run_worker_turns(agent, frame, [])

    assert result["compression_deferred"] and len(agent.calls) == 1
    assert session_kanban.worker_exit_code(path, context) == kb.KANBAN_RATE_LIMIT_EXIT_CODE
    payload = session_kanban.worker_result(path, context)
    assert payload.get("failure_reason") == "compression_deferred"


def test_closed_claim_denies_deferral_reprompt(tmp_path, monkeypatch):
    """No proof, no retry: a closed claim ends the deferral loop without re-entering
    the model; the run books the transient requeue exit, never a crash."""
    path, context, frame = _claimed_frame(tmp_path, monkeypatch, expired=True)
    monkeypatch.setattr(session_kanban, "_compression_pass_running", lambda agent: False)
    agent = _Agent([_deferred_result()])

    result = session_kanban.run_worker_turns(agent, frame, [])

    assert result["compression_deferred"] and len(agent.calls) == 1
    assert session_kanban.worker_exit_code(path, context) == kb.KANBAN_RATE_LIMIT_EXIT_CODE