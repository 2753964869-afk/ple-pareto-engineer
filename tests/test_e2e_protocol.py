"""Real HTTP + WebSocket protocol tests. No Docker, model endpoint or dataset needed."""

import asyncio
import json
import os
import socket
import sys

import pytest

import taskbridge
from harness import llm_client
from harness.budget import BudgetTracker
from harness.config import PROFILES, HarnessConfig
from harness.protocol_client import ProtocolClient
from tests.conftest import ROOT
from tests.mock_harbor import Harbor
from tests.mock_llm import MockLLM, call, contents, turn

SMOKE = ("Create a file named hello.txt in the current working directory whose entire content "
         "is the single line HELLO. Reply with the word done and stop.")
MCP_TASK = ("Call the MCP get_word tool and write the single word it returns into mcp.txt. "
            "Reply done.")
WORK = ("Compute the area in square metres of a 3 by 4 metre rectangle in Python. "
        "Save a JSON object with numeric area in /app/area.json and report the result.")


def setup(monkeypatch, llm, model="gemini-4-neon"):
    monkeypatch.setenv("MODEL_BASE_URL", llm.url + "/v1")
    monkeypatch.setenv("MODEL_API_KEY", "test-key-placeholder")
    monkeypatch.setenv("MODEL_NAME", model)


def write(name="write_file", filename="hello.txt", content="HELLO"):
    return call(name, path=filename, content=content)


def offered(req):
    return {t.get("function", t)["name"] for t in req["tools"]}


def assert_success(harbor, llm, *, full_usage=True):
    assert not llm.errors
    assert not llm.steps, (harbor.logs, harbor.ends)
    assert harbor.malformed == 0
    assert [m["type"] for m in harbor.ends] == ["done"]
    assert all(r["stream"] for r in llm.requests)
    assert len(harbor.usage) == len(llm.requests) == harbor.summary["calls"]
    assert harbor.summary["status"] == "completed", harbor.ends
    if full_usage:
        assert all(m["input_tokens"] == 91 and m["output_tokens"] == 13
                   and m["cache_read_tokens"] == 17 for m in harbor.usage)


async def test_fast_path(tmp_path, monkeypatch):
    async with MockLLM([turn(write()), "done"]) as llm, Harbor(tmp_path) as harbor:
        setup(monkeypatch, llm)
        assert await harbor.run(SMOKE) == "done", harbor.logs
        assert_success(harbor, llm)
        assert (tmp_path / "app/hello.txt").read_bytes() == b"HELLO"
        assert [m["type"] for m in harbor.requests] == ["exec", "write_file"]
        assert llm.signatures_checked == 1
        assert harbor.summary["path"] == "fast"
        assert all(req["reasoning_effort"] in {"low", "medium"} for req in llm.requests)
        assert not list((tmp_path / "app").glob("*.py"))


async def test_small_direct_mcp(tmp_path, monkeypatch):
    def request(req):
        assert "mcp_find" not in offered(req)
        return turn(call(next(n for n in offered(req) if n.endswith("get_word"))))

    def save(req):
        assert "ORCHID" in contents(req["messages"][-1])
        return turn(write(filename="mcp.txt", content="ORCHID"))

    async with (MockLLM([request, save, "done"]) as llm,
                Harbor(tmp_path, mcp_count=1, fail_initial=1) as harbor):
        setup(monkeypatch, llm)
        assert await harbor.run(MCP_TASK) == "done"
        assert_success(harbor, llm)
        assert (tmp_path / "app/mcp.txt").read_text() == "ORCHID"
        assert harbor.mcp.methods.count("initialize") == 2
        assert len(harbor.mcp.called) == 1


async def test_large_lazy_mcp(tmp_path, monkeypatch):
    def find(req):
        assert "mcp_find" in offered(req)
        assert len(json.dumps(req)) < 18_000
        assert "records_fetch_" in json.dumps(req)
        assert "schema detail" not in json.dumps(req)
        return turn(call("mcp_find", query="get word", limit=1))

    def invoke(req):
        schema = json.loads(contents(req["messages"][-1]))[0]
        assert schema["tool"] == "apps/get_word"
        return turn(call("mcp_call", tool=schema["tool"], arguments={}))

    steps = [find, invoke, "Word obtained.", "Write and reopen.",
             turn(write(filename="mcp.txt", content="ORCHID")),
             turn(call("verify_deliverables", paths=["mcp.txt"])), "Saved.",
             turn(call("calculate", code="print(read_text('/app/mcp.txt'))"),
                  call("verify_deliverables", paths=["mcp.txt"])), "PASS", "done"]
    async with MockLLM(steps) as llm, Harbor(tmp_path, mcp_count=260) as harbor:
        setup(monkeypatch, llm)
        assert await harbor.run(MCP_TASK) == "done"
        assert_success(harbor, llm)
        assert harbor.summary["mcp_tools"] == 260
        assert harbor.mcp.methods.count("tools/list") == 5
        assert len(harbor.mcp.called) == 1
        assert (tmp_path / "app/mcp.txt").read_text() == "ORCHID"


def ledger_call(*, objective=False, status="pending"):
    args = {"deliverables": [{"path": "/app/area.json", "format": "json"}],
            "hard_constraints": [{"id": "dimension", "description": "Area equals length times width",
                                  "unit": "m^2", "status": status,
                                  "evidence": "calculated area" if status == "pass" else ""}]}
    if objective:
        args["objectives"] = [{"metric_name": "material", "unit": "kg",
                               "direction": "min", "current_value": 23}]
    return call("update_ledger", **args)


def audit():
    return call("verify_deliverables", paths=["/app/area.json"])


def independently_check(req):
    assert "VERIFY" in contents(req["messages"][0])
    assert "worker-private-plan" not in json.dumps(req)
    assert "bash" not in offered(req)
    assert "update_ledger" not in offered(req)
    assert "write_file" not in offered(req)
    assert not any(m["role"] == "assistant" for m in req["messages"])
    return turn(call("calculate", code="print(3*4, json_file('/app/area.json')['area'])"), audit())


async def test_engineering_pipeline_repairs_and_rechecks(tmp_path, monkeypatch):
    def confirm_bug(req):
        assert "12 11" in contents(req["messages"][-2])
        return "1. [HARD] Export contains 11 m², expected 12 m²."

    def confirm_fix(req):
        assert "12 12" in contents(req["messages"][-2])
        assert json.loads(contents(req["messages"][-1]))[0]["parsed"]
        return "PASS"

    steps = [
        turn(ledger_call()), "Extracted the area requirement.", "worker-private-plan",
        turn(write(filename="area.json", content='{"area":11}'), audit()), "Worker handover.",
        independently_check, confirm_bug,
        turn(call("edit_file", path="area.json", old_text="11", new_text="12"), audit(),
             ledger_call(status="pass")), "Saved corrected result.",
        independently_check, confirm_fix, "Area 12 m² in /app/area.json.",
    ]
    async with MockLLM(steps) as llm, Harbor(tmp_path) as harbor:
        setup(monkeypatch, llm)
        monkeypatch.setenv("TRACE_PATH", str(tmp_path / "trace.jsonl"))
        result = await harbor.run(WORK)
        assert "12 m²" in result, (result, harbor.logs, llm.errors)
        assert_success(harbor, llm)
        assert json.loads((tmp_path / "app/area.json").read_text()) == {"area": 12}
        metrics = harbor.summary
        assert metrics["verifier_rounds"] == 2 and metrics["repairs"] == 1
        assert metrics["hard_constraints"]["pass"] == 1 and metrics["review_passed"]
        assert list(metrics["phase_seconds"]) == ["RECON", "PLAN", "EXECUTE", "VERIFY",
                                                   "REPAIR", "WRAP_UP"]
        assert metrics["phase_caps"]["RECON"] <= 48
        assert metrics["phase_caps"]["PLAN"] <= 36
        trace = (tmp_path / "trace.jsonl").read_text()
        assert "test-key-placeholder" not in trace and "worker-private-plan" not in trace
        assert json.loads(trace.splitlines()[-1])["event"] == "ple_summary"


async def test_cancel_interrupts_silent_model(tmp_path, monkeypatch):
    async with MockLLM([turn(write()), turn(wait=True)]) as llm, Harbor(tmp_path) as harbor:
        setup(monkeypatch, llm)
        work = asyncio.create_task(harbor.run(SMOKE))
        await asyncio.wait_for(llm.waiting.wait(), 8)
        await harbor.cancel()
        answer = await asyncio.wait_for(work, 3)
        assert "/app/hello.txt" in answer and "5 bytes" in answer
        assert harbor.finished_at - harbor.cancelled_at < 3
        assert harbor.summary["status"] == "cancelled"
        assert harbor.ends[0]["type"] == "done"


@pytest.mark.parametrize("status", [408, 409, 429, 500, 503])
async def test_transient_retry(status, tmp_path, monkeypatch):
    monkeypatch.setattr(llm_client, "BACKOFF", (0.01, 0.02))
    async with (MockLLM([{"status": status}, turn(write()), "done"]) as llm,
                Harbor(tmp_path) as harbor):
        setup(monkeypatch, llm)
        assert await harbor.run(SMOKE) == "done"
        assert_success(harbor, llm, full_usage=False)
        assert harbor.summary["retries"] == 1 and harbor.summary["missing_usage"] == 1
        assert harbor.summary["input_tokens"] == 182
        assert harbor.usage[0]["output_tokens"] == 0


@pytest.mark.parametrize("fault", [
    turn(write(filename="partial.txt"), drop=True),
    turn(write(filename="partial.txt"), cut=True),
    turn(write(filename="partial.txt"), stream_error=True),
    turn(write(filename="partial.txt"), finish="length"),
    turn({**write(), "raw": '{"path":"partial.txt","content":'}),
    turn({**write(), "raw": '{"path":"partial.txt","n":NaN}'}),
    turn(),
])
async def test_discard_unusable_reply(fault, tmp_path, monkeypatch):
    monkeypatch.setattr(llm_client, "BACKOFF", (0.01, 0.02))
    steps = [fault, turn(write("write_file<|channel|>")), "done"]
    async with MockLLM(steps) as llm, Harbor(tmp_path) as harbor:
        setup(monkeypatch, llm)
        assert await harbor.run(SMOKE) == "done", harbor.ends
        assert_success(harbor, llm, full_usage=False)
        assert not (tmp_path / "app/partial.txt").exists()
        assert sum(m["type"] == "write_file" for m in harbor.requests) == 1
        assert "partial.txt" not in json.dumps(llm.requests[1])
        assert harbor.summary["retries"] == 1


@pytest.mark.parametrize(("error", "missing", "present"), [
    ("unsupported parameter max_completion_tokens, use max_tokens instead",
     "max_completion_tokens", "max_tokens"),
    ("unknown argument stream_options", "stream_options", "max_completion_tokens"),
    ("reasoning_effort is not supported", "reasoning_effort", "max_completion_tokens"),
    ("maximum context length is 8,192 tokens. 8900 tokens in the messages.",
     None, "max_completion_tokens"),
    ("max_completion_tokens must be at most 4096", None, "max_completion_tokens"),
])
async def test_auto_remedy_400(error, missing, present, tmp_path, monkeypatch):
    steps = [{"status": 400, "message": error}, turn(write()), "done"]
    async with MockLLM(steps) as llm, Harbor(tmp_path) as harbor:
        setup(monkeypatch, llm)
        assert await harbor.run(SMOKE) == "done"
        assert_success(harbor, llm, full_usage=False)
        for req in llm.requests[1:]:
            assert missing not in req and present in req
        assert llm.requests[0] != llm.requests[1]
        if "context" in error:
            assert harbor.summary["compactions"] == 1
            assert all(0 < r[present] < 8192 for r in llm.requests[1:])
        if "at most" in error:
            assert llm.requests[1][present] == 4096


async def test_claude_cache_and_signed_thinking(tmp_path, monkeypatch):
    async with MockLLM([turn(write()), "done"]) as llm, Harbor(tmp_path) as harbor:
        setup(monkeypatch, llm, "claude-opus-5-5")
        assert await harbor.run(SMOKE) == "done"
        assert_success(harbor, llm)
        assert llm.thinking_checked == 1


@pytest.mark.parametrize("redirect", [False, True])
async def test_responses_round_trip(redirect, tmp_path, monkeypatch):
    steps = [turn(write()), "done"]
    if redirect:
        steps.insert(0, {"status": 400, "message": "This model requires /v1/responses."})
    async with MockLLM(steps) as llm, Harbor(tmp_path) as harbor:
        setup(monkeypatch, llm, "custom-model" if redirect else "gpt-6-local")
        assert await harbor.run(SMOKE) == "done", harbor.ends
        assert_success(harbor, llm, full_usage=not redirect)
        assert llm.paths[-2:] == ["/v1/responses"] * 2
        assert llm.encrypted_checked == 1
        assert (tmp_path / "app/hello.txt").read_text() == "HELLO"


async def test_shared_concurrency_guard(tmp_path):
    async def parallel(session):
        p = ProtocolClient(session, BudgetTracker(HarnessConfig()))
        await p.write_file("one.txt", "one")
        client = taskbridge.MCPClient(p, session.mcp_servers[0]["url"])
        await client.initialize()
        calls = [p.read_file("one.txt") for _ in range(20)]
        calls += [client.call_tool("get_word", {}) for _ in range(10)]
        results = await asyncio.gather(*calls)
        assert results[0] == "one" and results[-1]["content"][0]["text"] == "ORCHID"
        return "done"

    async with Harbor(tmp_path, handler=parallel, mcp_count=1, delay=0.03) as harbor:
        assert await harbor.run("Concurrent tools") == "done"
        assert harbor.peak == 6 and harbor.malformed == 0


async def test_chunked_write_slice_edit_and_timeout(tmp_path):
    async def handler(session):
        p = ProtocolClient(session, BudgetTracker(HarnessConfig()))
        await p.write_file("data.txt", "first\n" + "x" * 10_000_001 + "\nlast\n")
        assert (await p.read_file("data.txt", 3, 3)).strip() == "last"
        await p.write_file("edits.txt", "a\na\n")
        assert "2 matches" in await p.edit_file("edits.txt", "a", "b")
        assert "Nearby lines" in await p.edit_file("edits.txt", "ax", "b")
        await p.edit_file("edits.txt", "a", "b", True)
        await p.write_file("edits.txt", "c", append=True)
        assert await p.read_file("edits.txt") == "b\nb\nc"
        assert "timed out" in await p.bash("sleep 2", 1)
        assert "exit_code=0" in await p.bash("pwd", 9000)
        assert "ERROR:" in await p.bash("false")
        return "done"

    async with Harbor(tmp_path, handler=handler) as harbor:
        assert await harbor.run("Container operations") == "done"
        chunks = [r for r in harbor.requests if r.get("path") == "/app/data.txt"]
        assert [len(r["content"]) for r in chunks] == [4194304, 4194304, 1611405]
        assert [r["append"] for r in chunks] == [False, True, True]
        assert all(r.get("timeout_sec", 1) <= 600 for r in harbor.requests)
        assert harbor.malformed == 0


async def test_optimizer_one_round_then_reverify(tmp_path, monkeypatch):
    steps = [turn(ledger_call(objective=True, status="pass")), "Recorded.", "Plan.",
             turn(write(filename="area.json", content='{"area":12}'), audit()), "Feasible.",
             independently_check, "PASS",
             turn(audit()), "Retained incumbent.", independently_check, "PASS", "Final answer."]
    async with MockLLM(steps) as llm, Harbor(tmp_path) as harbor:
        setup(monkeypatch, llm)
        assert await harbor.run(WORK) == "Final answer."
        assert_success(harbor, llm)
        assert harbor.summary["optimizations"] == 1
        assert harbor.summary["verifier_rounds"] == 2
        assert "OPTIMIZE" in harbor.summary["phase_seconds"]


async def test_controlled_ablations(tmp_path, monkeypatch):
    steps = ["Recon.", "Plan.", turn(write(), call("verify_deliverables", paths=["hello.txt"])),
             "Executed.", "done"]
    async with MockLLM(steps) as llm, Harbor(tmp_path) as harbor:
        setup(monkeypatch, llm)
        for flag in ("FAST_PATH", "LEDGER", "VERIFIER", "DOMAIN_SKILLS", "EFFORT_ROUTING"):
            monkeypatch.setenv("ENABLE_" + flag, "false")
        assert await harbor.run(SMOKE) == "done"
        assert_success(harbor, llm)
        assert harbor.summary["path"] == "full"
        assert harbor.summary["hard_constraints"] is None
        assert harbor.summary["verifier_rounds"] == 0
        assert all(r["reasoning_effort"] == "high" for r in llm.requests)
        assert not any("update_ledger" in offered(r) for r in llm.requests if r.get("tools"))


async def test_verifier_requires_all_outputs_even_after_a_successful_subset(tmp_path, monkeypatch):
    first, second = "/app/area.json", "/app/basis.txt"

    def review_again(req):
        message = contents(req["messages"][-1])
        assert second in message
        assert first not in message
        return "PASS"

    steps = [
        turn(call("update_ledger", deliverables=[{"path": first}, {"path": second}])),
        "Recorded.", "Plan.",
        turn(write(filename=first, content='{"area":12}'), write(filename=second, content="3 x 4"),
             call("verify_deliverables", paths=[first, second])), "Exported.",
        independently_check, "PASS", review_again, "Review incomplete.",
    ]
    async with MockLLM(steps) as llm, Harbor(tmp_path) as harbor:
        setup(monkeypatch, llm)
        monkeypatch.setenv("MAX_FIX_ROUNDS", "0")
        assert await harbor.run(WORK + " Include the calculation basis in basis.txt.") == "Review incomplete."
        assert_success(harbor, llm)
        assert not harbor.summary["review_passed"]
        assert "[HARD]" in contents(llm.requests[-1]["messages"][-1])


async def test_fast_path_does_not_accept_early_done(tmp_path, monkeypatch):
    async with MockLLM(["done", turn(write()), "done"]) as llm, Harbor(tmp_path) as harbor:
        setup(monkeypatch, llm)
        assert await harbor.run(SMOKE) == "done"
        assert_success(harbor, llm)
        assert (tmp_path / "app/hello.txt").read_text() == "HELLO"


async def test_unrecoverable_http_error_preserves_partial_state(tmp_path, monkeypatch):
    async with (MockLLM([turn(write()), {"status": 403, "message": "not authorized"}]) as llm,
                Harbor(tmp_path) as harbor):
        setup(monkeypatch, llm)
        answer = await harbor.run(SMOKE)
        assert "/app/hello.txt" in answer and "403" in answer
        assert harbor.summary["status"] == "interrupted"
        assert harbor.summary["retries"] == 0 and len(llm.requests) == 2
        assert "test-key-placeholder" not in answer + str(harbor.logs)


async def test_cancellation_while_evaluator_request_is_outstanding(tmp_path, monkeypatch):
    async with MockLLM([]) as llm, Harbor(tmp_path, delay=5) as harbor:
        setup(monkeypatch, llm)
        work = asyncio.create_task(harbor.run(SMOKE))
        async with asyncio.timeout(5):
            while not harbor.requests:
                await asyncio.sleep(0.02)
        await harbor.cancel()
        answer = await asyncio.wait_for(work, 3)
        assert answer and harbor.ends[0]["type"] == "done"
        assert harbor.finished_at - harbor.cancelled_at < 3
        assert not llm.requests and not harbor.malformed


async def test_harbor_accepts_done_with_eight_active_requests(tmp_path):
    async def send_eight(session):
        for i in range(8):
            await session.send({"type": "exec", "id": str(i), "command": "pwd"})
        await session.log("all slots active")
        return "complete"

    async with Harbor(tmp_path, handler=send_eight, delay=5) as harbor:
        assert await asyncio.wait_for(harbor.run("capacity"), timeout=3) == "complete"
        assert harbor.logs == ["all slots active"] and harbor.peak == 8


async def test_simulator_malformed_frame_boundary(tmp_path):
    async def send_invalid(session):
        for _ in range(20):
            await session.send({"type": "deliberately_invalid"})
        return "still connected"

    async with Harbor(tmp_path, handler=send_invalid) as harbor:
        assert await harbor.run("boundary") == "still connected"
        assert harbor.malformed == 20


async def test_simulator_blocks_frame_after_ninth_request_until_slot_frees(tmp_path):
    async def send_nine(session):
        for i in range(9):
            await session.send({"type": "read_file", "id": str(i), "path": "/app/no-file"})
        return "complete"

    async with Harbor(tmp_path, handler=send_nine, delay=0.1) as harbor:
        assert await harbor.run("capacity") == "complete"
        assert harbor.peak == 8
        assert len(harbor.requests) == 9


async def test_overflow_with_unread_tool_result_uses_real_summary(tmp_path, monkeypatch):
    def summary(req):
        assert "Compress engineering" in contents(req["messages"][0])
        assert "tools" not in req
        assert req["reasoning_effort"] == "low"
        transcript = contents(req["messages"][1])
        assert "hello.txt" in transcript and "call-marker" not in transcript
        return "A text file was saved at /app/hello.txt."

    def resumed(req):
        messages = req["messages"]
        assert "Earlier work" in contents(messages[2])
        assert messages[-1]["role"] == "tool" and contents(messages[-1]) == "HELLO"
        assert messages[-2]["tool_calls"][0]["id"] == messages[-1]["tool_call_id"]
        assert req["max_completion_tokens"] < 8192
        return "done"

    steps = [turn(write()), turn(call("read_file", path="hello.txt")),
             {"status": 400, "message": "input token count (9300) exceeds the maximum "
                                          "number of tokens allowed (8192)"}, summary, resumed]
    async with MockLLM(steps) as llm, Harbor(tmp_path) as harbor:
        setup(monkeypatch, llm)
        assert await harbor.run(SMOKE) == "done"
        assert_success(harbor, llm, full_usage=False)
        assert harbor.summary["compactions"] == 1
        assert harbor.summary["input_tokens"] == 4 * 91


async def test_fallback_does_not_retry_unknown_bad_request(tmp_path, monkeypatch):
    async with MockLLM([{"status": 400, "message": "invalid model configuration"}]) as llm, \
            Harbor(tmp_path) as harbor:
        setup(monkeypatch, llm)
        assert "400" in await harbor.run(SMOKE)
        assert len(llm.requests) == 1 and not harbor.summary["retries"]


async def test_local_phase_expiry_retains_slots_until_remote_reply(tmp_path):
    (tmp_path / "input.txt").write_bytes(b"ready")

    async def delayed(session):
        budget = BudgetTracker(HarnessConfig(), 30)
        p = ProtocolClient(session, budget)
        with budget.phase("RECON", 0.15):
            reads = await asyncio.gather(*(p.read_file("/input.txt") for _ in range(9)),
                                         return_exceptions=True)
            assert all(isinstance(r, TimeoutError) for r in reads)
            assert len(p._pending) == 6
        assert await p.read_file("/input.txt") == "ready"
        assert not p._pending
        return "recovered"

    async with Harbor(tmp_path, handler=delayed, delay=0.45) as harbor:
        assert await harbor.run("Check a stalled task filesystem") == "recovered"
        assert harbor.peak == 6 and len(harbor.requests) == 7
        assert not harbor.malformed


async def test_actual_serve_entrypoint_uses_evaluator_port(tmp_path):
    """Test taskbridge.run in a separate interpreter with a mock-only endpoint."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    async with MockLLM([turn(write()), "done"]) as llm:
        env = {name: os.environ[name] for name in ("SYSTEMROOT", "WINDIR", "PATH") if name in os.environ}
        env.update(PORT=str(port), MODEL_NAME="gemini-4-neon", MODEL_BASE_URL=llm.url + "/v1",
                   MODEL_API_KEY="test-key-placeholder", NO_PROXY="localhost,127.0.0.1",
                   PYTHONDONTWRITEBYTECODE="1", HOME=str(tmp_path), TEMP=str(tmp_path),
                   TMP=str(tmp_path))
        proc = await asyncio.create_subprocess_exec(
            sys.executable, str(ROOT / "serve.py"), cwd=tmp_path, env=env,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        )
        try:
            async with asyncio.timeout(120):
                assert (await proc.stdout.readline()).strip() == f"listening on {port}".encode()
                async with Harbor(tmp_path, port=port) as harbor:
                    assert await harbor.run(SMOKE) == "done"
                    assert_success(harbor, llm)
                    assert (tmp_path / "app/hello.txt").read_bytes() == b"HELLO"
        finally:
            if proc.returncode is None:
                proc.terminate()
            await proc.wait()


@pytest.mark.parametrize("model", sorted(PROFILES))
async def test_sponsored_model_wire_contracts(model, tmp_path, monkeypatch):
    """The same two-turn task must use each vendor's actual parameter set."""
    async with MockLLM([turn(write()), "done"]) as llm, Harbor(tmp_path) as harbor:
        setup(monkeypatch, llm, model)
        monkeypatch.setenv("REASONING_EFFORT", "xhigh")
        assert await harbor.run(SMOKE) == "done"
        assert_success(harbor, llm)
        profile = PROFILES[model]
        assert llm.paths == ["/v1/chat/completions"] * 2
        for req in llm.requests:
            assert req["model"] == model
            assert req["stream_options"] == {"include_usage": True}
            assert req["max_completion_tokens"] == profile.default_max_output
            if profile.supported_efforts:
                assert req["reasoning_effort"] == profile.supported_efforts[-1]
            else:
                assert "reasoning_effort" not in req
        assert harbor.summary["estimated_cost_usd"] == pytest.approx(profile.estimate(182, 34, 26))
        assert harbor.summary["estimated_cost_usd"] > 0
