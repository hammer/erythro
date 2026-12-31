"""Start one private session and retain both attempted and completed usage."""

import json
import os
import signal
import subprocess
import time

from run import counters


def agy_readonly(workspace):
    """Grant only source inspection for the duration of the Q&A invocation."""
    if any(ch in str(workspace) for ch in "()*\n"):
        raise ValueError("unsupported workspace path in permission rule")
    return dict(
        agentMode="",
        toolPermission="request-review",
        allowNonWorkspaceAccess=False,
        enableTerminalSandbox=True,
        permissions=dict(
            allow=[f"read_file({workspace})"],
            deny=[
                "command(*)",
                "write_file(*)",
                "read_url(*)",
                "execute_url(*)",
                "mcp(*)",
            ],
        ),
    )


def command(agent, config, readonly, folder, timeout):
    if agent == "agy":
        flags = (
            ["--settings", json.dumps(agy_readonly(folder / "workspace"))]
            if readonly
            else ["--mode", "accept-edits"]
        )
        if config["effort"]:
            flags.extend(["--effort", config["effort"]])
        return [
            "agy",
            "--sandbox",
            "--disable-slash-commands",
            *flags,
            "--model",
            config["model"],
            "--output-format",
            "stream-json",
            "--print-timeout",
            f"{timeout}s",
            "--print",
        ]
    if agent == "codex":
        return [
            "codex",
            "--ask-for-approval",
            "never",
            "exec",
            "--ignore-user-config",
            "--skip-git-repo-check",
            "--sandbox",
            "read-only" if readonly else "workspace-write",
            "-c",
            f'model_reasoning_effort="{config["effort"]}"',
            "--model",
            config["model"],
            "--json",
            "-o",
            folder / "answer.txt",
        ]
    tools = "Read,Grep,Glob,Bash"
    if not readonly:
        tools += ",Write,Edit"
    return [
        "claude",
        "--print",
        "--model",
        config["model"],
        "--effort",
        config["effort"],
        "--output-format",
        "stream-json",
        "--verbose",
        "--tools",
        tools,
        "--permission-mode",
        "dontAsk" if readonly else "acceptEdits",
        "--setting-sources",
        "",
        "--disable-slash-commands",
    ]


def agy_metrics(events, model):
    """Measure Gemini model replies using only this invocation's stream."""
    steps = {}
    result = None
    init = None
    with events.open() as stream:
        for line in stream:
            event = json.loads(line)
            if event["event"] == "init":
                if init is not None or event["init"]["model"] != model:
                    raise ValueError("unexpected Antigravity session or model")
                init = event["init"]
            elif event["event"] == "step_update":
                step = event["step_update"]
                if step["state"] != "DONE" or "usage" not in step:
                    continue
                item = (step["step_type"], step["usage"])
                if steps.setdefault(step["step_index"], item) != item:
                    raise ValueError("Antigravity counters changed after DONE")
            elif event["event"] == "result":
                if result is not None:
                    raise ValueError("multiple Antigravity results")
                result = event["result"]
    if init is None:
        raise ValueError("missing Antigravity session")
    if result is not None:
        (events.parent / "answer.txt").write_text(result.get("response", ""))
        for key in ("input_tokens", "output_tokens", "cache_read_tokens"):
            actual = sum(usage.get(key, 0) for _, usage in steps.values())
            if result["usage"].get(key, 0) != actual:
                raise ValueError(f"Antigravity step and total {key} disagree")
    replies = [usage for kind, usage in steps.values() if kind == "agent_response"]
    if not replies:
        raise ValueError("no measured Antigravity model responses")
    cached = sum(u.get("cache_read_tokens", 0) for u in replies)
    inputs = sum(u["input_tokens"] for u in replies) + cached
    return dict(
        calls=len(replies),
        input=inputs,
        cached_input=cached,
        mean_input=round(inputs / len(replies), 2),
        output=sum(u["output_tokens"] for u in replies),
        auxiliary_input=sum(
            u["input_tokens"] + u.get("cache_read_tokens", 0)
            for k, u in steps.values()
            if k != "agent_response"
        ),
        auxiliary_output=sum(
            u["output_tokens"] for k, u in steps.values() if k != "agent_response"
        ),
        completed=bool(result and result["status"] == "SUCCESS"),
    )


def claude_metrics(events, model):
    # Claude can split a single message over tool-use blocks. The last usage
    # for each message ID contains the cumulative output for that model turn.
    calls = {}
    completed = False
    with events.open() as stream:
        for line in stream:
            event = json.loads(line)
            if event["type"] == "assistant":
                message = event["message"]
                if message["model"] != model:
                    raise ValueError("Claude model changed")
                calls[message["id"]] = message["usage"]
            elif event["type"] == "result":
                completed = event["subtype"] == "success" and not event.get("is_error")
                (events.parent / "answer.txt").write_text(event.get("result", ""))
    if not calls:
        raise ValueError("missing Claude usage")
    inputs = sum(
        u["input_tokens"]
        + u.get("cache_creation_input_tokens", 0)
        + u.get("cache_read_input_tokens", 0)
        for u in calls.values()
    )
    return dict(
        calls=len(calls),
        input=inputs,
        output=sum(u["output_tokens"] for u in calls.values()),
        mean_input=round(inputs / len(calls), 2),
        completed=completed,
    )


def devices():
    rows = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=uuid,name,driver_version,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=10,
    )
    result = {}
    for row in rows.splitlines():
        uuid, name, driver, util = (piece.strip() for piece in row.split(","))
        if "H100" not in name:
            raise ValueError("expected H100")
        result[uuid] = dict(name=name, driver=driver, percent=int(util))
    if len(result) != 8:
        raise ValueError("expected eight exclusive H100s")
    return result


def run_session(proc, timeout, log, gpu):
    start = last = time.monotonic()
    active = 0.0
    status = "finished"
    try:
        while proc.poll() is None:
            remaining = timeout - (time.monotonic() - start)
            if remaining <= 0:
                status = "timeout"
                break
            try:
                proc.wait(timeout=min(1.0, remaining) if gpu else remaining)
            except subprocess.TimeoutExpired:
                pass
            if gpu:
                sample = devices()
                now = time.monotonic()
                if any(d["percent"] > 0 for d in sample.values()):
                    active += now - last
                log.write(json.dumps(dict(seconds=now - start, devices=sample)) + "\n")
                last = now
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
    row = dict(seconds=round(time.monotonic() - start, 3), exit_code=proc.returncode)
    if gpu:
        row["gpu_seconds"] = round(active, 3)
    row["status"] = "failed" if status == "finished" and proc.returncode else status
    return row


def invoke(folder, workspace, prompt, env, agent, config, readonly, timeout, relay):
    if not readonly and not relay:
        if any(d["percent"] for d in devices().values()):
            raise ValueError("expected idle dedicated devices before the session")
    path = folder / "events.jsonl"
    with (
        path.open("wb") as events,
        (folder / "stderr").open("wb") as err,
        (folder / "devices.jsonl").open("w") as log,
        subprocess.Popen(
            command(agent, config, readonly, folder, timeout) + [prompt],
            cwd=workspace,
            stdin=subprocess.DEVNULL,
            stdout=events,
            stderr=err,
            env=env,
            start_new_session=True,
        ) as proc,
    ):
        row = run_session(proc, timeout, log, not readonly and not relay)
    try:
        if agent == "codex":
            row.update(counters(path, config["model"], config["effort"]))
        elif agent == "agy":
            row.update(agy_metrics(path, config["model"]))
        else:
            row.update(claude_metrics(path, config["model"]))
    except (ValueError, OSError, KeyError, StopIteration) as exc:
        (folder / "counter-error.txt").write_text(str(exc))
        if row["status"] == "finished":
            row["status"] = "unmeasured"
    if agent == "agy":
        # Soft denials still exit zero and return SUCCESS in headless mode.
        notices = (folder / "stderr").read_text(errors="replace").lower().splitlines()
        row["denial_notices"] = sum(
            "headless" in line and "denied" in line for line in notices
        )
        if row["denial_notices"] and row["status"] == "finished":
            row["status"] = "permission_blocked"
    if row["status"] == "finished" and not row["completed"]:
        row["status"] = "incomplete"
    if relay and row["status"] == "finished":
        row["status"] = "relay_pilot"
    return row
