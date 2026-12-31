"""Start one private session and retain both attempted and completed usage."""

import json
import os
import signal
import subprocess
import time

from run import counters


def command(agent, config, readonly, folder):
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


def invoke(folder, workspace, prompt, env, agent, config, readonly, timeout):
    if not readonly:
        if any(d["percent"] for d in devices().values()):
            raise ValueError("expected idle dedicated devices before the session")
    path = folder / "events.jsonl"
    with (
        path.open("wb") as events,
        (folder / "stderr").open("wb") as err,
        (folder / "devices.jsonl").open("w") as log,
        subprocess.Popen(
            command(agent, config, readonly, folder) + [prompt],
            cwd=workspace,
            stdin=subprocess.DEVNULL,
            stdout=events,
            stderr=err,
            env=env,
            start_new_session=True,
        ) as proc,
    ):
        row = run_session(proc, timeout, log, not readonly)
    try:
        if agent == "codex":
            row.update(counters(path, config["model"], config["effort"]))
        else:
            row.update(claude_metrics(path, config["model"]))
    except (ValueError, OSError, KeyError, StopIteration) as exc:
        (folder / "counter-error.txt").write_text(str(exc))
        if row["status"] == "finished":
            row["status"] = "unmeasured"
    if row["status"] == "finished" and not row["completed"]:
        row["status"] = "incomplete"
    return row
