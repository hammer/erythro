"""Resolve Blood definitions and calls with the compiler's language server."""

from pathlib import Path
import json
import re
import subprocess
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parents[1]


def request(method, params, number=None):
    payload = {"jsonrpc": "2.0", "method": method, "params": params}
    if number is not None:
        payload["id"] = number
    body = json.dumps(payload).encode()
    return f"Content-Length: {len(body)}\r\n\r\n".encode() + body


def locations(symbols, positions):
    # Opening a workspace file initializes the project index on Blood 0.0.28.
    entries = dict.fromkeys(path for path, _, _ in positions) or [
        ROOT / "rill/main.blood"
    ]
    batch = [
        request(
            "initialize",
            {"processId": None, "rootUri": ROOT.as_uri(), "capabilities": {}},
            0,
        ),
        request("initialized", {}),
    ]
    for entry in entries:
        batch.append(
            request(
                "textDocument/didOpen",
                {
                    "textDocument": {
                        "uri": entry.as_uri(),
                        "languageId": "blood",
                        "version": 1,
                        "text": entry.read_text(),
                    }
                },
            )
        )
    for i, symbol in enumerate(symbols, 1):
        batch.append(request("workspace/symbol", {"query": symbol.split(".")[-1]}, i))
    for i, (path, line, column) in enumerate(positions, len(symbols) + 1):
        batch.append(
            request(
                "textDocument/definition",
                {
                    "textDocument": {"uri": path.as_uri()},
                    "position": {"line": line, "character": column},
                },
                i,
            )
        )
    batch += [request("shutdown", None, len(batch)), request("exit", None)]
    process = subprocess.run(
        ["blood", "lsp", "--stdio"],
        cwd=ROOT,
        input=b"".join(batch),
        capture_output=True,
    )
    if process.returncode:
        raise ValueError(process.stderr.decode())
    data = process.stdout
    answers = {}
    while data:
        header, data = data.split(b"\r\n\r\n", 1)
        n = int(header.splitlines()[0].split(b":")[1])
        reply = json.loads(data[:n])
        data = data[n:]
        if "error" in reply:
            raise ValueError(reply["error"]["message"])
        if "id" in reply:
            answers[reply["id"]] = reply["result"]
    resolved = {}
    for i, symbol in enumerate(symbols, 1):
        for hit in answers[i]:
            if hit["name"] == symbol:
                resolved[symbol] = hit["location"]
                break
    return resolved, [answers[i + len(symbols) + 1] for i in range(len(positions))]


def location(hit):
    path = Path(unquote(urlparse(hit["uri"]).path)).relative_to(ROOT)
    return f"{path}:{hit['range']['start']['line'] + 1}"


def sources(symbols):
    found, _ = locations(symbols, [])
    return {name: location(hit) for name, hit in found.items()}


def calls(name, callers):
    """Use compiler edges to bound the search, then resolve each token's definition."""
    token = re.compile(r"\b" + re.escape(name.split(".")[-1]) + r"\b")
    candidates = {}
    for caller in callers:
        path = ROOT / caller["file"]
        lines = path.read_text().splitlines()
        start = caller["line"] - 1
        while start < len(lines) and lines[start].startswith(("///", "@")):
            start += 1
        for line in range(start, len(lines)):
            text = lines[line]
            if line != start and text.startswith(("pub ", "priv ", "test ", "fn ")):
                break
            for match in token.finditer(text):
                column = len(text[: match.start()].encode("utf-16-le")) // 2
                candidates[path, line, column] = caller["name"]
    targets, hits = locations([name] + [item["name"] for item in callers], candidates)
    paths = {key: location(hit) for key, hit in targets.items()}
    result = {}
    if name not in targets:
        return paths, result
    for (path, line, column), hit in zip(candidates, hits, strict=True):
        if hit == targets[name]:
            caller = candidates[path, line, column]
            site = f"{path.relative_to(ROOT)}:{line + 1}:{column + 1}"
            result.setdefault(caller, []).append(site)
    return paths, result
