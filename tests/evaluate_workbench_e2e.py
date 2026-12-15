"""Run fixed public-source selection cases through a running workbench's HTTP API."""

import argparse
import json
import re
import statistics
import time
from collections import Counter
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from uuid import uuid4

CASES_PATH = Path(__file__).parent / "fixtures" / "workbench_e2e_cases.json"
TERMINAL = {"completed", "failed", "cancelled"}
SEARCH_TOOLS = {"tavily_search", "web_search_exa", "web_fetch_exa", "ask_wiki_question", "read_wiki_structure"}


def request(base, path, *, form=None, payload=None, attachment=None):
    body, headers = None, {}
    if attachment is not None:
        filename, content = attachment
        boundary = uuid4().hex
        parts = [
            (f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n').encode("utf-8")
            for name, value in form.items()
        ]
        parts.extend([
            (f'--{boundary}\r\nContent-Disposition: form-data; name="files"; filename="{filename}"\r\n'
             'Content-Type: text/plain; charset=utf-8\r\n\r\n').encode("utf-8"),
            content,
            f"\r\n--{boundary}--\r\n".encode("ascii"),
        ])
        body = b"".join(parts)
        headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
    elif form is not None:
        body = urlencode(form).encode("utf-8")
        headers = {"Content-Type": "application/x-www-form-urlencoded"}
    elif payload is not None:
        body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
    with urlopen(Request(base + path, data=body, headers=headers), timeout=20) as response:
        return json.load(response)


def event_detail(event):
    try:
        value = json.loads(event.get("detail") or "{}")
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def summarize_task(task):
    calls = Counter()
    errors = []
    ranking = None
    frame = None
    for event in task.get("events", []):
        detail = event_detail(event)
        if event["event_type"] == "tool" and "output" in detail:
            name = detail.get("tool")
            if name in SEARCH_TOOLS:
                calls[name] += 1
        if event["event_type"] == "error":
            error = str(detail.get("error", ""))
            status = re.search(r"(?:error code|status code|HTTP)\s*[: ]\s*([45]\d\d)", error, re.I)
            errors.append({"node": detail.get("node"), "http_status": int(status[1]) if status else None})
        output = detail.get("output")
        if event["event_type"] == "node" and isinstance(output, dict):
            output = output.get("update", output)
            if isinstance(output, dict):
                frame = output.get("selection_frame", frame)
                ranking = output.get("selection_results", ranking)

    budget = task.get("budget") or {}
    report = task.get("report") or ""
    warnings = task.get("warnings") or []
    if task["status"] != "completed" or not report:
        outcome = "failed"
    elif budget.get("stop_reason") or report.startswith("# 技术方案选型报告（基于现有证据）") or any(
        "研究部分完成" in warning or "评分未完成" in warning for warning in warnings
    ):
        outcome = "degraded"
    elif not calls:
        outcome = "no_search"
    else:
        outcome = "complete"
    elapsed = (datetime.fromisoformat(task["updated_at"]) - datetime.fromisoformat(task["created_at"])).total_seconds()
    return {
        "task_status": task["status"], "outcome": outcome, "seconds": elapsed, "search_calls": dict(calls),
        "budget": {key: budget.get(key) for key in ("used", "limit", "research_used", "research_limit", "stop_reason")},
        "constraint_frame": frame.get("constraints", []) if isinstance(frame, dict) else [],
        "selection_results": ranking, "provider_errors": errors,
        "sources": task.get("sources", []), "warnings": warnings, "report": report,
    }


def run_case(base, case, record, save, *, wait_seconds, attachment=None):
    if "task_id" not in record:
        submitted = request(
            base, "/api/research", form={"query": case["query"], "document_ids": "[]"}, attachment=attachment,
        )
        record["task_id"] = submitted["id"]
        print(f"{case['id']}: submitted {record['task_id']}", flush=True)
        save()
    path = f"/api/research/{record['task_id']}"
    deadline = time.monotonic() + wait_seconds
    previous_stage = None
    while time.monotonic() < deadline:
        try:
            task = request(base, path + "?include_event_details=false")
        except URLError:
            time.sleep(3)
            continue
        stage = (task["status"], task.get("stage"))
        if stage != previous_stage:
            print(f"{case['id']}: {stage[0]} {stage[1] or ''}", flush=True)
            previous_stage = stage
        if task["status"] in TERMINAL:
            record.update(summarize_task(request(base, path)))
            save()
            print(f"{case['id']}: {record['outcome']} in {record['seconds']:.0f}s", flush=True)
            return
        approval = (task.get("budget") or {}).get("approval")
        if task["status"] == "awaiting_approval" and approval and task.get("can_resume"):
            action = "approve" if approval["suggested_task_limit"] <= approval["current_task_limit"] else "finish"
            try:
                request(base, path + "/budget/" + action, payload={"approval_id": approval["id"]})
            except HTTPError as error:
                if error.code != 409:
                    raise
            else:
                record.setdefault("approval_actions", []).append(action)
                save()
                print(f"{case['id']}: budget {action} (task cap {approval['current_task_limit']})", flush=True)
        time.sleep(3)
    record["outcome"] = "timed_out"
    save()
    print(f"{case['id']}: polling timed out", flush=True)


def totals(records):
    outcomes = Counter(record.get("outcome", "unfinished") for record in records)
    elapsed = [record["seconds"] for record in records if "seconds" in record]
    return {
        "cases": len(records), "outcomes": dict(outcomes),
        "execution_failure_rate": (
            round((outcomes["failed"] + outcomes["timed_out"] + outcomes["submission_error"]) / len(records), 3)
            if records else None
        ),
        "median_seconds_for_terminal_tasks": statistics.median(elapsed) if elapsed else None,
        "elapsed_seconds_for_terminal_tasks": sum(elapsed),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--attachments-dir", type=Path, help="Upload one <case-id>.txt file per case.")
    parser.add_argument("--case", action="append", help="Run only this case ID. May be repeated.")
    parser.add_argument("--wait-seconds", type=int, default=1200)
    args = parser.parse_args()
    base = args.base_url.rstrip("/")
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    if args.case:
        unknown = set(args.case) - {case["id"] for case in cases}
        if unknown:
            parser.error(f"unknown case IDs: {', '.join(sorted(unknown))}")
        cases = [case for case in cases if case["id"] in args.case]
    attachments = {}
    if args.attachments_dir is not None:
        for case in cases:
            path = args.attachments_dir / f"{case['id']}.txt"
            try:
                content = path.read_bytes()
            except OSError as error:
                parser.error(f"could not read attachment {path}: {error.strerror}")
            if not content.strip():
                parser.error(f"attachment is empty: {path}")
            attachments[case["id"]] = (path.name, content)
    health = request(base, "/api/health")
    if not health.get("model_configured") or not health.get("web_search_configured"):
        parser.error("workbench model or Tavily configuration is missing")
    result = json.loads(args.output.read_text(encoding="utf-8")) if args.output.exists() else {
        "base_url": base, "model_provider": health.get("model_provider"), "runs": {},
    }
    if result["base_url"] != base or result["model_provider"] != health.get("model_provider"):
        parser.error("existing output belongs to a different workbench configuration")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        result["summary"] = totals(list(result["runs"].values()))
        temp = args.output.with_suffix(".tmp")
        temp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temp.replace(args.output)

    for case in cases:
        attachment = attachments.get(case["id"])
        initial_record = {"title": case["title"]}
        if attachment is not None:
            filename, content = attachment
            initial_record["attachment"] = {"filename": filename, "sha256": sha256(content).hexdigest()}
        record = result["runs"].setdefault(case["id"], initial_record)
        if record.get("attachment") != initial_record.get("attachment"):
            parser.error(f"existing output has a different attachment for {case['id']}")
        if record.get("outcome") in {"complete", "degraded", "no_search", "failed", "submission_error"}:
            continue
        try:
            run_case(base, case, record, save, wait_seconds=args.wait_seconds, attachment=attachment)
        except (URLError, TimeoutError) as error:
            if "task_id" in record:
                save()
                raise
            record.update(outcome="submission_error", error_type=type(error).__name__)
            save()
            print(f"{case['id']}: submission error ({type(error).__name__})", flush=True)
    save()
    print(json.dumps(result["summary"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
