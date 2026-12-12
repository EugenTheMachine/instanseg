#!/usr/bin/env python3
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import requests

KERNEL_ID = "eugenfromkharkov/instanseg-kaggle-training"
# DATASET_SOURCE = "eugenfromkharkov/overfit-small-dataset"
DATASET_SOURCE = "eugenfromkharkov/livecell-cellseg1-a172"


def load_token(token_path="kaggle_token.txt") -> str:
    path = Path(token_path)
    if not path.exists():
        raise FileNotFoundError(f"Kaggle token file not found at: {path.resolve()}")
    token = path.read_text(encoding="utf-8").strip()
    if not token:
        raise ValueError(f"Token file {path.resolve()} is empty.")
    return token

def get_kernel_status(env: dict) -> str:
    cmd = ["kaggle", "kernels", "status", KERNEL_ID]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"Error checking kernel status:\n{res.stderr}", file=sys.stderr)
        return "UNKNOWN"
    return res.stdout.strip()


def ensure_dataset_source(metadata_path="kernel-metadata.json") -> None:
    path = Path(metadata_path)
    if not path.exists():
        raise FileNotFoundError(f"Kaggle kernel metadata not found at: {path.resolve()}")

    metadata = json.loads(path.read_text(encoding="utf-8"))
    dataset_sources = metadata.setdefault("dataset_sources", [])
    if DATASET_SOURCE not in dataset_sources:
        dataset_sources.append(DATASET_SOURCE)
        path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

def fetch_and_display_logs(env: dict):
    print("\nFetching latest execution logs...", flush=True)
    cmd = ["kaggle", "kernels", "logs", KERNEL_ID]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode == 0 and res.stdout:
        lines = res.stdout.splitlines()
        print("\n--- Execution Logs (Tail) ---", flush=True)
        for line in lines[-100:]:
            try:
                print(line)
            except Exception:
                print(line.encode("ascii", "replace").decode("ascii"))
        print("-----------------------------\n", flush=True)
    else:
        print("Could not fetch execution logs or logs were empty.", flush=True)

def push_kernel(env: dict) -> subprocess.CompletedProcess:
    push_cmd = ["kaggle", "kernels", "push", "-p", ".", "--accelerator", "NvidiaTeslaP100"]
    return subprocess.run(
        push_cmd,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

def print_status(status_line: str) -> None:
    try:
        print(f"[{time.strftime('%H:%M:%S')}] Status: {status_line}", flush=True)
    except Exception:
        print(
            f"[{time.strftime('%H:%M:%S')}] Status: {status_line.encode('ascii', 'replace').decode('ascii')}",
            flush=True,
        )

def discover_kernel_session_ids(env: dict, push_output: str = "") -> list[int]:
    session_ids = set()

    for match in re.findall(
        r"(?:kernelSessionId|kernel_session_id|session[_ -]?id)[\"']?\s*[:=]\s*[\"']?(?P<id>\d+)",
        push_output,
        flags=re.IGNORECASE,
    ):
        session_ids.add(int(match))

    for match in re.findall(r"/(?:kernels/)?sessions/(?:[^\d]*(\d+))", push_output):
        session_ids.add(int(match))

    owner, slug = KERNEL_ID.split("/", 1)
    urls = [
        f"https://www.kaggle.com/code/{owner}/{slug}",
        f"https://www.kaggle.com/api/v1/kernels/status",
    ]
    headers = {
        "Authorization": f"Bearer {env['KAGGLE_API_TOKEN']}",
        "Accept": "application/json",
    }

    for url in urls:
        try:
            response = requests.get(url, headers=headers, timeout=15)
            if response.status_code != 200:
                continue

            text = response.text
            patterns = [
                r'"(?:kernelSessionId|kernel_session_id|sessionId)"\s*:\s*"?(\d+)"?',
                r"(?:kernelSessionId|kernel_session_id|sessionId)[\"']?\s*[=:]\s*[\"']?(\d+)",
                r"/sessions/(\d+)",
            ]
            for pattern in patterns:
                for match in re.findall(pattern, text, flags=re.IGNORECASE):
                    session_id = int(match)
                    if session_id > 0:
                        session_ids.add(session_id)
        except requests.RequestException as exc:
            print(f"Could not discover Kaggle kernel session ID: {exc}", file=sys.stderr, flush=True)

    return sorted(session_ids)

def cancel_current_kernel_session(env: dict, push_output: str = "") -> bool:
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kernels.types.kernels_api_service import ApiCancelKernelSessionRequest

    token = env.get("KAGGLE_API_TOKEN", "")
    if not token:
        print("Cannot cancel Kaggle kernel: KAGGLE_API_TOKEN is missing.", file=sys.stderr, flush=True)
        return False

    previous_token = os.environ.get("KAGGLE_API_TOKEN")
    os.environ["KAGGLE_API_TOKEN"] = token
    try:
        for attempt in range(1, 6):
            session_ids = discover_kernel_session_ids(env, push_output)
            if not session_ids:
                print(
                    f"Cancellation check {attempt}/5 could not determine the queued session ID.",
                    file=sys.stderr,
                    flush=True,
                )
            else:
                session_id = max(session_ids)
                try:
                    api = KaggleApi()
                    api.authenticate()
                    with api.build_kaggle_client() as kaggle:
                        request = ApiCancelKernelSessionRequest()
                        request.kernel_session_id = session_id
                        response = kaggle.kernels.kernels_api_client.cancel_kernel_session(request)
                except (Exception, SystemExit) as exc:
                    print(
                        f"Cancellation check {attempt}/5 failed for session {session_id}: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                else:
                    error_message = getattr(response, "error_message", "")
                    if error_message:
                        print(
                            f"Cancellation check {attempt}/5 failed for session {session_id}: {error_message}",
                            file=sys.stderr,
                            flush=True,
                        )
                    else:
                        print(
                            f"Cancellation request {attempt}/5 accepted for session {session_id}.",
                            flush=True,
                        )

                        for verification in range(1, 4):
                            time.sleep(1)
                            status_line = get_kernel_status(env)
                            print_status(status_line)
                            status_upper = status_line.upper()
                            if "QUEUED" not in status_upper:
                                print(
                                    f"Verified previous kernel session {session_id} is no longer queued "
                                    f"(status: {status_line}).",
                                    flush=True,
                                )
                                return True

            if attempt < 5:
                time.sleep(1)

        print(
            "Could not verify cancellation after 5 checks; proceeding to re-push as the final fallback.",
            file=sys.stderr,
            flush=True,
        )
        return False
    finally:
        if previous_token is None:
            os.environ.pop("KAGGLE_API_TOKEN", None)
        else:
            os.environ["KAGGLE_API_TOKEN"] = previous_token

def wait_for_kernel_scheduling(env: dict, max_repushes=15, push_output: str = "") -> str:
    """
    Wait for Kaggle to leave QUEUED state, re-pushing the kernel if needed.

    Returns the first status that is not QUEUED. If all scheduling attempts
    remain queued, prints the required error and exits.
    """
    for repush_number in range(max_repushes + 1):
        for iteration in range(1, 5):
            wait_seconds = 0.368 * (2.718 ** iteration)
            time.sleep(wait_seconds)
            status_line = get_kernel_status(env)
            print_status(status_line)

            status_upper = status_line.upper()
            if "QUEUED" not in status_upper:
                return status_line

        if repush_number == max_repushes:
            break

        print(
            f"Kernel remained queued after the scheduling retries; "
            f"canceling/replacing it and re-pushing (re-push {repush_number + 1}/{max_repushes})...",
            flush=True,
        )
        cancellation_verified = cancel_current_kernel_session(env, push_output)
        if not cancellation_verified:
            print(
                "Cancellation was not fully verified, but retrying with a new kernel version anyway.",
                file=sys.stderr,
                flush=True,
            )

        res = push_kernel(env)
        if res.returncode != 0:
            print(f"Failed to re-push kernel:\n{res.stderr}", file=sys.stderr, flush=True)
            sys.exit(res.returncode)
        print(res.stdout, flush=True)
        push_output = res.stdout

    print(
        "Notebook could not be scheduled due to possible high demand. Please, try again later",
        file=sys.stderr,
        flush=True,
    )
    sys.exit(1)

def run_and_monitor(poll_interval=60, timeout=1800, push=False):
    token = load_token()
    os.environ["KAGGLE_API_TOKEN"] = token
    env = os.environ.copy()
    env["KAGGLE_API_TOKEN"] = token
    env["PYTHONIOENCODING"] = "utf-8"

    if push:
        ensure_dataset_source()
        print(f"Triggering execution of kernel '{KERNEL_ID}' on P100 GPU...", flush=True)
        res = push_kernel(env)
        if res.returncode != 0:
            print(f"Failed to start kernel execution:\n{res.stderr}", file=sys.stderr, flush=True)
            sys.exit(res.returncode)
        print(res.stdout, flush=True)
    else:
        print(f"Monitoring the latest execution of kernel '{KERNEL_ID}' without pushing...", flush=True)

    start_time = time.time()
    print("Monitoring execution status...", flush=True)

    if push:
        scheduling_status = wait_for_kernel_scheduling(env, push_output=res.stdout)
        if "RUNNING" in scheduling_status.upper():
            time.sleep(poll_interval)

    while True:
        status_line = get_kernel_status(env)
        print_status(status_line)

        status_upper = status_line.upper()
        if "COMPLETE" in status_upper and "RUNNING" not in status_upper:
            print("\nKernel execution completed successfully!", flush=True)
            fetch_and_display_logs(env)
            break
        elif any(err in status_upper for err in ["ERROR", "CANCELLED", "FAILED"]):
            print(f"\nKernel execution failed with status: {status_line}", flush=True)
            fetch_and_display_logs(env)
            sys.exit(1)

        if time.time() - start_time > timeout:
            print(f"\nExecution timed out after {timeout} seconds.", flush=True)
            fetch_and_display_logs(env)
            sys.exit(1)

        time.sleep(poll_interval)

def main():
    parser = argparse.ArgumentParser(
        description="Monitor the latest Kaggle kernel execution, optionally pushing the notebook first."
    )
    parser.add_argument(
        "--push",
        action="store_true",
        default=True,
        help="Push and run the current notebook before monitoring it.",
    )
    parser.add_argument(
        "--poll-interval",
        type=int,
        default=60,
        help="Seconds between status and log checks (default: 60).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=1800,
        help="Maximum monitoring time in seconds (default: 1800).",
    )
    args = parser.parse_args()
    run_and_monitor(
        poll_interval=args.poll_interval,
        timeout=args.timeout,
        push=args.push,
    )


if __name__ == "__main__":
    main()
