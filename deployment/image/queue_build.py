"""Queue exactly one ACR run and preserve its real handle before monitoring."""
from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path
import re
import subprocess


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--context", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    cfg = json.loads(args.config.read_text())
    acr = cfg["acr"]
    if not os.environ.get("AZURE_CONFIG_DIR"):
        raise SystemExit("Use build_image.sh via the server azure-submitter entrypoint")
    args.output.mkdir(parents=True, exist_ok=True)
    attempt = args.output / "submission-started.json"
    # An interrupted client may have queued a run. Never silently submit again.
    with attempt.open("x") as stream:
        json.dump({"started_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                   "tag": acr["tag"], "context": str(args.context.resolve())}, stream, indent=2)
    common = ["--registry", acr["name"], "--subscription", acr["subscription"], "--resource-group", acr["resource_group"]]
    def read(command):
        return json.loads(subprocess.check_output(command, text=True))
    meta = read(["az", "acr", "show", "--name", acr["name"], "--subscription", acr["subscription"],
                 "--resource-group", acr["resource_group"], "--query", "{name:name,resourceGroup:resourceGroup,loginServer:loginServer,location:location}", "-o", "json"])
    if meta["loginServer"] != acr["registry"]:
        raise RuntimeError("ACR registry differs from config")
    repos = read(["az", "acr", "repository", "list", "--name", acr["name"], "--subscription", acr["subscription"], "-o", "json"])
    if acr["repository"] in repos:
        tags = read(["az", "acr", "repository", "show-tags", "--name", acr["name"], "--subscription", acr["subscription"], "--repository", acr["repository"], "-o", "json"])
        if acr["tag"] in tags:
            raise RuntimeError("Tag already exists; choose a new tag, never overwrite")
    (args.output / "acr-resource.json").write_text(json.dumps(meta, indent=2) + "\n")
    command = ["az", "acr", "build", *common, "--file", "Dockerfile", "--image", acr["repository"] + ":" + acr["tag"],
               "--platform", "linux/amd64", "--timeout", str(cfg["build_timeout_seconds"]),
               "--build-arg", "BASE_IMAGE=" + cfg["base_image"],
               "--build-arg", "MICROMAMBA_VERSION=" + cfg["micromamba_version"],
               "--no-wait", "--output", "json", str(args.context.resolve())]
    (args.output / "build-command.json").write_text(json.dumps(command, indent=2) + "\n")
    with (args.output / "submission.stdout.log").open("x") as stdout, (args.output / "submission.stderr.log").open("x") as stderr:
        result = subprocess.run(command, stdout=stdout, stderr=stderr, text=True, cwd=args.context)
    (args.output / "submission.exit").write_text(str(result.returncode) + "\n")
    raw = (args.output / "submission.stdout.log").read_text()
    try:
        run = json.loads(raw)
    except ValueError:
        run = {}
    run_id = run.get("runId")
    if not run_id:
        text = raw + "\n" + (args.output / "submission.stderr.log").read_text()
        match = re.search(r"(?:Queued a build with ID|Run ID|runId)[\s:\"']+([a-zA-Z0-9]+)", text)
        run_id = match.group(1) if match else None
    if run_id:
        handle = {"run_id": run_id, "registry": acr["name"], "subscription": acr["subscription"],
                  "resource_group": acr["resource_group"], "image_reference": acr["registry"] + "/" + acr["repository"] + ":" + acr["tag"],
                  "submission_exit_code": result.returncode, "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat()}
        (args.output / "build-handle.json").write_text(json.dumps(handle, indent=2) + "\n")
        print(json.dumps(handle, indent=2), flush=True)
    if result.returncode or not run_id:
        raise SystemExit("Submission requires inspection of saved output and ACR runs; do not resubmit automatically")


if __name__ == "__main__":
    main()
