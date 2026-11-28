"""Collect one existing ACR run; never starts or repeats a build."""
from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess


def read_json(command):
    return json.loads(subprocess.check_output(command, text=True))


def marker_json(text, marker):
    pos = text.rfind(marker)
    if pos < 0:
        raise RuntimeError("Build log does not contain " + marker)
    return json.JSONDecoder().raw_decode(text[pos + len(marker):])[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--build-record", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get("AZURE_CONFIG_DIR"):
        raise SystemExit("Run through azure_run.py --mode gpu")
    cfg = json.loads(args.config.read_text())
    handle = json.loads((args.build_record / "build-handle.json").read_text())
    acr = cfg["acr"]
    run = read_json(["az", "acr", "task", "show-run", "--registry", handle["registry"],
                     "--subscription", handle["subscription"], "--resource-group", handle["resource_group"],
                     "--run-id", handle["run_id"], "--query",
                     "{runId:runId,status:status,createTime:createTime,startTime:startTime,finishTime:finishTime,runErrorMessage:runErrorMessage,outputImages:outputImages,agentConfiguration:agentConfiguration,platform:platform,timeout:timeout}", "-o", "json"])
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (args.build_record / ("status-" + stamp + ".json")).write_text(json.dumps(run, indent=2) + "\n")
    if args.manifest.exists():
        manifest = json.loads(args.manifest.read_text())
    else:
        attempt = json.loads((args.build_record / "submission-started.json").read_text())
        manifest = {"deployment_id": cfg["deployment_id"], "build_context": attempt["context"],
                    "build_log": str((args.build_record / "build.log").resolve())}
    manifest.update(build_run_id=run["runId"], build_status=run["status"], build_details=run,
                    updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
    if run["status"] != "Succeeded":
        manifest["status"] = "build_" + run["status"].lower()
        args.manifest.write_text(json.dumps(manifest, indent=2) + "\n")
        print(json.dumps(run, indent=2))
        return
    log = Path(manifest["build_log"])
    contents = log.read_text()
    report = marker_json(contents, "IMAGE_VERIFICATION_JSON=")
    versions = marker_json(contents, "IMAGE_PACKAGE_VERSIONS_JSON=")
    if datetime.datetime.fromisoformat(report["created_at"]) < datetime.datetime.fromisoformat(run["startTime"]):
        raise RuntimeError("CPU report predates the final ACR execution")
    if not report["ok"] or not all(x["ok"] for x in report["checks"]):
        raise RuntimeError("CPU checks are not all successful")
    required = {"main", "tools", "auk", "sam", "stable_audio", "ace_step", "qwen3_omni"}
    if set(report["environments"]) != required:
        raise RuntimeError("Required environment inventory differs")
    published = read_json(["az", "acr", "repository", "show", "--name", acr["name"],
                          "--subscription", acr["subscription"], "--image", acr["repository"] + ":" + acr["tag"],
                          "--query", "{digest:digest,name:name,createdTime:createdTime,lastUpdateTime:lastUpdateTime}", "-o", "json"])
    outputs = [i for i in run["outputImages"] if i["repository"] == acr["repository"] and i["tag"] == acr["tag"]]
    if len(outputs) != 1 or outputs[0]["digest"] != published["digest"]:
        raise RuntimeError("Published digest does not match the successful build output")
    root = args.manifest.parent
    (root / "cpu-checks.json").write_text(json.dumps(report, indent=2) + "\n")
    (root / "package-versions.json").write_text(json.dumps(versions, indent=2) + "\n")
    (root / "published-image.json").write_text(json.dumps(published, indent=2) + "\n")
    reference = acr["registry"] + "/" + acr["repository"] + ":" + acr["tag"]
    environments = {}
    for name, value in report["environments"].items():
        environments[name] = dict(value)
        if name != "tools":
            # CPU report uses python for the version; the install record uses it for the executable.
            environments[name]["python_version"] = value["python"]
            environments[name]["python"] = value["executable"]
    source_lock = json.loads((Path(manifest["build_context"]) / "installer/dependencies/sources.lock.json").read_text())
    environments["tools"]["versions"] = {"node": cfg["node_version"], "ffmpeg": source_lock["ffmpeg"]["version"],
                                           "dsh": environments["tools"]["dsh"]["version"]}
    interface_path = manifest.get("interface_record")
    if interface_path:
        interface = json.loads(Path(interface_path).read_text())
        expected = interface["container_record_examples"]["environment"]["environments"]
        for name, fields in expected.items():
            for key, value in fields.items():
                if environments[name].get(key) != value:
                    raise RuntimeError(f"Built installation record differs from interface: {name}.{key}")
        interface.update(status="published_and_record_fields_verified", image_reference=reference,
                         image_digest=published["digest"], verification_source=str(root / "cpu-checks.json"))
        Path(interface_path).write_text(json.dumps(interface, indent=2) + "\n")
    manifest.update(status="published_cpu_verified", image_reference=reference,
                    image_digest=published["digest"], immutable_reference=acr["registry"] + "/" + acr["repository"] + "@" + published["digest"],
                    environments=environments, paths=cfg["paths"], target_gpu=cfg["target_gpu"],
                    base_image=cfg["base_image"], cpu_checks={"status": "passed", "count": len(report["checks"]), "report": str(root / "cpu-checks.json")},
                    package_versions=str(root / "package-versions.json"),
                    gpu_checks={"status": "not_run", "checks": report["gpu_checks_not_run"]},
                    pull_mapping={"registry": acr["registry"], "username": acr["docker_username"], "key_vault": acr["docker_key_vault"],
                                  "submitter_mapping_checked": True, "actual_job_pull_verified": False},
                    limitations=["No GPU task submitted; full model inference, multi-service operation, SSH and real image pull remain stage 2 checks.",
                                 "Qwen baseline has no standalone flash-attn. Validate audio-tower result consistency in the real task.",
                                 "Each extension architecture is listed separately. SM80 presence does not establish H100 support."],
                    source_locks={"original_six_environments": "installer/dependencies", "qwen": "deployment/image/locks/qwen3_omni.lock", "qwen_conda": "deployment/image/locks/qwen3_omni.conda.lock"})
    manifest["build_progress"] = {"completed_installations_in_current_execution": list(report["environments"]),
                                  "total_environments": len(required), "final_cpu_validation": "passed"}
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"manifest": str(args.manifest), "status": manifest["status"], "image_reference": reference,
                      "image_digest": published["digest"], "cpu_checks": manifest["cpu_checks"]}, indent=2))


if __name__ == "__main__":
    main()
