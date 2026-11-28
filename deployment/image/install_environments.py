"""Build isolated environments using the project's pinned installer."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--component", required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    source = args.config.parent / "installer"
    sys.path.insert(0, str(source))
    from speech_agent.installation import executor as install
    from speech_agent.installation.checks import check_conda, check_packages

    install.INDEX = cfg["pip_index"]
    env_root = Path(cfg["paths"]["env_root"])
    runtime = Path(cfg["paths"]["runtime"])
    runtime.mkdir(parents=True, exist_ok=True)
    env_root.mkdir(parents=True, exist_ok=True)
    lock = install.sources_lock(source)
    name = args.component
    prefix = env_root / ("speech-editing-agent" + ("-" + name if name != "main" else ""))
    record = {"name": name, "prefix": str(prefix)}
    if name == "tools":
        record.update(install.install_tools(cfg["conda_executable"], env_root, runtime, lock))
        from speech_agent.installation.dsh import bootstrap
        record["dsh"] = bootstrap(runtime, Path(record["node_path"]))
    elif name == "qwen3_omni":
        conda_lock = args.config.parent / "locks/qwen3_omni.conda.lock"
        install.create_conda(cfg["conda_executable"], prefix, conda_lock)
        python = prefix / "bin/python"
        req = args.config.parent / "locks/qwen3_omni.lock"
        rows = req.read_text().splitlines()
        torch_rows = [r for r in rows if r.split("==")[0] in ("torch", "torchaudio", "torchvision")]
        build_rows = [r for r in rows if r.split("==")[0] in ("setuptools", "wheel")]
        rest = [r for r in rows if r not in torch_rows + build_rows and r and not r.startswith("#")]
        for label, selected, index in [
            ("build", build_rows, cfg["pip_index"]),
            ("torch", torch_rows, cfg["torch_index"]),
            ("runtime", rest, cfg["pip_index"]),
        ]:
            path = Path("/tmp") / ("qwen-" + label + ".txt")
            path.write_text("\n".join(selected) + "\n")
            install.run([python, "-m", "pip", "install", "--no-deps", "--no-build-isolation", "--index-url", index, "-r", path])
        check_packages(python, req)
        check_conda(prefix, conda_lock)
        install.check_pip_consistency(python)
        install.conda_journal(prefix).unlink()
        record.update(python=str(python), model=cfg["qwen"]["model"], revision=cfg["qwen"]["revision"])
        (runtime / "qwen3_omni-installation.json").write_text(json.dumps(record, indent=2) + "\n")
    else:
        req = source / ("dependencies/requirements.lock" if name == "main" else f"dependencies/environments/{name}.lock")
        python = install.ensure_environment(cfg["conda_executable"], prefix, lock["python"][name], req)
        record["python"] = python
        if name != "main":
            repo = install.checkout(lock["sources"][name], runtime, name)
            record.update(repo=str(repo), source=lock["sources"][name])
    records = runtime / "environment-installation.json"
    facts = json.loads(records.read_text()) if records.exists() else {
        "schema_version": 1,
        "scope": "Environment, tools and fixed upstream libraries only; service code supplied at deployment.",
        "paths": cfg["paths"],
        "environments": {},
    }
    facts["environments"][name] = record
    records.write_text(json.dumps(facts, indent=2) + "\n")
    subprocess.run([cfg["conda_executable"], "clean", "--all", "--yes"], check=True)
    print("ENVIRONMENT_INSTALLED=" + json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
