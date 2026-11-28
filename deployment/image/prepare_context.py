"""Copy only the installer, tool sources and locks into a new build context."""
from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--image-files", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--config", type=Path, help="Image settings (defaults to build-config.json in --image-files)")
    args = parser.parse_args()
    source = args.source.resolve()
    destination = args.destination.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    for name in ("Dockerfile", "install_environments.py", "verify_environment.py"):
        shutil.copy2(args.image_files / name, destination / name)
    image_config = json.loads((args.config or args.image_files / "build-config.json").read_text())
    image_config.pop("acr", None)
    (destination / "build-config.json").write_text(json.dumps(image_config, indent=2) + "\n")
    locks = destination / "locks"
    locks.mkdir()
    for name in ("qwen3_omni.lock", "qwen3_omni.conda.lock"):
        shutil.copy2(args.image_files / "locks" / name, locks / name)
    installer = destination / "installer"
    installer.mkdir()
    for name in ("dependencies", "speech_agent/installation", "dsh_plugins"):
        shutil.copytree(source / name, installer / name,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "node_modules", ".git"))
    for name in ("speech_agent/__init__.py", "speech_agent/models/registry.py", "scripts/fix_decord_metadata.py"):
        target = installer / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / name, target)
    (installer / "speech_agent/models/__init__.py").write_text(
        '"""Installer-only package; runtime model clients are supplied at deployment."""\n')
    (destination / ".dockerignore").write_text(
        "**/__pycache__\n**/*.pyc\n**/.git\n**/node_modules\n**/local.json\n**/.env*\n"
        "**/*.pem\n**/*.key\n**/*.safetensors\n**/*.pt\n**/*.pth\n**/*.wav\n**/*.mp3\n")
    result = {"created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "source": str(source), "context": str(destination),
              "files": [str(p.relative_to(destination)) for p in sorted(destination.rglob("*")) if p.is_file()]}
    # Provenance is outside the Docker context: no host paths in the image.
    destination.with_suffix(".provenance.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"context": str(destination), "files": len(result["files"])}, indent=2))


if __name__ == "__main__":
    main()
