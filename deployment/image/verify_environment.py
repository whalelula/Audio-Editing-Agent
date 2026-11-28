"""CPU checks and binary architecture inventory; never load model weights."""
from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys


def capture(command, *, env=None, timeout=180):
    result = subprocess.run([str(x) for x in command], text=True, capture_output=True, env=env, timeout=timeout)
    if result.returncode:
        raise RuntimeError(f"{command}: exit {result.returncode}\n{result.stdout}\n{result.stderr}")
    return result.stdout.strip()


def required_extensions(lib, name):
    patterns = {
        "sam": ["xformers/_C.so"],
        "stable_audio": ["flash_attn_2_cuda*.so"],
        "ace_step": ["flash_attn_2_cuda*.so"],
        "qwen3_omni": ["xformers/_C.so", "vllm/_C.abi3.so", "vllm/_moe_C.abi3.so",
                       "vllm/vllm_flash_attn/_vllm_fa2_C.abi3.so"],
    }
    binaries = []
    for pattern in patterns.get(name, []):
        found = list(lib.glob("python*/site-packages/" + pattern))
        if not found:
            raise RuntimeError("Required extension is missing: " + pattern)
        binaries.extend(found)
    return binaries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    paths = cfg["paths"]
    facts = json.loads((Path(paths["runtime"]) / "environment-installation.json").read_text())
    source = args.config.parent / "installer"
    sys.path.insert(0, str(source))
    from speech_agent.installation.checks import check_packages, check_conda, check_checkout
    from speech_agent.installation.dsh import verify_published_runtime
    report = {"schema_version": 1, "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "ok": False, "target_gpu": cfg["target_gpu"], "checks": [], "environments": {},
              "gpu_checks_not_run": ["CUDA kernel execution on A100", "vLLM native extension dynamic loading (requires libcuda.so.1 driver)", "full model weight loading and inference", "Qwen tensor parallel=2", "concurrent services and peak VRAM", "actual Submitter image pull and SSH service"]}
    versions = {}
    validation = Path(paths["validation"])
    validation.mkdir(parents=True, exist_ok=True)
    (validation / "versions").mkdir(exist_ok=True)

    def check(name, work):
        try:
            value = work()
            report["checks"].append({"name": name, "ok": True})
            return value
        except Exception as exc:
            report["checks"].append({"name": name, "ok": False, "error": str(exc)})
            return None

    imports = {
        "main": "import fastapi, uvicorn, httpx, soundfile, scipy, cryptography",
        "auk": "import torch, torchaudio, transformers, soundfile; from auk.infer.infer_auk import AukInfer",
        "sam": "import torch, torchaudio, torchcodec, xformers.ops; from sam_audio import SAMAudio; from core.audio_visual_encoder import PEAudioFrame, PEAudioFrameTransform; import dacvae",
        "stable_audio": "import torch, torchaudio, flash_attn; from stable_audio_3 import StableAudioModel",
        "ace_step": "import torch, torchaudio, torchcodec, torchao, flash_attn; from torchcodec.decoders import AudioDecoder; from acestep.handler import AceStepHandler",
        "qwen3_omni": "import torch, torchaudio, vllm, qwen_omni_utils, xformers; from transformers import Qwen3OmniMoeProcessor, Qwen3OmniMoeForConditionalGeneration",
    }
    for name, installed in facts["environments"].items():
        if name == "tools":
            check("tools.node", lambda: capture([installed["node_path"], "--version"]) == "v" + cfg["node_version"] or (_ for _ in ()).throw(ValueError("Node mismatch")))
            check("tools.dsh", lambda: verify_published_runtime(installed["dsh"]))
            check("tools.ffmpeg_audio", lambda: capture([installed["ffmpeg_path"], "-v", "error", "-f", "lavfi", "-i", "sine=duration=0.1", "-af", "rubberband=tempo=1.1:pitch=1.1", "-f", "null", "-"]))
            report["environments"][name] = installed
            continue
        python = installed["python"]
        req = (args.config.parent / "locks/qwen3_omni.lock" if name == "qwen3_omni" else source / ("dependencies/requirements.lock" if name == "main" else f"dependencies/environments/{name}.lock"))
        native = (args.config.parent / "locks/qwen3_omni.conda.lock" if name == "qwen3_omni" else source / f"dependencies/environments/{name}.conda.lock")
        check(name + ".locked_packages", lambda: check_packages(python, req))
        check(name + ".conda_builds", lambda: check_conda(Path(python).parents[1], native))
        check(name + ".pip_check", lambda: capture([python, "-m", "pip", "check"]))
        source_path = installed.get("repo", "")
        if name == "auk":
            source_path += "/src"
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONPATH=source_path)
        check(name + ".imports", lambda: capture([python, "-c", imports[name]], env=env))
        if name in ("sam", "qwen3_omni"):
            check(name + ".xformers_native_load", lambda: capture([python, "-c", "import torch,xformers; assert xformers._has_cpp_library, str(xformers._cpp_lib._cpp_library_load_exception)"], env=env))
        if "repo" in installed:
            check(name + ".source_commit", lambda: check_checkout(installed["repo"], installed["source"]))
        info_code = "import sys,json,importlib.metadata as m; d={'executable':sys.executable,'python':sys.version.split()[0]};\n"
        if name != "main":
            info_code += "import torch; d.update(torch=torch.__version__,cuda_runtime=torch.version.cuda,cuda_available=torch.cuda.is_available());\n"
        info_code += "d['packages']={d.metadata['Name']:d.version for d in m.distributions()}; print(json.dumps(d))"
        info = check(name + ".versions", lambda: json.loads(capture([python, "-c", info_code])))
        if info:
            versions[name] = info.pop("packages")
            (validation / "versions" / (name + ".json")).write_text(json.dumps(versions[name], indent=2) + "\n")
            report["environments"][name] = {**installed, **info}
        check(name + ".audio_io", lambda: capture([python, "-c", "import io,numpy as np,soundfile as sf; b=io.BytesIO(); sf.write(b,np.zeros(1600),16000,format='WAV'); b.seek(0); a,s=sf.read(b); assert len(a)==1600 and s==16000"]))
        if name in ("sam", "ace_step"):
            codec_code = "import io,numpy as np,soundfile as sf,torch; from torchcodec.decoders import AudioDecoder; b=io.BytesIO(); sf.write(b,np.sin(np.arange(1600)*0.1)*0.1,16000,format='WAV'); a=AudioDecoder(b.getvalue(),sample_rate=16000,num_channels=1).get_all_samples(); assert a.sample_rate==16000 and a.data.shape==(1,1600) and torch.isfinite(a.data).all() and a.data.abs().max()>0; assert not torch.cuda.is_initialized()"
            check(name + ".torchcodec_decode", lambda: capture([python, "-c", codec_code], env=env))
        if name != "main":
            lib = Path(python).parents[1] / "lib"
            binaries = check(name + ".required_extensions", lambda: required_extensions(lib, name)) or []
            architecture = []
            for binary in binaries:
                listing = check(name + ".architecture." + binary.name, lambda: capture([cfg["cuobjdump"], "--list-elf", binary], timeout=120))
                sm = sorted(set(re.findall(r"sm_[0-9]+[a-z]?", listing or "")))
                architecture.append({"file": str(binary), "native_architectures": sm})
                if listing is not None and "sm_80" not in sm:
                    report["checks"].append({"name": name + ".sm80." + binary.name, "ok": False, "error": "Required A100 native architecture missing"})
            report["environments"].setdefault(name, {})["extensions"] = architecture
    check("openssh", lambda: capture(["bash", "-c", "test -x /usr/sbin/sshd && dpkg-query -W openssh-server"]))
    check("interactive_tools", lambda: capture(["bash", "-c", "command -v ssh scp rsync curl tar bash git; test -x /usr/sbin/sshd"]))
    report["ok"] = all(c["ok"] for c in report["checks"])
    (validation / "cpu-checks.json").write_text(json.dumps(report, indent=2) + "\n")
    print("IMAGE_PACKAGE_VERSIONS_JSON=" + json.dumps(versions, separators=(",", ":")), flush=True)
    print("IMAGE_VERIFICATION_JSON=" + json.dumps(report, separators=(",", ":")), flush=True)
    if not report["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
