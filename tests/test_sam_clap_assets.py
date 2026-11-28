"""Regression checks for LAION-CLAP's eagerly loaded offline tokenizers."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import types

import pytest

from speech_agent.models.sam import checks
from speech_agent.installation import preflight

REVISIONS = {
    "bert-base-uncased": "86b5e0934494bd15c9632b12f734a8a67f723594",
    "roberta-base": "e2da8e2f811d1448a5b465c236feacd80ffbac7b",
    "facebook/bart-base": "aadd2ab0ae0c8268c7c9693540e9904811f36177",
}
FILES = {
    "bert-base-uncased": ("config.json", "tokenizer_config.json", "vocab.txt"),
    "roberta-base": ("config.json", "tokenizer_config.json", "vocab.json", "merges.txt"),
    "facebook/bart-base": ("config.json", "vocab.json", "merges.txt"),
}

def cache_fixture(root, repos=None, *, missing=(), empty=(), weights="single", wrong_revision=None):
    """Tiny structural fixtures, never model assets or deployment payloads."""
    root.mkdir()
    for repo in REVISIONS if repos is None else repos:
        base = root / ("models--" + repo.replace("/", "--"))
        revision = REVISIONS[repo]
        (base / "refs").mkdir(parents=True)
        (base / "refs/main").write_text("0" * 40 if repo == wrong_revision else revision)
        snapshot = base / "snapshots" / revision
        snapshot.mkdir(parents=True)
        for name in FILES[repo]:
            if (repo, name) not in missing:
                (snapshot / name).write_text("" if (repo, name) in empty else "{}")
        if repo == "roberta-base" and weights == "single":
            (snapshot / "model.safetensors").write_text("fixture weight bytes")
        elif repo == "roberta-base" and weights in {"sharded", "missing-shard"}:
            (snapshot / "model.safetensors.index.json").write_text(json.dumps({
                "weight_map": {"a": "part-1.safetensors", "b": "part-2.safetensors"},
            }))
            (snapshot / "part-1.safetensors").write_text("fixture shard")
            if weights == "sharded":
                (snapshot / "part-2.safetensors").write_text("fixture shard")
    return root

def simulated_transformers(monkeypatch, *, reject_tokenizer=None):
    """Exercise the actual child probe with file-backed library boundaries."""
    tokenizers = []
    requests = []
    effective_cache = []
    def run(argv, *, env, **kwargs):
        assert env["HF_HUB_OFFLINE"] == env["TRANSFORMERS_OFFLINE"] == "1"
        cache = Path(env.get("TRANSFORMERS_CACHE") or env["HF_HUB_CACHE"])
        effective_cache.append(str(cache))
        transformers = types.ModuleType("transformers")
        for name in ("BertTokenizer", "RobertaTokenizer", "BartTokenizer", "RobertaConfig"):
            def load(cls, repo, *, local_files_only=False, **options):
                assert local_files_only is True
                if cls.__name__ == reject_tokenizer:
                    raise ValueError("Invalid " + cls.__name__ + " assets")
                if cls.__name__.endswith("Tokenizer"):
                    tokenizers.append(repo)
                return object()
            setattr(transformers, name, type(name, (), {"from_pretrained": classmethod(load)}))
        utils = types.ModuleType("transformers.utils")
        hub = types.ModuleType("transformers.utils.hub")
        hub.TRANSFORMERS_CACHE = str(cache)
        def cached_file(repo, filename, *, local_files_only=False, revision="main", **options):
            assert local_files_only is True
            requests.append((repo, filename))
            base = cache / ("models--" + repo.replace("/", "--"))
            ref = base / "refs" / revision
            resolved = ref.read_text().strip() if ref.is_file() else revision
            path = base / "snapshots" / resolved / filename
            return str(path) if path.is_file() else None
        hub.cached_file = cached_file
        output, errors = io.StringIO(), io.StringIO()
        at = argv.index("-c")
        with monkeypatch.context() as child:
            child.setitem(sys.modules, "transformers", transformers)
            child.setitem(sys.modules, "transformers.utils", utils)
            child.setitem(sys.modules, "transformers.utils.hub", hub)
            child.setattr(sys, "argv", ["-c", *argv[at + 2:]])
            try:
                with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
                    exec(compile(argv[at + 1], "<sam-clap-preflight>", "exec"), {})
            except Exception as exc:
                return subprocess.CompletedProcess(argv, 1, output.getvalue(), type(exc).__name__ + ": " + str(exc))
        return subprocess.CompletedProcess(argv, 0, output.getvalue(), errors.getvalue())
    monkeypatch.setattr(checks.subprocess, "run", run)
    monkeypatch.delenv("TRANSFORMERS_CACHE", raising=False)
    return tokenizers, requests, effective_cache

def configuration(cache):
    return {"python": sys.executable, "hf_cache": str(cache)}

def test_roberta_only_cache_rejects_both_eager_dependencies(tmp_path, monkeypatch):
    cache = cache_fixture(tmp_path / "hub", ["roberta-base"])
    simulated_transformers(monkeypatch)
    result = checks.clap_cache_check(configuration(cache))
    assert not result["ok"]
    assert "bert-base-uncased" in result["detail"]
    assert "facebook/bart-base" in result["detail"]

def test_complete_cache_loads_all_three_tokenizers(tmp_path, monkeypatch):
    cache = cache_fixture(tmp_path / "hub")
    tokenizers, requests, _ = simulated_transformers(monkeypatch)
    result = checks.clap_cache_check(configuration(cache))
    assert result["ok"], result
    assert set(tokenizers) == set(REVISIONS)
    assert all(repo == "roberta-base" for repo, filename in requests if filename.endswith((".bin", ".safetensors")))

def test_bert_only_repair_still_rejects_missing_bart(tmp_path, monkeypatch):
    cache = cache_fixture(tmp_path / "hub", ["bert-base-uncased", "roberta-base"])
    simulated_transformers(monkeypatch)
    result = checks.clap_cache_check(configuration(cache))
    assert not result["ok"]
    assert "facebook/bart-base" in result["detail"]

@pytest.mark.parametrize("missing,empty", [
    ([("bert-base-uncased", "vocab.txt")], []),
    ([], [("bert-base-uncased", "vocab.txt")]),
])
def test_missing_or_empty_vocab_is_actionable(tmp_path, monkeypatch, missing, empty):
    cache = cache_fixture(tmp_path / "hub", missing=missing, empty=empty)
    simulated_transformers(monkeypatch)
    result = checks.clap_cache_check(configuration(cache))
    assert not result["ok"]
    assert "bert-base-uncased/vocab.txt" in result["detail"]
    assert "NoneType" not in result["detail"]

def test_wrong_main_revision_is_rejected(tmp_path, monkeypatch):
    cache = cache_fixture(tmp_path / "hub", wrong_revision="bert-base-uncased")
    simulated_transformers(monkeypatch)
    result = checks.clap_cache_check(configuration(cache))
    assert not result["ok"]
    assert "refs/main" in result["detail"]
    assert REVISIONS["bert-base-uncased"] in result["detail"]

@pytest.mark.parametrize("weights,expected", [("none", False), ("missing-shard", False), ("sharded", True)])
def test_roberta_requires_complete_model_weights(tmp_path, monkeypatch, weights, expected):
    cache = cache_fixture(tmp_path / "hub", weights=weights)
    simulated_transformers(monkeypatch)
    result = checks.clap_cache_check(configuration(cache))
    assert result["ok"] is expected, result
    if weights == "missing-shard":
        assert "part-2.safetensors" in result["detail"]

def test_tokenizer_load_errors_are_not_replaced_with_success(tmp_path, monkeypatch):
    cache = cache_fixture(tmp_path / "hub")
    simulated_transformers(monkeypatch, reject_tokenizer="BertTokenizer")
    result = checks.clap_cache_check(configuration(cache))
    assert not result["ok"]
    assert "Invalid BertTokenizer assets" in result["detail"]

def test_effective_cache_matches_worker_inherited_setting(tmp_path, monkeypatch):
    configured = cache_fixture(tmp_path / "configured")
    inherited = cache_fixture(tmp_path / "inherited", ["roberta-base"])
    _, _, effective = simulated_transformers(monkeypatch)
    monkeypatch.setenv("TRANSFORMERS_CACHE", str(inherited))
    result = checks.clap_cache_check(configuration(configured))
    assert not result["ok"]
    assert effective == [str(inherited)]

def test_main_preflight_includes_missing_clap_tokenizers(tmp_path, monkeypatch):
    cache = cache_fixture(tmp_path / "hub", ["roberta-base"])
    simulated_transformers(monkeypatch)
    config = {"model_services": {"enabled": ["sam"]}, "sam": configuration(cache)}
    result = preflight.engine_checks(config)
    missing = next(item for item in result if item["name"] == "sam.clap.offline_cache")
    assert not missing["ok"]
    assert "bert-base-uncased" in missing["detail"] and "facebook/bart-base" in missing["detail"]

def test_asset_manifest_pins_sources_without_bert_or_bart_model_weights():
    manifest = json.loads(Path(checks.__file__).with_name("clap_assets.json").read_text())
    dependencies = {entry["repo_id"]: entry for entry in manifest["tokenizers"]}
    assert {repo: entry["revision"] for repo, entry in dependencies.items()} == REVISIONS
    assert dependencies["bert-base-uncased"]["source_repo_id"] == "google-bert/bert-base-uncased"
    for repo in ("bert-base-uncased", "facebook/bart-base"):
        assert set(dependencies[repo]["files"]) == set(FILES[repo])
    assert manifest["text_encoder"]["repo_id"] == "roberta-base"
