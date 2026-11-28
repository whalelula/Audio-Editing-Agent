"""ACE raw snapshots remain read-only while each installation owns its view."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


def snapshots(root):
    repo = root / 'source'
    code = repo / 'acestep/models/base'
    code.mkdir(parents=True)
    for name in ('configuration_acestep_v15.py', 'modeling_acestep_v15_base.py', 'configuration_acestep_v15_base.py'):
        (code / name).write_text('PINNED = True\n')
    base = root / 'base'
    base.mkdir()
    for name, content in {'config.json': '{}', 'model.safetensors': 'weights',
                          'silence_latent.pt': 'latent', 'modeling_acestep_v15_base.py': 'OLD = True\n'}.items():
        (base / name).write_text(content)
    common = root / 'common'
    for name in ('vae', 'Qwen3-Embedding-0.6B', 'acestep-5Hz-lm-1.7B'):
        folder = common / name
        folder.mkdir(parents=True)
        (folder / 'config.json').write_text('{}')
        (folder / ('diffusion_pytorch_model.safetensors' if name == 'vae' else 'model.safetensors')).write_bytes(b'weights')
        if name != 'vae':
            (folder / 'tokenizer.json').write_text('{}')
            (folder / 'tokenizer_config.json').write_text('{}')
    return repo, base, common


class AcePathTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.repo, self.base, self.common = snapshots(self.root)
        self.target = self.root / 'runtime/ace_step/checkpoints'

    def prepare(self, base=None):
        from speech_agent.models.ace_step.checkpoints import prepare_ace_checkpoints
        return prepare_ace_checkpoints(self.target, self.repo, base or self.base, self.common)

    def test_config_sources_resolve_relative_paths_and_environment(self):
        from speech_agent.configuration.loader import _read_layer, validate_settings
        config = self.root / 'local.json'
        config.write_text(json.dumps({'ace_step': {'base_dir': 'base', 'common_dir': '${ACE_TEST_COMMON}'}}))
        with patch.dict(os.environ, {'ACE_TEST_COMMON': str(self.common)}):
            cfg = _read_layer(config)
        self.assertEqual(cfg['ace_step']['base_dir'], str(self.base))
        self.assertEqual(cfg['ace_step']['common_dir'], str(self.common))
        validate_settings(cfg)
        with self.assertRaisesRegex(ValueError, 'checkpoint_root'):
            validate_settings({'ace_step': {'checkpoint_root': str(self.target)}})

    def test_private_view_copies_mutable_files_and_links_weights_without_source_changes(self):
        before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for root in (self.base, self.common, self.repo)
                  for p in root.rglob('*') if p.is_file()}
        self.assertEqual(self.prepare(), self.target)
        dit = self.target / 'acestep-v15-base'
        self.assertFalse((dit / 'config.json').is_symlink())
        self.assertEqual((dit / 'modeling_acestep_v15_base.py').read_text(), 'PINNED = True\n')
        self.assertFalse((dit / 'modeling_acestep_v15_base.py').is_symlink())
        self.assertTrue((dit / 'model.safetensors').is_symlink())
        self.assertTrue((dit / 'silence_latent.pt').is_symlink())
        for name in ('vae', 'Qwen3-Embedding-0.6B', 'acestep-5Hz-lm-1.7B'):
            self.assertTrue((self.target / name).is_symlink())
            self.assertEqual((self.target / name).resolve(), self.common / name)
        self.assertEqual(before, {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in before})
        stamp = (dit / 'config.json').stat().st_mtime_ns
        self.assertEqual(self.prepare(), self.target)
        self.assertEqual((dit / 'config.json').stat().st_mtime_ns, stamp)

    def test_changed_source_identity_preserves_existing_view(self):
        self.prepare()
        other = self.root / 'other-base'
        other.mkdir()
        marker = self.target / '.speech-agent-checkpoints.json'
        before = marker.read_bytes()
        with self.assertRaisesRegex(RuntimeError, 'preserved'):
            self.prepare(other)
        self.assertEqual(marker.read_bytes(), before)

    def test_missing_components_and_shards_fail_without_publishing_view(self):
        index = self.base / 'model.safetensors.index.json'
        index.write_text(json.dumps({'weight_map': {'a': 'missing.safetensors'}}))
        with self.assertRaisesRegex(ValueError, 'missing.safetensors'):
            self.prepare()
        self.assertFalse(self.target.exists())
        index.write_text(json.dumps({'weight_map': {'a': '../escape.safetensors'}}))
        with self.assertRaisesRegex(ValueError, 'shard'):
            self.prepare()
        index.write_text(json.dumps({'weight_map': {'a': 'model.safetensors'}}))
        tokenizer = self.common / 'acestep-5Hz-lm-1.7B/tokenizer.json'
        tokenizer.write_bytes(b'')
        with self.assertRaisesRegex(ValueError, 'tokenizer.json'):
            self.prepare()
        self.assertFalse(self.target.exists())

    def test_readonly_checks_accept_raw_layout_without_creating_view(self):
        from speech_agent.models.ace_step.checks import asset_checks
        pe = self.root / 'pe.json'
        pe.write_text('{}')
        checks = asset_checks({'base_dir': str(self.base), 'common_dir': str(self.common),
                               'checkpoint_root': str(self.target), 'pe_config': str(pe)})
        self.assertTrue(all(c['ok'] for c in checks), checks)
        self.assertFalse(self.target.parent.exists())

    def test_existing_view_is_revalidated_on_reuse(self):
        self.prepare()
        (self.target / 'acestep-v15-base/config.json').write_text('invalid')
        with self.assertRaisesRegex(ValueError, 'configuration'):
            self.prepare()

    def test_installation_rejects_view_outside_runtime(self):
        from speech_agent.installation.records import read_installation
        from speech_agent.installation.checks import sources_lock
        lock = sources_lock()
        runtime = self.root / 'runtime'
        runtime.mkdir()
        project = self.root / 'project'
        (project / 'dependencies').mkdir(parents=True)
        (project / 'dependencies/sources.lock.json').write_text(json.dumps(lock))
        dsh = runtime / 'packages' / ('dsh-' + lock['sources']['dsh']['version'])
        facts = {'installation_version': 1, 'project_root': str(project), 'main_python': '/env/bin/python',
                 'env_root': '/envs', 'tools': {'node_path': '/envs/node', 'ffmpeg_path': '/tools/ffmpeg'},
                 'dsh': {'source_dir': str(dsh), 'node_path': '/envs/node',
                         'cli_path': str(dsh / 'node_modules/@deepseek-ai/dsh/lib/bin.js'),
                         'version': lock['sources']['dsh']['version'], 'package_name': lock['sources']['dsh']['package'],
                         'revision': lock['sources']['dsh']['commit']},
                 'engines': {'ace_step': {'python': '/envs/ace/bin/python',
                    'repo': str(runtime / 'sources' / ('ace_step-' + lock['sources']['ace_step']['commit'])),
                    'checkpoint_root': str(self.root / 'shared-weights')}}}
        record = runtime / 'installation.json'
        record.write_text(json.dumps(facts))
        with self.assertRaisesRegex(ValueError, 'runtime'):
            read_installation(runtime, project)
        facts['engines']['ace_step']['checkpoint_root'] = str(self.target)
        record.write_text(json.dumps(facts))
        self.assertEqual(read_installation(runtime, project)['engines']['ace_step']['checkpoint_root'], str(self.target))

    def test_model_initialization_creates_view_and_reuses_it(self):
        import sys
        from types import SimpleNamespace
        from speech_agent.models.ace_step.runtime import AceRuntime
        config = {'base_dir': str(self.base), 'common_dir': str(self.common),
                  'checkpoint_root': str(self.target), 'repo': str(self.repo), 'device': 'cuda',
                  'pe_config': str(Path(__file__).parents[1] / 'resources/prompts/ace_step_pe.json')}
        calls = []
        class Handler:
            def initialize_service(inner, **kwargs):
                self.assertTrue((self.target / 'acestep-v15-base/config.json').is_file())
                calls.append('dit')
                return 'ready', True
        class LM:
            llm_initialized = True
            def initialize(inner, **kwargs):
                self.assertEqual(kwargs['checkpoint_dir'], str(self.target))
                calls.append('lm')
                return 'ready', True
        modules = {'torch': SimpleNamespace(bfloat16='bf16', cuda=SimpleNamespace(is_available=lambda: True)),
                   'acestep.handler': SimpleNamespace(AceStepHandler=Handler),
                   'acestep.llm_inference': SimpleNamespace(LLMHandler=LM),
                   'acestep.gpu_config': SimpleNamespace(get_global_gpu_config=lambda: SimpleNamespace())}
        with patch.dict(sys.modules, modules), patch.dict(os.environ):
            AceRuntime(config)
            stamp = (self.target / 'acestep-v15-base/config.json').stat().st_mtime_ns
            AceRuntime(config)
        self.assertEqual(calls, ['dit', 'lm', 'dit', 'lm'])
        self.assertEqual((self.target / 'acestep-v15-base/config.json').stat().st_mtime_ns, stamp)

    def test_each_missing_required_asset_fails_before_publishing(self):
        required = [self.base / 'config.json', self.base / 'model.safetensors', self.base / 'silence_latent.pt',
                    self.common / 'vae/config.json', self.common / 'vae/diffusion_pytorch_model.safetensors']
        for name in ('Qwen3-Embedding-0.6B', 'acestep-5Hz-lm-1.7B'):
            required.extend(self.common / name / file for file in ('config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json'))
        for file in required:
            with self.subTest(asset=str(file)):
                content = file.read_bytes()
                file.write_bytes(b'')
                try:
                    with self.assertRaises(ValueError):
                        self.prepare()
                    self.assertFalse(self.target.exists())
                finally:
                    file.write_bytes(content)

    def test_raw_snapshot_provenance_requires_all_shards_and_checks_conflicts(self):
        from speech_agent.models.ace_step.checks import weight_provenance
        base_revision, common_revision = 'base-revision', 'common-revision'
        lock = {'base': {'revision': base_revision}, 'common': {'revision': common_revision}}
        cfg = {'base_dir': str(self.base), 'common_dir': str(self.common)}
        def metadata(root, file, revision):
            target = root / '.cache/huggingface/download' / (str(file.relative_to(root)) + '.metadata')
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(revision + '\netag\n0\n')
            return target
        (self.base / 'part-1.safetensors').write_bytes(b'weight1')
        (self.base / 'part-2.safetensors').write_bytes(b'weight2')
        (self.base / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {'a': 'part-1.safetensors', 'b': 'part-2.safetensors'}}))
        self.assertEqual(weight_provenance(cfg, lock), {})
        for root, revision in ((self.base, base_revision), (self.common, common_revision)):
            for file in list(root.rglob('*')):
                if file.is_file():
                    metadata(root, file, revision)
        self.assertEqual(weight_provenance(cfg, lock), {'model_revision': base_revision, 'common_revision': common_revision})
        metadata(self.base, self.base / 'part-2.safetensors', 'wrong')
        with self.assertRaisesRegex(ValueError, 'revision differs'):
            weight_provenance(cfg, lock)
        self.assertFalse(self.target.parent.exists())

    def test_installer_records_private_destination_without_creating_view(self):
        from contextlib import ExitStack
        import speech_agent.configuration.loader as loader
        import speech_agent.installation.executor as install
        import speech_agent.installation.dsh as dsh
        from speech_agent.installation.checks import sources_lock
        project = self.root / 'project'
        (project / 'config').mkdir(parents=True)
        (project / 'config/default.json').write_text('{}')
        config = project / 'config/local.json'
        config.write_text(json.dumps({'model_services': {'enabled': ['ace_step']},
                                     'ace_step': {'base_dir': str(self.base), 'common_dir': str(self.common)}}))
        runtime = self.root / 'runtime'
        lock = sources_lock()
        with ExitStack() as stack:
            for owner, name, value in [
                (loader, 'V1', project), (install, 'V1', project),
                (install, 'platform_check', lambda: None),
                (install, 'sources_lock', lambda root: lock),
                (install, 'output', lambda args: str(self.root / 'conda')),
                (install, 'ensure_environment', lambda conda, prefix, *a, **k: str(prefix / 'bin/python')),
                (install, 'checkout', lambda spec, runtime, name: runtime / 'sources' / (name + '-' + spec['commit'])),
                (install, 'install_tools', lambda *a: {'node_path': '/node', 'ffmpeg_path': '/ffmpeg'}),
                (dsh, 'bootstrap', lambda **k: {})]:
                stack.enter_context(patch.object(owner, name, value))
            stack.enter_context(patch.dict(os.environ, {'CONDA_EXE': '/conda'}))
            install.main(['--runtime', str(runtime), '--config', str(config)])
        facts = json.loads((runtime / 'installation.json').read_text())
        self.assertEqual(facts['engines']['ace_step']['checkpoint_root'], str(self.target))
        self.assertEqual(facts['engines']['ace_step']['weights'], lock['weights']['ace_step'])
        self.assertFalse(self.target.parent.exists())

    def test_private_validation_rejects_an_unrequested_model(self):
        from speech_agent.models.ace_step.checkpoints import validate_checkpoints
        self.prepare()
        with self.assertRaisesRegex(ValueError, 'base DiT'):
            validate_checkpoints({'checkpoint_root': str(self.target), 'model': 'acestep-v15-turbo'})

    def test_reuse_rejects_links_to_foreign_sources_and_real_file_replacements(self):
        import shutil
        cases = [('acestep-v15-base/' + name, False)
                 for name in ('model.safetensors', 'silence_latent.pt', 'extra-weights.bin')]
        cases.extend((name, True) for name in ('vae', 'Qwen3-Embedding-0.6B', 'acestep-5Hz-lm-1.7B'))
        (self.base / 'extra-weights.bin').write_bytes(b'extra')
        foreign_root = self.root / 'foreign'
        foreign_root.mkdir()
        _, foreign_base, foreign_common = snapshots(foreign_root)
        (foreign_base / 'extra-weights.bin').write_bytes(b'foreign-extra')
        for number, (relative, directory) in enumerate(cases):
            for replacement in ('foreign-link', 'real-copy'):
                with self.subTest(asset=relative, replacement=replacement):
                    self.target = self.root / 'runtime' / (str(number) + replacement) / 'checkpoints'
                    self.prepare()
                    marker = self.target / '.speech-agent-checkpoints.json'
                    before = marker.read_bytes(), marker.stat().st_mtime_ns
                    link = self.target / relative
                    source = foreign_common / relative if directory else foreign_base / Path(relative).name
                    # These paths belong exclusively to this TemporaryDirectory fixture.
                    link.unlink()
                    if replacement == 'foreign-link':
                        link.symlink_to(source, target_is_directory=directory)
                    elif directory:
                        shutil.copytree(source, link)
                    else:
                        shutil.copy2(source, link)
                    with self.assertRaisesRegex(RuntimeError, 'preserved'):
                        self.prepare()
                    self.assertEqual((marker.read_bytes(), marker.stat().st_mtime_ns), before)
                    self.assertEqual(link.is_symlink(), replacement == 'foreign-link')
                    if replacement == 'foreign-link':
                        self.assertEqual(link.resolve(), source.resolve())

    def test_reuse_allows_legitimate_private_config_and_code_updates(self):
        self.prepare()
        private = self.target / 'acestep-v15-base'
        (private / 'config.json').write_text('{"runtime_updated": true}')
        (private / 'modeling_acestep_v15_base.py').write_text('UPDATED_BY_UPSTREAM = True\n')
        self.assertEqual(self.prepare(), self.target)
        self.assertEqual((private / 'config.json').read_text(), '{"runtime_updated": true}')
        self.assertEqual((private / 'modeling_acestep_v15_base.py').read_text(), 'UPDATED_BY_UPSTREAM = True\n')


if __name__ == '__main__':
    unittest.main()
