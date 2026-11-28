"""SAM configuration, weight and offline dependency checks."""
import json
import os
from pathlib import Path
import subprocess
from ..assets import check_assets


def validate_config(config):
    if config.get('reranking_candidates', 8) < 1:
        raise ValueError('sam.reranking_candidates must be an integer >= 1')


def asset_checks(config):
    fields = ('checkpoint', 't5_path', 'judge_checkpoint', 'clap_checkpoint')
    if config.get('predict_spans', True):
        fields += ('span_checkpoint',)
    checks = check_assets('sam', config, fields,
                          files={'checkpoint': ('config.json', 'checkpoint.pt'),
                                 'judge_checkpoint': ('config.json', 'checkpoint.pt'),
                                 'span_checkpoint': ('model.safetensors',)},
                          file_fields={'clap_checkpoint'})
    if 'span_checkpoint' in fields and config.get('span_checkpoint'):
        checks.append(span_format_check(config['span_checkpoint']))
    return checks


def span_format_check(checkpoint):
    """Local directories bypass upstream's perception_models revision selection."""
    detail = ('Use facebook/pe-a-frame-large from revision perception_models; '
              'its config and model.safetensors must come from the same snapshot. '
              'The main-branch Transformers format cannot be loaded by SAM.')
    try:
        config = json.loads((Path(checkpoint) / 'config.json').read_text())
        valid = (isinstance(config, dict)
                 and isinstance(config.get('audio_model'), dict)
                 and isinstance(config.get('text_model'), dict))
    except (OSError, ValueError) as exc:
        valid = False
        detail += ' ' + str(exc)
    return {'name': 'sam.span_checkpoint.format', 'ok': valid,
            'detail': 'PEAudioFrame perception_models config layout' if valid else detail}


def dependency_checks(config):
    return [clap_cache_check(config)]


def clap_cache_check(cfg):
    """Check every eager CLAP tokenizer and the configured RoBERTa text encoder."""
    check = {'name': 'sam.clap.offline_cache', 'ok': False,
             'detail': 'Prepare bert-base-uncased and facebook/bart-base tokenizers plus complete '
                       'roberta-base assets in sam.hf_cache; pinned sources: sam/clap_assets.json; '
                       'no files are downloaded'}
    python = cfg.get('python')
    if not python or not Path(python).is_file():
        check['detail'] += '; run scripts/setup_env.sh to configure the SAM interpreter'
        return check
    # Match create_worker, including any inherited Transformers cache override.
    env = {**os.environ, 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
           'PYTHONDONTWRITEBYTECODE': '1'}
    if cfg.get('hf_cache'):
        env['HF_HUB_CACHE'] = str(cfg['hf_cache'])
    code = '''import json
from pathlib import Path
import sys
import transformers
from transformers.utils.hub import cached_file, TRANSFORMERS_CACHE

assets = json.loads(sys.argv[1])
cache = Path(TRANSFORMERS_CACHE)
def locate(repo, name):
    return cached_file(repo, name, local_files_only=True,
                       _raise_exceptions_for_missing_entries=False,
                       _raise_exceptions_for_connection_errors=False)

missing = []
for item in assets["tokenizers"]:
    repo = item["repo_id"]
    ref = cache / ("models--" + repo.replace("/", "--")) / "refs/main"
    revision = ref.read_text().strip() if ref.is_file() else None
    if revision != item["revision"]:
        missing.append(repo + ": refs/main must point to " + item["revision"])
    for filename in item["files"]:
        path = locate(repo, filename)
        if not path or not Path(path).is_file() or Path(path).stat().st_size == 0:
            missing.append(repo + "/" + filename)
if missing:
    raise FileNotFoundError("Missing or invalid CLAP cache files: " + "; ".join(missing))
for item in assets["tokenizers"]:
    tokenizer = getattr(transformers, item["tokenizer_class"])
    tokenizer.from_pretrained(item["repo_id"], local_files_only=True)

encoder = assets["text_encoder"]
repo = encoder["repo_id"]
getattr(transformers, encoder["config_class"]).from_pretrained(repo, local_files_only=True)
weights = next((path for name in encoder["weight_files"] if (path := locate(repo, name))), None)
if weights:
    if Path(weights).stat().st_size == 0:
        raise ValueError(repo + " model weight file is empty")
else:
    index = next((path for name in encoder["weight_index_files"] if (path := locate(repo, name))), None)
    if not index:
        raise FileNotFoundError(repo + " model weights missing")
    mapping = json.loads(Path(index).read_text()).get("weight_map", {})
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError(repo + " weight index is empty or invalid")
    for filename in set(mapping.values()):
        path = locate(repo, filename)
        if not path or Path(path).stat().st_size == 0:
            raise FileNotFoundError(repo + " missing shard: " + filename)
print("CLAP dependencies available offline; effective cache: " + str(cache))
'''
    try:
        manifest = Path(__file__).with_name('clap_assets.json').read_text()
        process = subprocess.run([python, '-B', '-c', code, manifest], env=env,
                                 capture_output=True, text=True, timeout=90)
        if process.returncode:
            raise RuntimeError(process.stderr[-1500:])
        check.update(ok=True, detail='BERT/BART tokenizers and roberta-base tokenizer/config/weights '
                     'available offline in SAM environment; ' + process.stdout.strip())
    except Exception as exc:
        check['detail'] += '; ' + str(exc)[-1500:]
    return check
