"""SAM configuration, weight and offline dependency checks."""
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
    return check_assets('sam', config, fields,
                        files={'checkpoint': ('config.json', 'checkpoint.pt'),
                               'judge_checkpoint': ('config.json', 'checkpoint.pt')},
                        file_fields={'clap_checkpoint'})


def dependency_checks(config):
    return [clap_cache_check(config)]


def clap_cache_check(cfg):
    """Verify the exact upstream RoBERTa dependency offline in SAM's interpreter."""
    check={'name':'sam.clap.roberta_cache','ok':False,
           'detail':'Prepare complete roberta-base tokenizer/config/weights in sam.hf_cache; no files are downloaded'}
    python=cfg.get('python')
    if not python or not Path(python).is_file():
        check['detail']+='; run scripts/setup_env.sh to configure the SAM interpreter'
        return check
    env={**os.environ,'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','PYTHONDONTWRITEBYTECODE':'1'}
    if cfg.get('hf_cache'):
        env['HF_HUB_CACHE']=str(cfg['hf_cache'])
    code='''import json
from pathlib import Path
from transformers import RobertaTokenizer, RobertaConfig
from transformers.utils.hub import cached_file
RobertaTokenizer.from_pretrained("roberta-base", local_files_only=True)
RobertaConfig.from_pretrained("roberta-base", local_files_only=True)
def locate(name):
    return cached_file("roberta-base", name, local_files_only=True,
                       _raise_exceptions_for_missing_entries=False)
weights = locate("model.safetensors") or locate("pytorch_model.bin")
if not weights:
    index = locate("model.safetensors.index.json") or locate("pytorch_model.bin.index.json")
    if not index:
        raise FileNotFoundError("roberta-base model weights missing")
    mapping = json.loads(Path(index).read_text()).get("weight_map", {})
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("roberta-base weight index is empty or invalid")
    for filename in set(mapping.values()):
        if not locate(filename):
            raise FileNotFoundError("roberta-base missing shard: " + filename)
print("roberta-base tokenizer/config/weights available offline")
'''
    try:
        process=subprocess.run([python,'-c',code],env=env,capture_output=True,text=True,timeout=90)
        if process.returncode:raise RuntimeError(process.stderr[-1500:])
        check.update(ok=True,detail='roberta-base tokenizer/config/weights available offline in SAM environment')
    except Exception as exc:
        check['detail']+='; '+str(exc)[-1500:]
    return check
