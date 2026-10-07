"""Read-only validation of explicit model asset requirements."""
import json
from pathlib import Path


def check_assets(engine, config, required, *, files=None, file_fields=()):
    files = files or {}
    checks = []
    def check(name, ok, detail):
        checks.append({'name': name, 'ok': bool(ok), 'detail': str(detail)})
    for field in required:
        value=config.get(field)
        path=Path(value) if value else None
        valid=path is not None and path.exists()
        if field in file_fields:valid=path is not None and path.is_file()
        check(f'{engine}.{field}',valid,value or f'Set {engine}.{field} in config/local.json')
        if not valid:continue
        required_files=[(path.parent if path.is_file() else path) / item for item in files.get(field, ())]
        if field in ('qwen_path','t5_path','judge_checkpoint','span_checkpoint'):
            if field!='t5_path':required_files.append(path/'tokenizer_config.json')
            tokenizer=any((path/name).is_file() for name in ('tokenizer.json','spiece.model','vocab.json'))
            check(f'{engine}.{field}.tokenizer',tokenizer,f'Tokenizer files in {path}')
        if field in ('qwen_path','t5_path','span_checkpoint'):
            required_files.append(path/'config.json')
            if field in ('qwen_path','span_checkpoint'):required_files.append(path/'preprocessor_config.json')
            indexes=list(path.glob('*.index.json'))
            for index in indexes:
                try:
                    mapping=json.loads(index.read_text()).get('weight_map',{})
                    if not isinstance(mapping,dict) or not mapping:
                        raise ValueError(f'Empty or invalid weight_map in {index}')
                    required_files.extend(path/part for part in set(mapping.values()))
                except (ValueError,TypeError) as exc:check(f'{engine}.{field}.index',False,exc)
            if not indexes:
                check(f'{engine}.{field}.weights',any(path.glob('*.safetensors')) or (path/'pytorch_model.bin').is_file(),f'Model weights in {path}')
        for file in required_files:check(f'{engine}.{field}.file',file.is_file(),file)
    return checks
