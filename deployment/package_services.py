"""Create an exclusive, allowlisted service snapshot from the current working tree."""
from __future__ import annotations
import argparse
import datetime
import json
from pathlib import Path
import shutil
import uuid


def package_services(source, destination, cloud_config):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    snapshot_id = 'services-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]
    entries = []
    roots = ['speech_agent', 'deployment/services', 'resources/prompts']
    files = [source/'config/default.json', source/'dependencies/sources.lock.json']
    for name in roots:
        files.extend(p for p in (source/name).rglob('*') if p.is_file() and not p.is_symlink()
                     and '__pycache__' not in p.parts and p.suffix in {'.py', '.json', '.md'})
    for path in sorted(files):
        rel = path.relative_to(source)
        target = destination/rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        entries.append({'path':rel.as_posix(),'bytes':target.stat().st_size})
    cfg = json.loads(Path(cloud_config).read_text())
    cfg['code_snapshot_id'] = snapshot_id
    (destination/'cloud.json').write_text(json.dumps(cfg, indent=2)+'\n')
    (destination/'.amlignore').write_text('__pycache__/\n*.pyc\n*.log\n.secrets/\n')
    manifest = dict(schema_version=1, snapshot_id=snapshot_id, snapshot_path='.',
                    deployment_id=cfg['deployment_id'], files=entries)
    (destination/'snapshot.json').write_text(json.dumps(manifest, indent=2)+'\n')
    return dict(manifest,snapshot_path=str(destination))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--destination',type=Path,required=True)
    parser.add_argument('--cloud-config',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(package_services(args.source,args.destination,args.cloud_config),indent=2))


if __name__=='__main__':main()
