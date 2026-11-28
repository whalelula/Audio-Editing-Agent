"""Explicitly authorized, non-overwriting model storage preparation via azure_run."""
import argparse
import datetime
import json
import os
from pathlib import Path
import re
import subprocess


def run(arguments):
    return subprocess.run(arguments,capture_output=True,text=True,check=True).stdout


def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['datastore','upload'])
    parser.add_argument('--config',type=Path,required=True);args=parser.parse_args()
    if os.environ.get('AZCOPY_AUTO_LOGIN_TYPE')!='AZCLI':raise ValueError('Use azure_run.py --mode gpu')
    cfg=json.loads(args.config.read_text());out=Path(cfg['output']);out.mkdir(parents=True,exist_ok=True)
    now=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()
    if args.action=='datastore':
        scope=['--subscription',cfg['subscription'],'--resource-group',cfg['resource_group'],'--workspace-name',cfg['workspace']]
        entries=json.loads(run(['az','ml','datastore','list',*scope,'--query',"[?name=='"+cfg['datastore']+"'].{name:name,account_name:account_name,container_name:container_name}",'--output','json']))
        expected={'name':cfg['datastore'],'account_name':cfg['account'],'container_name':cfg['container']}
        if entries:
            if entries!=[expected]:raise ValueError('Existing datastore points to another target')
            action='reused'
        else:
            path=out/'models-datastore.yaml'
            with path.open('x') as stream:json.dump(dict(expected,type='azure_blob',endpoint='core.windows.net',protocol='https'),stream,indent=2)
            run(['az','ml','datastore','create','--file',str(path),*scope,'--output','none']);action='created'
        report={'action':action,'datastore':expected,'checked_at':now(),'scope':'workspace mapping; mount/write not verified'}
        (out/'datastore-report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report));return
    run(['az','account','get-access-token','--resource','https://storage.azure.com/','--output','none'])
    version=run(['azcopy','--version']);match=re.search(r'(\d+)\.(\d+)\.',version)
    if match is None or tuple(map(int,match.groups()))<(10,22):raise ValueError('AzCopy 10.22 or later is required')
    print(version,flush=True)
    listing=['az','storage','blob','list','--account-name',cfg['account'],'--container-name',cfg['container'],
             '--prefix',cfg['prefix'],'--auth-mode','login','--output','json']
    if json.loads(run(listing)):raise ValueError('Target prefix is not empty; review it before transferring')
    source=Path(cfg['source'])
    files=sorted([p for p in source.iterdir() if p.is_file()]+list((source/'.cache/huggingface/download').glob('*.metadata')))
    manifest=[{'path':p.relative_to(source).as_posix(),'size':p.stat().st_size} for p in files]
    (out/'sam-transfer-input.json').write_text(json.dumps({'revision':cfg['revision'],'files':manifest},indent=2))
    for item in manifest:
        url='https://'+cfg['account']+'.blob.core.windows.net/'+cfg['container']+'/'+cfg['prefix']+item['path']
        print('UPLOAD '+item['path'],flush=True)
        subprocess.run(['azcopy','copy',str(source/item['path']),url,'--overwrite=false'],check=True)
    objects=json.loads(run(listing))
    actual={p['name'][len(cfg['prefix']):]:p['properties']['contentLength'] for p in objects}
    if actual!={p['path']:p['size'] for p in manifest}:raise ValueError('Uploaded names/sizes differ')
    report=dict(passed=True,kind='real',checked_at=now(),revision=cfg['revision'],account=cfg['account'],
                container=cfg['container'],prefix=cfg['prefix'],files=manifest,total_bytes=sum(p['size'] for p in manifest))
    (out/'sam-transfer-report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'passed':True,'files':len(manifest),'total_bytes':report['total_bytes']}),flush=True)


if __name__=='__main__':main()
