"""One bounded Azure discovery query per node; run through azure_run.py."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def expand_proxy_endpoint(endpoint, node_index):
    from scripts.cloud.azure_proxy import proxy_url
    value = endpoint.replace('<nodeIndex>', str(node_index))
    if '<' in value or '>' in value:
        raise ValueError('Unexpanded Azure SSH proxy placeholder')
    proxy_url(value)
    return value


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--deployment-manifest',type=Path,required=True)
    parser.add_argument('--cloud-config',type=Path,required=True);parser.add_argument('--connection-options',type=Path,required=True)
    parser.add_argument('--subscription',required=True);parser.add_argument('--resource-group',required=True)
    args=parser.parse_args()
    if os.environ.get('AZCOPY_AUTO_LOGIN_TYPE')!='AZCLI':raise ValueError('Use azure_run.py --mode gpu')
    manifest=json.loads(args.deployment_manifest.read_text());cloud=json.loads(args.cloud_config.read_text())
    options=json.loads(args.connection_options.read_text());job=manifest['job']
    if not job['id']:raise ValueError('There is no submitted deployment')
    nodes=[];discovery=[]
    for index,layout in enumerate(cloud['nodes']):
        command=['az','ml','job','show-services','--name',job['id'],'--node-index',str(index),
                 '--subscription',args.subscription,'--resource-group',args.resource_group,
                 '--workspace-name',job['workspace'],'--output','json']
        result=subprocess.run(command,check=True,capture_output=True,text=True,timeout=90)
        services=json.loads(result.stdout)
        selected=[service for service in services.values() if str(service.get('type','')).lower()=='ssh' and str(service.get('status','')).lower()=='running']
        if len(selected)!=1:raise ValueError(f'Node {index} has no unique running SSH service')
        endpoint=expand_proxy_endpoint(selected[0]['properties']['ProxyEndpoint'],index)
        names=list(layout['services'])
        if cloud['deepseek']['node_index']==index:names.append('deepseek')
        ports=options['remote_ports']
        nodes.append({'node_index':index,'host':urlsplit(endpoint).hostname,'port':22,'user':'azureuser',
            'proxy_endpoint':endpoint,'state_path':str(Path(cloud['persistent_root'])/'logs'/('node-'+str(index))/'node.json'),
            'forwards':[{'service':name,'local_port':options['local_ports'][name],'remote_port':ports[name]} for name in names]})
        discovery.append({'node_index':index,'ssh_service':selected[0]})
    root=args.deployment_manifest.parent;path=root/'ssh-config.json'
    config={**options,'deployment_id':manifest['deployment_id'],'code_snapshot_id':cloud['code_snapshot_id'],'client_root':str(root),'config_path':str(path),
            'manifest_path':str(args.deployment_manifest.resolve()),'persistent_root':cloud['persistent_root'],
            'qwen_model':cloud['qwen']['served_model_name'],'deepseek_model':cloud['deepseek']['model'],'nodes':nodes}
    # Configuration is nonsecret; actual HTTP credentials are retrieved separately over SSH.
    path.write_text(json.dumps(config,indent=2)+'\n')
    (root/'ssh-discovery.json').write_text(json.dumps(discovery,indent=2)+'\n')
    print(json.dumps({'ssh_config_path':str(path),'nodes':len(nodes)}))


if __name__=='__main__':main()
