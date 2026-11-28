"""Prepare reviewed Azure YAML, then submit it exactly once through Azure CLI."""
from __future__ import annotations
import argparse
import datetime
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))


def check_capacity(report,vc,requested,limit):
    if (report.get('inventory_complete') is not True or report.get('all_pages_read') is not True
            or report.get('vc')!=vc):
        raise ValueError('Full current VC inventory is unknown; cannot submit')
    rows=report.get('all_nonterminal_jobs');unresolved=report.get('unresolved')
    if not isinstance(rows,list) or not isinstance(unresolved,list):
        raise ValueError('Current VC inventory evidence is missing')
    ids=[row.get('id') for row in rows]
    if (any(not isinstance(rid,str) or not rid for rid in ids) or len(set(ids))!=len(ids)
            or report.get('jobs_scanned')!=len(rows) or report.get('unique_jobs_scanned')!=len(rows)):
        raise ValueError('Current VC inventory is incomplete or contains duplicates')
    if any(item.get('reason')!='owner_unknown' for item in unresolved):
        raise ValueError('Unresolved inventory evidence cannot establish a GPU upper bound')
    unknown={item.get('id') for item in unresolved}
    if not unknown.issubset(ids):raise ValueError('An unattributed job is absent from the inventory')
    for row in rows:
        if row.get('vc_matches') is not True or type(row.get('self')) is not bool:
            raise ValueError('A job has unknown VC or ownership classification')
        if type(row.get('gpus')) is not int or row['gpus']<0:
            raise ValueError('Job GPU allocation is unknown')
        if (not row.get('creator_object_id') or row.get('creator_name_is_opaque')) and row['id'] not in unknown:
            raise ValueError('An unknown owner was not accounted for')
    # Charge every unattributed job to this user once, without claiming ownership.
    confirmed=sum(row['gpus'] for row in rows if row['self'] and row['id'] not in unknown)
    unknown_jobs=[{'id':row['id'],'gpus':row['gpus']} for row in rows if row['id'] in unknown]
    unknown_gpus=sum(row['gpus'] for row in unknown_jobs)
    maximum=confirmed+unknown_gpus+requested
    if maximum>limit:raise ValueError('Selected VC would exceed the user GPU limit under conservative accounting')
    return dict(basis='conservative_upper_bound' if unknown else 'confirmed_ownership',
                inventory_complete=True,ownership_complete=not unknown,confirmed_owned_gpus=confirmed,
                unknown_owner_jobs=unknown_jobs,unknown_owner_gpus=unknown_gpus,
                current_gpu_upper_bound=confirmed+unknown_gpus,requested_gpus=requested,
                maximum_after_request=maximum,user_gpu_limit=limit,user_limit_check_passed=True)


def check_cluster_policy(resource,cluster,sla,requested):
    properties=resource['properties']
    minimum=properties['policies'].get('minimumGpusPerJobPolicy',{})
    if minimum.get('status')=='Enabled' and requested<minimum['gpus']:
        raise ValueError('Requested GPUs are below the current VC minimum')
    # The shared capacity pool can be in a different region from the job.
    matches=[dict(item,quota_region=region) for region,quota in properties['managed']['quotas'].items()
             for item in quota['limits'] if item['id']==cluster and item.get('slaTier','').lower()==sla.lower()]
    if len(matches)!=1:raise ValueError('Current shared capacity is unknown or ambiguous')
    quota=matches[0]
    if any(not isinstance(quota.get(key),int) or quota[key]<0 for key in ('limit','used')):
        raise ValueError('Current shared capacity has no valid allocation count')
    if requested>quota['limit']:
        raise ValueError(f"Requested {requested} GPUs exceed the total shared {sla} quota {quota['limit']}")
    # Current availability determines whether the submission may need to queue.
    quota.update(observed_available_gpus=quota['limit']-quota['used'],
                 queue_may_be_required=quota['limit']-quota['used']<requested)
    return quota


def prepare_command(cfg,image,code,mount_path):
    image_registry,image_path=image['image_reference'].split('/',1)
    image_name,image_tag=image_path.rsplit(':',1)
    return ['submitter-aml','--vc',cfg['vc'],'--cluster',cfg['cluster'],'--gpu',str(cfg['gpu_count']),
        '--sla_tier',cfg['sla_tier'],'--priority',cfg['priority'],'--distributed','false','--force_use_ib','false',
        '--use_cluster_isolation','false','--submitter_workload','inference','--docker_registry',image_registry,
        '--docker_image_name',image_name,'--docker_tag',image_tag,'--docker_username',cfg['docker_username'],
        '--docker_key_vault',cfg['docker_key_vault'],'--data_container_name',cfg['data_container'],
        '--model_container_name',cfg['model_container'],'--aml_exp_name',cfg['experiment_name'],'--aml_job_name',cfg['job_name'],
        '--aml_job_name_prefix',cfg['user_alias'],'--local_code_dir',str(code),'--run_cmd',cfg['run_command'],
        '--extra_params','','--auto_add_model_log_args','false','--set_model_dir','false',
        '--ssh_public_key_path',cfg['ssh_public_key_path'],'--interactive','false','--custom_storage_yml',str(mount_path),'--prepare_only']


def finalize_yaml(value, *, node_count,region,image,digest,runtime):
    if value['resources']['instance_count']!=node_count or value['distribution']['process_count_per_instance']!=1:
        raise ValueError('Generated YAML does not match one process per assigned node')
    value['resources']['properties']['singularity']['location']=json.dumps([region])
    value['resources']['properties']['singularity']['interactive']=False
    value['services']['ssh_service']['nodes']='all'
    value['environment']['image']=image+'@'+digest
    if runtime is not None:value.setdefault('limits',{})['timeout']=runtime
    return value


def submitted_manifest(root, image_path, image, snapshot, cloud, job):
    services = {
        name: dict(ready=False, instance_id=None, node_index=index, gpus=gpus,
                   client_url=None, cloud_url=None, identity={}, report_path=None)
        for index, node in enumerate(cloud['nodes']) for name, gpus in node['services'].items()
    }
    services['deepseek'] = dict(ready=False, instance_id=None, node_index=cloud['deepseek']['node_index'],
                                gpus=[], client_url=None, cloud_url=None, identity={}, report_path=None)
    checks = {name: dict(passed=False, kind='not_run', report_path=None, request_ids=[])
              for name in [*services, 'ssh', 'artifacts', 'parallel', 'cancellation']}
    return dict(schema_version=1, protocol_version='audio-artifacts/1', deployment_id=cloud['deployment_id'],
                status='submitted', checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                client_config_path=str(root/'client-config.json'), connection_file=str(root/'connections.json'),
                image=dict(manifest_path=str(image_path), reference=image['image_reference'], digest=image['image_digest']),
                code=dict(snapshot_id=cloud['code_snapshot_id'], snapshot_path=str(snapshot)), job=job,
                services=services, ssh=dict(config_path=None, nodes=[], commands=dict(connect=[], status=[], disconnect=[])),
                verification=dict(passed=False, checks=checks, unverified=list(checks)))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',type=Path,required=True)
    args=parser.parse_args();cfg=json.loads(args.config.read_text())
    if os.environ.get('AZCOPY_AUTO_LOGIN_TYPE')!='AZCLI' or not os.environ.get('AZURE_CONFIG_DIR'):
        raise ValueError('Run the entire submission through azure-submitter azure_run.py --mode gpu')
    if not cfg['resource_selection_confirmed']:raise ValueError('VC, actual GPU count and runtime have not been confirmed')
    requested=cfg['gpu_count'];limit=cfg['user_vc_gpu_limit'];node_count=cfg['node_count']
    if requested!=node_count*cfg['gpus_per_node'] or requested<6:raise ValueError('Six work GPUs require the configured whole-node allocation')
    report=json.loads(Path(cfg['occupancy_report']).read_text())
    stamp=datetime.datetime.fromisoformat(report['checked_at'])
    if (datetime.datetime.now(datetime.timezone.utc)-stamp).total_seconds()>cfg['occupancy_max_age_seconds']:
        raise ValueError('VC occupancy report is stale; query all owned jobs again')
    capacity=check_capacity(report,cfg['vc'],requested,limit)
    image=json.loads(Path(cfg['image_manifest']).read_text())
    if not image.get('image_digest') or image.get('cpu_checks',{}).get('status')!='passed':
        raise ValueError('Image digest and successful build checks are required')
    if cfg['cluster']=='NDH100v5' and not image.get('target_gpu',{}).get('h100_validated'):
        raise ValueError('This image has no verified H100 architecture coverage')
    snapshot=Path(cfg['snapshot_path']).resolve()
    cloud=json.loads((snapshot/'cloud.json').read_text())
    if (not cloud['resource_selection_confirmed'] or len(cloud['nodes'])!=node_count
            or cloud['max_runtime_seconds']!=cfg['service_runtime_seconds'] or cloud['stop_policy']!=cfg['stop_policy']):
        raise ValueError('Fixed cloud configuration differs from the selected resources')
    if image['deployment_id']!=cloud['deployment_id']:raise ValueError('Image and code deployment IDs differ')
    root=Path(cfg['submission_path']).resolve();root.mkdir(parents=True,exist_ok=False)
    capacity.update(occupancy_report=str(Path(cfg['occupancy_report']).resolve()),source_checked_at=report['checked_at'])
    (root/'user-capacity-check.json').write_text(json.dumps(capacity,indent=2)+'\n')
    resource_id=('/subscriptions/'+cfg['subscription']+'/resourceGroups/'+cfg['resource_group']
                 +'/providers/Microsoft.MachineLearningServices/virtualClusters/'+cfg['vc'])
    current=subprocess.run(['az','resource','show','--ids',resource_id,'--api-version',cfg['vc_api_version'],
                            '--output','json'],capture_output=True,text=True,check=True,timeout=90)
    resource=json.loads(current.stdout)
    (root/'cluster-policy.json').write_text(json.dumps(dict(
        checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),resource=resource),indent=2)+'\n')
    quota=check_cluster_policy(resource,cfg['cluster'],cfg['sla_tier'],requested)
    (root/'cluster-capacity-check.json').write_text(json.dumps(quota,indent=2)+'\n')
    code=root/'code';shutil.copytree(snapshot,code)
    if not re.fullmatch(r'[A-Za-z0-9_./-]+',str(code)):raise ValueError('Unsupported Submitter code path')
    import yaml
    mounts=[{'account':cfg['storage_account'],'container_to_mount':cfg['model_container'],
             'io_type':kind,'io_name':name,'mount_path_on_vm':path,'mode':mode,'type':'uri_folder'}
            for kind,name,path,mode in [('inputs','models_blob',cloud['model_mount_path'],'ro_mount'),('outputs','output','/modelblob','rw_mount')]]
    mount_path=root/'mounts.yaml';mount_path.write_text(yaml.safe_dump(mounts))
    command=prepare_command(cfg,image,code,mount_path)
    with (root/'prepare.log').open('xb') as log:subprocess.run(command,cwd=code,stdout=log,stderr=subprocess.STDOUT,check=True)
    generated=code/'tmp_cfg_aml.yaml'
    value=finalize_yaml(yaml.safe_load(generated.read_text()),node_count=node_count,region=cfg['region'],
                        image=image['image_reference'],digest=image['image_digest'],runtime=cfg['job_timeout_seconds'])
    final=root/'submitted.yaml';final.write_text(yaml.safe_dump(value,sort_keys=False))
    # The installed Submitter retries failed creates. This explicit CLI call never does.
    command=['az','ml','job','create','--file',str(final),'--subscription',cfg['subscription'],
             '--resource-group',cfg['resource_group'],'--workspace-name',cfg['workspace'],'--output','json']
    with (root/'submit.json').open('xb') as out,(root/'submit.stderr').open('xb') as err:
        result=subprocess.run(command,cwd=code,stdout=out,stderr=err)
    (root/'submit.exit').write_text(str(result.returncode)+'\n')
    if result.returncode:raise RuntimeError('Azure submit failed or acknowledgement is unknown; inspect the saved job name before any new action')
    job=json.loads((root/'submit.json').read_text());job_id=job['name']
    portal='https://ml.azure.com/runs/'+job_id+'?wsid=/subscriptions/'+cfg['subscription']+'/resourcegroups/'+cfg['resource_group']+'/workspaces/'+cfg['workspace']
    handle={'id':job_id,'portal_url':portal,'vc':cfg['vc'],'workspace':cfg['workspace'],'region':cfg['region'],
            'allocated_gpus':requested,'sla_tier':cfg['sla_tier'],'submission_path':str(root)}
    (root/'job-handle.json').write_text(json.dumps(handle,indent=2)+'\n')
    manifest_path=root/'deployment-manifest.json'
    manifest=submitted_manifest(root, Path(cfg['image_manifest']).resolve(), image, snapshot, cloud, handle)
    from speech_agent.models.lifecycle import private_json
    private_json(manifest_path,manifest)
    print(json.dumps(handle,indent=2))


if __name__=='__main__':main()
