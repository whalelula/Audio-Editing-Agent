import copy
import datetime
import json

import pytest


def occupancy_report(owned=(), unknown=(4,), other=(32,)):
    rows=[]
    for group,values in [('owned',owned),('unknown',unknown),('other',other)]:
        rows.extend(dict(id=f'{group}-{i}',gpus=gpus,self=group=='owned',vc_matches=True,
                         creator_object_id='fixture-'+group,creator_name_is_opaque=group=='unknown')
                    for i,gpus in enumerate(values))
    return dict(vc='fixture',complete=not unknown,inventory_complete=True,all_pages_read=True,
                checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                jobs_scanned=len(rows),unique_jobs_scanned=len(rows),all_nonterminal_jobs=rows,
                jobs=[row for row in rows if row['self']],
                unresolved=[{'id':row['id'],'reason':'owner_unknown'} for row in rows if row['creator_name_is_opaque']])


def test_generated_yaml_requires_two_nodes_one_process_each_and_all_ssh():
    from scripts.cloud.submission import finalize_yaml
    source={'resources':{'instance_count':2,'properties':{'singularity':{}}},
            'distribution':{'process_count_per_instance':1},'services':{'ssh_service':{'type':'ssh'}},
            'environment':{'image':'fixture:tag'}}
    result=finalize_yaml(source,node_count=2,region='eastus',image='fixture:tag',digest='sha256:fixture',runtime=3600)
    assert result['services']['ssh_service']['nodes']=='all'
    assert result['resources']['properties']['singularity']['location']=='["eastus"]'
    assert result['resources']['properties']['singularity']['interactive'] is False
    assert result['limits']['timeout']==3600
    source['distribution']['process_count_per_instance']=4
    with pytest.raises(ValueError):finalize_yaml(source,node_count=2,region='eastus',image='fixture:tag',digest='sha256:fixture',runtime=3600)


def test_unknown_or_incomplete_occupancy_cannot_pass():
    from scripts.cloud.submission import check_capacity
    with pytest.raises(ValueError):check_capacity({'complete':False,'jobs':[]},'fixture',8,16)
    with pytest.raises(ValueError):check_capacity(occupancy_report(owned=(12,),unknown=()),'fixture',8,16)
    check_capacity(occupancy_report(owned=(4,),unknown=()),'fixture',8,16)


def test_complete_inventory_bounds_unknown_ownership_without_claiming_it_known():
    from scripts.cloud.submission import check_capacity
    report=occupancy_report();before=copy.deepcopy(report)
    decision=check_capacity(report,'fixture',8,16)
    assert decision['confirmed_owned_gpus']==0
    assert decision['unknown_owner_gpus']==4
    assert decision['current_gpu_upper_bound']==4
    assert decision['maximum_after_request']==12
    assert decision['ownership_complete'] is False
    assert decision['unknown_owner_jobs']==[{'id':'unknown-0','gpus':4}]
    assert report==before and report['complete'] is False


def test_capacity_counts_every_unknown_job_and_deduplicates_self_overlap():
    from scripts.cloud.submission import check_capacity
    report=occupancy_report(owned=(4,),unknown=(2,2))
    report['all_nonterminal_jobs'][1]['self']=True
    decision=check_capacity(report,'fixture',8,16)
    assert decision['confirmed_owned_gpus']==4
    assert decision['unknown_owner_gpus']==4
    assert decision['maximum_after_request']==16
    report['all_nonterminal_jobs'][2]['gpus']=3
    with pytest.raises(ValueError,match='limit'):check_capacity(report,'fixture',8,16)


@pytest.mark.parametrize('failure',[
    'incomplete_inventory','unfinished_pages','wrong_vc','missing_rows','duplicate_rows',
    'unknown_gpu_count','unmatched_vc','unaccounted_owner','missing_owner_row','other_unresolved'])
def test_unknown_owner_bound_requires_complete_evidence(failure):
    from scripts.cloud.submission import check_capacity
    report=occupancy_report()
    if failure=='incomplete_inventory':report['inventory_complete']=False
    elif failure=='unfinished_pages':report['all_pages_read']=False
    elif failure=='wrong_vc':report['vc']='another-vc'
    elif failure=='missing_rows':report['all_nonterminal_jobs'].pop()
    elif failure=='duplicate_rows':report['all_nonterminal_jobs'][1]['id']='unknown-0'
    elif failure=='unknown_gpu_count':report['all_nonterminal_jobs'][0]['gpus']=None
    elif failure=='unmatched_vc':report['all_nonterminal_jobs'][0]['vc_matches']=False
    elif failure=='unaccounted_owner':report['unresolved']=[]
    elif failure=='missing_owner_row':report['unresolved'][0]['id']='absent'
    elif failure=='other_unresolved':report['unresolved'].append({'reason':'partial_search_coverage'})
    with pytest.raises(ValueError):check_capacity(report,'fixture',8,16)


def test_capacity_proof_does_not_bypass_required_image_checks(tmp_path,monkeypatch):
    from scripts.cloud import submission
    report=tmp_path/'occupancy.json';report.write_text(json.dumps(occupancy_report()))
    image=tmp_path/'image.json';image.write_text(json.dumps({'image_digest':None,'cpu_checks':{'status':'not_run'}}))
    config=tmp_path/'config.json'
    config.write_text(json.dumps(dict(resource_selection_confirmed=True,gpu_count=8,user_vc_gpu_limit=16,
        node_count=2,gpus_per_node=4,vc='fixture',occupancy_report=str(report),occupancy_max_age_seconds=300,
        image_manifest=str(image))))
    monkeypatch.setenv('AZCOPY_AUTO_LOGIN_TYPE','AZCLI');monkeypatch.setenv('AZURE_CONFIG_DIR',str(tmp_path))
    monkeypatch.setattr(submission.sys,'argv',['submission.py','--config',str(config)])
    monkeypatch.setattr(submission.subprocess,'run',lambda *a,**k: pytest.fail('No cloud call is allowed before image verification'))
    with pytest.raises(ValueError,match='Image digest'):submission.main()


def test_prepare_arguments_parse_and_do_not_enable_interactive(tmp_path):
    import argparse
    from scripts.cloud.submission import prepare_command
    cfg={name:'fixture' for name in ['vc','cluster','sla_tier','priority','docker_username','docker_key_vault',
        'data_container','model_container','experiment_name','job_name','user_alias','run_command','ssh_public_key_path']}
    cfg['gpu_count']=8
    command=prepare_command(cfg,{'image_reference':'fixture.azurecr.io/repo:tag'},tmp_path/'code',tmp_path/'mounts.yaml')
    parser=argparse.ArgumentParser()
    parser.add_argument('--model_dir_argument',default='--model_dir')
    parser.add_argument('--log_dir_argument',default='--log_dir')
    parser.add_argument('--interactive')
    parsed,_=parser.parse_known_args(command[1:])
    assert parsed.model_dir_argument=='--model_dir' and parsed.log_dir_argument=='--log_dir'
    assert parsed.interactive=='false'


def test_shared_premium_capacity_is_checked_without_switching_sla():
    from scripts.cloud.submission import check_cluster_policy
    resource={'properties':{'policies':{'minimumGpusPerJobPolicy':{'status':'Enabled','gpus':4}},
         'managed':{'quotas':{'westus2':{'limits':[{'id':'NC_A100_v4','slaTier':'Premium','limit':132,'used':126}]}}}}}
    before=copy.deepcopy(resource)
    quota=check_cluster_policy(resource,'NC_A100_v4','premium',8)
    assert quota['observed_available_gpus']==6
    assert quota['queue_may_be_required'] is True
    assert quota['slaTier']=='Premium' and resource==before
    resource['properties']['managed']['quotas']['westus2']['limits'][0]['used']=124
    quota=check_cluster_policy(resource,'NC_A100_v4','premium',8)
    assert quota['observed_available_gpus']==8
    assert quota['queue_may_be_required'] is False


def test_request_must_fit_total_shared_quota_even_when_queueing_is_possible():
    from scripts.cloud.submission import check_cluster_policy
    resource={'properties':{'policies':{'minimumGpusPerJobPolicy':{'status':'Enabled','gpus':4}},
         'managed':{'quotas':{'westus2':{'limits':[{'id':'NC_A100_v4','slaTier':'Premium','limit':4,'used':0}]}}}}}
    with pytest.raises(ValueError,match='total'):check_cluster_policy(resource,'NC_A100_v4','premium',8)
    with pytest.raises(ValueError,match='minimum'):check_cluster_policy(resource,'NC_A100_v4','premium',2)
