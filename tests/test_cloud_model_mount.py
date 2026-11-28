"""Regressions for the model mount conflict seen before cloud service startup."""
import datetime
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import yaml


class ModelMountTests(unittest.TestCase):
    def test_submission_uses_configured_mount_instead_of_image_models_directory(self):
        from scripts.cloud import submission

        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            report=root/'occupancy.json'
            report.write_text(json.dumps(dict(vc='fixture',complete=True,inventory_complete=True,all_pages_read=True,
                checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),jobs_scanned=0,
                unique_jobs_scanned=0,all_nonterminal_jobs=[],jobs=[],unresolved=[])))
            image=root/'image.json'
            image.write_text(json.dumps(dict(image_digest='sha256:fixture',cpu_checks={'status':'passed'},
                deployment_id='fixture',image_reference='fixture.azurecr.io/repo:tag')))
            snapshot=root/'snapshot';snapshot.mkdir()
            (snapshot/'cloud.json').write_text(json.dumps(dict(deployment_id='fixture',resource_selection_confirmed=True,
                nodes=[{},{}],max_runtime_seconds=None,stop_policy='after_validation',
                model_mount_path='/fixture-assets',model_blob_prefix='users/fixture/models')))
            cfg={name:'fixture' for name in ['subscription','resource_group','vc_api_version','storage_account',
                'model_container','vc','priority','docker_username','docker_key_vault','data_container',
                'experiment_name','job_name','user_alias','run_command','ssh_public_key_path']}
            cfg.update(resource_selection_confirmed=True,gpu_count=8,user_vc_gpu_limit=16,node_count=2,gpus_per_node=4,
                occupancy_report=str(report),occupancy_max_age_seconds=300,image_manifest=str(image),cluster='NC_A100_v4',
                snapshot_path=str(snapshot),service_runtime_seconds=None,stop_policy='after_validation',
                submission_path=str(root/'prepared'),sla_tier='standard')
            config=root/'config.json';config.write_text(json.dumps(cfg))
            resource={'properties':{'policies':{'minimumGpusPerJobPolicy':{'status':'Enabled','gpus':4}},
                'managed':{'quotas':{'westus2':{'limits':[{'id':'NC_A100_v4','slaTier':'Standard','limit':132,'used':0}]}}}}}

            class Prepared(Exception):pass

            def external(command,**kwargs):
                if command[:3]==['az','resource','show']:
                    return SimpleNamespace(stdout=json.dumps(resource))
                if command[0]=='submitter-aml':
                    mount_path=command[command.index('--custom_storage_yml')+1]
                    mounts=yaml.safe_load(Path(mount_path).read_text())
                    by_name={item['io_name']:item for item in mounts}
                    self.assertEqual(by_name['models_blob']['mount_path_on_vm'],'/fixture-assets')
                    self.assertEqual(by_name['models_blob']['mode'],'ro_mount')
                    self.assertEqual(by_name['output']['mount_path_on_vm'],'/modelblob')
                    self.assertEqual(by_name['output']['mode'],'rw_mount')
                    raise Prepared
                self.fail('Unexpected external call; this regression must never create a cloud job')

            # The production entry point runs on Linux. Permit the Windows temp
            # directory only in this fixture, leaving the POSIX path guard real.
            fullmatch=submission.re.fullmatch
            def platform_path(pattern,value):
                if os.name=='nt' and pattern==r'[A-Za-z0-9_./-]+' and value==str((root/'prepared/code').resolve()):
                    return True
                return fullmatch(pattern,value)

            with patch.dict(os.environ,AZCOPY_AUTO_LOGIN_TYPE='AZCLI',AZURE_CONFIG_DIR=str(root)), \
                    patch.object(submission.sys,'argv',['submission.py','--config',str(config)]), \
                    patch.object(submission.subprocess,'run',external), \
                    patch.object(submission.re,'fullmatch',platform_path):
                with self.assertRaises(Prepared):submission.main()

    def test_qwen_and_worker_roots_follow_the_configured_blob_mount(self):
        from deployment.services import node
        cfg=dict(model_mount_path='/fixture-assets',model_blob_prefix='users/fixture/models',
            qwen=dict(port=18001,model_subdirectory='qwen-fixture',served_model_name='fixture',
                max_model_len=8192,max_num_seqs=2,gpu_memory_utilization=0.9,dtype='bfloat16',max_audios_per_request=1))
        command=node.qwen_command(cfg,{'python':'/envs/qwen/bin/python'})
        self.assertEqual(command[command.index('--model')+1],'/fixture-assets/users/fixture/models/qwen-fixture')
        self.assertEqual(node.model_root(cfg),'/fixture-assets/users/fixture/models')
        cfg['model_mount_path']='/other-assets'
        command=node.qwen_command(cfg,{'python':'/envs/qwen/bin/python'})
        self.assertEqual(command[command.index('--model')+1],'/other-assets/users/fixture/models/qwen-fixture')
        self.assertEqual(node.model_root(cfg),'/other-assets/users/fixture/models')


if __name__=='__main__':unittest.main()
