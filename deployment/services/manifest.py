"""Validate the single handoff contract, including cross-field readiness rules."""
import json
from pathlib import Path


def validate_manifest(manifest, *, require_verified=False, verify_evidence=False):
    import jsonschema
    schema = json.loads(Path(__file__).with_name('manifest_schema.json').read_text())
    try:
        jsonschema.Draft202012Validator(schema).validate(manifest)
    except jsonschema.ValidationError as exc:
        raise ValueError('Invalid deployment manifest: '+exc.message) from exc
    if require_verified and manifest['status'] != 'services_verified':
        raise ValueError('Cloud services have not been verified')
    if manifest['status'] == 'services_verified':
        nodes = [node['node_index'] for node in manifest['ssh']['nodes']]
        expected = {service['node_index'] for service in manifest['services'].values()}
        if len(nodes) != len(set(nodes)) or set(nodes) != expected:
            raise ValueError('SSH verification must cover every service node exactly once')
        if verify_evidence:
            for name, check in manifest['verification']['checks'].items():
                evidence = json.loads(Path(check['report_path']).read_text())
                if not evidence.get('passed') or evidence.get('kind') != 'real' or evidence.get('deployment_id') != manifest['deployment_id']:
                    raise ValueError('Missing or inconsistent real verification evidence: '+name)
    return manifest
