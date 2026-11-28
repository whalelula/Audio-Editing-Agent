"""Explicit recovery: query the existing request; never replay inference."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from speech_agent.configuration.loader import load_config
from speech_agent.models.artifact_client import ArtifactClient

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True)
    parser.add_argument('--engine',required=True);parser.add_argument('--receipt',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(ArtifactClient(load_config(args.config),args.engine).resume(args.receipt),ensure_ascii=False,indent=2))
