"""Resolve ./run's interpreter using only the Conda base standard library."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from speech_agent.configuration.loader import load_config


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--config', type=Path)
    args, _ = parser.parse_known_args()
    try:
        config = load_config(args.config)
        # Keep the installed prefix spelling: bin/python may itself be a symlink.
        prefix = Path(config['_installation']['main_python']).parent.parent
        if not (prefix / 'conda-meta').is_dir() or not (prefix / 'bin/python').is_file():
            raise ValueError('Installed main environment is missing; run scripts/setup_env.sh')
        print(prefix)
        return 0
    except (ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
