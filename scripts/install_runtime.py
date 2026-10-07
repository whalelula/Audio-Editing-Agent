"""Install the selected base runtime and models."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from speech_agent.installation.executor import main

if __name__ == '__main__':
    main()
