"""Apply the unchanged reliability rule to prespecified larger-gap tasks."""

import json
from pathlib import Path
import sys

import run_reliability as job


if __name__ == "__main__":
    protocol_path = Path(__file__).resolve().with_name("reliability_enriched_protocol.json")
    job.study.PROTOCOL_PATH = protocol_path
    job.study.PROTOCOL = json.loads(protocol_path.read_text(encoding="utf-8"))
    job.FROZEN = json.loads(Path(sys.argv[sys.argv.index("--rule") + 1]).read_text(encoding="utf-8"))
    if job.FROZEN.get("hypothesis_number") != 4 or job.FROZEN.get("condition_id") != "reliable_164":
        raise ValueError("Expected the unchanged reliable_164 rule")
    job.study.evaluate_episode = job.evaluate_with_precheck
    job.study.main()
