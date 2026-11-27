from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from amygdala_mood.io import read_json, write_json


class Manifest:
    def __init__(self, path: str | Path, experiment_id: str):
        self.path = Path(path)
        if self.path.is_file():
            self.data = read_json(self.path)
        else:
            self.data = {"schema_version": 1, "experiment_id": experiment_id, "jobs": {}}

    def update(self, job_id: str, **fields: Any) -> None:
        record = self.data["jobs"].setdefault(job_id, {})
        record.update(fields)
        record["updated_at"] = datetime.now(timezone.utc).isoformat()
        write_json(self.path, self.data)

