"""Package real metrics and image tiles into a self-contained HTML report."""

import json
from pathlib import Path


def write_report(result: dict, output: Path) -> None:
    template = Path(__file__).with_name("report_template.html").read_text(encoding="utf-8")
    data = json.dumps(result, ensure_ascii=True, separators=(",", ":")).replace("<", "\\u003c")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(template.replace("__PATCH_ATLAS_RESULTS__", data), encoding="utf-8")
