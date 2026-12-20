"""Save validation report with UTF-8 encoding."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Run the full fast validation and capture output
import io
import contextlib

buf = io.StringIO()
# Monkey-patch emit to write to buf
import scripts.scientific_validation_fast as v
# Lines were already collected in v.lines during import (script ran on import)
report_path = Path("docs/validation_report.md")
report_path.parent.mkdir(exist_ok=True)
report_path.write_text("\n".join(v.lines), encoding="utf-8")
print(f"Saved {len(v.lines)} lines -> {report_path}")
print(f"Size: {report_path.stat().st_size:,} bytes")
