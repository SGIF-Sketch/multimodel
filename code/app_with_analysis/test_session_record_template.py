"""Smoke-test the browser-side remote session recording UI wiring."""

from __future__ import annotations

from pathlib import Path


APP_DIR = Path(__file__).resolve().parent
TEMPLATE = APP_DIR / "templates" / "index.html"


REQUIRED_SNIPPETS = [
    "id=\"sessionRecordStatus\"",
    "id=\"sessionRecordToggleBtn\"",
    "id=\"sessionExportCsvBtn\"",
    "id=\"sessionExportJsonBtn\"",
    "function buildSessionSummary()",
    "function recordSceneResult(data)",
    "function exportSessionCsv()",
    "function exportSessionJson()",
    "recordSceneResult(data);",
    "'scene_id', 'scene_name', 'model_version', 'model_variant'",
    "'modalities', 'contributions', 'factors'",
]


def main() -> None:
    source = TEMPLATE.read_text(encoding="utf-8")
    missing = [snippet for snippet in REQUIRED_SNIPPETS if snippet not in source]
    assert not missing, f"missing session recorder snippets: {missing}"
    assert source.index("function recordSceneResult(data)") < source.index("socket.on('scene_result'")
    print("session record template checks passed")


if __name__ == "__main__":
    main()
