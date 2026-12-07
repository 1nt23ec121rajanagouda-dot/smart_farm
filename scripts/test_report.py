"""Render the actual JUnit assertions and browser evidence as a readable report."""

import ast, json, re
from pathlib import Path
from xml.etree import ElementTree as ET

root = Path(__file__).resolve().parents[1]
docs = root / "docs"
suite = ET.parse(docs / "test-results.xml").getroot().find("testsuite")
defs = {
    n.name: ast.get_docstring(n)
    for n in ast.parse((root / "tests/test_system.py").read_text()).body
    if isinstance(n, ast.FunctionDef)
}
details = {
    "TS16": "First ingestion returns 201 and replay returns 409.",
    "TS17": "Missing GPS fix clears coordinates; no GeoJSON point is created.",
    "TS19": "Five generated records increase totals by five; the field filter returns those five.",
    "TS20": "CSV parses to 64 records; reports match database counts and GeoJSON contains points.",
    "TS21": "Automatic timer adds records, then count remains stable after stop.",
    "TS22": "Unconfirmed reset fails; confirmed reset clears simulation and retains a live record.",
    "TS23": "A locally exported Joblib bundle imports as a fourth registered model.",
    "TS24": "Rollback restores 0.50 and preserves the original recorded threshold version.",
    "TS25": "An 18-value model matrix and live qualification of a simulated model are rejected.",
    "TS26": "Equal reference vectors return 422; missing calibration ID returns 404.",
    "TS27": "Unknown records, invalid GPS/time, saturation and missing bands return appropriate errors.",
    "TS28": "Reject invalid CSV, train three models, predict 90 records, retain missing 940 nm and reserve separate learning plants.",
    "TS29": "Disconnected UI reports backend unavailable without an application exception.",
    "TS30": "Store 100/100 batch records, generate one more, retrieve predictions and synchronized aggregate totals.",
    "TS06": "Physically drive the L298N and observe motor response.",
    "test_fault_injection": "Missing or invalid channels reject each record; connection loss drops transmissions.",
    "test_periodic_learning": "Scheduled batch processes verified labels through the independent validation gate.",
    "test_resampling_and_missing": "Band-average nearby wavelengths and reject a missing source value.",
    "test_concurrent_duplicate": "Two concurrent identical submissions yield one 201 and one 409.",
    "test_filter_pagination": "Successive pages have distinct IDs and out-of-scope filters return empty lists.",
    "test_migration_preserves_records": "Snapshot version 1 database, add sensor_id, and retain all 64 samples.",
    "test_offline_swagger": "Serve Swagger page and JavaScript from the local API.",
}
lines = [
    "# Executed verification report",
    "",
    f"Pytest started {suite.get('timestamp')}. Linux, Python 3.12, pinned dependency environment. Total suite time **{suite.get('time')} s**.",
    "",
    f"**{int(suite.get('tests')) - sum(int(suite.get(k)) for k in ('failures', 'errors', 'skipped'))} passed · {suite.get('failures')} failed · {suite.get('errors')} errors · {suite.get('skipped')} skipped.**",
    "",
    "| Test | Expected behavior / assertion | Actual observation | Duration (s) | Status |",
    "|---|---|---|---:|---|",
]
for case in suite.findall("testcase"):
    name = case.get("name")
    match = re.match(r"test_(TS\d+)", name)
    code = match.group(1) if match else name
    expected = defs.get(name) or details.get(code, name)
    issue = next(
        (
            case.find(tag)
            for tag in ("failure", "error", "skipped")
            if case.find(tag) is not None
        ),
        None,
    )
    actual = (
        (issue.get("message") or issue.tag)
        if issue is not None
        else "Assertions satisfied"
    )
    status = issue.tag.upper() if issue is not None else "PASS"
    props = case.findall("properties/property")
    if props:
        actual += ". " + ", ".join(p.get("name") + "=" + p.get("value") for p in props)
    lines.append(
        f"| {code} | {expected} | {actual.replace('|', '/')} | {case.get('time')} | {status} |"
    )
lines += [
    "",
    "The raw per-case records and any error details are in [test-results.xml](test-results.xml). The test-client dependency emits a deprecation warning about its HTTP adapter. TS4, TS5 and TS7 cover software contracts. Physical ESP32, GPS, AS7265x, power and motion tests remain pending.",
    "",
    "## Browser checks",
    "",
    "Chromium exercised a running Streamlit frontend and FastAPI backend on a disposable database.",
    "",
    "| Interaction | Observed outcome |",
    "|---|---|",
]
for r in json.loads((docs / "browser-results.json").read_text()):
    lines.append(f"| {r['check']} | {r['observed']} |")
b = json.loads((docs / "benchmark.json").read_text())
lines += [
    "",
    "## Local HTTP benchmark",
    "",
    f"Stored {b['stored']}/{b['requests']} single-sample requests. End-to-end latency was {b['median_http_ms']:.2f} ms median, {b['p95_http_ms']:.2f} ms p95 and {b['maximum_http_ms']:.2f} ms maximum on this host. Identical-input score range was {b['software_repeat_score_range']:.1f} across {b['repeats']} repetitions.",
    "",
    "The separate threshold experiment used 200 optimization and 200 validation plants. The complete before/after metrics and confusion matrices are in [benchmark.json](benchmark.json). Run scripts/benchmark.py to repeat with a fresh isolated database.",
    "",
    "## Reproduction",
    "",
    "Run the pytest command in README.md from the project root. The isolated test fixture creates a fresh store per API scenario. scripts/browser_check.py documents browser prerequisites. After capturing evidence, run python scripts/test_report.py to rebuild this report.",
]
(docs / "TEST_REPORT.md").write_text("\n".join(lines) + "\n")
