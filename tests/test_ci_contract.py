from configparser import ConfigParser
from pathlib import Path

import pytest
import yaml

from scripts.ci.check_junit import check_report, main

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("tag", ["skipped", "failure", "error"])
def test_ci_rejects_nonpassing_cases_even_without_aggregate_counters(tmp_path, tag):
    report = tmp_path / "report.xml"
    report.write_text(f'<testsuite><testcase name="critical"><{tag}/></testcase></testsuite>')
    with pytest.raises(ValueError, match="critical"):
        check_report(report)


def test_ci_counts_nested_junit_cases_once(tmp_path):
    report = tmp_path / "report.xml"
    report.write_text(
        '<testsuites tests="2"><testsuite tests="2">'
        '<testcase name="one"/><testcase name="two"/></testsuite></testsuites>'
    )
    assert check_report(report) == 2
    assert main([str(report)]) == 0


@pytest.mark.parametrize("content", ["<testsuites/>", "<not-junit/>", "broken xml"])
def test_ci_cli_fails_on_empty_or_malformed_report(tmp_path, content):
    report = tmp_path / "report.xml"
    report.write_text(content)
    with pytest.raises(SystemExit) as exc:
        main([str(report)])
    assert exc.value.code == 1


def test_ci_cli_fails_when_pytest_report_is_missing(tmp_path):
    with pytest.raises(SystemExit) as exc:
        main([str(tmp_path / "absent.xml")])
    assert exc.value.code == 1


def test_ci_selection_is_explicit_and_all_modules_exist():
    config = ConfigParser()
    config.read(ROOT / "pytest-ci.ini")
    paths = config["pytest"]["testpaths"].split()
    assert paths
    assert len(set(paths)) == len(paths)
    assert all((ROOT / path).is_file() for path in paths)
    assert "tests/test_public_runner_wiring.py" in paths
    assert "tests/test_trainer_distributed_records.py" in paths


def test_workflow_is_cpu_only_read_only_and_retains_evidence():
    # BaseLoader preserves GitHub's YAML 1.2 `on` key instead of YAML 1.1 booleans.
    workflow = yaml.load((ROOT / ".github/workflows/ci.yml").read_text(), Loader=yaml.BaseLoader)
    assert set(workflow["on"]) == {"push", "pull_request", "workflow_dispatch"}
    assert workflow["permissions"] == {"contents": "read"}
    job = workflow["jobs"]["cpu-contracts"]
    assert job["env"]["CUDA_VISIBLE_DEVICES"] == ""
    assert int(job["timeout-minutes"]) <= 20
    for step in job["steps"]:
        if "uses" in step:
            revision = step["uses"].split("@", 1)[1]
            assert len(revision) == 40
            int(revision, 16)
    artifacts = job["steps"][-1]
    assert artifacts["if"] == "always()"
    assert "output/ci/junit.xml" in artifacts["with"]["path"]
