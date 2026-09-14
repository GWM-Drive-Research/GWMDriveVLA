"""Require a nonempty JUnit report with no skipped, failed, or errored cases."""

import argparse
from pathlib import Path
import xml.etree.ElementTree as ET


def check_report(path):
    root = ET.parse(path).getroot()
    if root.tag not in {"testsuites", "testsuite"}:
        raise ValueError(f"Not a JUnit report: {root.tag}")
    cases = list(root.iter("testcase"))
    if not cases:
        raise ValueError("CPU contracts collected zero test cases")
    rejected = [
        f"{case.get('classname', '')}::{case.get('name', '')}"
        for case in cases
        if any(case.find(tag) is not None for tag in ("skipped", "failure", "error"))
    ]
    if rejected:
        raise ValueError(
            f"CPU contracts contain {len(rejected)} skipped/failed/errored cases: "
            + ", ".join(rejected[:10])
        )
    return len(cases)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args(argv)
    try:
        count = check_report(args.report)
    except (OSError, ET.ParseError, ValueError) as exc:
        parser.exit(1, f"CPU contract report rejected: {exc}\n")
    print(f"CPU contracts: {count} passed; zero skipped/failed/errored cases")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
