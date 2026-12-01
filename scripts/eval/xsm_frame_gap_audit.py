"""Exercise the XSMDAS v1.2 frame-gap pass on synthetic timestamps only."""

import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from sara_engine.utils.project_paths import ensure_output_directory, workspace_path


SOURCE_SHA256 = "e1064600e2439e0e36d1989d9b9cc4180ddf6a56a90b3fc5433ec9d1c3c65141"
CASES = (
    ("continuous", [0, 1, 2, 3], [(-0.01, 3.99)]),
    ("interior gap", [0, 1, 5, 6], [(-0.01, 1.99), (4.99, 6.99)]),
    ("final gap", [0, 1, 2, 6], [(-0.01, 6.99)]),
    ("repeated time", [0, 1, 1, 2, 3], [(-0.01, 3.99)]),
)
PREFIX = """
#include <cstdio>
#include <vector>
using std::vector;
struct Frame { double time; };
struct gtiData { double tstart, tstop; };
int main() {
    vector<Frame> hkDataVec;
    double time;
    while (std::scanf("%lf", &time) == 1) hkDataVec.push_back({time});
    if (hkDataVec.empty()) return 1;
"""
SUFFIX = """
    for (auto interval : goodFrameGTI)
        std::printf("%.2f %.2f\\n", interval.tstart, interval.tstop);
}
"""


def main():
    source = sys.stdin.buffer.read(1024 * 1024)
    if hashlib.sha256(source).hexdigest() != SOURCE_SHA256:
        raise SystemExit("Expected the original XSMDAS v1.2 xsmgtigen.cpp on stdin.")
    # Lines 232–255 comprise the frame-gap pass before other GTI intersections.
    fragment = "\n".join(source.decode().splitlines()[231:255])
    with tempfile.TemporaryDirectory(dir=ensure_output_directory(workspace_path())) as work:
        binary = Path(work) / "frame-gaps"
        subprocess.run(
            ["c++", "-std=c++11", "-x", "c++", "-", "-o", binary],
            input=PREFIX + fragment + SUFFIX, text=True, check=True,
            env={**os.environ, "TMPDIR": work},
        )
        for name, times, expected in CASES:
            run = subprocess.run(
                [binary], input=" ".join(map(str, times)), text=True, capture_output=True, check=True,
            )
            intervals = [tuple(map(float, row.split())) for row in run.stdout.splitlines()]
            if intervals != expected:
                raise SystemExit(f"{name}: expected {expected}, observed {intervals}")
            print(f"{name}: {intervals}")


if __name__ == "__main__":
    main()
