"""
Tests for nanochat/report.py utilities.

python -m pytest tests/test_report.py -v
"""

import datetime
import os

from nanochat.report import (
    DummyReport,
    Report,
    estimate_cost,
    extract,
    extract_timestamp,
    slugify,
)


# --------------------------------------------------------------------------- #
# slugify
# --------------------------------------------------------------------------- #

class TestSlugify:

    def test_simple(self):
        assert slugify("Hello World") == "hello-world"

    def test_no_spaces(self):
        assert slugify("foobar") == "foobar"

    def test_multiple_spaces(self):
        assert slugify("Base Model Training") == "base-model-training"

    def test_already_lowercase(self):
        assert slugify("abc") == "abc"


# --------------------------------------------------------------------------- #
# extract
# --------------------------------------------------------------------------- #

class TestExtract:

    def test_single_key(self):
        section = "- CORE: 0.2585\n- something: else\n"
        result = extract(section, "CORE")
        assert result == {"CORE": "0.2585"}

    def test_multiple_keys(self):
        section = "- ARC-Easy: 0.80\n- ARC-Challenge: 0.50\n- MMLU: 0.60\n"
        result = extract(section, ["ARC-Easy", "MMLU"])
        assert result == {"ARC-Easy": "0.80", "MMLU": "0.60"}

    def test_key_not_found(self):
        section = "- CORE: 0.25\n"
        result = extract(section, "MISSING")
        assert result == {}

    def test_string_key_wrapped_in_list(self):
        section = "- CORE: 0.25\n"
        result = extract(section, "CORE")
        assert "CORE" in result


# --------------------------------------------------------------------------- #
# extract_timestamp
# --------------------------------------------------------------------------- #

class TestExtractTimestamp:

    def test_valid_timestamp(self):
        content = "Run started: 2025-01-15 10:30:00\nother stuff\n"
        ts = extract_timestamp(content, "Run started")
        assert ts == datetime.datetime(2025, 1, 15, 10, 30, 0)

    def test_timestamp_prefix(self):
        content = "timestamp: 2025-06-01 08:15:30\n"
        ts = extract_timestamp(content, "timestamp")
        assert ts == datetime.datetime(2025, 6, 1, 8, 15, 30)

    def test_no_match(self):
        content = "no timestamp here\n"
        ts = extract_timestamp(content, "Run started")
        assert ts is None

    def test_invalid_format(self):
        content = "timestamp: not-a-date\n"
        ts = extract_timestamp(content, "timestamp")
        assert ts is None


# --------------------------------------------------------------------------- #
# estimate_cost
# --------------------------------------------------------------------------- #

class TestEstimateCost:

    def test_no_gpu(self):
        result = estimate_cost({"available": False})
        assert result is None

    def test_h100_cost(self):
        gpu_info = {
            "available": True,
            "count": 8,
            "names": ["NVIDIA H100 80GB HBM3"],
        }
        result = estimate_cost(gpu_info, runtime_hours=2.0)
        assert result["hourly_rate"] == 3.00 * 8
        assert result["estimated_total"] == 3.00 * 8 * 2.0

    def test_a100_cost(self):
        gpu_info = {
            "available": True,
            "count": 4,
            "names": ["NVIDIA A100-SXM4-80GB"],
        }
        result = estimate_cost(gpu_info, runtime_hours=1.0)
        assert result["hourly_rate"] == 1.79 * 4
        assert result["estimated_total"] == 1.79 * 4 * 1.0

    def test_unknown_gpu_default_rate(self):
        gpu_info = {
            "available": True,
            "count": 2,
            "names": ["Unknown GPU"],
        }
        result = estimate_cost(gpu_info, runtime_hours=3.0)
        assert result["hourly_rate"] == 2.0 * 2
        assert result["estimated_total"] == 2.0 * 2 * 3.0

    def test_no_runtime(self):
        gpu_info = {
            "available": True,
            "count": 1,
            "names": ["NVIDIA H100 80GB HBM3"],
        }
        result = estimate_cost(gpu_info)
        assert result["estimated_total"] is None


# --------------------------------------------------------------------------- #
# Report class
# --------------------------------------------------------------------------- #

class TestReport:

    def test_log_creates_file(self, tmp_path):
        report = Report(str(tmp_path))
        path = report.log("Test Section", [{"key": "value"}])
        assert os.path.exists(path)
        with open(path) as f:
            content = f.read()
        assert "## Test Section" in content
        assert "key: value" in content

    def test_log_with_string_data(self, tmp_path):
        report = Report(str(tmp_path))
        path = report.log("Info", ["This is a raw string.\n"])
        with open(path) as f:
            content = f.read()
        assert "This is a raw string." in content

    def test_log_with_float(self, tmp_path):
        report = Report(str(tmp_path))
        path = report.log("Metrics", [{"loss": 0.123456}])
        with open(path) as f:
            content = f.read()
        assert "0.1235" in content  # 4 decimal places

    def test_log_with_large_int(self, tmp_path):
        report = Report(str(tmp_path))
        path = report.log("Stats", [{"tokens": 1000000}])
        with open(path) as f:
            content = f.read()
        assert "1,000,000" in content

    def test_log_skips_falsy_items(self, tmp_path):
        report = Report(str(tmp_path))
        path = report.log("Section", [None, {}, {"ok": 1}])
        with open(path) as f:
            content = f.read()
        assert "ok: 1" in content

    def test_log_slug_filename(self, tmp_path):
        report = Report(str(tmp_path))
        path = report.log("Base Model Training", [{"step": 100}])
        assert "base-model-training.md" in path

    def test_reset_removes_files(self, tmp_path):
        report = Report(str(tmp_path))
        # Create a section file
        report.log("Tokenizer Training", [{"vocab": 32000}])
        section_file = os.path.join(str(tmp_path), "tokenizer-training.md")
        assert os.path.exists(section_file)
        # Reset should remove it (and write header)
        report.reset()
        assert not os.path.exists(section_file)
        header_file = os.path.join(str(tmp_path), "header.md")
        assert os.path.exists(header_file)

    def test_generate_report(self, tmp_path):
        report = Report(str(tmp_path))
        # Create header
        header_path = os.path.join(str(tmp_path), "header.md")
        with open(header_path, "w") as f:
            f.write("# nanochat training report\n\n")
            f.write("Run started: 2025-01-01 00:00:00\n\n")
            f.write("### Bloat\n- Lines: 1000\n\n")
        # Create a section
        report.log("Base Model Evaluation", [{"CORE": 0.2585}])
        # Generate
        report_file = report.generate()
        assert os.path.exists(report_file)
        with open(report_file) as f:
            content = f.read()
        assert "## Summary" in content


# --------------------------------------------------------------------------- #
# DummyReport
# --------------------------------------------------------------------------- #

class TestDummyReport:

    def test_log_noop(self):
        d = DummyReport()
        d.log("section", [{"key": "val"}])

    def test_reset_noop(self):
        d = DummyReport()
        d.reset()
