# AI USE DISCLAIMER - Generated with Claude Opus 5.5 (Claude Code)
"""Tests for mobile.parse_report. No models needed: the report text is a saved checker run."""

import json

import onnx
import pytest

from samphone import results
from samphone.compress import mobile
from samphone.compress.mobile import EPS, parse_report

# Trimmed from the real report on models/l0_encoder.fp32_static.onnx (ORT 1.32, 2026-11-24).
FP32_REPORT = """\
INFO:  Checking models/l0_encoder.fp32_static.onnx for usability with ORT Mobile.
INFO:  Checking NNAPI
INFO:  2 partitions with a total of 433/436 nodes can be handled by the NNAPI EP.
INFO:  \tPartition sizes: [373, 60]
INFO:  Unsupported nodes due to operator=0
INFO:  Unsupported nodes due to input having a dynamic shape=3
INFO:  Model should perform well with NNAPI as is: MAYBE
INFO:  ================
INFO:  Checking CoreML NeuralNetwork
INFO:  4 partitions with a total of 431/436 nodes can be handled by the CoreML NeuralNetwork EP.
INFO:  \tPartition sizes: [373, 51, 2, 5]
INFO:  Unsupported nodes due to operator=2
INFO:  \tUnsupported ops: ai.onnx:ReduceMean
INFO:  Model should perform well with CoreML NeuralNetwork as is: NO
INFO:  ================
INFO:  Checking CoreML MLProgram
INFO:  6 partitions with a total of 429/436 nodes can be handled by the CoreML MLProgram EP.
INFO:  \tPartition sizes: [211, 43, 42, 42, 32, 59]
INFO:  Unsupported nodes due to operator=4
INFO:  \tUnsupported ops: ai.onnx:Pad
INFO:  Model should perform well with CoreML MLProgram as is: NO
INFO:  ================
"""


def test_parses_every_ep():
    r = parse_report(FP32_REPORT)
    assert list(r) == list(EPS)
    assert r["NNAPI"] == {
        "partitions": 2,
        "nodes_supported": 433,
        "nodes_total": 436,
        "frac_nodes_supported": pytest.approx(433 / 436),
    }
    assert r["CoreML NeuralNetwork"]["partitions"] == 4
    assert r["CoreML MLProgram"]["nodes_supported"] == 429


def test_blocks_dont_leak_into_each_other():
    # "CoreML MLProgram" must read its own line, not the NeuralNetwork block's.
    r = parse_report(FP32_REPORT)
    assert [r[ep]["partitions"] for ep in EPS] == [2, 4, 6]


def test_single_partition_is_singular():
    text = FP32_REPORT.replace(
        "2 partitions with a total of 433/436", "1 partition with a total of 436/436"
    )
    r = parse_report(text)
    assert r["NNAPI"]["partitions"] == 1
    assert r["NNAPI"]["frac_nodes_supported"] == 1.0


def test_missing_partitions_line_fails_loudly():
    text = FP32_REPORT.replace(
        "2 partitions with a total of 433/436 nodes can be handled by the NNAPI EP.",
        "NNAPI cannot handle this model.",
    )
    with pytest.raises(ValueError, match="NNAPI"):
        parse_report(text)


def test_record_logs_a_mobile_row(tmp_path, monkeypatch):
    # No checker run and no write to the real results.csv: fake the report, redirect the file.
    # A real (one-node) ONNX file: record() measures its size with model_stats.file_size_mb.
    model = tmp_path / "l0_encoder.fp16.onnx"
    io = [
        onnx.helper.make_tensor_value_info(n, onnx.TensorProto.FLOAT, [1]) for n in "xy"
    ]
    node = onnx.helper.make_node("Identity", ["x"], ["y"])
    onnx.save(
        onnx.helper.make_model(onnx.helper.make_graph([node], "g", io[:1], io[1:])),
        model,
    )
    csv_path = tmp_path / "results.csv"
    real_append = results.append_row
    monkeypatch.setattr(mobile, "check_usability", lambda m: FP32_REPORT)
    monkeypatch.setattr(
        results, "append_row", lambda *a, **k: real_append(*a, path=csv_path, **k)
    )

    summary = mobile.record("fp16", model)

    df = results.load_results(csv_path)
    assert len(df) == 1
    row = df.iloc[0]
    assert (row["kind"], row["variant"], row["component"]) == (
        "mobile",
        "fp16",
        "encoder",
    )
    details = (
        row["details"]
        if isinstance(row["details"], dict)
        else json.loads(row["details"])
    )
    assert details["mobile"] == json.loads(json.dumps(summary))
    assert details["encoder"] == model.name


def test_check_all_checks_every_variant(monkeypatch):
    # nothing is skipped, fp32-graphopt-offline included (we report on ARM64 Macs).
    monkeypatch.setattr(mobile, "record", lambda v, p: parse_report(FP32_REPORT))
    out = mobile.check_all({"fp16": "a.onnx", "fp32-graphopt-offline": "b.onnx"})
    assert list(out) == ["fp16", "fp32-graphopt-offline"]


def test_ort_notes():
    assert "CPU only" in mobile.ort_note("int8-dynamic")
    assert mobile.ort_note("fp32-4mask") is None


def test_format_table():
    table = mobile.format_table({"fp32-4mask": parse_report(FP32_REPORT)})
    assert "99.3% / 2 part" in table and "98.4% / 6 part" in table
