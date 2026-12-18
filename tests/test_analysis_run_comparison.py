from enerfl.analysis import (
    load_run,
    load_runs,
    parse_run_name,
    summary_rows,
    write_comparison_csv,
)
from enerfl.analysis.run_comparison import RunSummary

_CSV = (
    "round,accuracy_evaluate,total_energy_joules,num_rounds,"
    "profiler_intrusion_fraction\n"
    "1,0.5,250,2,0.02\n"
    "2,0.8,250,2,0.02\n"
)


def _write_run(directory, name, body=_CSV):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.csv"
    path.write_text(body)
    return path


def test_parse_run_name_extracts_metadata():
    assert parse_run_name(
        "metrics_CIFAR-100_SCAFFOLD_ResNet-50_c8_rtest_p1_99999"
    ) == {
        "dataset": "CIFAR-100",
        "algorithm": "SCAFFOLD",
        "model": "ResNet-50",
        "clients": 8,
        "job_id": "99999",
    }


def test_parse_run_name_returns_empty_on_a_foreign_name():
    assert parse_run_name("something_else") == {}


def test_load_run_reads_metadata_and_summary_metrics(tmp_path):
    path = _write_run(
        tmp_path, "metrics_CIFAR-100_SCAFFOLD_ResNet-50_c8_rtest_p1_99999"
    )
    summary = load_run(str(path))
    assert (summary.dataset, summary.algorithm, summary.model, summary.clients) == (
        "CIFAR-100",
        "SCAFFOLD",
        "ResNet-50",
        8,
    )
    assert summary.metrics["total_energy_joules"] == 250.0
    assert summary.metrics["num_rounds"] == 2.0
    assert summary.metrics["energy_per_round"] == 125.0
    assert summary.metrics["final_accuracy"] == 0.8
    assert summary.metrics["profiler_intrusion_fraction"] == 0.02


def test_load_run_degrades_when_the_name_is_unexpected(tmp_path):
    path = _write_run(tmp_path, "metrics_freeform")
    summary = load_run(str(path))
    assert summary.dataset == "unknown"
    assert summary.clients is None
    assert summary.metrics["final_accuracy"] == 0.8


def test_load_runs_discovers_each_run_under_the_root(tmp_path):
    _write_run(
        tmp_path / "a", "metrics_FEMNIST_FedAvg_EfficientNet-B0_c2_r1_p1_1"
    )
    _write_run(tmp_path / "b", "metrics_FEMNIST_FedDyn_EfficientNet-B0_c2_r1_p1_2")
    summaries = load_runs(str(tmp_path))
    assert sorted(s.algorithm for s in summaries) == ["FedAvg", "FedDyn"]


def test_write_comparison_csv_has_one_row_per_run(tmp_path):
    summaries = [
        RunSummary(
            path="p",
            dataset="CIFAR-100",
            algorithm="FedAvg",
            model="ResNet-50",
            clients=8,
            job_id="1",
            metrics={"total_energy_joules": 100.0, "final_accuracy": 0.7},
        )
    ]
    out = tmp_path / "comparison.csv"
    write_comparison_csv(summaries, str(out))

    lines = out.read_text().splitlines()
    assert lines[0].startswith("dataset,model,algorithm,clients,job_id")
    assert len(lines) == 2
    rows = summary_rows(summaries)
    assert rows[0]["algorithm"] == "FedAvg"
    assert rows[0]["total_energy_joules"] == 100.0
