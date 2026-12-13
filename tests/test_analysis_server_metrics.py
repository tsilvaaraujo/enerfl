from enerfl.analysis import ServerMetrics
from enerfl.server import Profiler


def sample_csv(path):
    profiler = Profiler(enabled=True, algorithm_name="FedAvg")
    profiler.set_round(1)
    profiler.record(
        "communication_train",
        {
            "configure_train_time": 2.0,
            "send_receive_train_time": 5.0,
            "weight_aggregation_train_time": 1.0,
            "train_payload_bytes_sent": 1000.0,
        },
    )
    profiler.set_round(2)
    profiler.record(
        "communication_train",
        {
            "configure_train_time": 2.0,
            "send_receive_train_time": 4.0,
            "weight_aggregation_train_time": 1.0,
        },
    )
    profiler.record("total", {"total_time": 30.0})
    profiler.record_global("num_rounds", 2)
    profiler.record_global("total_bytes_sent", 3000)
    profiler.record_global("total_bytes_received", 1500)
    profiler.record_global("total_bytes", 4500)
    profiler.to_csv(str(path))
    return str(path)


def test_reads_the_rounds(tmp_path):
    metrics = ServerMetrics.from_csv(sample_csv(tmp_path / "m.csv"))
    assert metrics.rounds() == [1, 2]


def test_a_stage_time_is_summed_over_rounds(tmp_path):
    metrics = ServerMetrics.from_csv(sample_csv(tmp_path / "m.csv"))
    stages = metrics.stage_seconds()
    assert stages["send_receive_train_time"] == 9.0
    assert stages["configure_train_time"] == 4.0


def test_a_round_series_keeps_the_per_round_values(tmp_path):
    metrics = ServerMetrics.from_csv(sample_csv(tmp_path / "m.csv"))
    assert metrics.round_series("send_receive_train_time") == {1: 5.0, 2: 4.0}


def test_communication_comes_from_the_run_totals(tmp_path):
    metrics = ServerMetrics.from_csv(sample_csv(tmp_path / "m.csv"))
    assert metrics.communication() == {"sent": 3000.0, "received": 1500.0, "total": 4500.0}


def test_a_total_on_the_last_row_is_a_run_total(tmp_path):
    metrics = ServerMetrics.from_csv(sample_csv(tmp_path / "m.csv"))
    assert metrics.run_total("total_time") == 30.0


def test_carbon_is_none_when_it_was_not_recorded(tmp_path):
    metrics = ServerMetrics.from_csv(sample_csv(tmp_path / "m.csv"))
    assert metrics.carbon() == {"energy_joules": None, "emissions_kg": None}


def test_a_stage_absent_from_the_run_is_not_reported(tmp_path):
    metrics = ServerMetrics.from_csv(sample_csv(tmp_path / "m.csv"))
    assert "server_evaluation_time" not in metrics.stage_seconds()
