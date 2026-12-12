from enerfl.energy import Domain, Method, PmCountersBackend


def write_counter(root, name, text):
    root.mkdir(parents=True, exist_ok=True)
    (root / name).write_text(text)


def test_discovers_node_cpu_memory_and_accel_energy_with_domains(tmp_path):
    write_counter(tmp_path, "energy", "1000 J")
    write_counter(tmp_path, "cpu_energy", "600 J")
    write_counter(tmp_path, "memory_energy", "200 J")
    write_counter(tmp_path, "accel_energy", "150 J")

    sources = {s.device: s for s in PmCountersBackend.discover(root=str(tmp_path))}

    assert sources["node"].domain is Domain.NODE
    assert sources["cpu"].domain is Domain.CPU
    assert sources["memory"].domain is Domain.DRAM
    assert sources["accel"].domain is Domain.GPU
    assert all(s.method is Method.COUNTER for s in sources.values())


def test_energy_counter_reads_joules_with_unit_suffix(tmp_path):
    write_counter(tmp_path, "energy", "123456 J")
    (counter,) = PmCountersBackend.discover(root=str(tmp_path))
    assert counter.read() == 123456.0
    assert counter.max_joules is None


def test_read_reflects_the_current_counter_value(tmp_path):
    write_counter(tmp_path, "energy", "100 J")
    (counter,) = PmCountersBackend.discover(root=str(tmp_path))
    assert counter.read() == 100.0
    (tmp_path / "energy").write_text("4500 J")
    assert counter.read() == 4500.0


def test_power_meter_used_when_no_energy_for_that_stem(tmp_path):
    write_counter(tmp_path, "accel_power", "90 W")
    (meter,) = PmCountersBackend.discover(root=str(tmp_path))
    assert meter.method is Method.POWER
    assert meter.domain is Domain.GPU
    assert meter.device == "accel"
    assert meter.read() == 90.0


def test_energy_is_preferred_over_power_for_the_same_stem(tmp_path):
    write_counter(tmp_path, "energy", "1000 J")
    write_counter(tmp_path, "power", "450 W")
    sources = PmCountersBackend.discover(root=str(tmp_path))
    assert [s.method for s in sources] == [Method.COUNTER]
    assert sources[0].device == "node"


def test_scan_interval_comes_from_raw_scan_hz(tmp_path):
    write_counter(tmp_path, "energy", "10 J")
    write_counter(tmp_path, "raw_scan_hz", "10")
    (counter,) = PmCountersBackend.discover(root=str(tmp_path))
    assert counter.min_interval_s == 0.1


def test_scan_interval_falls_back_when_raw_scan_hz_absent(tmp_path):
    write_counter(tmp_path, "energy", "10 J")
    (counter,) = PmCountersBackend.discover(root=str(tmp_path))
    assert counter.min_interval_s == 0.1


def test_unreadable_value_is_skipped(tmp_path):
    write_counter(tmp_path, "cpu_energy", "garbage")
    write_counter(tmp_path, "memory_energy", "200 J")
    devices = [s.device for s in PmCountersBackend.discover(root=str(tmp_path))]
    assert devices == ["memory"]


def test_unrelated_counters_are_ignored(tmp_path):
    write_counter(tmp_path, "energy", "1000 J")
    write_counter(tmp_path, "freshness", "42")
    write_counter(tmp_path, "power_cap", "500 W")
    write_counter(tmp_path, "version", "1.0")
    devices = [s.device for s in PmCountersBackend.discover(root=str(tmp_path))]
    assert devices == ["node"]


def test_missing_root_returns_no_sources(tmp_path):
    assert PmCountersBackend.discover(root=str(tmp_path / "absent")) == []
