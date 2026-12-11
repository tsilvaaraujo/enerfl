from enerfl.energy import Domain, EnergyAccumulator, Method, RaplBackend


def make_zone(root, zone_name, display_name, energy_uj, max_uj=None):
    zone = root / zone_name
    zone.mkdir(parents=True)
    (zone / "name").write_text(display_name)
    (zone / "energy_uj").write_text(str(energy_uj))
    if max_uj is not None:
        (zone / "max_energy_range_uj").write_text(str(max_uj))
    return zone


def test_discovers_package_dram_and_core_with_domains(tmp_path):
    make_zone(tmp_path, "intel-rapl-0", "package-0", 1_000_000, 262_143_000_000)
    make_zone(tmp_path, "intel-rapl-0-0", "core", 500_000)
    make_zone(tmp_path, "intel-rapl-0-1", "dram", 250_000, 65_000_000_000)

    sources = {s.device: s for s in RaplBackend.discover(root=str(tmp_path))}

    assert sources["package-0"].domain is Domain.CPU
    assert sources["core"].domain is Domain.CPU
    assert sources["dram"].domain is Domain.DRAM
    assert all(s.method is Method.COUNTER for s in sources.values())


def test_counter_reads_joules_from_microjoules(tmp_path):
    make_zone(tmp_path, "intel-rapl-0", "package-0", 3_500_000, 262_143_000_000)
    (counter,) = RaplBackend.discover(root=str(tmp_path))
    assert counter.read() == 3.5
    assert counter.max_joules == 262_143.0
    assert counter.min_interval_s == 0.001


def test_read_reflects_the_current_counter_value(tmp_path):
    zone = make_zone(tmp_path, "intel-rapl-0", "package-0", 1_000_000)
    (counter,) = RaplBackend.discover(root=str(tmp_path))
    assert counter.read() == 1.0
    (zone / "energy_uj").write_text("4000000")
    assert counter.read() == 4.0


def test_missing_root_returns_no_sources(tmp_path):
    assert RaplBackend.discover(root=str(tmp_path / "absent")) == []


def test_zone_without_energy_file_is_skipped(tmp_path):
    zone = tmp_path / "intel-rapl-0"
    zone.mkdir()
    (zone / "name").write_text("package-0")
    assert RaplBackend.discover(root=str(tmp_path)) == []


def test_unreadable_counter_value_is_skipped(tmp_path):
    make_zone(tmp_path, "intel-rapl-0", "package-0", "garbage")
    make_zone(tmp_path, "intel-rapl-1", "package-1", 2_000_000)
    devices = [s.device for s in RaplBackend.discover(root=str(tmp_path))]
    assert devices == ["package-1"]


def test_duplicate_names_are_disambiguated(tmp_path):
    make_zone(tmp_path, "intel-rapl-0", "package-0", 1_000_000)
    make_zone(tmp_path, "intel-rapl-0-0", "dram", 1_000)
    make_zone(tmp_path, "intel-rapl-1", "package-1", 1_000_000)
    make_zone(tmp_path, "intel-rapl-1-0", "dram", 2_000)
    devices = sorted(s.device for s in RaplBackend.discover(root=str(tmp_path)))
    assert devices == ["dram", "dram:intel-rapl-1-0", "package-0", "package-1"]


def test_missing_max_range_leaves_wraparound_undefined(tmp_path):
    make_zone(tmp_path, "intel-rapl-0", "core", 1_000_000)
    (counter,) = RaplBackend.discover(root=str(tmp_path))
    assert counter.max_joules is None


def test_wraparound_is_applied_through_the_accumulator(tmp_path):
    zone = make_zone(tmp_path, "intel-rapl-0", "package-0", 900_000_000, 1_000_000_000)
    (counter,) = RaplBackend.discover(root=str(tmp_path))
    acc = EnergyAccumulator([counter])
    acc.observe(0.0, [counter.read()])
    (zone / "energy_uj").write_text("100000000")
    acc.observe(1.0, [counter.read()])
    assert acc.total_joules() == 200.0
