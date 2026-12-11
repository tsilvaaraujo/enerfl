from enerfl.energy import Domain, HwmonBackend, Method


def make_chip(root, chip_dir, name, files):
    chip = root / chip_dir
    chip.mkdir(parents=True)
    if name is not None:
        (chip / "name").write_text(name)
    for filename, content in files.items():
        (chip / filename).write_text(str(content))
    return chip


def test_energy_channels_become_counters_in_joules(tmp_path):
    make_chip(
        tmp_path,
        "hwmon0",
        "amd_energy",
        {
            "energy1_input": 5_000_000,
            "energy1_label": "Esocket0",
            "energy2_input": 1_000_000,
            "energy2_label": "Ecore0",
        },
    )
    sources = {s.device: s for s in HwmonBackend.discover(root=str(tmp_path))}

    assert set(sources) == {"Esocket0", "Ecore0"}
    assert sources["Esocket0"].method is Method.COUNTER
    assert sources["Esocket0"].domain is Domain.CPU
    assert sources["Esocket0"].read() == 5.0
    assert sources["Esocket0"].max_joules is None
    assert sources["Esocket0"].min_interval_s == 0.001


def test_power_channel_becomes_a_power_meter_in_watts(tmp_path):
    make_chip(
        tmp_path,
        "hwmon1",
        "acpi_power_meter",
        {"power1_average": 90_000_000, "power1_label": "module"},
    )
    (meter,) = HwmonBackend.discover(root=str(tmp_path))

    assert meter.method is Method.POWER
    assert meter.device == "module"
    assert meter.read() == 90.0
    assert meter.max_joules is None
    assert meter.min_interval_s == 1.0


def test_power_input_is_preferred_over_average(tmp_path):
    make_chip(
        tmp_path,
        "hwmon0",
        "meter",
        {"power1_input": 42_000_000, "power1_average": 90_000_000},
    )
    (meter,) = HwmonBackend.discover(root=str(tmp_path))
    assert meter.read() == 42.0


def test_label_falls_back_to_chip_and_channel(tmp_path):
    make_chip(tmp_path, "hwmon3", "mychip", {"energy1_input": 2_000_000})
    (counter,) = HwmonBackend.discover(root=str(tmp_path))
    assert counter.device == "mychip:energy1"


def test_repeated_labels_are_disambiguated(tmp_path):
    make_chip(
        tmp_path,
        "hwmon0",
        "a",
        {"energy1_input": 1_000_000, "energy1_label": "rail"},
    )
    make_chip(
        tmp_path,
        "hwmon1",
        "b",
        {"energy1_input": 2_000_000, "energy1_label": "rail"},
    )
    devices = sorted(s.device for s in HwmonBackend.discover(root=str(tmp_path)))
    assert devices == ["rail", "rail#2"]


def test_temperature_only_chip_yields_nothing(tmp_path):
    make_chip(tmp_path, "hwmon0", "coretemp", {"temp1_input": 45000})
    assert HwmonBackend.discover(root=str(tmp_path)) == []


def test_unreadable_channel_is_skipped(tmp_path):
    make_chip(
        tmp_path,
        "hwmon0",
        "amd_energy",
        {"energy1_input": "garbage", "energy2_input": 7_000_000, "energy2_label": "ok"},
    )
    devices = [s.device for s in HwmonBackend.discover(root=str(tmp_path))]
    assert devices == ["ok"]


def test_missing_root_returns_no_sources(tmp_path):
    assert HwmonBackend.discover(root=str(tmp_path / "absent")) == []


def test_domain_heuristics(tmp_path):
    make_chip(
        tmp_path,
        "hwmon0",
        "chip",
        {
            "power1_input": 1_000_000,
            "power1_label": "GPU rail",
            "power2_input": 1_000_000,
            "power2_label": "DRAM rail",
            "power3_input": 1_000_000,
            "power3_label": "backplane",
        },
    )
    domains = {s.device: s.domain for s in HwmonBackend.discover(root=str(tmp_path))}
    assert domains["GPU rail"] is Domain.GPU
    assert domains["DRAM rail"] is Domain.DRAM
    assert domains["backplane"] is Domain.NODE
