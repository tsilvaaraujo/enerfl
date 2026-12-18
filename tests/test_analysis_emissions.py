from enerfl.analysis import emissions_kg, intensity_for
from enerfl.analysis.emissions import DEFAULT_REGION, INTENSITY_GCO2_PER_KWH


def test_emissions_kg_converts_one_kwh():
    assert emissions_kg(3.6e6, 400.0) == 0.4


def test_emissions_kg_is_zero_without_energy():
    assert emissions_kg(0.0, 400.0) == 0.0


def test_emissions_kg_scales_linearly_with_energy():
    assert emissions_kg(7.2e6, 400.0) == 0.8


def test_intensity_for_known_region():
    assert intensity_for("USA") == INTENSITY_GCO2_PER_KWH["USA"]


def test_intensity_for_is_case_insensitive():
    assert intensity_for("usa-tva") == INTENSITY_GCO2_PER_KWH["USA-TVA"]


def test_intensity_for_unknown_region_falls_back_to_world():
    assert intensity_for("ZZ") == INTENSITY_GCO2_PER_KWH[DEFAULT_REGION]


def test_intensity_for_none_uses_the_default_region():
    assert intensity_for(None) == INTENSITY_GCO2_PER_KWH[DEFAULT_REGION]
