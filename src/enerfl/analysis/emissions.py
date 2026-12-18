_JOULES_PER_KWH = 3.6e6

DEFAULT_REGION = "WORLD"

INTENSITY_GCO2_PER_KWH: dict[str, float] = {
    "WORLD": 475.0,
    "USA": 380.0,
    "USA-TVA": 350.0,
    "FRA": 60.0,
    "PRT": 180.0,
}


def intensity_for(region: str | None) -> float:
    if region is None:
        return INTENSITY_GCO2_PER_KWH[DEFAULT_REGION]
    return INTENSITY_GCO2_PER_KWH.get(
        region.upper(), INTENSITY_GCO2_PER_KWH[DEFAULT_REGION]
    )


def emissions_kg(energy_joules: float, intensity_gco2_per_kwh: float) -> float:
    energy_kwh = energy_joules / _JOULES_PER_KWH
    return energy_kwh * intensity_gco2_per_kwh / 1000.0
