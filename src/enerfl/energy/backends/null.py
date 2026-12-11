from ..backend import Backend
from ..types import EnergySource


class NullBackend(Backend):
    name = "null"

    @classmethod
    def discover(cls) -> list[EnergySource]:
        return []
