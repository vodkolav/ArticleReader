
from typing import Protocol
from Benchmarking.telemetry_manager import TelemetryManager, Telemetry


class TelemetryClient(Protocol):

    # A protocol that gives a component of Benchmarking Job access to tele attribute,
    # which gives easy access to other components of a job through self.tele.{CAse, pipeline, sensors, etc}

    _tele: TelemetryManager

    @property
    def tele(self):
        if hasattr(self, "_tele") and self._tele:
            return self._tele
        else:
            return Telemetry()

    @tele.setter
    def tele(self, val):
        # TODO: validate val
        self._tele = val
