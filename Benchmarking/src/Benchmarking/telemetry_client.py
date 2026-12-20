
from typing import Protocol
from Benchmarking.telemetry_manager import TelemetryManager, DummyTelemetryManager


class TelemetryClient(Protocol):

    _tele: TelemetryManager

    @property
    def tele(self):
        if hasattr(self, "_tele") and self._tele:
            return self._tele
        else:
            return DummyTelemetryManager()

    @tele.setter
    def tele(self, val):
        # TODO: validate val
        self._tele = val
