from typing import Protocol


class JobContext(Protocol):
    @property
    def CASE(self): ...

    @property
    def tele(self): ...

    @property
    def pipeline(self): ...

    def get_sensor(self, name: str): ...

    @property
    def onerror(self): ...
