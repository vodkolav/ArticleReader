from abc import abstractmethod
from Benchmarking.telemetry_client import TelemetryClient

class Pipeline(TelemetryClient):

    initializers: dict

    @property
    def results(self):
        pass

    def __init__(self):
        self.delamination_spec = []
        pass
    
    @abstractmethod
    def run_case(self, new_case):
        pass
    
    @abstractmethod
    def output(self):
        pass


    @abstractmethod
    def init_telemetry(self):
        pass

    @abstractmethod
    def post_case(self):
        pass
