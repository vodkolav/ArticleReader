

from Benchmarking import utils as butils
from Benchmarking.Case import Case
from Benchmarking.timeutils import Time as T
from Benchmarking.interfaces import JobContext


import os
import numpy as np
import logging
import traceback
from typing import Dict
from copy import deepcopy


class Telemetry:
    # TODO: maybe make it an abstract base class, 
    # and have TelemetryManager inherit from it.
    # also, make it a simple proxy for print() with 
    # a total silent option 

    def __init__(self):
        pass

    def print(self, *what):
        pass

    def error(self, *what):
        pass

    def ping(self, *what):
        pass

    def warning(self, *what):
        pass

    def debug(self, *what):
        pass

    def brpt(self, expr):
        if expr:
            self.debug("break me fully")

    @property
    def CAse(self): ...

    @property
    def pipeline(self): ...

    def get_sensor(self, name: str): ...


class TelemetryManager(Telemetry):
    #TODO: rename to just Telemetry
    #TODO: implement proper logging
    #TODO: implement progression percentage of individual cases and the whole experiment
    """
    Manages the collection of training and evaluation metrics.
    """
    log: list

    Job: JobContext

    @property
    def CAse(self):
        return self.Job.CASE

    @property
    def pipeline(self):
        return self.Job.pipeline

    def get_sensor(self, name: str): 
        return self.Job.get_sensor(name)


    def __init__(self, hostJob: JobContext, log_level=logging.WARNING): # experiment_config: dict ):

        # sensors are independent components that 
        # usually track system resources, such as memory/GPU etc.
        # run on separate threads
        # not in sync with telemetry episodes/epochs

        self.Job = hostJob

        self.log = []

        self.lastType = "info"

        #TODO: define float format, ex: Avg Reward (last 100): {avg_reward:.2f}

        #self.tstp_format = "%Y%m%d-%H%M%S-%f"
        self.tstp_format = "%Y%m%d-%H%M%S"


    def intercept_logging(self, log_level=logging.WARNING):
        """enables interception of all system logs by this telemetry.
        Args:
            log_level (_type_, optional): logging level to intercept. Defaults to logging.WARNING.
        """
        # TODO: check if this might be a problem when we try to run many jobs multithreaded

        self.print("TelemetryManager: intercepting system logs at level:", logging.getLevelName(log_level))

        NPERRSTATE = 'warn'
        # This acts as the global safety net across your entire app 
        np.seterr(divide=NPERRSTATE, invalid=NPERRSTATE, over=NPERRSTATE, under=NPERRSTATE)
        # 2. Redirect standard warnings into the logging framework
        logging.captureWarnings(True)

        # 3. Create the bridge handler (passing 'self' as the telemetry instance)
        # We can define the handler class right below or keep it separate
        telemetry_handler = TelemetryManagerHandler(self)

        # 4. Set formatting
        formatter = logging.Formatter('%(filename)s:%(lineno)d - %(message)s')
        telemetry_handler.setFormatter(formatter)

        # This ensures the log message passed to your manager is formatted correctly
        # formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

        # 5. Attach the handler to the Root Logger
        root_logger = logging.getLogger()
        root_logger.setLevel(log_level)  # Configurable log level

        # REMOVE CONSOLE DOUBLE-PRINTING:
        # Wipe out any default handlers (like StreamHandler) that Python auto-creates
        for handler in root_logger.handlers[:]:
            root_logger.removeHandler(handler)

        root_logger.addHandler(telemetry_handler)


    def reset_log(self):
        self.log = []


    def print(self, *what):
        # print is same as info
        self.Log(*what, type = "info")

    def info(self, *what):
        self.print(*what)


    def Log(self, *what, type = 'info', **kwargs):

        #TODO: make this make sense
        what = " ".join([str(w) for w in  what])

        what = what + kwargs['message'] if 'message' in kwargs else what

        time = kwargs["time"] if 'time' in kwargs else T.now()
        entry = {
            "type": type,
            "time": time,
            "message": what,
            }
        
        if 'source' in kwargs:
            entry['source'] = kwargs['source']

        if 'traceback' in kwargs:
            entry['traceback'] = kwargs['traceback']

        self.log.append(entry)

        message = self.format_entry(entry)

        self.display(message, type)


    def display(self, what, type = 'info') -> None:

        if self.lastType == "ping" and type == "ping":
            print("\r", what, end='')
        else:
            print("\n", what, end='')

        self.lastType = type


    def ping(self, *what) -> None:  
        self.Log(*what, type= 'ping' )


    def warning(self, *what):
        kwargs = self.process_exceptions(what)
        self.Log(*what, type = "warning", **kwargs)


    def error(self, *what):
        kwargs = self.process_exceptions(what)
        self.Log(*what, type = "error", **kwargs)


    def process_exceptions(self, *what):
        gotExceptions = [isinstance(w,Exception) for w in what]
        kwargs = {}
        if any(gotExceptions):
            i = gotExceptions.index(1)
            what = list(what)
            ex = what.pop(i)
            trace = '\n'.join(traceback.format_tb(ex.__traceback__))
            kwargs = {"message": " ".join(what), 
                        "exception": ex.__repr__(),
                        "traceback": trace} 
        return kwargs


    def debug(self, *what):
        self.Log(*what, type = "debug")


    def format_entry(self, entry: dict):
        newentry = entry.copy()
        newentry['timestamp'] = T.timestamp(newentry['time'])
        disp = "[{type}] {timestamp}: {message}"
        return disp.format(**newentry).replace("\n", " ")


    def collect_log(self, CAse: Case):
        CAse.update_case(".tracks.log", {})
        CAse.update_case(".tracks.log.data", self.log)
        # TODO: make log one of the sensors? 


class TelemetryManagerHandler(logging.Handler):
    """
    A custom handler that sends log records to a specified manager object.
    """
    def __init__(self, manager_object: TelemetryManager):
        super().__init__()
        self.manager = manager_object

    def emit(self, record: logging.LogRecord):
        """
        Called by the logging system for each log record.
        """

        # Format the record before passing it to the manager
        message =  self.format(record)
        # dont remove - it's the line that creates record.message
        # TODO: make it proper
        
        entry = {
            "message" : message,
            "type" : record.levelname.lower(),
            "time" : record.created,
            "source": record.name # 'speechbrain.utils.fetching'
        }
        # other properties from record can be added

        # Pass the formatted message and/or the raw record to your manager
        # The exact method call depends on your manager's API
        self.manager.Log(**entry)

