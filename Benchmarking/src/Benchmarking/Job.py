from Benchmarking.Case import Case
from Benchmarking.telemetry_manager import TelemetryManager
from Benchmarking.timeutils import Time as T
from Benchmarking.sensors.Sensor import Sensor
from Benchmarking.Pipeline import Pipeline
from Benchmarking import utils as butils

from typing import Dict
import os
from copy import deepcopy
import logging

class Job: # or worker? for multithreading...

    tele: TelemetryManager # telemetry for current case

    pipeline: Pipeline

    CAse: Case

    sensors: Dict[str,Sensor] = {}

    bench = None


    @property
    def CASE(self):
        return self.CAse


    @property
    def onerror(self):
        return self.bench.onerror


    def __init__(self, bench):

        self.CAse = Case({})
        self.tele = TelemetryManager(self)
        self.tele.intercept_logging(log_level=logging.WARNING)
        self.bench = bench
        self.pipeline = bench.pipeline()
        self.pipeline.tele = self.tele



    #TODO: think about whole lifecycle of the log (and other tracked data)
    # when it's loaded from previous runs and continued. 
    # including re-run of individual cases.


    def execute_case(self, new_case):
        try:
            
            self.init_case(new_case)  # deals with configs             #timeit

            self.pipeline.run_case()
            status = "Ok"

        except Exception as e:

            cid = self.CAse.ID["case_id"]
            self.tele.error("Error executing case", cid, ":", str(e), e)
            status = "Error"
            #TODO: Set the case.summary.status to 'error', so that it can be queried in the final report data

            if self.onerror == "fail":
                raise

        finally:
            cid = self.CAse.ID["case_id"]
            #TODO: these might fail as well. handle that gracefully
            self.close_case()
            try:
                 self.pipeline.post_case()
            except Exception as ee:
                self.tele.error("Error producing post-processing data for case:", cid, ee)
                if self.onerror == "fail":
                    raise
        return status


    def fits(self, obj, **kwargs):
        obn = type(obj).__name__
        if "Class" in kwargs.keys():
            cls = kwargs["Class"] 
            if cls == obn: 
                return obj
            # elif hasattr(obj, "pipeline"):
            #     obn = type(obj.pipeline).__name__
            #     if obn == cls: 
            #         return obj.pipeline
            #     else: 
            #         return None
            else:
                return None
        elif "func_name" in kwargs.keys():
            fnc = kwargs["func_name"]
            if hasattr(obj, fnc):
                return obj
            else:
                return None
        else:
            return None


    def AttachSensor(self, obj, path, **kwargs):

        level, tracks, label = butils.nunpack(path.split("."),3)

        if tracks != "tracks":
            raise ValueError("path not recognized: " + path)

        sensor = kwargs["sensor"]

        obj = self.fits(obj, **kwargs)
        if obj == None:
            return

        match sensor:
            case "harvest":
                config = kwargs 
                from Benchmarking.sensors.Harvester import Harvester
                snsr = Harvester(**config)
                snsr.attach_to(obj)

            case "timer":
                config = kwargs
                from Benchmarking.sensors.Timer import Timer
                snsr = Timer(**config)
                snsr.attach_to(obj)

            case "episodes":
                config = self.CAse.get_path(path) # TODO: change these to kwarrgs too
                from Benchmarking.sensors.EpisodeTracker import EpisodeTracker
                snsr = EpisodeTracker(**config)
                summ_func = getattr(obj, kwargs['summary_func'])
                func = snsr.attach_to(func, summ_func)

            case "resources":

                if "config" in kwargs:
                    config = kwargs["config"]
                else:
                    config = self.CAse.get_path(path)
                from Benchmarking.sensors.MemoryMonitor import MemoryMonitor
                snsr = MemoryMonitor(**config)
                #summ_func = kwargs['summary_func']
                func = snsr.attach_to(func)

            case "profile":
                if  path in self.sensors:
                    snsr = self.sensors[path]
                else:
                    if "config" in kwargs:
                        config = kwargs["config"]
                    else:
                        config = self.CAse.get_path(path)
                        # config = butils.get_path(path, self.case, default= {})  
                        # TODO: verify we really don't need 'default' parameter
                    from Benchmarking.sensors.MemoryProfiler import MemoryProfiler
                    snsr = MemoryProfiler(**config)
                func = snsr.attach_to(func)

        #TODO: check whether its better to do this inside sensor.attach_to or here. 
        #copilot: probably here, because we want to keep the original func intact for other sensors to attach to it.
        
        snsr.tele = self.tele

        if path in self.sensors.keys():
            self.tele.warning("replacing sensor", path)

        self.sensors[path] = snsr

            #case "log":  TODO: decide if me make it a sensor too. or leave it special


    def collect_sensors(self, CAse: Case):

        for k,v in self.sensors.items():
            sens_summary = deepcopy(v.summarize())
            sens_data    = deepcopy(v.results())
            if "profile" in k and sens_summary['data']!=[]:
                self.save_other(sens_summary)

            CAse.update_case(k + ".summary", sens_summary)
            CAse.update_case(k + ".data", sens_data)
            v.reset()


    def init_telemetry(self, obj, new_case: Case):
        # re-runs for every new case
        # TODO: attach monitors for particular pipeline components 

        if obj == None:
            return # no object to attach to 
        # TODO: currently telemetry attempts to attach all the trackers to each obj provided.
        # a case where different trackers are attached to different objs is not addressed.
        # there is only this simple check that skips attaching if the obj is None, 
        # e.g if it's initializer (in the pipeline) did not return a handle to this object.
        # This is fine for now, but more granular control should be implemented.
        # - add object type alongside 'func_name' in the config for matching
        # or
        # - only attach if the obj has an attribute specified by 'func_name'  
        
        tracks = new_case['tracks']

        for path, conf in tracks.items():

            self.AttachSensor(obj, path=".tracks." + path, **conf)
        
        if hasattr(obj, 'tele'):
            obj.tele = self.tele 


    def tracks_configs(self, tracks):
        #TODO: this method is pretty flimsy. 
        # it relies on existence of 'func_name' key in the 
        # tracks data, which is not always the case.
        # need to find a more concrete anchor for identifying the sensor path.
        for snsr, snsconf in tracks.items():
            if "func_name" in snsconf.keys():
                yield snsr, snsconf
            else:
                for k, v in snsconf.items():
                    k = snsr + "." + k
                    yield k , v


    def init_case(self, new_case: Case):

        force = False
        if not self.CAse:
            self.CAse = new_case
            force = True  # first run, so all initializers must run

        elif self.CAse.config == new_case.config:
            self.tele.warning("all configs are already identical, which should not happen")  # raise Error?;  


        if 'data' in new_case.get_path('tracks.curves').keys():
            #TODO: make this check not dependent of specific path above
            self.tele.warning("There is already data in the new case. This should not happen")

        #Check for all initializers, whether their value changed and 
        #re-init whichever have and all their downstream initializers

        for key, init_func in self.pipeline.initializers.items():
            try:
                cur_val = self.CAse.get_path(key)
                new_val = new_case.get_path(key)
            except KeyError as e:
                raise ValueError(f"Case is missing required key: {key}")

            different = cur_val != new_val
            if different or force:
                force = True # once a change is detected, all downstream initializers must run
                if not different:
                    self.tele.print(f" initializing {key} to {new_val}")
                else:
                    self.tele.print(f" re-initializing {key} from {cur_val} to {new_val}")
                # self.CAse.update_case(key, new_val)
                obj = init_func(new_case)
                self.init_telemetry(obj, new_case)
            else:
                continue  # already initialized to the same value
        force = False

        self.CAse = new_case


    def close_case(self):

        #result.update(models_result)
        self.CAse.summary["end_time"] = T.now()
        self.collect_sensors(self.CAse)
        case_indx = self.CAse.ID["case_index"]
        case_sign = self.CAse.ID["case_signature"]
        self.tele.print("Case", case_indx, "Done:\n", case_sign )
        self.tele.collect_log(self.CAse)
        self.tele.reset_log()


    # def results(self):
    #     return deepcopy(self.CAse.results)