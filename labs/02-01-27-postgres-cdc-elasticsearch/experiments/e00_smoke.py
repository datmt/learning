from lab import *
reset(20000)
import lab
put_connector(lab.SINK,sink_cfg()); put_connector(lab.SRC,source_cfg())
print(wait_running(lab.SRC),wait_running(lab.SINK))
print(wait_converged(180))
print(status(lab.SRC),status(lab.SINK),sep="\n")
