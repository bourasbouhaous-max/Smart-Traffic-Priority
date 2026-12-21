"""Metrics from tripinfo XML (never from reward)."""
import xml.etree.ElementTree as ET


def parse_tripinfo(path) -> dict:
    return {t.get("id"): {k: (float(v) if v.replace(".", "", 1).replace("-", "", 1).isdigit() else v)
                          for k, v in t.attrib.items()}
            for t in ET.parse(path).getroot().iter("tripinfo")}


def bus_delay(duration_s: float, dwell_s: float, free_flow_s: float) -> float:
    """D_bus = trip duration - scheduled dwell - free-flow time (free-flow measured WITH the
    stop manoeuvre in an empty network, excluding its own dwell). Scheduled dwell never counts."""
    return duration_s - dwell_s - free_flow_s
