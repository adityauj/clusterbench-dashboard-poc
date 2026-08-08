"""Reading numbers back out of a rendered Plotly figure.

Not a test module. Plotly 6 serialises a numpy-backed array to base64 rather
than to a JSON list, so a trace's `y` arrives as
{"dtype": "i2", "bdata": "..."} and not as the numbers themselves. Anything
asserting on plotted values has to decode it -- and a test that forgets will
not error, it will quietly compare two dicts, or sum nothing and pass.
"""
import base64

import numpy as np


def values(field):
    """One trace field as a plain list of Python numbers.

    Handles both encodings, because which one Plotly picks depends on whether
    the figure was built from a numpy array or a list -- the same builder can
    produce either, depending on its inputs. `None` entries (a gap in a line)
    survive the list path unchanged; a base64 array cannot hold them.
    """
    if field is None:
        return []
    if isinstance(field, list):
        return field
    if isinstance(field, dict) and "bdata" in field:
        raw = base64.b64decode(field["bdata"])
        return np.frombuffer(raw, dtype=field.get("dtype", "f8")).tolist()
    raise TypeError(f"unrecognised trace field encoding: {type(field).__name__}")


def trace_values(spec, key, index=0):
    """`key` of one trace in a figure spec, decoded. [] when there is no trace
    at that index -- an empty panel is an expected state, not a failure."""
    data = spec.get("data", [])
    if index >= len(data):
        return []
    return values(data[index].get(key))
