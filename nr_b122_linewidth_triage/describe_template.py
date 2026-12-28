"""Public parameterized template; caller supplies authorized aligned f32 mono arrays."""
import numpy as np
from triage_core import power,whole_rms,per_view
def describe_view(X,Y,B83,B):
    q=dict(X=X,Y=Y,B83=B83,B=B)
    assert all(np.asarray(v).shape==(256000,) and np.asarray(v).dtype==np.float32 for v in q.values())
    return per_view({k:power(v) for k,v in q.items()},{k:whole_rms(v) for k,v in q.items()})
