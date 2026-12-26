"""Paired v4 clean-scene veto, independent of aggregate panel metrics."""
import numpy as np


def clean_guard(reference, candidate):
    def clean(frame):
        rows = frame.loc[frame.group == "v4_clean", ["scene", "input_sha256", "rms"]]
        if len(rows) != 40 or rows.isna().any().any() or rows.scene.duplicated().any():
            raise ValueError("Invalid v4 clean panel")
        if not np.isfinite(rows.rms).all():
            raise ValueError("Invalid clean RMS")
        return rows.set_index(["scene", "input_sha256"]).rms.sort_index()

    base, current = clean(reference), clean(candidate)
    if not base.index.equals(current.index):
        raise ValueError("Mismatched v4 clean inputs")
    ranked = base.rename("baseline_dbfs").to_frame()
    ranked["candidate_dbfs"] = current
    ranked["delta_db"] = current - base
    ranked = ranked.reset_index().sort_values("delta_db", ascending=False, kind="stable")
    worst = ranked.iloc[0]
    return dict(v4_clean_pass=bool(worst.delta_db <= 1.0),
                v4_clean_worst_scene=worst.scene,
                v4_clean_worst_delta_db=float(worst.delta_db)), ranked
