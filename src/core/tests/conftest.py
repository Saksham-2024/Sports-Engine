import os

import pytest


def _snapshot(dirs):
    """{file path: last-modified time} for every file under the given folders."""
    snap = {}
    for d in dirs:
        for root, _, files in os.walk(d):
            for name in files:
                full = os.path.join(root, name)
                snap[full] = os.stat(full).st_mtime_ns
    return snap


@pytest.fixture(scope="session", autouse=True)
def real_data_untouched():
    """Guard 2 (runs once for the whole test session).
    Records every real data file before the tests, and checks after the tests
    that nothing was created, deleted or changed. If anything was, the run errors
    and lists the files. The real PathResolver is imported directly from configs.py,
    so Guard 1 doesn't affect it."""
    from src.core.utils.configs import PathResolver as RealResolver
    real = RealResolver()
    dirs = [real.get_path(k) for k in (
        "dataset_creation.segments_dir",
        "dataset_creation.shuttle_tracks_dir",
        "global.video_dir",
    )]
    before = _snapshot(dirs)
    yield
    after = _snapshot(dirs)
    changed = sorted(p for p in before.keys() | after.keys() if before.get(p) != after.get(p))
    assert not changed, f"Tests touched REAL data files: {changed[:20]}"