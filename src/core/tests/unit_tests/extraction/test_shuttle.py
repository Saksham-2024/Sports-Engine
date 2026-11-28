import os
import json
import pytest
import builtins
import subprocess
from pathlib import Path
from concurrent.futures import Future
from unittest.mock import patch

import src.core.extraction.shuttle as shuttle
from src.core.extraction.shuttle import (
    ShuttleDetector,
    ShuttleExtractionPipeline,
    SegmentStatus,
    SegmentOutcome,
    ExitCodes,
    DataLoadError,
    _is_retryable,
)


# =============================================================================
# GROUP 0: shared fixtures and helpers
# =============================================================================
# These live at module level (not inside a class) because BOTH test classes
# need them. pytest finds a fixture by its name: when a test has a parameter
# called `detector`, pytest runs the `detector` fixture and passes the result.
# Fixtures can use other fixtures the same way (detector -> fake_resolver -> tmp_path).
#
# SAFETY RULES for this file (an old test overwrote real match1 data):
#   1. Test match names always start with "dummy_" so they can never match real data.
#   2. Every path comes from FakeResolver, which points into tmp_path.
#   3. Two guards below enforce this, so a mistake fails the test instead of
#      silently writing into outputs/.


@pytest.fixture(autouse=True)
def block_real_path_resolver(monkeypatch):
    """Guard 1 (runs before every test, because autouse=True).
    If a test forgets `fake_resolver`, shuttle.py would build the REAL PathResolver
    and use the real outputs/ folders. Here we make that impossible: the real one
    raises. `fake_resolver` replaces this again with the fake."""
    def _refuse():
        raise RuntimeError("Test used the real PathResolver. Request the `fake_resolver` fixture.")
    monkeypatch.setattr(shuttle, "PathResolver", _refuse)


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


class FakeResolver:
    """Stands in for PathResolver. Same two methods, but every path points into tmp_path,
    so tests never read the real configs.yaml and never write into the real outputs/."""

    def __init__(self, root: Path):
        self.paths = {
            "models.tracknet": root / "TrackNetV3",
            "models.tracknet_venv": root / "TrackNetV3" / "tracknet",
            "dataset_creation.segments_dir": root / "segments",
            "dataset_creation.shuttle_tracks_dir": root / "shuttle_tracks",
            "global.video_dir": root / "videos",
        }
        self.configs = {
            "dataset_creation.retry_limit": 3,
            "dataset_creation.max_parallel_matches": 2,
            "tracknet.inference.batch_size": 8,
        }

    # Real get_path returns a Path, so the fake does too.
    def get_path(self, key):
        return self.paths[key]

    def get_config(self, key):
        return self.configs[key]


@pytest.fixture
def fake_resolver(tmp_path, monkeypatch):
    resolver = FakeResolver(tmp_path)

    # Build the folder layout that ShuttleDetector.__init__ checks for.
    tracknet = resolver.paths["models.tracknet"]
    (tracknet / "tracknet" / "bin").mkdir(parents=True)
    (tracknet / "predict.py").touch()
    (tracknet / "tracknet" / "bin" / "python").touch()
    resolver.paths["dataset_creation.segments_dir"].mkdir()
    resolver.paths["global.video_dir"].mkdir()

    # Patch where the name is USED: shuttle.py did `from ... import PathResolver`,
    # so it has its own name `shuttle.PathResolver`. Replacing it in configs.py would
    # do nothing here. monkeypatch undoes this automatically when the test ends.
    monkeypatch.setattr(shuttle, "PathResolver", lambda: resolver)
    return resolver


@pytest.fixture
def detector(fake_resolver):
    return ShuttleDetector()


@pytest.fixture
def pipeline(fake_resolver):
    return ShuttleExtractionPipeline()

def write_segments(resolver, match_stem, content):
    """Write <segments_dir>/<match_stem>.json.
    `content` is a dict/list (dumped as JSON) or a str (written as-is, e.g. broken JSON)."""
    path = resolver.paths["dataset_creation.segments_dir"] / f"{match_stem}.json"
    text = content if isinstance(content, str) else json.dumps(content)
    path.write_text(text, encoding="utf-8")
    return path


# Ready-made statuses, so tests don't repeat long constructor calls.
OK = SegmentStatus(ok=True, returncode=0, message="ok")
OOM = SegmentStatus(ok=False, returncode=1, message="CUDA out of memory")
BUG = SegmentStatus(ok=False, returncode=1, message="SyntaxError in predict.py")
SHUTTLE = "src.core.extraction.shuttle"

# =============================================================================
# GROUP 1: _is_retryable
# =============================================================================
# parametrize = run the same test once per row. Each row is one scenario.
# The test name in the output shows which row failed, e.g. test_is_retryable[-9--True].

@pytest.mark.parametrize("returncode, msg, expected", [
    (-9, "", True),                          # killed by a signal (SIGKILL)
    (1, "CUDA out of memory", True),         # OOM
    (1, "SyntaxError: invalid syntax", False),
    (0, "", False),
    (1, "OUT OF Memory", True),
    (18, "kuch bhi out of memory", True),
    (-15, "any error", True)
])
def test_is_retryable(returncode, msg, expected):
    assert _is_retryable(returncode, msg) is expected


class TestShuttleDetector:

    # =========================================================================
    # GROUP 2: __init__
    # =========================================================================
    # pytest.raises checks that the code inside the `with` block raises this error.
    # `match=` is a regex searched in the error message, so we know WHICH check fired.

    def test_init_raises_when_predict_py_missing(self, fake_resolver):
        (fake_resolver.paths["models.tracknet"] / "predict.py").unlink()

        with pytest.raises(FileNotFoundError, match="predict.py"):
            ShuttleDetector()

    def test_init_raises_when_interpreter_missing(self, fake_resolver):
        (fake_resolver.paths["models.tracknet_venv"] / "bin" / "python").unlink()

        with pytest.raises(FileNotFoundError, match="bin/python"):
            ShuttleDetector()

    def test_init_reads_retry_limit_from_config(self, fake_resolver):
        fake_resolver.configs["dataset_creation.retry_limit"] = 7
        assert ShuttleDetector().retry_limit == 7

    # =========================================================================
    # GROUP 3: _load_segments
    # =========================================================================
    # Arrange: write a json file. Act: call the method once. Assert: check the result.

    def test_load_segments_returns_list(self, detector, fake_resolver):
        write_segments(fake_resolver, "dummy_match1", {"segments": [[0, 100], [150, 300]]})

        segments = detector._load_segments("dummy_match1")

        assert segments == [[0, 100], [150, 300]]

    def test_load_segments_missing_file(self, detector):
        # `as exc_info` keeps the raised error, so we can check its fields afterwards.
        with pytest.raises(DataLoadError) as exc_info:
            detector._load_segments("dummy_missing")

        assert exc_info.value.code is ExitCodes.NO_FILE_FOUND

    @pytest.mark.parametrize("content, exit_code", [
        ('{"segments": [[0, 100], [150, 300]]', ExitCodes.JSON_DECODE_ERROR),
        ({"segments": [[0, 100, 125], [150]]}, ExitCodes.TYPE_ERROR),
        ({"segments": [[0.0, 100], [150.75, 300]]}, ExitCodes.TYPE_ERROR),
        ({"segments": [[0, 100], [150, True]]}, ExitCodes.TYPE_ERROR),
        ({"segments": [[0, 100], [150, 125]]}, ExitCodes.VALUE_ERROR),
        ({"segments": [[-5, 100], [150, 300]]}, ExitCodes.VALUE_ERROR),
        ({"segments": [[100, 100]]}, ExitCodes.VALUE_ERROR),
        ({"segments": [0, 100]}, ExitCodes.TYPE_ERROR), # this should raise Type Error after checking that 0 is not of type list since we expect a list of lists
        ({"segs": [[0, 100]]}, ExitCodes.VALUE_ERROR),
        ([[0, 100]], ExitCodes.VALUE_ERROR)
    ])
    def test_load_segments_error_codes(self, content, exit_code, detector, fake_resolver):
        write_segments(fake_resolver, "dummy_match1", content)
        with pytest.raises(DataLoadError) as exc_info:
            detector._load_segments("dummy_match1")
        
        assert exc_info.value.code is exit_code
    
    def test_load_segments_permission_error(self, detector, fake_resolver):
        with patch("builtins.open", side_effect=PermissionError("denied")):
            with pytest.raises(DataLoadError) as exc_info:
                detector._load_segments("dummy_match1")
        
        assert exc_info.value.code is ExitCodes.NO_PERMISSION
    
    def test_load_segments_os_error(self, detector, fake_resolver):
        with patch("builtins.open", side_effect=OSError("OS_ERROR")):
            with pytest.raises(DataLoadError) as exc_info:
                detector._load_segments("dummy_match")
            
        assert exc_info.value.code is ExitCodes.OS_ERROR
    
    def test_load_segments_encoding_error(self, detector, fake_resolver):
        path = fake_resolver.paths["dataset_creation.segments_dir"] / "dummy_match1.json"
        path.write_bytes('{"segments": [[0, 100]]}'.encode("utf-16"))
        with pytest.raises(DataLoadError) as exc_info:
            detector._load_segments("dummy_match1")
        assert exc_info.value.code is ExitCodes.ENCODING_ERROR

    # =========================================================================
    # GROUP 4: _build_command / _build_env
    # =========================================================================
    # These methods have no side effects: no disk, no subprocess. So no mocks needed.

    def test_build_command_flags(self, detector):
        cmd = detector._build_command("v/dummy_match1.mp4", "out/segment1", [10, 20], "m.npz")

        # Helper: the value right after a flag.
        def value_of(flag):
            return cmd[cmd.index(flag) + 1]

        assert cmd[:2] == [detector.tracknet_exe, "predict.py"]
        assert value_of("--video_file") == "v/dummy_match1.mp4"
        assert value_of("--save_dir") == "out/segment1"
        assert value_of("--video_range") == "10,20"
        assert value_of("--batch_size") == "8"      # from FakeResolver.configs, as a str
        assert "--large_video" in cmd
        # subprocess needs every item to be a str (or a path). An int would crash it.
        assert all(isinstance(part, (str, os.PathLike)) for part in cmd)

    def test_build_env_with_gpu(self, detector):
        env = detector._build_env(0)
        assert env["CUDA_VISIBLE_DEVICES"] == "0"
    
    def test_build_env_cpu(self, detector, monkeypatch):
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        env = detector._build_env(-1)
        assert "CUDA_VISIBLE_DEVICES" not in env

    def test_build_env_does_not_change_os_environ(self, detector, monkeypatch):
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        env = detector._build_env(1)
        assert env["CUDA_VISIBLE_DEVICES"] == "1"
        assert "CUDA_VISIBLE_DEVICES" not in os.environ

    # =========================================================================
    # GROUP 5: _command
    # =========================================================================
    # We never run real TrackNet in unit tests. We replace subprocess.run with a fake
    # that returns a CompletedProcess (the real type subprocess.run returns).
    # Again: patch where it is used -> "src.core.extraction.shuttle.subprocess.run".

    def test_command_success(self, detector):
        fake_result = subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")

        with patch("src.core.extraction.shuttle.subprocess.run", return_value=fake_result) as mock_run:
            status = detector._command(["cmd"], seg_index=0, env={})

        assert status.ok is True
        assert status.returncode == 0
        assert status.outcome is None    # _command never decides the outcome
        # call_args.kwargs = the keyword arguments the fake received.
        assert mock_run.call_args.kwargs["cwd"] == detector.tracknet_path

    def test_command_failure(self, detector):
        fake_result = subprocess.CompletedProcess(args=[], returncode=1, stdout="boom", stderr="boom")

        with patch("src.core.extraction.shuttle.subprocess.run", return_value=fake_result) as mock_run:
            status = detector._command(["cmd"], seg_index=2, env={})
        
        assert status.ok is False
        assert status.returncode == 1
        assert status.outcome is None
        assert "boom" in status.message
        assert mock_run.call_args.kwargs["env"] == {}
        assert mock_run.call_args.kwargs["check"] is False
        assert mock_run.call_args.kwargs["cwd"] == detector.tracknet_path

    # =========================================================================
    # GROUP 6: _retry_segment
    # =========================================================================
    # We don't care about subprocess here, so we fake _command itself.
    # side_effect=[a, b] -> first call returns a, second call returns b.
    # (A third call would raise StopIteration, which also tells us it ran too often.)

    def test_retry_stops_after_first_success(self, detector):
        with patch.object(detector, "_command", side_effect=[OOM, OK]) as mock_cmd:
            status = detector._retry_segment(["cmd"], seg_index=0, env={}, match_stem="dummy_match1")

        assert status.ok is True
        assert mock_cmd.call_count == 2

    def test_retry_for_all_OOM(self, detector):
        with patch.object(detector, "_command", side_effect=[OOM, OOM, OOM]) as mock_cmd:
            status = detector._retry_segment(["cmd"], seg_index=0, env={}, match_stem="dummy_match1")

        assert status.ok is False
        assert mock_cmd.call_count == 3

    def test_logs_for_retry(self, detector, caplog):
        with caplog.at_level("WARNING"):
            with patch.object(detector, "_command", side_effect=[OOM, BUG, OK]) as mock_cmd:
                detector._retry_segment(["cmd"], seg_index=1, env={}, match_stem="dummy_match1")

        retry_logs = [r.getMessage() for r in caplog.records if "retrying" in r.getMessage()]
        assert len(retry_logs) == 3
        assert "1/3" in retry_logs[0]
        
    # =========================================================================
    # GROUP 7: run_tracknet_command
    # =========================================================================

    def test_run_empty_segments_writes_placeholder(self, detector, fake_resolver, tmp_path):
        write_segments(fake_resolver, "dummy_match1", {"segments": []})
        save_dir = tmp_path / "shuttle_tracks" / "dummy_match1"

        match_stem, exec_status = detector.run_tracknet_command(
            video_path="videos/dummy_match1.mp4", save_dir=str(save_dir), gpu_id=-1, thread_id=0
        )
        assert match_stem == "dummy_match1"
        assert (save_dir / "segment1" / "dummy_match1_ball.csv").exists()
        assert list(exec_status) == [-1]           # only the match-level entry
        assert exec_status[-1].returncode is ExitCodes.NO_SEGMENTS
        assert exec_status[-1].outcome is SegmentOutcome.FAILED
    
    def test_no_segment_file_run_tracknet_command(self, detector, tmp_path):
        save_dir = tmp_path / "shuttle_tracks" / "dummy_match1"
        match_stem, exec_status = detector.run_tracknet_command(
            video_path="videos/dummy_match1.mp4", save_dir=str(save_dir), gpu_id=-1, thread_id=0
        )
        assert match_stem == "dummy_match1"
        assert not (save_dir / "segment1" / "dummy_match1_ball.csv").exists()
        assert list(exec_status) == [-1]
        assert exec_status[-1].returncode is ExitCodes.NO_FILE_FOUND
        assert exec_status[-1].outcome is SegmentOutcome.FAILED

    def test_segment_outcome(self, detector, tmp_path, fake_resolver):
        write_segments(fake_resolver, "dummy_match1", {"segments": [[0,10], [20, 30], [40, 50]]})
        with patch.object(detector, "_command", side_effect=[OK, BUG, OOM, OOM, OOM, OOM]) as mock_cmd:
            _, exec_status = detector.run_tracknet_command(
                video_path="videos/dummy_match1.mp4", save_dir=str(tmp_path / "out"), gpu_id=-1, thread_id=0
            )
        assert exec_status[0].outcome is SegmentOutcome.SUCCESS
        assert exec_status[1].outcome is SegmentOutcome.FAILED
        assert exec_status[2].outcome is SegmentOutcome.RETRY_EXHAUSTED
        assert mock_cmd.call_count == 6

    def test_success_for_first_retry(self, detector, tmp_path, fake_resolver):
        write_segments(fake_resolver, "dummy_match1", {"segments": [[0, 10]]})
        with patch.object(detector, "_command", side_effect=[OOM, OK]) as mock_cmd:
            _, exec_status = detector.run_tracknet_command(
                video_path="videos/dummy_match1.mp4", save_dir=str(tmp_path / "out"), gpu_id=-1, thread_id=0
            )
        assert exec_status[0].outcome is SegmentOutcome.SUCCESS
        assert mock_cmd.call_count == 2

    def test_retry_limit_zero(self, tmp_path, fake_resolver):
        fake_resolver.configs["dataset_creation.retry_limit"] = 0
        detector = ShuttleDetector()
        write_segments(fake_resolver, "dummy_match1", {"segments": [[0, 10]]})
        with patch.object(detector, "_command", side_effect=[OOM]) as mock_cmd:
            _, exec_status = detector.run_tracknet_command(
                video_path="videos/dummy_match1.mp4", save_dir=str(tmp_path / "out"), gpu_id=-1, thread_id=0
            )        
        assert exec_status[0].outcome is SegmentOutcome.RETRY_EXHAUSTED
        assert mock_cmd.call_count == 1


class TestShuttleExtractionPipeline:

    # =========================================================================
    # GROUP 8: pipeline
    # =========================================================================
    # _summarize only counts. Hand-made input in, numbers out. No mocks needed.

    def test_summarize_counts_each_outcome(self, pipeline):
        results = {
            "dummy_match1": {
                0: OK._replace(outcome=SegmentOutcome.SUCCESS),
                1: OOM._replace(outcome=SegmentOutcome.RETRY_EXHAUSTED),
                2: BUG._replace(outcome=SegmentOutcome.FAILED),
            },
            "dummy_match2": {
                -1: SegmentStatus(ok=False, returncode=ExitCodes.NO_FILE_FOUND,
                                  message="missing", outcome=SegmentOutcome.FAILED),
            },
        }

        (failed_matches, failed_segments, possible_retries,
         total_completed, total_retries, total_fails) = pipeline._summarize(results)

        assert failed_matches == {"dummy_match2": "missing"}
        assert failed_segments == {"dummy_match1": [(2, BUG.message)]}
        assert possible_retries == {"dummy_match1": [1]}
        assert (total_completed, total_retries, total_fails) == (1, 1, 1)

    # run_extraction uses real threads. To test it we swap ThreadPoolExecutor for a
    # fake that runs each job right away and returns an already-finished Future.
    # (The old test mocked `submit` to return nothing, so as_completed waited forever.)

    class FakeExecutor:
        def __init__(self, max_workers=None):
            pass

        # `with FakeExecutor() as executor:` calls these two.
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def submit(self, fn, *args, **kwargs):
            future = Future()
            try:
                future.set_result(fn(*args, **kwargs))
            except Exception as e:
                future.set_exception(e)     # future.result() will re-raise it
            return future

    def test_run_extraction_assigns_gpus_round_robin(self, pipeline, fake_resolver, monkeypatch):
        video_dir = fake_resolver.paths["global.video_dir"]
        for i in range(1, 6):
            (video_dir / f"dummy_match{i}.mp4").touch()     # only the names matter here

        monkeypatch.setattr(shuttle, "ThreadPoolExecutor", self.FakeExecutor)
        monkeypatch.setattr(pipeline, "get_available_gpus", lambda: [0, 1])

        def fake_run(self, video_path, save_dir, gpu_id, thread_id):
            return os.path.splitext(os.path.basename(video_path))[0], {}

        # autospec=True keeps the real signature, so `self` is passed like a real method.
        with patch.object(ShuttleDetector, "run_tracknet_command",
                          autospec=True, side_effect=fake_run) as mock_run:
            pipeline.run_extraction()

        gpus = [c.kwargs["gpu_id"] for c in mock_run.call_args_list]
        assert gpus == [0, 1, 0, 1, 0]

    def test_get_available_gpus(self, pipeline):
        with patch('torch.cuda.is_available', return_value=False):
            AVAILABLE_GPUS = pipeline.get_available_gpus()
        assert AVAILABLE_GPUS == []

        with patch('torch.cuda.is_available', return_value=True):
            with patch('torch.cuda.device_count', return_value=2):
                AVAILABLE_GPUS = pipeline.get_available_gpus()
        
        assert AVAILABLE_GPUS == [0, 1]

    def test_is_processed(self, pipeline, tmp_path):
        save_dir = tmp_path / "dummy_match1"
        assert pipeline._is_processed("dummy_match1", str(save_dir)) is False
        save_dir.mkdir()
        (save_dir / "metadata").mkdir()
        assert pipeline._is_processed("dummy_match1", str(save_dir)) is False
        (save_dir / "segment1").mkdir()
        assert pipeline._is_processed("dummy_match1", str(save_dir)) is True

    
    @pytest.mark.parametrize("processed, expected_calls", [
        ([False, False], 2),   # nothing processed: both run
        ([True, False], 1),    # match1 processed: only match2 runs
        ([True, True], 0),     # both processed: nothing runs
    ])
    def test_run_extraction_skips_processed_match(self, pipeline, processed, expected_calls):
        with patch(f"{SHUTTLE}.ShuttleExtractionPipeline._list_videos", return_value=["dummy_match1.mp4", "dummy_match2.mp4"]), \
            patch(f"{SHUTTLE}.ShuttleExtractionPipeline._is_processed", side_effect=processed), \
            patch(f"{SHUTTLE}.ShuttleExtractionPipeline.get_available_gpus", return_value=[]), \
            patch(f"{SHUTTLE}.ShuttleDetector.run_tracknet_command", return_value=("dummy_match2", {})) as mock_run:
            pipeline.run_extraction()

        assert mock_run.call_count == expected_calls

    def test_run_extraction_survives_worker_crash(self, pipeline, caplog):
        with patch(f"{SHUTTLE}.ShuttleExtractionPipeline._list_videos", return_value=["dummy_match1.mp4"]), \
            patch(f"{SHUTTLE}.ShuttleExtractionPipeline._is_processed", return_value=False), \
            patch(f"{SHUTTLE}.ShuttleExtractionPipeline.get_available_gpus", return_value=[]), \
            patch(f"{SHUTTLE}.ShuttleDetector.run_tracknet_command", side_effect=RuntimeError("boom")):
            pipeline.run_extraction()

        assert "dummy_match1 -- boom" in caplog.text

    def test_list_videos_natural_order(self, pipeline):
        with patch("os.listdir", return_value=["dummy_match10.mp4", "dummy_match2.mp4", "dummy_match1.mp4", "notes.txt"]):
            assert pipeline._list_videos() == ["dummy_match1.mp4", "dummy_match2.mp4", "dummy_match10.mp4"]
