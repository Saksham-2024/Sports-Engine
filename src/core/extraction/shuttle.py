import re
import os
import json
import torch 
import itertools
import subprocess
import pandas as pd
from tqdm import tqdm
from typing import NamedTuple
from enum import IntEnum, Enum
from src.core.utils.logger import get_logger
from src.core.utils.configs import PathResolver
from concurrent.futures import ThreadPoolExecutor, as_completed

def _is_retryable(returncode, msg):
    if returncode < 0 or any(term in msg.lower() for term in ["OOM", "out of memory"]):
        return True
    else:
        return False

class ExitCodes(IntEnum):
    NO_SEGMENTS = 10
    NO_FILE_FOUND = 11 
    NO_PERMISSION = 12  
    JSON_DECODE_ERROR = 13
    VALUE_ERROR = 14
    TYPE_ERROR = 15
    OS_ERROR = 16
    WORKER_CRASHED = 17
    ENCODING_ERROR = 18

class DataLoadError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code
        self.message = message

class SegmentOutcome(Enum):
    SUCCESS = "success"
    FAILED = "failed"
    RETRY_EXHAUSTED = "retry_exhausted"

class SegmentStatus(NamedTuple):
    ok: bool
    returncode: int
    message: str
    outcome: SegmentOutcome | None = None

class ShuttleDetector:
    def __init__(self):
        self.resolver = PathResolver()
        self.tracknet_path = self.resolver.get_path("models.tracknet")
        self.tracknet_exe = os.path.join(self.resolver.get_path("models.tracknet_venv"), "bin", "python")
        self.logger = get_logger(f"{__name__}.{type(self).__name__}")
        self.retry_limit = self.resolver.get_config("dataset_creation.retry_limit")

        if not os.path.exists(os.path.join(self.tracknet_path, "predict.py")):
            raise FileNotFoundError(f"Tracknet predict.py not found at {self.tracknet_path}")
        if not os.path.exists(self.tracknet_exe):
            raise FileNotFoundError(f"Tracknet Interpreter not found at {self.tracknet_exe}")

    def _load_segments(self, match_stem):
        segment_file = os.path.join(self.resolver.get_path("dataset_creation.segments_dir"), f"{match_stem}.json")
        try:
            with open(segment_file, 'r', encoding="utf-8") as f:
                data = json.load(f)
                if not isinstance(data, dict) or not isinstance(data.get("segments"), list):
                    raise DataLoadError(ExitCodes.VALUE_ERROR, "JSON must be an object containing a 'segments' list")

                segments = data["segments"]

                for i, v in enumerate(segments):
                    if not isinstance(v, (list, tuple)) or len(v) != 2:
                        raise DataLoadError(ExitCodes.TYPE_ERROR, f"Segment at index {i} must have exactly 2 elements in a list/tuple, got: {v}. Match {match_stem}")
                    if not all (isinstance(x, int) and not isinstance(x,bool) for x in v):
                        raise DataLoadError(ExitCodes.TYPE_ERROR, f"either start or end value for segment number {i + 1} at index {i} is not an integer. Match {match_stem}")
                    if v[0] >= v[1] or v[0] < 0:
                        raise DataLoadError(ExitCodes.VALUE_ERROR, f"Invalid range at index {i}: start ({v[0]}) >= end ({v[1]}) or start ({v[0]}) < 0. Match {match_stem}")

        except FileNotFoundError:
            msg = f"Segment file for match {match_stem} not found at {segment_file}"
            raise DataLoadError(ExitCodes.NO_FILE_FOUND, msg)
            
        except UnicodeDecodeError:
            msg = f"Segment file is not encoded using 'utf-8' encoding"
            raise DataLoadError(ExitCodes.ENCODING_ERROR, msg)

        except PermissionError:
            msg = f"No permission to read file: {segment_file}"
            raise DataLoadError(ExitCodes.NO_PERMISSION, msg)
            
        except json.JSONDecodeError as e:
            msg = f"Invalid JSON format at line {e.lineno} at column {e.colno} for match {match_stem}. \n Error: {e.msg}"
            raise DataLoadError(ExitCodes.JSON_DECODE_ERROR, msg)
            
        except OSError as e:
            msg = f"Error for file {segment_file}: {e}"
            raise DataLoadError(ExitCodes.OS_ERROR, msg)

        except ValueError as e:
            raise DataLoadError(ExitCodes.VALUE_ERROR, str(e))
        
        return segments
    
    def _write_placeholder(self, save_dir, match_stem):
        segment_dir = os.path.join(save_dir, "segment1")
        os.makedirs(segment_dir, exist_ok=True)

        df = pd.DataFrame(columns=['Frame', 'Visibility', 'X', 'Y'])
        df.to_csv(os.path.join(segment_dir, f'{match_stem}_ball.csv'), index=False)
    
    def _build_env(self, gpu_id):
        env = os.environ.copy()
        if gpu_id != -1:
            env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
        return env
    
    def _build_command(self, video_path, seg_dir, seg, median_file):
        command = [
            self.tracknet_exe, "predict.py",
            "--video_file", video_path,
            "--tracknet_file", "ckpts/TrackNet_best.pt",
            "--inpaintnet_file", "ckpts/InpaintNet_best.pt",
            "--save_dir", seg_dir,
            "--batch_size", str(self.resolver.get_config("tracknet.inference.batch_size")), 
            "--large_video",
            "--video_range", f"{seg[0]},{seg[1]}",
            "--median_file", median_file
        ]
        return command

    def _command(self, command, seg_index, env):

        result = subprocess.run(
            command,
            cwd=self.tracknet_path,
            check=False,
            capture_output=True,
            text=True,
            env=env
        )
        
        if result.returncode == 0:
            self.logger.debug(f"Processed segment {seg_index + 1} (segment index: {seg_index}) successfully.")
            return SegmentStatus(ok=True, returncode=result.returncode, message=f"Processed segment {seg_index + 1} (segment index: {seg_index}) successfully.")
        else:
            self.logger.warning(f"Failed at segment {seg_index+1} (segment index: {seg_index}), Return Code: {result.returncode}, Reason: {result.stderr}")
            return SegmentStatus(ok=False, returncode=result.returncode, message=f"Failed at segment {seg_index+1} (segment index: {seg_index}), Return Code: {result.returncode}, Reason: {result.stderr}")
    
    def _retry_segment(self, cmd, seg_index, env, match_stem):
        for i in range(self.retry_limit):
            self.logger.warning(f"retrying {match_stem} segment {seg_index + 1} (segment index: {seg_index}) - {i + 1}/{self.retry_limit}")
            re_status = self._command(cmd, seg_index, env)
            if re_status.ok:
                return re_status        
        return re_status

    def run_tracknet_command(self, video_path, save_dir, gpu_id, thread_id):
        os.makedirs(save_dir, exist_ok=True)
        match_stem = os.path.splitext(os.path.basename(video_path))[0]
        
        # csv validation for segments file 
        exec_status = {}
        success, fail, retry = 0, 0, 0
        try:
            segments = self._load_segments(match_stem)
        except DataLoadError as e:
            self.logger.error(f"{e.code.name}\n{e.message}")
            exec_status[-1] = SegmentStatus(ok=False, returncode=e.code, message=e.message,outcome=SegmentOutcome.FAILED )
            return match_stem, exec_status
        
        if not segments:
            self._write_placeholder(save_dir, match_stem)
            self.logger.error(f"No segments found in json file for {match_stem}")
            exec_status[-1] = SegmentStatus(ok=False, returncode=ExitCodes.NO_SEGMENTS, message="No segments found in json file", outcome=SegmentOutcome.FAILED)
            return match_stem, exec_status

        # Global median array saved safely out of the way for re-use
        median_file = os.path.join(save_dir, "metadata", f"{match_stem}_median.npz")
        env = self._build_env(gpu_id)
        for seg_index, seg in enumerate(tqdm(segments, desc=f"{match_stem} (GPU {gpu_id})", position=thread_id, leave=False)):
            seg_dir = os.path.join(save_dir, f"segment{seg_index+1}")
            os.makedirs(seg_dir, exist_ok=True)
            
            cmd = self._build_command(video_path, seg_dir, seg, median_file)
            status = self._command(cmd, seg_index, env)
            if status.ok:
                success += 1
                status = status._replace(outcome=SegmentOutcome.SUCCESS)
            elif not _is_retryable(status.returncode, status.message):
                status = status._replace(outcome=SegmentOutcome.FAILED)
                fail += 1
            else:
                if self.retry_limit > 0:
                    status = self._retry_segment(cmd, seg_index, env, match_stem)
                if status.ok:
                    success += 1
                    status = status._replace(outcome=SegmentOutcome.SUCCESS)
                else:
                    retry += 1
                    status = status._replace(outcome=SegmentOutcome.RETRY_EXHAUSTED)
                        
            exec_status[seg_index] = status

        self.logger.info(f"Match {match_stem} status: {success}/{fail + retry + success} success, {fail} fails, {retry} can be retried")
        return match_stem, exec_status
    
class ShuttleExtractionPipeline:
    def __init__(self):
        self.resolver = PathResolver()
        self.logger = get_logger(f"{__name__}.{type(self).__name__}")
        self.video_dir = self.resolver.get_path("global.video_dir")
        self.segments_dir = self.resolver.get_path("dataset_creation.segments_dir")
        self.shuttle_tracks_dir = self.resolver.get_path("dataset_creation.shuttle_tracks_dir")
        self.max_parallel_matches = self.resolver.get_config("dataset_creation.max_parallel_matches")
        os.makedirs(self.shuttle_tracks_dir, exist_ok=True)
    
    def _natural_sort_key(self, s):
        return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', s)]

    def get_available_gpus(self):
        """Returns list of GPU IDs available for use."""
        if torch.cuda.is_available():
            try:
                count = torch.cuda.device_count()
                list_of_gpus = list(range(count))
                self.logger.info(f"Detected {count} GPU(s): {list_of_gpus}")
                return list_of_gpus
            except Exception as e:
                # Fallback: assume no GPU
                self.logger.warning(f"Error {e} encountered while listing available GPU's. Fallback to CPU")
                return []
        else:
            self.logger.info("No GPU detected. Running on CPU.")
            return []

    def _list_videos(self):
        match_vids = sorted(
            [f for f in os.listdir(self.video_dir) if f.lower().endswith(('.mp4', '.avi', '.mov'))],
            key=self._natural_sort_key
        )
        return match_vids

    def _is_processed(self, match_stem, save_tracks_dir):
        if os.path.exists(save_tracks_dir) and any(os.path.isdir(os.path.join(save_tracks_dir, d)) for d in os.listdir(save_tracks_dir) if d.startswith("segment")):
            self.logger.info(f" Skipping {match_stem} (already processed)")
            return True
        return False
    
    def _summarize(self, results):
        total_completed = 0
        failed_segments = {}
        failed_matches = {}
        possible_retries = {}
        total_retries = 0
        total_fails = 0
        for match_stem, exec_status in results.items():
            for seg_ind, status in exec_status.items():
                if seg_ind == -1:
                    failed_matches[match_stem] = status.message
                elif status.outcome is SegmentOutcome.SUCCESS:
                    total_completed += 1
                elif status.outcome is SegmentOutcome.RETRY_EXHAUSTED:
                    possible_retries.setdefault(match_stem, []).append(seg_ind)
                    total_retries += 1
                else:
                    failed_segments.setdefault(match_stem, []).append((seg_ind, status.message))        
                    total_fails += 1
            
        return (failed_matches, failed_segments, possible_retries, total_completed, total_retries, total_fails)

    def run_extraction(self):
        match_vids = self._list_videos()

        AVAILABLE_GPUS = self.get_available_gpus()
        
        gpu_cycle = itertools.cycle(AVAILABLE_GPUS or [-1])
        tasks = {}  # Map (future -> match info) for progress tracking
        results = {}
        shuttle_detector = ShuttleDetector()
        with ThreadPoolExecutor(max_workers=self.max_parallel_matches) as executor:
            
            # Submit all matches
            for thread_id, m in enumerate(match_vids):
                match_stem = os.path.splitext(m)[0]
                video_path = os.path.join(self.video_dir, m)
                save_tracks_dir = os.path.join(self.shuttle_tracks_dir, match_stem)
                
                if self._is_processed(match_stem, save_tracks_dir):
                    continue
                
                gpu_id = next(gpu_cycle)

                # Position the progress bar based on logical thread slot
                slot_id = thread_id % self.max_parallel_matches
                future = executor.submit(shuttle_detector.run_tracknet_command,
                    video_path=video_path,
                    save_dir=save_tracks_dir,
                    gpu_id=gpu_id,
                    thread_id=slot_id
                )
                tasks[future] = (match_stem, gpu_id)
            
            # Track completion
            for future in as_completed(tasks):
                match_stem, gpu_id = tasks[future]
                try:
                    match_stem, exec_status = future.result()
                    results[match_stem] = exec_status
                except Exception as e:
                    results[match_stem] = {-1: SegmentStatus(ok=False, returncode=ExitCodes.WORKER_CRASHED, message=str(e),outcome=SegmentOutcome.FAILED)}
                    self.logger.exception(f"Match {match_stem} -- {str(e)}")
                
        failed_matches, failed_segments, possible_retries, total_completed, total_retries, total_fails = self._summarize(results)
        self.logger.info(f"Total segments processed successfully {total_completed} across {len(results) - len(failed_matches)} processed videos")

        if total_fails > 0 or len(failed_matches) > 0:
            self.logger.info(f"\n A total of {(total_fails)} segments failed and {len(failed_matches)} matches failed")
        
        if total_retries > 0:
            self.logger.warning(f"Total {total_retries} segments can still be retried.")

        self.logger.info("\n All matches processed!")
