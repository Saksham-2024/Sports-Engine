import os
import cv2
import json
import pytest
import pathlib
import numpy as np
import pandas as pd
from ultralytics import YOLO
from src.core.utils.configs import PathResolver
from src.core.extraction.players import PlayerDetector, PlayerExtractionPipeline

class TestPlayerDetector:
    
    @pytest.fixture
    def frame(self):
        return np.random.randint(0, 256, size=(1080, 1920, 3), dtype=np.uint8)

    @pytest.fixture
    def detector(self):
        resolver = PathResolver()
        model_path = str(resolver.get_path("models.yolo"))
        homography = np.zeros((3,3))
        return PlayerDetector(model_path, homography)

    def test__init__(self, detector):
        assert isinstance(detector, PlayerDetector)
        assert detector.yolo is not None
        assert detector.H is not None
    
    def test__pixel_to_court(self, detector, x=500, y=700):
        ret = detector._pixel_to_court(x, y)
        print(ret, type(ret))
        assert ret is not None

    def test__is_on_court(self, detector):
        ret = detector._is_on_court(5, 7)
        assert ret is True
        ret = detector._is_on_court(-1, 7)
        assert ret is False
        ret = detector._is_on_court(5, -2)
        assert ret is False
        ret = detector._is_on_court(7, 7)
        assert ret is False
        ret = detector._is_on_court(5, 14)
        assert ret is False
    
    # this is integration test of yolo_predict and _heal_player_coords
    def test_yolo_predict(self, detector, frame):
        row = detector.yolo_predict(frame=frame, frame_idx=0)
        assert len(row) == 13
        assert row['frame'] == 0
        assert None in [row['p1_cx'], row['p1_cy'], row['p2_cx'], row['p2_cy']]
        assert None in [row['p1x1'], row['p1y1'], row['p1x2'], row['p1y2'], row['p2x1'], row['p2y1'], row['p2x2'], row['p2y2']]
        
class TestPlayerExtractionPipeline:
    
    @pytest.fixture
    def pipeline(self):
        return PlayerExtractionPipeline()
    
    def dummy_video(self, filename, frames=100, width=1920, height=1080):
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(filename, fourcc, 25.0, (width, height))
        for i in range(frames):
            color = (i % 255, 128, 255 - (i % 255)) # Slowly changing BGR color
            frame = np.full((height, width, 3), color, dtype=np.uint8)
            cv2.putText(frame, f"Frame: {i}", (100, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            out.write(frame)
        out.release()
        return filename
        
    # integration test of __init__ and _load_homography_matrices
    def test__init__(self, pipeline):
        assert isinstance(pipeline, PlayerExtractionPipeline)
        assert isinstance(pipeline.yolo, YOLO)
        assert isinstance(pipeline.video_dir, pathlib.Path)
        assert isinstance(pipeline.segments_dir, pathlib.Path)
        assert isinstance(pipeline.homography_cache, pathlib.Path)
        assert isinstance(pipeline.player_tracks_dir, pathlib.Path)
        assert isinstance(pipeline.matrices, dict)
        
    def test__init__negative_path(self):
        pipeline = PlayerExtractionPipeline()
        pipeline.homography_cache = "/non/existent/path"
        # Use pytest.raises to verify the exception is thrown
        with pytest.raises(FileNotFoundError):
            pipeline._load_homography_matrices()
    
    def test__natural_sort_key(self, pipeline):
        mock_data = ["video1.mp4", "video12.mp4", "video2.mp4"]
        sorted_data = sorted(mock_data, key=pipeline._natural_sort_key)
        assert sorted_data == ["video1.mp4", "video2.mp4", "video12.mp4"]
        
    def test__setup_capture_head(self, pipeline):
        cap = pipeline._setup_capture_header("/temp_vid.mp4")
        assert cap is None
        file = self.dummy_video("/home/saksham/projects and programming/BTech_Project/src/core/tests/unit_tests/extraction/dummy_match.mp4")
        cap = pipeline._setup_capture_header(file)
        assert cap is not None
        cap.release()
        os.remove(file)
    
    def test__total_frames(self, pipeline):
        file = self.dummy_video("/home/saksham/projects and programming/BTech_Project/src/core/tests/unit_tests/extraction/dummy_match.mp4")
        cap = pipeline._setup_capture_header(file)
        assert pipeline._total_frames(cap) == 100
        cap.release()
        os.remove(file)
    
    def test__seek_exact(self, pipeline):
        file = self.dummy_video("/home/saksham/projects and programming/BTech_Project/src/core/tests/unit_tests/extraction/dummy_match.mp4")
        cap = pipeline._setup_capture_header(file)
        pipeline._seek_exact(cap, 50)
        assert int(cap.get(cv2.CAP_PROP_POS_FRAMES)) == 50
        pipeline._seek_exact(cap, 25)
        assert int(cap.get(cv2.CAP_PROP_POS_FRAMES)) == 25
        pipeline._seek_exact(cap, 76)
        assert int(cap.get(cv2.CAP_PROP_POS_FRAMES)) == 76
        pipeline._seek_exact(cap, 0)
        assert int(cap.get(cv2.CAP_PROP_POS_FRAMES)) == 0
        pipeline._seek_exact(cap, 1000)
        assert int(cap.get(cv2.CAP_PROP_POS_FRAMES)) == 99 # 0 based indexing
        
        cap.release()
        os.remove(file)
    
    def test__get_segment(self, pipeline):
        segs = pipeline._get_segments("match2")
        assert segs is not None
        assert isinstance(segs, list)
        segs = pipeline._get_segments("match69")
        assert segs is None
    
    # def test__loop(self, pipeline):
    #     ...
    
    def test__write_data(self, pipeline):
        pipeline._write_data([], "match69")
        path = pipeline.player_tracks_dir / "match69_players.json"
        assert path.exists()
        with open(path, "r") as f:
            data = json.load(f)
        assert data == {"rally": []}
        os.remove(path)

        pipeline._write_data(
            [
                {
                    "segment": [1, 2],
                    "positions": [
                        {
                            "frame": 8320,
                            "p1_cx": None,
                            "p1_cy": None,
                            "p1x1": None,
                            "p1y1": None,
                            "p1x2": None,
                            "p1y2": None,
                            "p2_cx": None,
                            "p2_cy": None,
                            "p2x1": None,
                            "p2y1": None,
                            "p2x2": None,
                            "p2y2": None
                        }
                    ]
                }
            ], "match69")
        path = pipeline.player_tracks_dir / "match69_players.json"
        assert path.exists()
        with open(path, "r") as f:
            data = json.load(f)
        assert data == {
            "rally": [
                {
                    "segment": [1, 2],
                    "positions": [
                        {
                            "frame": 8320,
                            "p1_cx": None,
                            "p1_cy": None,
                            "p1x1": None,
                            "p1y1": None,
                            "p1x2": None,
                            "p1y2": None,
                            "p2_cx": None,
                            "p2_cy": None,
                            "p2x1": None,
                            "p2y1": None,
                            "p2x2": None,
                            "p2y2": None
                        }
                    ]
                }
            ]
        }
        os.remove(path)
    
    # def test__run(self, pipeline):
    #     ...
        


    
    


        
        
        
