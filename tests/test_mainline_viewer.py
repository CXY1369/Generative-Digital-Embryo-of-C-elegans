import importlib.util
from pathlib import Path

import pytest


def test_only_viewer_assets_and_r1_frames_are_served():
    path = Path(__file__).resolve().parents[1] / "viewer/serve_mainline.py"
    spec = importlib.util.spec_from_file_location("serve_mainline", path)
    server = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(server)
    assert server.asset_path("/") == server.REPO / "viewer/mainline.html"
    assert server.asset_path("/r1/force_off/frame_005.glb") == (
        server.REPO / "runs/mainline_dev/r1/force_off/frame_005.glb"
    )
    for request in ("/data/raw_archive", "/r1/../other", "/r1/%2e%2e/index.json",
                    "/runs/mainline_dev/r1/trajectories.csv", "/viewer/index.html"):
        with pytest.raises(FileNotFoundError):
            server.asset_path(request)
