#!/usr/bin/env python3
"""Serve only the mainline viewer, its bundled libraries, and the R1 GLBs."""

import argparse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

REPO = Path(__file__).resolve().parents[1]
VENDOR = "vendor/three-0.170.0/"
STATIC = frozenset({
    "/mainline.html", "/mainline.js",
    *(f"/{VENDOR}{path}" for path in (
        "build/three.module.js",
        "examples/jsm/loaders/GLTFLoader.js",
        "examples/jsm/controls/OrbitControls.js",
        "examples/jsm/utils/BufferGeometryUtils.js",
    )),
})


def asset_path(request_path):
    path = unquote(urlsplit(request_path).path)
    if path == "/":
        path = "/mainline.html"
    if path in STATIC:
        allowed = REPO / "viewer" / path[1:]
    elif path == "/r1/index.json" or re.fullmatch(r"/r1/(force_on|force_off|observed)/frame_[0-9]+\.glb", path):
        allowed = REPO / "runs/mainline_dev" / path[1:]
    else:
        raise FileNotFoundError(path)
    if allowed.resolve() != allowed:
        raise FileNotFoundError(path)
    return allowed


class R1Handler(SimpleHTTPRequestHandler):
    def send_head(self):
        try:
            path = asset_path(self.path)
        except FileNotFoundError:
            self.send_error(404)
            return None
        if not path.is_file():
            self.send_error(404)
            return None
        return super().send_head()

    def translate_path(self, path):
        return str(asset_path(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), R1Handler) as server:
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
