"""Contract checks for the viewer's palette and offline vendor files."""

import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import re
from urllib.parse import urlsplit

import pytest


VIEWER = Path(__file__).resolve().parents[1] / "viewer"
FOUNDERS = {
    "AB": "#479d90", "MS": "#cc8d53", "E": "#6e9e4e", "C": "#7194d1",
    "D": "#ab7fbd", "P4": "#cf727c", "early": "#c8ab60", "unnamed": "#8b9697",
}
AB_FAMILIES = ("ABal", "ABar", "ABpl", "ABpr")


def srgb_to_lab(hex_color):
    assert re.fullmatch(r"#[0-9a-fA-F]{6}", hex_color), hex_color
    rgb = [int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    r, g, b = [
        v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
        for v in rgb
    ]
    xyz = (
        (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047,
        0.2126729 * r + 0.7151522 * g + 0.0721750 * b,
        (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883,
    )
    delta = 6 / 29
    x, y, z = [
        v ** (1 / 3) if v > delta ** 3 else v / (3 * delta ** 2) + 4 / 29
        for v in xyz
    ]
    return 116 * y - 16, 500 * (x - y), 200 * (y - z)


def circular_difference(first, second):
    difference = abs(first - second) % 360
    return min(difference, 360 - difference)


def circular_mean(first, second):
    a, b = map(math.radians, (first, second))
    return math.degrees(math.atan2(math.sin(a) + math.sin(b), math.cos(a) + math.cos(b))) % 360


def test_color_math():
    assert srgb_to_lab("#ffffff")[0] == pytest.approx(100, abs=0.01)
    assert srgb_to_lab("#000000")[0] == 0
    assert srgb_to_lab("#ff0000") == pytest.approx((53.24, 80.09, 67.20), abs=0.05)
    assert circular_difference(350, 10) == 20
    assert circular_difference(circular_mean(350, 10), 0) == pytest.approx(0)


@pytest.fixture
def palette():
    return json.loads((VIEWER / "palette.json").read_text(encoding="utf-8"))


def test_founder_and_ab8_keys(palette):
    assert palette["founder"] == FOUNDERS
    assert set(palette["ab8"]) == {family + branch for family in AB_FAMILIES for branch in "ap"}


def test_color_distances(palette):
    colors = {name: srgb_to_lab(color) for name, color in (palette["founder"] | palette["ab8"]).items()}
    old_pairs = []
    for first, second in combinations(colors, 2):
        distance = math.dist(colors[first], colors[second])
        if first in palette["ab8"] or second in palette["ab8"]:
            assert distance >= 12, (first, second, distance)
        else:
            old_pairs.append((distance, first, second))
    distance, first, second = min(old_pairs)
    print(f"Minimum founder ΔE76: {first}/{second} {distance:.3f}")


def test_ab8_lightness_and_hues(palette):
    mean_hues = {}
    for family in AB_FAMILIES:
        (dark, a1, b1), (light, a2, b2) = [
            srgb_to_lab(palette["ab8"][family + branch]) for branch in "ap"
        ]
        h1, h2 = [math.degrees(math.atan2(b, a)) % 360 for a, b in ((a1, b1), (a2, b2))]
        assert light - dark >= 12, family
        assert circular_difference(h1, h2) <= 25, family
        mean_hues[family] = circular_mean(h1, h2)
    for first, second in combinations(mean_hues, 2):
        assert circular_difference(mean_hues[first], mean_hues[second]) >= 40, (first, second)


def test_vendor_inventory_and_sha256():
    vendor = VIEWER / "vendor"
    manifest = vendor / "SHA256SUMS"
    entries = {}
    for line in manifest.read_text(encoding="ascii").splitlines():
        expected, relative = line.split(maxsplit=1)
        assert relative not in entries
        entries[relative] = expected
    files = {path.relative_to(vendor).as_posix(): path
             for path in vendor.rglob("*") if path.is_file() and path != manifest}
    assert entries.keys() == files.keys()
    for relative, path in files.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entries[relative], relative


def test_viewer_has_no_remote_urls():
    for path in VIEWER.rglob("*"):
        if path.suffix not in {".js", ".html", ".css"} or "vendor" in path.relative_to(VIEWER).parts:
            continue
        for url in re.findall(r"""https?://[^\s"'<>]+""", path.read_text(encoding="utf-8"), re.I):
            assert urlsplit(url).hostname in {"127.0.0.1", "localhost", "www.w3.org"}, (path, url)
