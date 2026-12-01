"""Approximate georeferencing of pixel positions.

METHOD (documented assumption, NOT a survey-grade solution)
-----------------------------------------------------------
* The image is assumed to be a nadir (straight-down), north-up view.
* The image CENTRE pixel corresponds to the user-supplied latitude/longitude.
* The user supplies the estimated ground width covered by the image (metres).
  Ground height follows from the image aspect ratio (square pixels assumed).
* metres_per_pixel = footprint_width_m / image_width_px
* east offset  = (x - W/2) * metres_per_pixel
  north offset = (H/2 - y) * metres_per_pixel
* Offsets are converted to degrees with a spherical-earth approximation:
  1 deg latitude ~ 111,320 m, 1 deg longitude ~ 111,320 * cos(lat) m.

ACCURACY: Not validated. Real accuracy would need UAV GNSS, camera
orientation (roll/pitch/yaw), camera intrinsics, terrain and ground-control
points. All coordinates produced here are APPROXIMATE and no positional
accuracy figure is claimed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

M_PER_DEG_LAT = 111_320.0


@dataclass
class GeoConfig:
    lat: float
    lon: float
    footprint_width_m: float
    img_w: int
    img_h: int

    @property
    def m_per_px(self) -> float:
        return self.footprint_width_m / max(1, self.img_w)

    @property
    def footprint_height_m(self) -> float:
        return self.m_per_px * self.img_h

    def pixel_to_latlon(self, x: float, y: float) -> tuple[float, float]:
        east = (x - self.img_w / 2.0) * self.m_per_px
        north = (self.img_h / 2.0 - y) * self.m_per_px
        dlat = north / M_PER_DEG_LAT
        dlon = east / (M_PER_DEG_LAT * max(1e-6, math.cos(math.radians(self.lat))))
        return self.lat + dlat, self.lon + dlon

    def offset_m_to_latlon(self, east_m: float, north_m: float) -> tuple[float, float]:
        dlat = north_m / M_PER_DEG_LAT
        dlon = east_m / (M_PER_DEG_LAT * max(1e-6, math.cos(math.radians(self.lat))))
        return self.lat + dlat, self.lon + dlon

    def bounds(self) -> list[list[float]]:
        """[[south, west], [north, east]] of the assumed image footprint."""
        sw = self.pixel_to_latlon(0, self.img_h)
        ne = self.pixel_to_latlon(self.img_w, 0)
        return [[sw[0], sw[1]], [ne[0], ne[1]]]


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


COORD_DISCLAIMER = (
    "Coordinates are APPROXIMATE: derived from the user-supplied centre point and "
    "estimated ground footprint assuming a nadir, north-up image. Not validated "
    "against ground truth; no accuracy figure is claimed."
)
