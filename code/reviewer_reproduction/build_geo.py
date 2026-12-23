"""Rebuild geo.csv from the Natural Earth release identified in geo.md."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


SHA256 = "4caf607838c3cfd211a52edda259e315513390a717a11067c5eb280f766cfb78"

# Original numeric keys matched to Natural Earth's ADM0_A3 codes. TKL is
# assigned to two polygons split out of NZL, see read_boundaries.
CROSSWALK = """
6 CHN 7 PRK 8 TWN 10 KHM 11 IDN 12 LAO 13 MYS 14 MDV 15 MMR 16 PHL
17 LKA 18 THA 19 TLS 20 VNM 22 FJI 23 KIR 24 MHL 25 FSM 26 PNG 27 WSM
28 SLB 29 TON 30 VUT 33 ARM 34 AZE 35 GEO 36 KAZ 37 KGZ 38 MNG 39 TJK
40 TKM 41 UZB 43 ALB 44 BIH 45 BGR 46 HRV 47 CZE 48 HUN 49 MKD 50 MNE
51 POL 52 ROU 53 SRB 54 SVK 55 SVN 57 BLR 58 EST 59 LVA 60 LTU 61 MDA
62 RUS 63 UKR 66 BRN 67 JPN 68 KOR 69 SGP 71 AUS 72 NZL 74 AND 75 AUT
76 BEL 77 CYP 78 DNK 79 FIN 80 FRA 81 DEU 82 GRC 83 ISL 84 IRL 85 ISR
86 ITA 87 LUX 88 MLT 89 NLD 90 NOR 91 PRT 92 ESP 93 SWE 94 CHE 95 GBR
97 ARG 98 CHL 99 URY 101 CAN 102 USA 105 ATG 106 BHS 107 BRB 108 BLZ
109 CUB 110 DMA 111 DOM 112 GRD 113 GUY 114 HTI 115 JAM 116 LCA 117 VCT
118 SUR 119 TTO 121 BOL 122 ECU 123 PER 125 COL 126 CRI 127 SLV 128 GTM
129 HND 130 MEX 131 NIC 132 PAN 133 VEN 135 BRA 136 PRY 139 DZA 140 BHR
141 EGY 142 IRN 143 IRQ 144 JOR 145 KWT 146 LBN 147 LBY 148 MAR 149 PSX
150 OMN 151 QAT 152 SAU 153 SYR 154 TUN 155 TUR 156 ARE 157 YEM 160 AFG
161 BGD 162 BTN 163 IND 164 NPL 165 PAK 168 AGO 169 CAF 170 COG 171 COD
172 GNQ 173 GAB 175 BDI 176 COM 177 DJI 178 ERI 179 ETH 180 KEN 181 MDG
182 MWI 183 MUS 184 MOZ 185 RWA 186 SYC 187 SOM 189 TZA 190 UGA 191 ZMB
193 BWA 194 LSO 195 NAM 196 ZAF 197 SWZ 198 ZWE 200 BEN 201 BFA 202 CMR
203 CPV 204 TCD 205 CIV 206 GMB 207 GHA 208 GIN 209 GNB 210 LBR 211 MLI
212 MRT 213 NER 214 NGA 215 STP 216 SEN 217 SLE 218 TGO 298 ASM 305 BMU
320 COK 349 GRL 351 GUM 367 MCO 369 NRU 374 NIU 376 MNP 380 PLW 385 PRI
393 KNA 396 SMR 413 TKL 416 TUV 422 VIR 435 SDS 522 SDN
""".split()
LOCATIONS = dict(zip(map(int, CROSSWALK[::2]), CROSSWALK[1::2]))


def read_boundaries(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("The file hash differs from the Natural Earth release in geo.md")
    shapes = {}
    for record in json.loads(data)["features"]:
        geometry = record["geometry"]
        polys = geometry["coordinates"]
        if geometry["type"] == "Polygon":
            polys = [polys]
        code = record["properties"]["ADM0_A3"]
        shapes[code] = polys
    shapes["TKL"] = []
    shapes["NZL"], old_nzl = [], shapes["NZL"]
    for polygon in old_nzl:
        lon, lat = np.mean(polygon[0], axis=0)
        target = "TKL" if -174 < lon < -170 and -11 < lat < -8 else "NZL"
        shapes[target].append(polygon)
    assert len(shapes["TKL"]) == 2
    return shapes


def ring_moment(ring):
    """Integral of the unit radial vector over a minor spherical polygon."""
    lon, lat = np.deg2rad(np.asarray(ring)).T
    xyz = np.column_stack([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)])
    assert np.array_equal(xyz[0], xyz[-1])
    a, b = xyz[:-1], xyz[1:]
    cross = np.cross(a, b - a)
    lengths = np.linalg.norm(cross, axis=1)
    angles = np.arctan2(lengths, (a*b).sum(axis=1))
    scales = np.divide(angles, lengths, out=np.ones_like(angles), where=lengths > 0)
    moment = (cross * scales[:, None]).sum(axis=0) / 2
    return moment if np.dot(moment, xyz.mean(axis=0)) >= 0 else -moment


def center(polygons):
    xyz = np.zeros(3)
    for poly in polygons:
        xyz += ring_moment(poly[0])
        for hole in poly[1:]:
            xyz -= ring_moment(hole)
    x, y, z = xyz / np.linalg.norm(xyz)
    return np.rad2deg([np.arctan2(z, np.hypot(x, y)), np.arctan2(y, x)])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("geojson", type=Path)
    ap.add_argument("--out", type=Path, default=Path(__file__).with_name("geo.csv"))
    args = ap.parse_args()
    shapes = read_boundaries(args.geojson)
    assert len(LOCATIONS) == len(set(LOCATIONS.values())) == 204
    rows = []
    for key, code in LOCATIONS.items():
        lat, lon = center(shapes[code])
        assert -90 <= lat <= 90 and -180 <= lon <= 180
        rows.append([key, f"{lat:.6f}", f"{lon:.6f}", f"NE_5.1.2_{code}"])
    assert len({tuple(row[1:3]) for row in rows}) == 204
    with args.out.open("w", encoding="utf-8", newline="") as dest:
        writer = csv.writer(dest, lineterminator="\n")
        writer.writerow(["location_id", "lat", "lon", "source"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
