"""Step 3: points for the November QC polygons, and the Earth Engine script that samples them.

One point per polygon: the mean of the outer-ring vertices (first part of a multipolygon), as for the original QC set.
Each polygon is also matched to the nearest original QC polygon, to flag overlaps and label conflicts.

Usage:
  python step3_qc_nov_script.py <cropin_qc_data_forest_plantation_nov.geojson> <master_features_v3.csv> <out folder>
Writes (both hold Cropin's QC locations: keep local, never commit):
  qc_nov_points.csv   labels, area, and the overlap flags
  qc_nov_gee.js       paste into the Earth Engine Code Editor, Run, then "Run all" in the Tasks tab
"""
import json
import os
import sys
import numpy as np
import pandas as pd

GEOJSON, V3, OUT = sys.argv[1:4]
HERE = os.path.dirname(os.path.abspath(__file__))

rows = []
for i, f in enumerate(json.load(open(GEOJSON))['features']):
    geom = f['geometry']
    parts = [geom['coordinates']] if geom['type'] == 'Polygon' else geom['coordinates']
    ring = parts[0][0]
    xs, ys = np.array([p[0] for p in ring]), np.array([p[1] for p in ring])
    lat0 = np.deg2rad(ys.mean())
    area = 0
    for part in parts:                                   # shoelace area of each outer ring, in m2
        r = np.array(part[0])
        xx, yy = r[:, 0] * 111320 * np.cos(lat0), r[:, 1] * 110540
        area += abs(np.dot(xx[:-1], yy[1:]) - np.dot(xx[1:], yy[:-1])) / 2
    label = f['properties']['qc_label']
    rows.append(dict(nid=i, uid=f'nov_{i}', lon=xs[:-1].mean(), lat=ys[:-1].mean(), qc_label=label,
                     label=int(label == 'plantation'), area_ha=area / 1e4, n_parts=len(parts)))
N = pd.DataFrame(rows)

# nearest original QC polygon (centroid distance in metres)
Q = pd.read_csv(V3).query("set == 'qc'")
d = np.hypot((N.lon.values[:, None] - Q.lon.values[None]) * 111320 * np.cos(np.deg2rad(N.lat.values[:, None])),
             (N.lat.values[:, None] - Q.lat.values[None]) * 110540)
nearest = d.argmin(1)
N['near_old_m'] = d.min(1).round(1)
N['near_old_uid'] = Q.uid.values[nearest]
N['near_old_label'] = Q.label.values[nearest]
N['label_conflict'] = (N.near_old_m < 50) & (N.label != N.near_old_label)

os.makedirs(OUT, exist_ok=True)
N.to_csv(os.path.join(OUT, 'qc_nov_points.csv'), index=False)

new = [[round(r.lon, 7), round(r.lat, 7), int(r.nid)] for r in N.itertuples()]
old = [[round(r.lon, 7), round(r.lat, 7), int(r.id), int(r.asof_year)] for r in Q.itertuples()]
script = open(os.path.join(HERE, 'qc_nov_template.js')).read()
script = script.replace('__NEW__', json.dumps(new, separators=(',', ':'))).replace('__OLD__', json.dumps(old, separators=(',', ':')))
open(os.path.join(OUT, 'qc_nov_gee.js'), 'w').write(script)
print(f'{len(N)} November polygons {N.qc_label.value_counts().to_dict()} | {len(old)} original points for the check'
      f' | within 50 m of an original polygon: {int((N.near_old_m < 50).sum())} | label conflicts: {int(N.label_conflict.sum())}')
