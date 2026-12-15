"""Step 1: labelled MapBiomas points for all of Brazil, and the upload file for Earth Engine.

Label rule (same as the south): MapBiomas class 3 (forest) or 9 (plantation) in every year 2013-2022.
  - South (PR, SC, RS): the existing 2,253 points, with their ids and dev/lockbox split unchanged.
  - Other states: duplicates within 100 m removed (both dropped if labels disagree), 0.5-degree blocks,
    about 20% of blocks per state go to the lockbox (seed 2027).

Usage:
  python step1_prepare_points.py <mapbiomas_85k_points_validation.dbf> <south mb_points_all.csv> <out folder>
Writes (keep local, they hold labels):
  points_brazil.csv   one row per point, with label, split, block, region, biome and Earth Engine chunk
  points_upload.csv   uid, longitude, latitude, chunk only -> upload as a table asset for step 2
"""
import os
import struct
import sys
import numpy as np
import pandas as pd


def read_dbf(path):
    """Minimal dBase (.dbf) reader, so no GIS package is needed."""
    with open(path, 'rb') as f:
        nrec, hlen, rlen = struct.unpack('<IHH', f.read(32)[4:12])
        fields = []
        while True:
            d = f.read(32)
            if d[0] == 0x0D:
                break
            fields.append((d[:11].split(b'\x00')[0].decode(), chr(d[11]), d[16]))
        f.seek(hlen)
        rows = []
        for _ in range(nrec):
            r = f.read(rlen)
            if r[0:1] == b'*':          # deleted record
                continue
            pos, row = 1, []
            for name, kind, length in fields:
                v = r[pos:pos + length].decode('latin-1').strip(); pos += length
                if kind in 'NF':
                    try:
                        v = float(v) if v else None
                    except ValueError:
                        v = None
                row.append(v)
            rows.append(row)
    return pd.DataFrame(rows, columns=[f[0] for f in fields])


DBF, SOUTH, OUT = sys.argv[1:4]
SEED, CHUNK_SIZE = 2027, 5000
REGION = {**{s: 'north' for s in ['AC', 'AM', 'AP', 'PA', 'RO', 'RR', 'TO']},
          **{s: 'northeast' for s in ['AL', 'BA', 'CE', 'MA', 'PB', 'PE', 'PI', 'RN', 'SE']},
          **{s: 'centerwest' for s in ['DF', 'GO', 'MT', 'MS']},
          **{s: 'southeast' for s in ['ES', 'MG', 'RJ', 'SP']},
          **{s: 'south' for s in ['PR', 'SC', 'RS']}}

# ---- stable forest / plantation points outside the south ----
df = read_dbf(DBF)
df['lat'], df['lon'] = df['LON'], df['LAT']          # the two fields are swapped in the file
assert df.lat.between(-35, 6).all() and df.lon.between(-75, -28).all()
C = df[[f'CLASS_{y}' for y in range(2013, 2023)]]
df['label'] = np.where((C == 3).all(axis=1), 0, np.where((C == 9).all(axis=1), 1, -1))
df = df[(df.label >= 0) & ~df.SIGLA.isin(['PR', 'SC', 'RS'])].copy()
df['agree'], df['border'], df['state'] = df.COUNT_2022, df.BORDA_2022, df.SIGLA
df['biome'], df['weight'], df['id'] = df.BIOMA_250K, df.PESO_AMOS, df.TARGETID.astype(int)

# ---- remove points within 100 m of each other (keep the lowest id; drop both if labels disagree) ----
df = df.sort_values('id').reset_index(drop=True)
x = df.lon.values * 111320 * np.cos(np.deg2rad(df.lat.values))
y = df.lat.values * 110540
gx, gy = np.floor(x / 100).astype(int), np.floor(y / 100).astype(int)
cells = {}
for i, key in enumerate(zip(gx, gy)):
    cells.setdefault(key, []).append(i)
keep = np.ones(len(df), bool)
for i in range(len(df)):
    if not keep[i]:
        continue
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for j in cells.get((gx[i] + dx, gy[i] + dy), []):
                if j > i and keep[j] and np.hypot(x[j] - x[i], y[j] - y[i]) < 100:
                    keep[j] = False
                    if df.label.values[j] != df.label.values[i]:
                        keep[i] = False
df = df[keep].copy()

# ---- 0.5-degree blocks; 20% of each state's blocks to the lockbox ----
df['block'] = np.floor(df.lon / 0.5).astype(int).astype(str) + '_' + np.floor(df.lat / 0.5).astype(int).astype(str)
blocks = df.groupby('block').agg(state=('state', lambda s: s.mode()[0])).reset_index()
rng = np.random.default_rng(SEED)
lockbox = []
for _, g in blocks.groupby('state'):
    lockbox += list(rng.choice(g.block.values, size=int(round(0.2 * len(g))), replace=False))
df['split'] = np.where(df.block.isin(lockbox), 'lockbox', 'dev')

cols = ['id', 'lon', 'lat', 'label', 'agree', 'border', 'state', 'biome', 'weight', 'block', 'split']
P = pd.concat([pd.read_csv(SOUTH)[cols], df[cols]], ignore_index=True)
P['region'] = P.state.map(REGION)
P['uid'] = 'mb_' + P.id.astype(str)
assert P.uid.is_unique

# ---- Earth Engine chunks of up to 5,000 points per region ----
P = P.sort_values(['region', 'block', 'id']).reset_index(drop=True)
parts = []
for region, g in P.groupby('region', sort=True):
    for k, ix in enumerate(np.array_split(np.arange(len(g)), int(np.ceil(len(g) / CHUNK_SIZE)))):
        parts.append(g.iloc[ix].assign(chunk=f'{region}_{k + 1}'))
P = pd.concat(parts)

os.makedirs(OUT, exist_ok=True)
P.to_csv(os.path.join(OUT, 'points_brazil.csv'), index=False)
P[['uid', 'lon', 'lat', 'chunk']].rename(columns={'lon': 'longitude', 'lat': 'latitude'}) \
    .to_csv(os.path.join(OUT, 'points_upload.csv'), index=False)
print(P.groupby(['region', 'split', 'label']).size().unstack(fill_value=0)
      .rename(columns={0: 'forest', 1: 'plantation'}).to_string())
print('chunks:', P.groupby('chunk').size().to_dict())
