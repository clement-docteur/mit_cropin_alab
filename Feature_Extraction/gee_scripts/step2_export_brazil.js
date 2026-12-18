// Step 2: sample the satellite inputs at the MapBiomas points (Google Earth Engine Code Editor).
//
// Input: the table asset uploaded from points_upload.csv (columns uid, longitude, latitude, chunk). It holds no labels.
// Paste, click Run, then click "Run all" in the Tasks tab. Exports go to the Drive folder below.
//
// Tasks per chunk (about 2,000-5,000 points each):
//   m10_<chunk>     36 monthly Sentinel-2 medians, 2020-2022 (Cloud Score+ >= 0.6). The 12 Sentinel-2 features are
//                   computed from these in Python (features.py), which is lighter than computing them here.
//   static_<chunk>  canopy height (ETH), Sentinel-1 radar, Natural Forests 2020, MapBiomas 10 m, two season composites
//                   for Cropin's SAG and the tree filter, and AlphaEarth 2022
//   l30_<chunk>     yearly Landsat NBR/NDVI 1985-2025, MapBiomas Collection 9 classes 1985-2023, Hansen tree cover 2000,
//                   and (optionally) CCDC break and LandTrendr vertex counts
// One task for all points:
//   hansen          Hansen loss-year histogram within 150 m (for the loss-pixel feature)
//
// Notes from our run (Nov 2026):
//   - Earth Engine runs two tasks at a time; the whole set took about 15 hours.
//   - The 30 m task with CCDC failed for north_1, north_5 and northeast_1. They were rerun with WITH_CCDC = false.
//     CCDC is not in the final model, so those two columns are simply empty there.
//   - Without `selectors`, Earth Engine takes the CSV columns from the first row only, so a cloudy month at the first
//     point would disappear from the whole file. Every export lists its columns.

var POINTS = 'projects/cropin-510901/assets/x1_points';
var CHUNKS = ['southeast_1', 'centerwest_1', 'centerwest_2', 'northeast_1', 'north_1', 'north_2', 'north_3', 'north_4', 'north_5'];
var TASKS = {m10: true, statics: true, l30: true, hansen: true};
var WITH_CCDC = true;   // set to false if the 30 m task times out
var CELL = 0.25;        // points are processed in square cells of this size (degrees); smaller = lighter tasks
var ASOF = 2022;        // last year the features may use (MapBiomas labels are stable 2013-2022)
var FOLDER = 'cropin_expanded';

var allPoints = ee.FeatureCollection(POINTS).select(['uid', 'chunk']);
var CS = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED');
var S2_BANDS = ['B2', 'B3', 'B4', 'B5', 'B6', 'B8', 'B8A', 'B11'];
var S2_ALL = ['B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B11', 'B12'];


// ---------- helpers ----------

function dropGeometry(f) { return ee.Feature(null, f.toDictionary()); }

// Sample makeImage(cell) at the points of each cell, so images are only ever built over a small area.
function sampleByCell(points, makeImage, scale) {
  var withCell = points.map(function(f) {
    var c = f.geometry().coordinates();
    var x = ee.Number(c.get(0)).divide(CELL).floor().multiply(CELL);
    var y = ee.Number(c.get(1)).divide(CELL).floor().multiply(CELL);
    return f.set('cell', x.format('%.3f').cat('_').cat(y.format('%.3f')), 'cx', x, 'cy', y);
  });
  var cells = withCell.distinct('cell').map(function(f) {
    var x = ee.Number(f.get('cx')), y = ee.Number(f.get('cy'));
    return ee.Feature(ee.Geometry.Rectangle([x, y, x.add(CELL), y.add(CELL)]));
  });
  return cells.map(function(cell) {
    var r = cell.geometry();
    return makeImage(r).reduceRegions({collection: points.filterBounds(r), reducer: ee.Reducer.first(),
                                       scale: scale, tileScale: 16}).map(dropGeometry);
  }).flatten();
}

function sentinel2(region, start, end, bands) {
  return ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(region).filterDate(start, end)
    .linkCollection(CS, ['cs'])
    .map(function(im) { return im.updateMask(im.select('cs').gte(0.6)); })
    .select(bands);
}


// ---------- 1. monthly Sentinel-2 medians (m01 = Jan 2020 ... m36 = Dec 2022), reflectance 0-1 ----------

function monthlyImage(region) {
  var images = [];
  for (var i = 0; i < 36; i++) {
    var start = ee.Date.fromYMD(ASOF - 2 + Math.floor(i / 12), (i % 12) + 1, 1);
    var tag = 'm' + (i < 9 ? '0' : '') + (i + 1) + '_';
    var c = sentinel2(region, start, start.advance(1, 'month'), S2_BANDS);
    var empty = ee.Image.constant([0, 0, 0, 0, 0, 0, 0, 0]).rename(S2_BANDS).updateMask(0).toFloat();
    var med = ee.Image(ee.Algorithms.If(c.size().gt(0), c.median().toFloat(), empty)).divide(10000);
    images.push(med.rename(S2_BANDS.map(function(b) { return tag + b; })));
  }
  return ee.Image.cat(images);
}
var M10_COLS = ['uid'];
for (var k = 1; k <= 36; k++) {
  S2_BANDS.forEach(function(b) { M10_COLS.push('m' + (k < 10 ? '0' : '') + k + '_' + b); });
}


// ---------- 2. static layers, season composites and AlphaEarth ----------

var eth = ee.Image('users/nlang/ETH_GlobalCanopyHeight_2020_10m_v1').select([0], ['h']);
var ethSd50 = eth.reduceNeighborhood({reducer: ee.Reducer.stdDev(), kernel: ee.Kernel.circle(50, 'meters')});
var naturalForests = ee.ImageCollection('projects/nature-trace/assets/forest_typology/natural_forest_2020_v1_0_collection')
  .mosaic().select('B0');
var mb10Plantation = ee.Image('projects/mapbiomas-public/assets/brazil/lulc_10m/collection4/mapbiomas_10m_collection4_coverage_v1')
  .select('classification_' + ASOF).eq(9);
var alphaEarth = ee.ImageCollection('GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL')
  .filter(ee.Filter.calendarRange(ASOF, ASOF, 'year')).mosaic();

// season median of all 10 bands, plus NDVI and the number of clear images; columns start with `prefix`
function seasonComposite(region, start, end, prefix) {
  var c = sentinel2(region, start, end, S2_ALL);
  var med = c.median();
  var out = med.addBands(med.normalizedDifference(['B8', 'B4']).rename('NDVI'));
  out = out.rename(out.bandNames().map(function(b) { return ee.String(prefix).cat(b); }));
  return out.addBands(c.select('B8').count().rename(prefix + 'n_clear'));
}

function staticImage(region) {
  var s1 = ee.ImageCollection('COPERNICUS/S1_GRD').filterBounds(region)
    .filterDate(ee.Date.fromYMD(ASOF - 2, 1, 1), ee.Date.fromYMD(ASOF + 1, 1, 1))
    .filter(ee.Filter.eq('instrumentMode', 'IW'))
    .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
    .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
    .map(function(im) { return im.select('VH').addBands(im.select('VH').subtract(im.select('VV')).rename('VHminusVV')); });
  return ee.Image.cat([
      eth.rename('nc_E_eth_h'), ethSd50.rename('nc_E_eth_sd50'),
      s1.select('VHminusVV').median().rename('nc_F_VHminusVV_median'), s1.select('VH').median().rename('nc_F_VH_median'),
      naturalForests.rename('nc_nfw'), mb10Plantation.rename('nc_H_mapbiomas10m_plantation')]).toFloat()
    .addBands(seasonComposite(region, '2021-12-01', '2022-04-01', 'su_'))     // Dec-Mar: summer NDVI tree filter
    .addBands(seasonComposite(region, '2021-10-01', '2022-02-01', 'sg_'))     // Oct-Jan: Cropin's SAG
    .addBands(alphaEarth.rename(alphaEarth.bandNames().map(function(b) { return ee.String('ae_').cat(b); })));
}
var STATIC_COLS = ['uid', 'nc_E_eth_h', 'nc_E_eth_sd50', 'nc_F_VHminusVV_median', 'nc_F_VH_median', 'nc_nfw',
                   'nc_H_mapbiomas10m_plantation'];
['su_', 'sg_'].forEach(function(p) {
  S2_ALL.concat(['NDVI', 'n_clear']).forEach(function(b) { STATIC_COLS.push(p + b); });
});
for (var a = 0; a < 64; a++) { STATIC_COLS.push('ae_A' + (a < 10 ? '0' : '') + a); }


// ---------- 3. Landsat history (30 m) ----------

var L57 = ['SR_B1', 'SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B7'];
var L89 = ['SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B6', 'SR_B7'];

// Collection 2 Level 2 surface reflectance, clouds/shadows/snow masked, plus NDVI and NBR
function prepLandsat(img, bands) {
  var qa = img.select('QA_PIXEL');
  var clear = qa.bitwiseAnd(1 << 1).eq(0).and(qa.bitwiseAnd(1 << 3).eq(0))
    .and(qa.bitwiseAnd(1 << 4).eq(0)).and(qa.bitwiseAnd(1 << 5).eq(0));
  var sr = img.select(bands, ['blue', 'green', 'red', 'nir', 'swir1', 'swir2']).multiply(0.0000275).add(-0.2);
  return sr.addBands([sr.normalizedDifference(['nir', 'red']).rename('NDVI'),
                      sr.normalizedDifference(['nir', 'swir2']).rename('NBR')])
    .updateMask(clear).copyProperties(img, ['system:time_start']);
}

function landsat(region, start, end) {
  function get(id, bands) {
    return ee.ImageCollection(id).filterBounds(region).filterDate(start, end)
      .map(function(i) { return prepLandsat(i, bands); });
  }
  return get('LANDSAT/LT05/C02/T1_L2', L57).merge(get('LANDSAT/LE07/C02/T1_L2', L57))
    .merge(get('LANDSAT/LC08/C02/T1_L2', L89)).merge(get('LANDSAT/LC09/C02/T1_L2', L89))
    .sort('system:time_start');
}

// yearly median NBR and NDVI and minimum NBR, 1985-2025, scaled x10000 (-32768 = no data)
function yearlyLandsat(region) {
  var bands = [];
  for (var y = 1985; y <= 2025; y++) {
    var c = landsat(region, ee.Date.fromYMD(y, 1, 1), ee.Date.fromYMD(y + 1, 1, 1));
    var empty = ee.Image.constant([0, 0, 0]).rename(['NBR', 'NDVI', 'NBR_min']).updateMask(0).toFloat();
    var img = ee.Image(ee.Algorithms.If(c.size().gt(0),
      c.select(['NBR', 'NDVI']).median().addBands(c.select('NBR').min().rename('NBR_min')).toFloat(), empty));
    bands.push(img.rename(['NBR_' + y, 'NDVI_' + y, 'NBRmin_' + y]));
  }
  return ee.Image.cat(bands).multiply(10000).round().unmask(-32768).toInt16();
}

// CCDC breaks in the 20 years before the as-of year, and LandTrendr vertices in the 25 years before it
function changeCounts(region, last) {
  var yearly = ee.ImageCollection(ee.List.sequence(1985, last).map(function(y) {
    y = ee.Number(y);
    var c = landsat(region, ee.Date.fromYMD(y, 1, 1), ee.Date.fromYMD(y.add(1), 1, 1));
    var img = ee.Image(ee.Algorithms.If(c.size().gt(0), c.select('NBR').median(),
                                        ee.Image.constant(0).rename('NBR').updateMask(0).toFloat()));
    return img.multiply(-1000).toShort().rename('NBR').set('system:time_start', ee.Date.fromYMD(y, 7, 1).millis());
  }));
  var lt = ee.Algorithms.TemporalSegmentation.LandTrendr({
    timeSeries: yearly, maxSegments: 6, spikeThreshold: 0.9, vertexCountOvershoot: 3, preventOneYearRecovery: true,
    recoveryThreshold: 0.25, pvalThreshold: 0.05, bestModelProportion: 0.75, minObservationsNeeded: 6}).select('LandTrendr');
  var vertexYear = lt.arraySlice(0, 0, 1), isVertex = lt.arraySlice(0, 3, 4);
  var nVertices = isVertex.eq(1).and(vertexYear.gte(last - 24)).and(vertexYear.lte(last))
    .arrayProject([1]).arrayReduce(ee.Reducer.sum(), [0]).arrayGet([0]);
  var ccdc = ee.Algorithms.TemporalSegmentation.Ccdc({
    collection: landsat(region, '2000-01-01', (last + 1) + '-01-01').select(['green', 'red', 'nir', 'swir1', 'swir2', 'NDVI', 'NBR']),
    breakpointBands: ['green', 'red', 'nir', 'swir1', 'swir2'], tmaskBands: ['green', 'swir2'],
    minObservations: 6, chiSquareProbability: 0.99, minNumOfYearsScaler: 1.33, dateFormat: 1, lambda: 0.002, maxIterations: 10000});
  var tBreak = ccdc.select('tBreak');
  var nBreaks = tBreak.gte(last + 1 - 20).and(tBreak.lt(last + 1)).arrayReduce(ee.Reducer.sum(), [0]).arrayGet([0]);
  return ee.Image.cat([nBreaks.unmask(0).rename('nc_D_cc_n_breaks'), nVertices.unmask(0).rename('nc_D_lt_n_vertices')]).toFloat();
}

var mapbiomasHistory = ee.Image('projects/mapbiomas-public/assets/brazil/lulc/collection9/mapbiomas_collection90_integration_v1')
  .unmask(0).toUint8();
var hansen = ee.Image('UMD/hansen/global_forest_change_2025_v1_13');
var treeCover2000 = hansen.select(['treecover2000'], ['tc2000_30']);

function historyImage(region) {
  var img = yearlyLandsat(region).addBands(mapbiomasHistory);
  if (WITH_CCDC) img = img.addBands(changeCounts(region.buffer(300), ASOF));
  return img.addBands(treeCover2000);
}
var L30_COLS = ['uid'];
for (var yy = 1985; yy <= 2025; yy++) { L30_COLS.push('NBR_' + yy, 'NDVI_' + yy, 'NBRmin_' + yy); }
for (var cy = 1985; cy <= 2023; cy++) { L30_COLS.push('classification_' + cy); }
if (WITH_CCDC) L30_COLS.push('nc_D_cc_n_breaks', 'nc_D_lt_n_vertices');
L30_COLS.push('tc2000_30');


// ---------- exports ----------

CHUNKS.forEach(function(chunk) {
  var pts = allPoints.filter(ee.Filter.eq('chunk', chunk)).select(['uid']);
  function exportTable(name, image, scale, cols) {
    Export.table.toDrive({collection: sampleByCell(pts, image, scale), description: name + '_' + chunk,
                          folder: FOLDER, fileFormat: 'CSV', selectors: cols});
  }
  if (TASKS.m10) exportTable('m10', monthlyImage, 10, M10_COLS);
  if (TASKS.statics) exportTable('static', staticImage, 10, STATIC_COLS);
  if (TASKS.l30) exportTable('l30', historyImage, 30, L30_COLS);
});

if (TASKS.hansen) {
  var lossHistogram = hansen.select('lossyear').reduceRegions({
      collection: allPoints.map(function(f) { return f.buffer(150); }),
      reducer: ee.Reducer.frequencyHistogram(), scale: 30, tileScale: 8})
    .map(function(f) { return ee.Feature(null, {uid: f.get('uid'), histogram: f.get('histogram')}); });
  Export.table.toDrive({collection: lossHistogram, description: 'hansen', folder: FOLDER, fileFormat: 'CSV',
                        selectors: ['uid', 'histogram']});
}

print('Tasks created for', CHUNKS.length, 'chunks. Open the Tasks tab and click "Run all".');
