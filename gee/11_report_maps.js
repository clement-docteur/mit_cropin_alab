// #####################################################################
// 11_report_maps.js  (Meera, Dec 2026)
// WHAT IT DOES
//   Exports the inputs for the three map figures in the final report, all from public data:
//     r11  what MapBiomas sees over a plantation landscape in Parana
//     r12  the harvest rotation: Hansen year of tree loss over the same landscape
//     r13  our plantation map: the final 13-feature ridge model applied to every 10 m pixel of a
//          5 km x 5 km zoom, next to MapBiomas 10 m and SAG alone
//   The features and the model are computed in Python (src/report_maps.py) with the team's own
//   formulas (combined_model/master_v5/features.py), so the map uses the same definitions as the
//   master table. This script only exports the raw inputs.
//   A check export samples the same inputs at the 2,290 MapBiomas reference points
//   (mapbiomas_ref_south). report_maps.py compares the features it computes from them with the
//   master table before it draws the map.
// AREA
//   The landscape is the Parana test area of gee/06 (plantation grids next to native forest, with
//   9 MapBiomas reference points). No Cropin alert locations are used or shown.
// SAME CHOICES AS THE MASTER TABLE (combined_model/master_v5/step2_export_brazil.js)
//   As-of year 2022. Sentinel-2 SR harmonized, Cloud Score+ cs >= 0.6, monthly medians (2020-2022).
//   Yearly Landsat C2 L2 NBR/NDVI medians 1985-2022. MapBiomas Collection 9 classes 1985-2022.
//   Hansen GFC 2025 v1.13 (tree cover 2000 and loss 2003-2022 within 150 m). ETH canopy height SD
//   within 50 m. Natural Forests of the World 2020 (B0, raw 0-250). Tree filter: summer NDVI > 0.6.
// HOW TO RUN
//   1. Paste into a new script in the Code Editor (project cropin-510901). Run.
//   2. Tasks tab: RUN all five tasks (about 30-60 min in total; the check tables take longest).
//   3. Download the five files from Drive/cropin_exports into data/gee_exports/report_maps/
//      (gitignored), then: .venv/bin/python src/report_maps.py
// #####################################################################

var LAND = ee.Geometry.Rectangle([-50.55, -24.45, -50.40, -24.30]);   // about 15 km x 17 km
var ZOOM = ee.Geometry.Rectangle([-50.475, -24.35, -50.425, -24.305]); // about 5 km x 5 km
var CRS = 'EPSG:32722';           // UTM 22S
var ASOF = 2022;
var FOLDER = 'cropin_exports';
var REF = 'projects/cropin-510901/assets/mapbiomas_ref_south';
var CELL = 0.25;                  // check points are sampled in cells of this size (degrees)

var CS = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED');
var BANDS = ['B2', 'B3', 'B4', 'B8', 'B8A', 'B11'];
var WINTER = [4, 5, 6, 7, 8, 9], SUMMER = [1, 2, 3, 12];
var MONTHS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 12];
var NODATA = -32768;

function pad(m) { return (m < 10 ? '0' : '') + m; }

function s2(region, start, end, bands) {
  return ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(region).filterDate(start, end)
    .linkCollection(CS, ['cs'])
    .map(function(im) { return im.updateMask(im.select('cs').gte(0.6)); })
    .select(bands);
}

// Cropin's SAG: angle at the green band between the blue-green and red-green vectors (reflectance 0-1)
function sagAngle(img) {
  var b = img.select('B2'), g = img.select('B3'), r = img.select('B4');
  var dx1 = 0.4966 - 0.560, dx2 = 0.6645 - 0.560;
  var dy1 = b.subtract(g), dy2 = r.subtract(g);
  var cos = dy1.multiply(dy2).add(dx1 * dx2)
    .divide(dy1.pow(2).add(dx1 * dx1).sqrt().multiply(dy2.pow(2).add(dx2 * dx2).sqrt()));
  return cos.clamp(-1, 1).acos().multiply(180 / Math.PI);
}

function nd(img, a, b) { return img.select(a).subtract(img.select(b)).divide(img.select(a).add(img.select(b))); }

function toInt(img, factor) { return img.multiply(factor).round().unmask(NODATA).toInt16(); }


// ---------- 10 m inputs ----------
// Band order (report_maps.py relies on it):
//   R, G, B (2022 median, raw), mb10_2022, sg_SAG, su_NDVI, eth_sd50, nfw,
//   then for each month of 2020-2022 in MONTHS: winter months SAG, NDMI, NDVI, B8A; summer months NDMI.
var NAMES10 = ['R', 'G', 'B', 'mb10_2022', 'sg_SAG', 'su_NDVI', 'eth_sd50', 'nfw'];
for (var y = ASOF - 2; y <= ASOF; y++) {
  MONTHS.forEach(function(m) {
    var tag = '_' + y + '_' + pad(m);
    if (WINTER.indexOf(m) >= 0) { NAMES10.push('SAG' + tag, 'NDMI' + tag, 'NDVI' + tag, 'B8A' + tag); }
    else { NAMES10.push('NDMI' + tag); }
  });
}

var eth = ee.Image('users/nlang/ETH_GlobalCanopyHeight_2020_10m_v1').select([0], ['h']);
var ethSd50 = eth.reduceNeighborhood({reducer: ee.Reducer.stdDev(), kernel: ee.Kernel.circle(50, 'meters')});
var nfw = ee.ImageCollection('projects/nature-trace/assets/forest_typology/natural_forest_2020_v1_0_collection')
  .mosaic().select('B0');
var mb10 = ee.Image('projects/mapbiomas-public/assets/brazil/lulc_10m/collection4/mapbiomas_10m_collection4_coverage_v1')
  .select('classification_' + ASOF);

function image10(region) {
  var rgb = s2(region, ASOF + '-01-01', (ASOF + 1) + '-01-01', ['B4', 'B3', 'B2']).median();
  var sg = s2(region, (ASOF - 1) + '-10-01', ASOF + '-02-01', ['B2', 'B3', 'B4']).median().divide(10000);
  var su = s2(region, (ASOF - 1) + '-12-01', ASOF + '-04-01', ['B4', 'B8']).median();
  var parts = [rgb.unmask(NODATA).toInt16(), mb10.unmask(0).toInt16(),
               toInt(sagAngle(sg), 100), toInt(su.normalizedDifference(['B8', 'B4']), 10000),
               toInt(ethSd50, 100), nfw.unmask(NODATA).toInt16()];
  var empty = ee.Image.constant([0, 0, 0, 0, 0, 0]).rename(BANDS).updateMask(0).toFloat();
  for (var y = ASOF - 2; y <= ASOF; y++) {
    MONTHS.forEach(function(m) {
      var start = ee.Date.fromYMD(y, m, 1);
      var c = s2(region, start, start.advance(1, 'month'), BANDS);
      var med = ee.Image(ee.Algorithms.If(c.size().gt(0), c.median().toFloat(), empty)).divide(10000);
      if (WINTER.indexOf(m) >= 0) {
        parts.push(toInt(sagAngle(med), 100), toInt(nd(med, 'B8', 'B11'), 10000),
                   toInt(nd(med, 'B8', 'B4'), 10000), toInt(med.select('B8A'), 10000));
      } else {
        parts.push(toInt(nd(med, 'B8', 'B11'), 10000));
      }
    });
  }
  return ee.Image.cat(parts).rename(NAMES10);
}


// ---------- 30 m inputs ----------
// Band order: NBR_1985..NBR_2022, NDVI_1998..NDVI_2022 (x10000), mb_1985..mb_2022 (MapBiomas C9),
//             tc2000, loss150 (Hansen loss pixels 2003-2022 within 150 m, x100)
var NAMES30 = [];
for (var a = 1985; a <= ASOF; a++) NAMES30.push('NBR_' + a);
for (var b2 = ASOF - 24; b2 <= ASOF; b2++) NAMES30.push('NDVI_' + b2);
for (var c2 = 1985; c2 <= ASOF; c2++) NAMES30.push('mb_' + c2);
NAMES30.push('tc2000', 'loss150');

var L57 = ['SR_B1', 'SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B7'];
var L89 = ['SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B6', 'SR_B7'];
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
    .merge(get('LANDSAT/LC08/C02/T1_L2', L89)).merge(get('LANDSAT/LC09/C02/T1_L2', L89));
}

var mbHistory = ee.Image('projects/mapbiomas-public/assets/brazil/lulc/collection9/mapbiomas_collection90_integration_v1');
var hansen = ee.Image('UMD/hansen/global_forest_change_2025_v1_13');
var lossWindow = hansen.select('lossyear').gte(ASOF - 19 - 2000).and(hansen.select('lossyear').lte(ASOF - 2000));
var loss150 = lossWindow.unmask(0).reduceNeighborhood({reducer: ee.Reducer.sum(), kernel: ee.Kernel.circle(150, 'meters')});

function image30(region) {
  var nbr = [], ndvi = [];
  var empty = ee.Image.constant([0, 0]).rename(['NBR', 'NDVI']).updateMask(0).toFloat();
  for (var y = 1985; y <= ASOF; y++) {
    var c = landsat(region, ee.Date.fromYMD(y, 1, 1), ee.Date.fromYMD(y + 1, 1, 1));
    var med = ee.Image(ee.Algorithms.If(c.size().gt(0), c.select(['NBR', 'NDVI']).median().toFloat(), empty));
    nbr.push(toInt(med.select('NBR'), 10000));
    if (y >= ASOF - 24) ndvi.push(toInt(med.select('NDVI'), 10000));
  }
  var classes = [];
  for (var k = 1985; k <= ASOF; k++) classes.push(mbHistory.select('classification_' + k).unmask(0).toInt16());
  return ee.Image.cat(nbr.concat(ndvi).concat(classes)
      .concat([hansen.select('treecover2000').toInt16(), toInt(loss150, 100)])).rename(NAMES30);
}


// ---------- landscape (20 m) ----------
// Band order: R, G, B (2022 median, raw), mb30_2020 (MapBiomas C9), mb10_2022, lossyear, tc2000
function imageLand(region) {
  var rgb = s2(region, ASOF + '-01-01', (ASOF + 1) + '-01-01', ['B4', 'B3', 'B2']).median();
  return ee.Image.cat([rgb.unmask(NODATA).toInt16(),
                       mbHistory.select('classification_2020').unmask(0).toInt16(),
                       mb10.unmask(0).toInt16(),
                       hansen.select('lossyear').unmask(0).toInt16(),
                       hansen.select('treecover2000').toInt16()])
    .rename(['R', 'G', 'B', 'mb30_2020', 'mb10_2022', 'lossyear', 'tc2000']);
}


// ---------- check points: the same inputs at the MapBiomas reference points ----------
function dropGeometry(f) { return ee.Feature(null, f.toDictionary()); }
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


// ---------- exports ----------
function exportImage(name, img, region, scale) {
  Export.image.toDrive({image: img, description: name, folder: FOLDER, fileNamePrefix: name, region: region,
                        scale: scale, crs: CRS, maxPixels: 1e9, fileFormat: 'GeoTIFF'});
}
exportImage('rm_land_20m', imageLand(LAND), LAND, 20);
exportImage('rm_zoom_10m', image10(ZOOM), ZOOM, 10);
exportImage('rm_zoom_30m', image30(ZOOM.buffer(200)), ZOOM.buffer(200), 30);

var CHECK_N = 0;   // 0 = all 2,290 reference points; e.g. 400 for a faster check (random, fixed seed)
var ref = ee.FeatureCollection(REF).select(['id']);
if (CHECK_N > 0) ref = ref.randomColumn('r', 0).sort('r').limit(CHECK_N);
Export.table.toDrive({collection: sampleByCell(ref, image10, 10), description: 'rm_check_10m', folder: FOLDER,
                      fileFormat: 'CSV', selectors: ['id'].concat(NAMES10.slice(4))});
Export.table.toDrive({collection: sampleByCell(ref, image30, 30), description: 'rm_check_30m', folder: FOLDER,
                      fileFormat: 'CSV', selectors: ['id'].concat(NAMES30)});

// quick look
Map.centerObject(LAND, 12);
Map.addLayer(imageLand(LAND).select(['R', 'G', 'B']), {min: 0, max: 1500}, 'Sentinel-2 2022');
Map.addLayer(ee.Image().paint(ZOOM, 0, 2), {palette: ['ffff00']}, 'zoom area');
print('Five tasks created. Open the Tasks tab and RUN each one.');
