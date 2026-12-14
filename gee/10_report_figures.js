// #####################################################################
// 10_report_figures.js  (Meera, Nov 2026)
// WHAT IT DOES
//   Data for two report figures that do not depend on the final model. Uses public data only
//   (MapBiomas reference points, Landsat, Sentinel-2, Hansen); no Cropin alerts.
//   PART A  Yearly Landsat NBR, 1985-2024, at 30 plantation and 30 forest MapBiomas reference
//           points (high confidence). Plotted in Python as the "saw-tooth vs flat" figure
//           (src/report_figures.py, r04_nbr_history).
//   PART B  Before/after Sentinel-2 image pairs for the "what a false alarm looks like" figure:
//           3 candidate plantation harvests (MapBiomas plantation points with a sharp NBR drop
//           in 2019-2023) and 3 candidate native-forest clearings (Hansen loss 2021-2023 inside
//           MapBiomas 2020 forest formation, patch >= 50 Landsat pixels).
// ASSETS NEEDED
//   projects/cropin-510901/assets/mapbiomas_ref_south (2,290 points; label, high_conf)
// HOW TO RUN
//   Paste into a new script in the Code Editor (project cropin-510901) and press Run.
//   PART A: in the Tasks tab, RUN 'report_nbr_yearly'. Download the CSV from
//           Drive/cropin_exports to data/gee_exports/report_nbr_yearly.csv, then run
//           .venv/bin/python src/report_figures.py
//   PART B: the Console prints a panel per candidate with before/after thumbnails and
//           links. Pick one harvest and one clearing that look clean, right-click each
//           thumbnail and save it (or open the link) as PNG into figures/report/.
// NOTES
//   NBR = (NIR - SWIR2) / (NIR + SWIR2), yearly median of cloud-masked Landsat 5/7/8/9 C2 L2,
//   same prep as gee/09. Masked years export as empty cells.
// #####################################################################

var pts = ee.FeatureCollection('projects/cropin-510901/assets/mapbiomas_ref_south')
  .filter(ee.Filter.eq('high_conf', 1));
function pick(label, n) {
  return pts.filter(ee.Filter.eq('label', label)).randomColumn('r', 0).sort('r').limit(n);
}
var sample = pick('plantation', 30).merge(pick('forest', 30));
var region = sample.geometry().bounds();

// ---------------------------------------------------------------- Landsat yearly NBR
function prep(i, b) {
  var qa = i.select('QA_PIXEL');
  var clear = qa.bitwiseAnd(2).eq(0).and(qa.bitwiseAnd(8).eq(0)).and(qa.bitwiseAnd(16).eq(0)).and(qa.bitwiseAnd(32).eq(0));
  var s = i.select(b, ['green', 'red', 'nir', 'swir1', 'swir2']).multiply(0.0000275).add(-0.2);
  return s.normalizedDifference(['nir', 'swir2']).rename('NBR').updateMask(clear).toFloat()
    .copyProperties(i, ['system:time_start']);
}
function landsat(a, b) {
  function g(id, bands) { return ee.ImageCollection(id).filterBounds(region).filterDate(a, b).map(function(i) { return prep(i, bands); }); }
  var o = ['SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B7'], n = ['SR_B3', 'SR_B4', 'SR_B5', 'SR_B6', 'SR_B7'];
  return g('LANDSAT/LT05/C02/T1_L2', o).merge(g('LANDSAT/LE07/C02/T1_L2', o))
    .merge(g('LANDSAT/LC08/C02/T1_L2', n)).merge(g('LANDSAT/LC09/C02/T1_L2', n));
}
var yrs = []; for (var y = 1985; y <= 2024; y++) { yrs.push(y); }
var empty = ee.Image.constant(0).rename('NBR').toFloat().updateMask(0);
var stack = ee.Image.cat(yrs.map(function(y) {
  return landsat(y + '-01-01', (y + 1) + '-01-01').merge(ee.ImageCollection([empty])).median().rename('y' + y);
}));

// ---------------------------------------------------------------- PART A: export
var nbr = stack.reduceRegions({collection: sample, reducer: ee.Reducer.first(), scale: 30})
  .map(function(f) { return f.select(['id', 'label'].concat(yrs.map(function(y) { return 'y' + y; }))); });
Export.table.toDrive({collection: nbr, description: 'report_nbr_yearly', folder: 'cropin_exports',
  fileNamePrefix: 'report_nbr_yearly', fileFormat: 'CSV',
  selectors: ['id', 'label'].concat(yrs.map(function(y) { return 'y' + y; }))});

// ---------------------------------------------------------------- PART B: image pairs
var CS = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED');
function s2year(geom, year) {
  return ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(geom)
    .filterDate(year + '-01-01', (year + 1) + '-01-01').linkCollection(CS, ['cs'])
    .map(function(i) { return i.updateMask(i.select('cs').gte(0.6)); }).median();
}
function thumbs(title, lon, lat, before, after) {
  var box = ee.Geometry.Point([lon, lat]).buffer(1000).bounds();
  var vis = {bands: ['B4', 'B3', 'B2'], min: 0, max: 1500, gamma: 1.2};
  var marker = ee.Image().paint(ee.Geometry.Point([lon, lat]).buffer(60), 0, 2).visualize({palette: ['ffff00']});
  function th(year) {
    var img = s2year(box, year).visualize(vis).blend(marker);
    var params = {region: box, dimensions: 400, format: 'png'};
    return [ui.Thumbnail({image: img, params: params}), img.getThumbURL(params)];
  }
  var b = th(before), a = th(after);
  print(ui.Panel([ui.Label(title + '  (' + lon.toFixed(4) + ', ' + lat.toFixed(4) + ')'),
    ui.Panel([ui.Panel([ui.Label('Before: ' + before), b[0]]), ui.Panel([ui.Label('After: ' + after), a[0]])],
      ui.Panel.Layout.flow('horizontal'))]));
  print('  before link', b[1], '  after link', a[1]);
}

// Harvests: plantation points in the export with the largest one-year NBR drop in 2019-2023.
var plantNbr = stack.reduceRegions({collection: pick('plantation', 120), reducer: ee.Reducer.first(), scale: 30});
plantNbr.evaluate(function(fc) {
  var c = [];
  fc.features.forEach(function(f) {
    var p = f.properties, best = 0, yr = null;
    for (var y = 2019; y <= 2023; y++) {
      var a = p['y' + (y - 1)], b = p['y' + y];
      if (a !== null && b !== null && a > 0.5 && a - b > best) { best = a - b; yr = y; }
    }
    if (yr) { c.push({lon: f.geometry.coordinates[0], lat: f.geometry.coordinates[1], year: yr, drop: best}); }
  });
  c.sort(function(u, v) { return v.drop - u.drop; });
  print('PLANTATION HARVEST candidates (MapBiomas plantation points, largest NBR drop):');
  c.slice(0, 3).forEach(function(k, i) {
    thumbs('Harvest ' + (i + 1) + ', cut in ' + k.year + ' (NBR drop ' + k.drop.toFixed(2) + ')',
      k.lon, k.lat, k.year - 1, Math.min(k.year + 1, 2025));
  });
});

// Native-forest clearings: Hansen loss 2021-2023 inside MapBiomas 2020 forest formation.
var south = ee.Geometry.Rectangle([-57.5, -33.5, -48.2, -22.6]);
var mb2020 = ee.Image('projects/mapbiomas-public/assets/brazil/lulc/collection9/mapbiomas_collection90_integration_v1')
  .select('classification_2020');
var ly = ee.Image('UMD/hansen/global_forest_change_2024_v1_12').select('lossyear');
var clear = ly.gte(21).and(ly.lte(23)).and(mb2020.eq(3)).selfMask();
var big = clear.updateMask(clear.connectedPixelCount(100, true).gte(50));
var cand = big.addBands(ly.rename('ly')).sample({region: south, scale: 30, numPixels: 20000, seed: 0, geometries: true}).limit(3);
cand.evaluate(function(fc) {
  print('NATIVE FOREST CLEARING candidates (Hansen loss 2021-2023 in MapBiomas 2020 forest):');
  fc.features.forEach(function(f, i) {
    var yr = 2000 + f.properties.ly;
    thumbs('Clearing ' + (i + 1) + ', lost in ' + yr, f.geometry.coordinates[0], f.geometry.coordinates[1], yr - 1, Math.min(yr + 1, 2025));
  });
});
