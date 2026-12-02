// #####################################################################
// 08_ccdc_segments_template.js  (Meera, Nov 2026)
// WHAT IT DOES
//   Runs CCDC on Landsat at the team's points and exports every segment: its dates, fitted curve
//   (8 numbers per band), fit error and jump size. src/ccdc_features.py does all the maths.
//   Plan and definitions: docs/ccdc_protocol.md.
// HOW TO RUN
//   Don't paste this template. Run  .venv/bin/python src/ccdc_make_gee.py : it fills in the points and writes
//   data/processed/08_ccdc_segments_run.js (local only: it contains Cropin locations). Paste THAT into the
//   Code Editor (project cropin-510901), press Run, then RUN each task. Files land in Drive/cropin_exports;
//   copy them to data/gee_exports/.
// EXPORTS  ccdc_<run>_<set>.csv, one row per point.
//   base   2000 to as-of year, chi-square 0.99, 6 observations (Nathan's settings)
//   long   1985 to as-of year
//   loose  chi-square 0.95, 4 observations        strict  chi-square 0.999, 8 observations
//   post   QC only, 2000 to Nov 2026 (descriptive: does CCDC see the clearing itself?)
//   plus ccdc_neigh_<set>: share of 3x3 pixels and of a 150 m circle with >= 1 break (base settings)
// #####################################################################
var MB = __MB__;   // [lon, lat, id]            all with as-of year 2022
var QC = __QC__;   // [lon, lat, id, asof]
var mb = ee.FeatureCollection(MB.map(function(r) { return ee.Feature(ee.Geometry.Point([r[0], r[1]]), {id: r[2], asof: 2022}); }));
var qc = ee.FeatureCollection(QC.map(function(r) { return ee.Feature(ee.Geometry.Point([r[0], r[1]]), {id: r[2], asof: r[3]}); }));
print('MapBiomas points (expect __NMB__):', mb.size(), 'QC points (expect __NQC__):', qc.size());
var region = mb.merge(qc).geometry().bounds();

function prep(img, bands) {
  var qa = img.select('QA_PIXEL');
  var clear = qa.bitwiseAnd(1 << 1).eq(0).and(qa.bitwiseAnd(1 << 3).eq(0))
    .and(qa.bitwiseAnd(1 << 4).eq(0)).and(qa.bitwiseAnd(1 << 5).eq(0));
  var sr = img.select(bands, ['green', 'red', 'nir', 'swir1', 'swir2']).multiply(0.0000275).add(-0.2);
  return sr.addBands(sr.normalizedDifference(['nir', 'red']).rename('NDVI'))
    .addBands(sr.normalizedDifference(['nir', 'swir2']).rename('NBR'))
    .updateMask(clear).copyProperties(img, ['system:time_start']);
}
var L57 = ['SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B7'], L89 = ['SR_B3', 'SR_B4', 'SR_B5', 'SR_B6', 'SR_B7'];
function landsat(start, end) {
  function get(id, b) {
    return ee.ImageCollection(id).filterBounds(region).filterDate(start, end).map(function(i) { return prep(i, b); });
  }
  return get('LANDSAT/LT05/C02/T1_L2', L57).merge(get('LANDSAT/LE07/C02/T1_L2', L57))
    .merge(get('LANDSAT/LC08/C02/T1_L2', L89)).merge(get('LANDSAT/LC09/C02/T1_L2', L89)).sort('system:time_start');
}
function ccdc(start, end, chi, minObs) {
  return ee.Algorithms.TemporalSegmentation.Ccdc({
    collection: landsat(start, end), breakpointBands: ['green', 'red', 'nir', 'swir1', 'swir2'],
    tmaskBands: ['green', 'swir2'], minObservations: minObs, chiSquareProbability: chi,
    minNumOfYearsScaler: 1.33, dateFormat: 1, lambda: 0.002, maxIterations: 10000});   // dates = fractional years
}
var BANDS = ['NDVI', 'NBR', 'swir1', 'nir', 'green', 'red'];
var COLS = ['tStart', 'tEnd', 'tBreak', 'numObs', 'changeProb'];
BANDS.forEach(function(b) { COLS.push(b + '_coefs', b + '_rmse', b + '_magnitude'); });
var RUNS = {base: ['2000-01-01', 0.99, 6], long: ['1985-01-01', 0.99, 6], loose: ['2000-01-01', 0.95, 4], strict: ['2000-01-01', 0.999, 8]};

function pointsFor(fc, y) { return fc.filter(ee.Filter.eq('asof', y)); }
function segTable(fc, years, start, chi, minObs) {          // series ends on 31 Dec of each point's as-of year
  return ee.FeatureCollection(years.map(function(y) {
    var img = ccdc(start, (y + 1) + '-01-01', chi, minObs).select(COLS);
    return img.reduceRegions({collection: pointsFor(fc, y), reducer: ee.Reducer.first(), scale: 30, tileScale: 16});
  })).flatten();
}
function send(fc, name, cols) {
  Export.table.toDrive({collection: fc.map(function(f) { return ee.Feature(null, f.toDictionary()); }), description: name,
    folder: 'cropin_exports', fileFormat: 'CSV', selectors: ['id', 'asof'].concat(cols)});
}
var QCYEARS = __QCYEARS__;
var SETS = {mb: [mb, [2022]], qc: [qc, QCYEARS]};
Object.keys(RUNS).forEach(function(run) {
  Object.keys(SETS).forEach(function(s) {
    var r = RUNS[run];
    send(segTable(SETS[s][0], SETS[s][1], r[0], r[1], r[2]), 'ccdc_' + run + '_' + s, COLS);
  });
});
// QC to the latest image: descriptive only, never a feature
send(ccdc('2000-01-01', '2026-11-20', 0.99, 6).select(COLS).reduceRegions({collection: qc, reducer: ee.Reducer.first(), scale: 30, tileScale: 16}),
  'ccdc_post_qc', COLS);

// Neighbourhood: breaks in the last 20 years up to the as-of year
function neigh(fc, years) {
  return ee.FeatureCollection(years.map(function(y) {
    var brk = ccdc('2000-01-01', (y + 1) + '-01-01', 0.99, 6).select('tBreak');
    var n = brk.gte(y - 19).arrayReduce(ee.Reducer.sum(), [0]).arrayGet([0]);      // unbroken segments have tBreak = 0
    var img = n.gt(0).rename('has').addBands(n.rename('n'));
    var pts = pointsFor(fc, y);
    return ['b45', 'b150'].reduce(function(acc, k) {
      return img.reduceRegions({collection: acc.map(function(f) {
          return ee.Feature(f).setGeometry(ee.Feature(f).geometry().centroid(1).buffer(k === 'b45' ? 45 : 150)).copyProperties(f); }),
        reducer: ee.Reducer.mean(), scale: 30, tileScale: 16})
        .map(function(f) {
          return f.set('has_' + k, f.get('has'), 'n_' + k, f.get('n'));
        });
    }, pts);
  })).flatten();
}
send(neigh(mb, [2022]), 'ccdc_neigh_mb', ['has_b45', 'n_b45', 'has_b150', 'n_b150']);
send(neigh(qc, QCYEARS), 'ccdc_neigh_qc', ['has_b45', 'n_b45', 'has_b150', 'n_b150']);

// Quick look in the console: one point's segments
print('Example segments, one QC point (base run):',
  ccdc('2000-01-01', '2026-01-01', 0.99, 6).select(['tStart', 'tEnd', 'tBreak', 'numObs', 'NDVI_rmse', 'NBR_magnitude'])
    .reduceRegion({reducer: ee.Reducer.first(), geometry: ee.Feature(qc.first()).geometry(), scale: 30, tileScale: 8}));
