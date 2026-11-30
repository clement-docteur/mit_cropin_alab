// November QC polygons: sample every model input at each polygon (Google Earth Engine Code Editor).
//
// This is a TEMPLATE. step3_qc_nov_script.py fills in the point lists and writes qc_nov_gee.js.
// The generated file contains Cropin's QC locations: keep it local, never commit it.
//
// Points: one per polygon (mean of the outer-ring vertices, the same rule as the original QC set).
// The as-of year depends on each polygon's clearing date, so the features are exported for 2024 and 2025
// and the right year is picked in Python.
//
// Tasks (Drive folder cropin_qcnov), 5-40 minutes each:
//   qcnov_gee_features        Sentinel-2, radar, canopy height, Natural Forests, MapBiomas 10 m, Hansen; as-of 2024 and 2025
//   qcold_check_gee_features  the same features at the 414 original QC points, to check against master table v3
//   qcnov_s2_seasons          Dec-Mar and Oct-Jan composites, seasons 2023-2025 (tree filter and Cropin's SAG)
//   qcnov_ndvi_monthly        monthly NDVI and NBR, Jan 2022 - Nov 2026 (to date each clearing)
//   qcnov_landsat_mbhist      yearly Landsat NBR/NDVI 1985-2025 and MapBiomas Collection 9 classes 1985-2023
//   qcnov_hist                CCDC break and LandTrendr vertex counts, as-of 2024 and 2025
//   qcnov_ae_mb10             AlphaEarth 2024 and 2025, MapBiomas 10 m classes 2016-2025
//   qcnov_hansen              Hansen loss-year histogram within 150 m and tree cover 2000 at 30 m (new and original points)

var NEW = __NEW__;   // [lon, lat, nid]
var OLD = __OLD__;   // [lon, lat, id, asof]  original QC points (check only)
var FOLDER = 'cropin_qcnov';
var CRS = 'EPSG:32722';
var CS = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED');
var BANDS = ['B2', 'B3', 'B4', 'B5', 'B6', 'B8', 'B8A', 'B11'];
var B10 = ['B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B11', 'B12'];


// ---------- Sentinel-2 features, computed in Earth Engine (same definitions as features.py) ----------

// monthly medians and indices over the 3 calendar years ending at the as-of year (Cloud Score+ >= 0.6)
function monthly(region, asof) {
  var months = [];
  for (var y = asof - 2; y <= asof; y++) { for (var m = 1; m <= 12; m++) { months.push([y, m]); } }
  return ee.ImageCollection(months.map(function(ym) {
    var start = ee.Date.fromYMD(ym[0], ym[1], 1);
    var c = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(region)
      .filterDate(start, start.advance(1, 'month')).linkCollection(CS, ['cs'])
      .map(function(im) { return im.updateMask(im.select('cs').gte(0.6)); }).select(BANDS);
    var empty = ee.Image.constant([0, 0, 0, 0, 0, 0, 0, 0]).rename(BANDS).updateMask(0).toFloat();
    var img = ee.Image(ee.Algorithms.If(c.size().gt(0), c.median().toFloat(), empty)).divide(10000);
    var nd = function(a, b) { return img.select(a).subtract(img.select(b)).divide(img.select(a).add(img.select(b))); };
    // SAG: angle at green between the blue-green and red-green vectors (wavelengths 0.4966 / 0.560 / 0.6645 um)
    var dx1 = 0.4966 - 0.560, dx2 = 0.6645 - 0.560;
    var dy1 = img.select('B2').subtract(img.select('B3')), dy2 = img.select('B4').subtract(img.select('B3'));
    var cosT = dy1.multiply(dy2).add(dx1 * dx2).divide(dy1.pow(2).add(dx1 * dx1).sqrt().multiply(dy2.pow(2).add(dx2 * dx2).sqrt()));
    var sag = cosT.clamp(-1, 1).acos().multiply(180 / Math.PI);
    var t = ym[0] + (ym[1] - 0.5) / 12;
    return ee.Image.cat([nd('B8', 'B4').rename('NDVI'), nd('B8', 'B11').rename('NDMI'), nd('B8A', 'B5').rename('NDRE'),
        img.select('B11').rename('SWIR'), sag.rename('SAG'), img.select('B8A').rename('B8A'), img.select('B6').rename('B6'),
        ee.Image.constant(1).rename('c'), ee.Image.constant(Math.cos(2 * Math.PI * t)).rename('cos'),
        ee.Image.constant(Math.sin(2 * Math.PI * t)).rename('sin')]).toFloat()
      .set({year: ym[0], month: ym[1]});
  }));
}

// median over the given calendar months, all years pooled
function pooled(col, band, months) { return col.filter(ee.Filter.inList('month', months)).select(band).median(); }

// harmonic fit y ~ 1 + cos + sin on at least 12 valid months; returns [sin, cos] of the phase
function phase(col, band) {
  var fit = col.map(function(im) {
      return im.select(['c', 'cos', 'sin']).updateMask(im.select(band).mask()).addBands(im.select(band));
    }).reduce(ee.Reducer.linearRegression(3, 1)).select('coefficients')
    .arrayProject([0]).arrayFlatten([['c0', 'ccos', 'csin']]);
  var amp = fit.select('ccos').hypot(fit.select('csin'));
  var ok = col.select(band).count().gte(12);
  return [fit.select('csin').divide(amp).updateMask(ok), fit.select('ccos').divide(amp).updateMask(ok)];
}

// median of yearly (season) medians; each season needs at least 2 clear months
function seasonal(col, band, months, seasonOf, asof) {
  var keys = {};
  for (var y = asof - 2; y <= asof; y++) { months.forEach(function(m) { keys[seasonOf(y, m)] = true; }); }
  var imgs = Object.keys(keys).map(function(k) {
    var sel = [];
    for (var y = asof - 2; y <= asof; y++) {
      months.forEach(function(m) {
        if (seasonOf(y, m) == k) sel.push(ee.Filter.and(ee.Filter.eq('year', y), ee.Filter.eq('month', m)));
      });
    }
    var c = col.filter(ee.Filter.or.apply(null, sel)).select(band);
    return c.median().updateMask(c.count().gte(2)).rename(band);
  });
  return ee.ImageCollection(imgs).median();
}
var calendarYear = function(y, m) { return y; };
var summerSeason = function(y, m) { return m == 12 ? y : y - 1; };   // Dec-Mar, starts in December
var octJanSeason = function(y, m) { return m >= 10 ? y : y - 1; };   // Oct-Jan, starts in October

function features(region, asof) {
  var mo = monthly(region, asof);
  var winter = [4, 5, 6, 7, 8, 9];
  var sagPh = phase(mo, 'SAG'), ndrePh = phase(mo, 'NDRE'), swirPh = phase(mo, 'SWIR');
  var s1 = ee.ImageCollection('COPERNICUS/S1_GRD').filterBounds(region)
    .filterDate(ee.Date.fromYMD(asof - 2, 1, 1), ee.Date.fromYMD(asof + 1, 1, 1))
    .filter(ee.Filter.eq('instrumentMode', 'IW'))
    .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
    .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
    .map(function(im) { return im.select('VH').addBands(im.select('VH').subtract(im.select('VV')).rename('VHminusVV')); });
  var eth = ee.Image('users/nlang/ETH_GlobalCanopyHeight_2020_10m_v1').select([0], ['h']);
  var ethSd50 = eth.reduceNeighborhood({reducer: ee.Reducer.stdDev(), kernel: ee.Kernel.circle(50, 'meters')});
  var nfw = ee.ImageCollection('projects/nature-trace/assets/forest_typology/natural_forest_2020_v1_0_collection').mosaic().select('B0');
  var mb10 = ee.Image('projects/mapbiomas-public/assets/brazil/lulc_10m/collection4/mapbiomas_10m_collection4_coverage_v1')
    .select('classification_' + Math.min(asof, 2025)).eq(9);
  var hansen = ee.Image('UMD/hansen/global_forest_change_2025_v1_13');
  var worldCoverTrees = ee.ImageCollection('ESA/WorldCover/v200').first().select('Map').eq(10);
  return ee.Image.cat([
    pooled(mo, 'SAG', [9, 10, 11]).rename('nc_B_SAG_SON'),
    sagPh[0].rename('nc_B_SAG_phase_sin'),
    seasonal(mo, 'SAG', winter, calendarYear, asof).rename('mm_SAG_win'),
    seasonal(mo, 'NDMI', winter, calendarYear, asof).rename('nc_wi3_NDMI'),
    seasonal(mo, 'NDMI', [12, 1, 2, 3], summerSeason, asof).rename('nc_su3_NDMI'),
    seasonal(mo, 'NDVI', [10, 11, 12, 1], octJanSeason, asof).rename('nc_sg3_NDVI'),
    seasonal(mo, 'NDVI', winter, calendarYear, asof).rename('mm_NDVI_win'),
    seasonal(mo, 'B6', winter, calendarYear, asof).rename('mm_B6_win'),
    seasonal(mo, 'B8A', winter, calendarYear, asof).rename('mm_B8A_win'),
    ndrePh[0].rename('nc_B_NDRE_phase_sin'),
    swirPh[0].rename('nc_B_SWIR_phase_sin'), swirPh[1].rename('nc_B_SWIR_phase_cos'),
    eth.rename('nc_E_eth_h'), ethSd50.rename('nc_E_eth_sd50'),
    s1.select('VHminusVV').median().rename('nc_F_VHminusVV_median'), s1.select('VH').median().rename('nc_F_VH_median'),
    nfw.rename('nc_nfw'), mb10.rename('nc_H_mapbiomas10m_plantation'),
    hansen.select('treecover2000').rename('nc_hansen_tc2000'),
    worldCoverTrees.not().fastDistanceTransform(256).sqrt().multiply(10).rename('nc_wc_dist_nontree_m')
  ]).toFloat();
}
// Note: the loss-pixel feature is computed in Python from the qcnov_hansen histogram; an earlier in-Earth-Engine version
// of it returned 0 everywhere.


// ---------- Landsat history (same definitions as step2_export_brazil.js) ----------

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
    .merge(get('LANDSAT/LC08/C02/T1_L2', L89)).merge(get('LANDSAT/LC09/C02/T1_L2', L89))
    .sort('system:time_start');
}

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


// ---------- points and exports ----------

function toPoints(rows, props) {
  return ee.FeatureCollection(rows.map(function(r) {
    var p = {};
    props.forEach(function(k, i) { p[k] = r[i + 2]; });
    return ee.Feature(ee.Geometry.Point([r[0], r[1]]), p);
  }));
}
var newPts = toPoints(NEW, ['nid']);
var oldPts = toPoints(OLD, ['id', 'asof']);
var area = newPts.geometry().bounds();
function dropGeometry(f) { return ee.Feature(null, f.toDictionary()); }
function sampleAt(img, pts, scale) {
  return img.reduceRegions({collection: pts, reducer: ee.Reducer.first(), scale: scale, tileScale: 8}).map(dropGeometry);
}
function exportTable(collection, name, selectors) {
  var p = {collection: collection, description: name, folder: FOLDER, fileFormat: 'CSV'};
  if (selectors) p.selectors = selectors;
  Export.table.toDrive(p);
}

// 1. features at as-of 2024 and 2025
exportTable(ee.FeatureCollection([2024, 2025].map(function(y) {
  return sampleAt(features(area, y), newPts, 10).map(function(f) { return f.set('asof', y); });
})).flatten(), 'qcnov_gee_features');

// 2. check: the same features at the original QC points, each at its own as-of year
var oldYears = OLD.map(function(r) { return r[3]; }).filter(function(v, i, a) { return a.indexOf(v) === i; });
exportTable(ee.FeatureCollection(oldYears.map(function(y) {
  var p = oldPts.filter(ee.Filter.eq('asof', y));
  return sampleAt(features(p.geometry().bounds(), y), p, 10);
})).flatten(), 'qcold_check_gee_features');

// 3. season composites: su_ = Dec-Mar (tree filter), sg_ = Oct-Jan (Cropin's SAG)
function sentinel2(start, end) {
  return ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(area).filterDate(start, end)
    .linkCollection(CS, ['cs']).map(function(img) { return img.updateMask(img.select('cs').gte(0.6)); }).select(B10);
}
function seasonComposite(start, end, prefix) {
  var c = sentinel2(start, end);
  var med = c.median();
  var out = med.addBands(med.normalizedDifference(['B8', 'B4']).rename('NDVI'));
  out = out.rename(out.bandNames().map(function(b) { return ee.String(prefix).cat(b); }));
  return out.addBands(c.select('B8').count().rename(prefix + 'n_clear'));
}
exportTable(ee.FeatureCollection([2023, 2024, 2025].map(function(y) {
  var img = seasonComposite(y + '-12-01', (y + 1) + '-04-01', 'su_').addBands(seasonComposite(y + '-10-01', (y + 1) + '-02-01', 'sg_'));
  return sampleAt(img, newPts, 10).map(function(f) { return f.set('season_start', y); });
})).flatten(), 'qcnov_s2_seasons');

// 4. monthly NDVI and NBR, Jan 2022 - Nov 2026 (59 months), to date each clearing
exportTable(ee.FeatureCollection(ee.List.sequence(0, 58).map(function(i) {
  var start = ee.Date('2022-01-01').advance(i, 'month');
  var c = sentinel2(start, start.advance(1, 'month')).map(function(img) {
    return img.normalizedDifference(['B8', 'B4']).rename('NDVI').addBands(img.normalizedDifference(['B8', 'B12']).rename('NBR'));
  });
  var empty = ee.Image.constant([0, 0, 0]).rename(['NDVI', 'NBR', 'n_clear']).updateMask(0).toFloat();
  var img = ee.Image(ee.Algorithms.If(c.size().gt(0), c.median().addBands(c.select('NDVI').count().rename('n_clear')).toFloat(), empty));
  return sampleAt(img, newPts, 10).map(function(f) { return f.set('month', start.format('YYYY-MM')); });
})).flatten(), 'qcnov_ndvi_monthly', ['nid', 'month', 'NDVI', 'NBR', 'n_clear']);

// 5. yearly Landsat and MapBiomas Collection 9 classes
var mapbiomasHistory = ee.Image('projects/mapbiomas-public/assets/brazil/lulc/collection9/mapbiomas_collection90_integration_v1')
  .unmask(0).toUint8();
exportTable(sampleAt(yearlyLandsat(area).addBands(mapbiomasHistory), newPts, 30), 'qcnov_landsat_mbhist');

// 6. CCDC and LandTrendr counts at as-of 2024 and 2025
exportTable(ee.FeatureCollection([2024, 2025].map(function(y) {
  return sampleAt(changeCounts(area.buffer(300), y), newPts, 30).map(function(f) { return f.set('asof', y); });
})).flatten(), 'qcnov_hist');

// 7. AlphaEarth 2024 and 2025, MapBiomas 10 m classes 2016-2025
var embeddings = ee.ImageCollection('GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL');
var aeImg = ee.Image.cat([2024, 2025].map(function(y) {
  var im = embeddings.filter(ee.Filter.calendarRange(y, y, 'year')).mosaic();
  return im.rename(im.bandNames().map(function(b) { return ee.String('y' + y + '_').cat(b); }));
}));
var mb10All = ee.Image('projects/mapbiomas-public/assets/brazil/lulc_10m/collection4/mapbiomas_10m_collection4_coverage_v1');
exportTable(sampleAt(aeImg.addBands(mb10All), newPts, 10), 'qcnov_ae_mb10');

// 8. Hansen loss-year histogram within 150 m, and tree cover 2000 sampled at 30 m (new and original points)
var bothPts = newPts.map(function(f) { return f.set({id: f.get('nid'), set: 'nov'}); }).select(['id', 'set'])
  .merge(oldPts.map(function(f) { return f.set('set', 'qc'); }).select(['id', 'set']));
var hansen = ee.Image('UMD/hansen/global_forest_change_2025_v1_13');
var lossTable = hansen.select('lossyear').reduceRegions({collection: bothPts.map(function(f) { return f.buffer(150); }),
    reducer: ee.Reducer.frequencyHistogram(), scale: 30, tileScale: 4})
  .map(function(f) { return ee.Feature(null, {id: f.get('id'), set: f.get('set'), histogram: f.get('histogram')}); });
var coverTable = hansen.select(['treecover2000'], ['tc2000_30'])
  .reduceRegions({collection: bothPts, reducer: ee.Reducer.first(), scale: 30})
  .map(function(f) { return ee.Feature(null, {id: f.get('id'), set: f.get('set'), tc2000_30: f.get('first')}); });
exportTable(lossTable.merge(coverTable), 'qcnov_hansen', ['id', 'set', 'histogram', 'tc2000_30']);

print('new points', newPts.size(), '| original check points', oldPts.size());
