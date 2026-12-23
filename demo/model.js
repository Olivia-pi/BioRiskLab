/* BioRiskLab demo model. Plain JavaScript, no dependencies, runs from file:// and in Node.
   Same one-factor model as benchmark/core.py, projects are SYNTHETIC:
     latent_i = sqrt(rho)*M_target + sqrt(1-rho)*eps_i,   success if latent_i > -quantile(p_i)
   rho is the correlation of the latent variables, not of the 0/1 outcomes. */
(function (root) {
  'use strict';
  function cdf(x) {                       // same rational fit as core.py ndtr
    var z = Math.abs(x) / Math.SQRT2, t = 1 / (1 + 0.5 * z), poly = 0;
    [0.17087277, -0.82215223, 1.48851587, -1.13520398, 0.27886807, -0.18628806,
      0.09678418, 0.37409196, 1.00002368, -1.26551223].forEach(function (c) { poly = poly * t + c; });
    var tail = 0.5 * t * Math.exp(-z * z + poly);
    return x > 0 ? 1 - tail : tail;
  }
  function quantile(p) {
    var a = -8, b = 8;
    for (var i = 0; i < 60; i++) { var m = (a + b) / 2; if (cdf(m) < p) a = m; else b = m; }
    return (a + b) / 2;
  }
  var Z = [], WT = [], K = 161, LIM = 6, s = 0;
  for (var i = 0; i < K; i++) { Z.push(-LIM + 2 * LIM * i / (K - 1)); WT.push(Math.exp(-Z[i] * Z[i] / 2)); s += WT[i]; }
  WT = WT.map(function (v) { return v / s; });

  function curve(p, rho) {                // P(success | target factor) on the grid
    var q = quantile(p), r = Math.min(rho, 0.98);
    return Z.map(function (z) { return cdf((q + Math.sqrt(r) * z) / Math.sqrt(1 - r)); });
  }
  /* projects: [{id, group, p}]   results: {id: 'success' | 'failure' | 'stall'}
     A stall says nothing about the target, so it leaves every probability alone. */
  function weights(projects, results, rho) {
    var w = {};
    projects.forEach(function (x) { if (!w[x.group]) w[x.group] = WT.slice(); });
    projects.forEach(function (x) {
      var r = results[x.id];
      if (r !== 'success' && r !== 'failure') return;
      var c = curve(x.p, rho);
      w[x.group] = w[x.group].map(function (v, k) { return v * (r === 'success' ? c[k] : 1 - c[k]); });
    });
    return w;
  }
  function mean(w, c) {
    var a = 0, b = 0;
    for (var k = 0; k < K; k++) { a += w[k] * c[k]; b += w[k]; }
    return a / b;
  }
  function update(projects, results, rho) {
    var w = weights(projects, results, rho), out = {};
    projects.forEach(function (x) {
      var r = results[x.id];
      out[x.id] = r === 'success' ? 1 : r === 'failure' ? 0 : mean(w[x.group], curve(x.p, rho));
    });
    return out;
  }
  // distribution of the number of successes for projects that all start together
  function countDistribution(projects, rho) {
    var groups = {}, total = [1];
    projects.forEach(function (x) { (groups[x.group] = groups[x.group] || []).push(curve(x.p, rho)); });
    Object.keys(groups).forEach(function (g) {
      var cs = groups[g], d = cs.map(function () { return 0; }).concat(0);
      for (var k = 0; k < K; k++) {
        var f = [1];
        cs.forEach(function (c) { f = conv(f, [1 - c[k], c[k]]); });
        f.forEach(function (v, j) { d[j] += WT[k] * v; });
      }
      total = conv(total, d);
    });
    return total;
  }
  function conv(a, b) {
    var o = new Array(a.length + b.length - 1).fill(0);
    a.forEach(function (x, i) { b.forEach(function (y, j) { o[i + j] += x * y; }); });
    return o;
  }
  /* Next picks. 'even': list order. 'ranked': highest original p. 'dynamic': updated p; until something has
     succeeded, picks already running or just made are treated as failures, which spreads them over targets. */
  function nextPicks(projects, results, running, rho, n, rule) {
    var left = projects.filter(function (x) { return !results[x.id] && running.indexOf(x.id) < 0; }), picks = [];
    if (rule === 'even') return left.slice(0, n).map(function (x) { return x.id; });
    if (rule === 'ranked') return left.slice().sort(function (a, b) { return b.p - a.p; }).slice(0, n).map(function (x) { return x.id; });
    var won = projects.some(function (x) { return results[x.id] === 'success'; });
    var assumed = Object.assign({}, results);
    projects.forEach(function (x) { if (!won && (running.indexOf(x.id) >= 0 || results[x.id] === 'stall')) assumed[x.id] = 'failure'; });
    while (picks.length < n && left.length) {
      var u = update(projects, assumed, rho);
      left.sort(function (a, b) { return u[b.id] - u[a.id]; });
      var best = left.shift(); picks.push(best.id);
      if (!won) assumed[best.id] = 'failure';
    }
    return picks;
  }
  var api = { cdf: cdf, quantile: quantile, update: update, countDistribution: countDistribution, nextPicks: nextPicks };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.BioRisk = api;
})(this);
