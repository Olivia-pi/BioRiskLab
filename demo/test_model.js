// node demo/test_model.js
const assert = require('assert'), M = require('./model.js'), P = require('./projects.js'), R = require('./reference.json');
let worst = 0;
const near = (a, b, tol, what) => { worst = Math.max(worst, Math.abs(a - b)); assert(Math.abs(a - b) < tol, `${what}: ${a} vs ${b}`); };

for (const c of R.update) {                       // belief update against benchmark/core.py
  const list = [{ id: 'other', group: 'T', p: c.p_other }], res = {};
  for (let i = 0; i < c.failures + c.successes; i++) { list.push({ id: 's' + i, group: 'T', p: c.p_seen }); res['s' + i] = i < c.failures ? 'failure' : 'success'; }
  near(M.update(list, res, c.rho).other, c.expected, 1e-5, `update ${JSON.stringify(c)}`);
}
for (const c of R.count) {                        // number of successes against benchmark/core.py
  const d = M.countDistribution(Array.from({ length: c.n }, (_, i) => ({ id: 'x' + i, group: 'T', p: c.p })), c.rho);
  c.expected.forEach((v, k) => near(d[k], v, 1e-5, `count rho=${c.rho} n=${c.n} k=${k}`));
}
const base = M.update(P, {}, 0.4);
P.forEach(x => near(base[x.id], x.p, 1e-5, 'no evidence leaves p alone'));
const stall = M.update(P, { P01: 'stall' }, 0.4);
P.forEach(x => assert.strictEqual(stall[x.id], base[x.id], 'an enrolment stall changes no probability'));
const fail = M.update(P, { P01: 'failure' }, 0.4);
P.forEach(x => { if (x.id === 'P01') return; x.group === P[0].group ? assert(fail[x.id] < base[x.id]) : assert.strictEqual(fail[x.id], base[x.id]); });
const zero = M.update(P, { P01: 'failure' }, 0);
P.slice(1).forEach(x => near(zero[x.id], x.p, 1e-5, 'rho = 0 means no spill-over'));
near(M.countDistribution(P, 0.4).reduce((a, b) => a + b), 1, 1e-9, 'distribution sums to 1');
const groups = ids => new Set(ids.map(i => P.find(x => x.id === i).group)).size;
assert.strictEqual(groups(M.nextPicks(P, {}, [], 0.4, 3, 'dynamic')), 3, 'dynamic rule spreads the first picks');
assert.strictEqual(groups(M.nextPicks(P, {}, [], 0.4, 3, 'ranked')), 1, 'ranking alone puts them on one target');
console.log(`all checks passed, largest difference ${worst.toExponential(1)}`);
