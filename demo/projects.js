/* Ten SYNTHETIC projects on four made-up targets. No real drug, company or trial is described.
   p: assumed chance of moving to the next phase, spread around 28.9% (industry average, phase II to III, BIO 2011-2020).
   cost: assumed budget units for the next phase. */
(function (root) {
  var P = [
    { id: 'P01', group: '靶点 A', mechanism: '抑制剂', indication: '适应症 1', p: 0.34, cost: 1 },
    { id: 'P02', group: '靶点 A', mechanism: '抑制剂', indication: '适应症 2', p: 0.33, cost: 1 },
    { id: 'P03', group: '靶点 A', mechanism: '抗体', indication: '适应症 1', p: 0.32, cost: 1 },
    { id: 'P04', group: '靶点 A', mechanism: '降解剂', indication: '适应症 3', p: 0.31, cost: 1 },
    { id: 'P05', group: '靶点 B', mechanism: '激动剂', indication: '适应症 2', p: 0.30, cost: 1 },
    { id: 'P06', group: '靶点 B', mechanism: '抗体', indication: '适应症 2', p: 0.28, cost: 1 },
    { id: 'P07', group: '靶点 B', mechanism: '激动剂', indication: '适应症 4', p: 0.27, cost: 1 },
    { id: 'P08', group: '靶点 C', mechanism: '抑制剂', indication: '适应症 3', p: 0.27, cost: 1 },
    { id: 'P09', group: '靶点 C', mechanism: '基因疗法', indication: '适应症 4', p: 0.25, cost: 1 },
    { id: 'P10', group: '靶点 D', mechanism: '抗体', indication: '适应症 1', p: 0.24, cost: 1 }
  ];
  if (typeof module !== 'undefined' && module.exports) module.exports = P; else root.BioRiskProjects = P;
})(this);
