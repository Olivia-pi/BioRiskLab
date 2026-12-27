// Synthetic scenario. Each attributed report observes one factor, not the full outcome.
(function(root) {
  'use strict';
  const node = typeof module !== 'undefined';
  const {cdf, quantile} = node ? require('./model') : root.BioRisk;
  const projects = node ? require('./projects') : root.BioRiskProjects;
  const rows = projects.map((x,i)=>({...x, bio:x.group,
    platform:'平台 '+'ABCBACBDAD'[i], site:'中心 '+'1231423421'[i], q:quantile(x.p)}));
  const load = {bio:.4, platform:.3};
  const grid = Array.from({length:61},(_,i)=>(i-30)/5);
  function unit(a) {
    const sum = a.reduce((s,v)=>s+v,0);
    return a.map(v=>v/sum);
  }
  const prior = unit(grid.map(z=>Math.exp(-z*z/2)));
  function replay(events) {
    let cash = 5;
    const seen = new Set(), state = new Map(), factors = new Map(), review = new Set();
    for (const {id,key,type,w=1} of events) {
      if (!key || seen.has(key)) throw Error('事件编号缺失或重复');
      seen.add(key);
      const x = rows.find(p=>p.id===id);
      if (!x || !['start','delay','bio','platform','unknown','success','platformSuccess'].includes(type) ||
          !Number.isFinite(w) || w<0 || w>1) throw Error('无效事件');
      const old = state.get(id);
      if (type==='start') {
        if (old) throw Error('项目已启动');
        cash -= x.cost;
      } else {
        if (old!=='start' && old!=='delay') throw Error('项目不在进行中');
        if (type==='delay') {
          if (old==='delay') throw Error('本演示每个项目仅计一次延期');
          cash -= .5;
          review.add(x.site);
        }
      }
      if (cash<0) throw Error('预算不足');
      state.set(id,type);
      const positive = type==='success' || type==='platformSuccess';
      const axis = positive ? (type==='success'?'bio':'platform') : type;
      if (w>0 && (axis==='bio' || axis==='platform')) {
        const r=load[axis], name=x[axis], prev=factors.get(name)||prior;
        // Mixture of an informative outcome report and an unrelated report.
        factors.set(name,unit(grid.map((z,i)=>{
          const failure=cdf((-x.q-Math.sqrt(r)*z)/Math.sqrt(1-r));
          const likelihood = w*failure+(1-w)*(1-x.p);
          return prev[i]*(positive ? 1-likelihood : likelihood);
        })));
      }
    }
    const active = rows.map(x=>{
      const status=state.get(x.id)||'idle';
      const done=!['idle','start','delay'].includes(status);
      const a=factors.get(x.bio), b=factors.get(x.platform);
      let p=x.p;
      if (!done && (a||b)) {
        p=0;
        const residual=Math.sqrt(1-load.bio-load.platform);
        grid.forEach((z,i)=>grid.forEach((v,j)=>{
          p+=(a||prior)[i]*(b||prior)[j]*cdf(
            (x.q+Math.sqrt(load.bio)*z+Math.sqrt(load.platform)*v)/residual);
        }));
      }
      return {...x,initial:x.p,status,p:done?null:p,review:!done && status!=='delay' && review.has(x.site)};
    });
    // All starts cost one unit. Maximize expected count for the remaining slots.
    const available=active.filter(x=>x.status==='idle');
    const ranked=[...available].sort((a,b)=>b.p-a.p);
    const counts=new Map();
    const diversified=ranked.map(x=>{
      const rank=counts.get(x.bio)||0;
      counts.set(x.bio,rank+1);
      return {x,rank};
    }).sort((a,b)=>a.rank-b.rank).map(v=>v.x);
    function plan(label,list) {
      const chosen=list.slice(0,Math.floor(cash));
      return {label,ids:chosen.map(x=>x.id),expected:chosen.reduce((s,x)=>s+x.p,0)};
    }
    const plans=[plan('动态概率',ranked),plan('初始概率',available.sort((a,b)=>b.initial-a.initial)),
                 plan('靶点轮换',diversified)];
    return {cash,active,picks:plans[0].ids,plans};
  }
  if (node) module.exports=replay; else root.replay=replay;
})(this);
