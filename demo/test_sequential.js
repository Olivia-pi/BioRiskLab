const check=require('node:assert/strict'), run=require('./sequential');
const e=(id,type,w=1)=>({key:id+type,id:'P0'+id,type,w});
const a=[e(1,'start'),e(1,'bio')], b=[e(5,'start'),e(5,'platform')];
const initial=run([]), one=run(a), two=run([...a,...b]);
check.equal(two.cash,3);
check.deepEqual(two,run([...b,...a]));
check.ok(one.active[1].p<.33);
check.equal(one.active[4].p,.30);
check.ok(two.active[7].p<one.active[7].p || two.active[8].p<one.active[8].p);
check.throws(()=>run([...a,...a]));
check.throws(()=>run([e(1,'bio')]));
check.throws(()=>run([1,2,3,4,5,6].map(i=>e(i,'start'))));
const delay=run([e(1,'start'),e(1,'delay')]);
check.equal(delay.cash,3.5);
check.equal(delay.active[3].review,true);
check.deepEqual(delay.active.map(x=>x.p),initial.active.map(x=>x.p));
check.equal(run([a[0],e(1,'bio',0)]).active[1].p,.33);
check.ok(Math.abs(run([a[0],e(1,'bio',.5)]).active[1].p-(.33+one.active[1].p)/2)<1e-6);
check.ok(run([...a,e(2,'start'),e(2,'bio')]).active[2].p<one.active[2].p);
console.log([initial,one,two].map(s=>[s.cash,s.picks,s.active[1].p]));
const good=run([a[0],e(1,'success')]), platform=run([a[0],e(1,'platformSuccess')]);
check.ok(good.active[1].p>.33);
check.equal(good.active[4].p,.30);
check.ok(platform.active[4].p>.30);
check.equal(platform.active[1].p,.33);
check.equal(run([a[0],e(1,'success',0)]).active[1].p,.33);
for(const s of [initial,one,two,delay,good,platform]){
  for(const plan of s.plans){
    check.equal(new Set(plan.ids).size,Math.floor(s.cash));
    check.ok(plan.ids.every(id=>s.active.find(x=>x.id===id).status==='idle'));
    check.ok(plan.expected<=s.plans[0].expected+1e-9);
  }
}
console.log(good.active[1].p,one.plans)
