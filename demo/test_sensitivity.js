const run=require('./sequential'),compare=require('./sensitivity'),a=require('node:assert/strict')
let n=0
for(const type of ['bio','platform','success','platformSuccess','delay','unknown'])for(const w of [0,.5,1]){
 const log=['start',type].map(t=>({key:t,id:'P01',type:t,w}))
 const before=JSON.stringify(log),s=run(log),c=compare(log,run)
 a.equal(before,JSON.stringify(log))
 for(const r of c.rows){
  a.equal(r.ids.length,Math.floor(s.cash))
  a.ok(r.delta>=-1e-10)
  a.ok(Math.abs(r.expected-r.ids.reduce((v,id)=>v+s.active.find(x=>x.id===id).p,0))<1e-9)
  if(w===r.w)a.deepEqual(r.ids,s.picks)
  n++
 }
}
console.log(n,'comparisons OK')
const log=['start','bio'].map(type=>({key:type,id:'P01',type,w:1}))
a.ok(compare(log,run).changes.some(x=>x.id==='P02'&&x.to<x.from))
a.deepEqual(compare([],run).changes,[])
