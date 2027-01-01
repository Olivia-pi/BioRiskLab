function compareEvidence(log,run){
  const actual=run(log)
  const rows=[0,.5,1].map(w=>{
    const s=run(log.map(e=>['bio','platform','success','platformSuccess'].includes(e.type)?{...e,w}:e))
    const expected=actual.active.filter(x=>s.picks.includes(x.id)).reduce((sum,x)=>sum+x.p,0)
    return {w,ids:s.picks,expected,delta:actual.plans[0].expected-expected}
  })
  const prev=run(log.slice(0,-1))
  const changes=actual.active.flatMap((x,i)=>{
    const from=prev.active[i].p
    return from!==null&&x.p!==null&&Math.abs(x.p-from)>1e-8?[{id:x.id,from,to:x.p}]:[]
  })
  return {changes,rows,stable:actual.picks.filter(id=>rows.every(r=>r.ids.includes(id)))}
}
if(typeof module!=='undefined')module.exports=compareEvidence
