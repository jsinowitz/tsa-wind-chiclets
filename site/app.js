const lvl=(T,v)=>{let r=T[0];for(const t of T)if(v>=t.min)r=t;return r};
const compass=d=>['N','NNE','NE','ENE','E','ESE','SE','SSE','S','SSW','SW','WSW','W','WNW','NW','NNW'][Math.round(d/22.5)%16];
const dayLabel=s=>new Date(s).toLocaleDateString('en-US',{weekday:'short',month:'numeric',day:'numeric',timeZone:'America/Chicago'});
const getData=async()=>(await fetch('data.json',{cache:'no-store'})).json();
const upd=D=>'Updated '+new Date(D.updated).toLocaleString('en-US',{timeZone:'America/Chicago',timeZoneName:'short'});
function chiclet(D,v,i,sel,detail){const p=D.days[i][v];if(!p)return`<a class="chic" style="background:#ccc">n/a</a>`;
 const L=lvl(D.thresholds,p.max);
 return`<a class="chic${sel?' sel':''}" href="map.html?v=${v}&d=${i}" style="background:${L.hex};color:${L.text}">${L.name}${detail?`<span>${p.max} mph</span>`:''}</a>`}
