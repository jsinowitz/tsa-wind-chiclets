const lvl=(T,v)=>{let r=T[0];for(const t of T)if(v>=t.min)r=t;return r};
const compass=d=>['N','NNE','NE','ENE','E','ESE','SE','SSE','S','SSW','SW','WSW','W','WNW','NW','NNW'][Math.round(d/22.5)%16];
const dayLabel=s=>new Date(s).toLocaleDateString('en-US',{weekday:'short',month:'numeric',day:'numeric',timeZone:'America/Chicago'});
const timeLabel=s=>new Date(s).toLocaleString('en-US',{weekday:'short',month:'numeric',day:'numeric',hour:'numeric',minute:'2-digit',timeZone:'America/Chicago',timeZoneName:'short'});
const hourLabel=s=>new Date(s).toLocaleString('en-US',{weekday:'short',month:'numeric',day:'numeric',hour:'numeric',timeZone:'America/Chicago',timeZoneName:'short'});
const getData=async()=>(await fetch('data.json',{cache:'no-store'})).json();
const upd=D=>{const age=(Date.now()-new Date(D.updated))/36e5,e=document.getElementById('u'),old=age>3;
 if(e){e.style.color=old?'#b00020':'';e.style.fontWeight=old?'600':''}
 return (old?'Warning: data may be out of date. ':'')+'Updated '+timeLabel(D.updated)};
const box=(D,p,href,sel,detail)=>{if(!p)return`<a class="chic" style="background:#ccc">n/a</a>`;const L=lvl(D.thresholds,p.max);
 return`<a class="chic${sel?' sel':''}" href="${href}" style="background:${L.hex};color:${L.text}">${L.name}${detail?`<span>${p.max} mph</span>`:''}</a>`};
// Max Wind Magnitude chiclet for day i
const chiclet=(D,i,sel,detail)=>box(D,D.days[i].max,`map.html?v=max&d=${i}`,sel,detail);
// Today's current gusts chiclet
const chicletCur=(D,sel,detail)=>box(D,D.current,'map.html?v=cur&d=0',sel,detail);
