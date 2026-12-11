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

// ---- Snow chiclets: colored by the snow color scale at the area's highest amount, showing that amount in inches
const _hex=h=>[1,3,5].map(i=>parseInt(h.slice(i,i+2),16));
const snowHex=(D,key,v)=>{const st=D.snow&&D.snow.colors&&D.snow.colors[key];if(!st)return'#999999';
 if(v<=st[0][0])return st[0][1];
 for(let i=1;i<st.length;i++)if(v<=st[i][0]){const A=_hex(st[i-1][1]),B=_hex(st[i][1]),t=(v-st[i-1][0])/((st[i][0]-st[i-1][0])||1);
  return'#'+A.map((x,j)=>Math.round(x+(B[j]-x)*t).toString(16).padStart(2,'0')).join('')}
 return st[st.length-1][1]};
const _txt=h=>{const[r,g,b]=_hex(h);return(r*299+g*587+b*114)/1000>150?'#111':'#fff'};
const snowBox=(D,key,p,href,sel)=>{if(!p||p.max==null)return`<a class="chic" style="background:#ccc">n/a</a>`;
 const hx=snowHex(D,key,p.max);return`<a class="chic${sel?' sel':''}" href="${href}" style="background:${hx};color:${_txt(hx)}">${p.max<0.005?'None':p.max.toFixed(key==='sn7'?1:2)+' in'}</a>`};
const chicSn24=(D,i,sel)=>snowBox(D,'sn24',D.snow.days[i],`map.html?v=sn24&d=${i}`,sel);
const chicSn7=(D,sel)=>snowBox(D,'sn7',D.snow.total,'map.html?v=sn7',sel);
const chicSnObs=(D,sel)=>snowBox(D,'obs',D.snow.obs,'map.html?v=snobs',sel);
