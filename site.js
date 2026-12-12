(() => {
  const $=id=>document.getElementById(id);
  const sim=$('sim'),full=$('expandSim');
  function syncFull(){
    const on=document.fullscreenElement===sim||sim.classList.contains('expanded');
    document.documentElement.classList.toggle('locked',on);
    full.setAttribute('aria-pressed',on);
    full.textContent=on?'Exit full screen ×':'Full screen ⤢';
    if(on)sim.scrollTop=0;
  }
  full.onclick=async()=>{
    if(document.fullscreenElement)return document.exitFullscreen();
    if(!sim.classList.contains('expanded')&&sim.requestFullscreen){
      try{await sim.requestFullscreen();return;}catch{}
    }
    sim.classList.toggle('expanded');
    syncFull();
  };
  document.addEventListener('fullscreenchange',syncFull);
  document.addEventListener('keydown',e=>{
    if(e.key==='Escape'&&sim.classList.contains('expanded'))full.click();
  });

  const viewer=document.createElement('dialog');
  viewer.id='viewer';
  viewer.setAttribute('aria-label','Enlarged paper figure');
  viewer.innerHTML='<div><button>Zoom in</button><button>Close ×</button></div><section><img alt=""></section>';
  document.body.append(viewer);
  const [zoom,close]=viewer.querySelectorAll('button'),img=viewer.querySelector('img');
  function magnify(on){
    img.classList.toggle('zoom',on);
    zoom.textContent=on?'Fit to screen':'Zoom in';
  }
  zoom.onclick=img.onclick=()=>magnify(!img.classList.contains('zoom'));
  close.onclick=()=>viewer.close();
  viewer.onclick=e=>{if(e.target===viewer)viewer.close();};
  for(const f of document.querySelectorAll('figure.img-frame')){
    const thumb=f.querySelector('img'),b=document.createElement('button');
    b.setAttribute('aria-label','Enlarge '+thumb.alt);
    b.className='enlarge';
    b.innerHTML='<span>Enlarge ⤢</span>';
    b.prepend(thumb);
    f.append(b);
    b.onclick=()=>{
      img.src=thumb.src;img.alt=thumb.alt;
      magnify(false);
      viewer.showModal();
      viewer.querySelector('section').scrollTo(0,0);
    };
  }
  for(const pre of document.querySelectorAll('.quick pre')){
    const b=document.createElement('button');
    b.className='quiet';
    b.textContent='Copy commands';
    pre.after(b);
    b.onclick=async()=>{
      try{await navigator.clipboard.writeText(pre.textContent);b.textContent='Copied ✓';}
      catch{window.getSelection().selectAllChildren(pre);b.textContent='Text selected';}
      setTimeout(()=>b.textContent='Copy commands',2000);
    };
  }

  // Orthographic left lateral view. Rasterize the existing mesh once, caching
  // the nearest parcel and sulcal depth per pixel for all 40 horizons.
  const canvas=$('spatial'),ctx=canvas.getContext('2d');
  const {width:w,height:h}=canvas,M=window.MESH;
  const decode=(key,T)=>new T(Uint8Array.from(atob(M[key]),c=>c.charCodeAt(0)).buffer);
  const pos=decode('pos',Int16Array),faces=decode('faces',Uint16Array);
  const label=decode('label',Uint16Array),sulc=decode('sulc',Uint8Array);
  const vertices=Array.from({length:M.nv/2},(_,i)=>[-pos[3*i+1],-pos[3*i+2],pos[3*i]]);
  const limits=[0,1].map(j=>{const a=vertices.map(v=>v[j]);return [Math.min(...a),Math.max(...a)];});
  const scale=Math.min(...limits.map(([a,b],i)=>((i?h:w)-6)/(b-a)));
  for(const v of vertices)for(let j=0;j<2;j++)v[j]=(j?h:w)/2+scale*(v[j]-(limits[j][0]+limits[j][1])/2);
  const depth=new Float32Array(w*h).fill(Infinity),parcels=new Uint16Array(w*h);
  const shade=new Float32Array(w*h),pixels=ctx.createImageData(w,h);
  for(let i=0;i<faces.length/2;i+=3){
    const a=faces[i],b=faces[i+1],c=faces[i+2];
    const [x,y,z]=vertices[a],[u,v,t]=vertices[b],[r,s,d]=vertices[c];
    const det=(v-s)*(x-r)+(r-u)*(y-s);
    if(!det)continue;
    for(let j=Math.ceil(Math.min(y,v,s));j<=Math.max(y,v,s);j++){
      for(let k=Math.ceil(Math.min(x,u,r));k<=Math.max(x,u,r);k++){
        const A=((v-s)*(k-r)+(r-u)*(j-s))/det,B=((s-y)*(k-r)+(x-r)*(j-s))/det,C=1-A-B;
        if(Math.min(A,B,C)<0)continue;
        const p=j*w+k,Z=A*z+B*t+C*d;
        if(Z>=depth[p])continue;
        depth[p]=Z;
        parcels[p]=label[A>B?(A>C?a:c):(B>C?b:c)];
        shade[p]=1-.21*(A*sulc[a]+B*sulc[b]+C*sulc[c])/255;
      }
    }
  }
  const colors=Array.from({length:101},(_,i)=>{
    const target=i<50?[207,119,34]:[20,116,122];
    return [251,248,236].map((v,j)=>v+(target[j]-v)*Math.abs(i-50)/50);
  });
  const series=Object.entries(window.FIG.state_share_by_seconds).sort((a,b)=>a[0]-b[0]);
  const x=i=>43+i*338/39,y=i=>139-series[i][1]*128;
  const line=series.map((_,i)=>x(i)+','+y(i)).join(' ');
  $('area').innerHTML='<rect x="43" y="11" width="338" height="128" fill="#f6d7b7"/>'+
    '<polygon points="43,139 '+line+' 381,139" fill="#72b9b7"/>'+
    '<line x1="43" y1="75" x2="381" y2="75" stroke="#fff" stroke-dasharray="4 4"/>'+
    '<polyline points="'+line+'" fill="none" stroke="#0e585d" stroke-width="2"/>'+
    '<g font-size="13" fill="#4b565a"><text x="2" y="16">100%</text><text x="10" y="79">50%</text><text x="18" y="142">0%</text><text x="43" y="163">1.5 s</text><text x="195" y="163">30 s</text><text x="381" y="163" text-anchor="end">59.6 s</text></g>'+
    '<g id="cursor" stroke="#182226" stroke-width="2"><path d="M0 6V144"/><circle r="5" fill="#fff"/></g>';
  let region=0;
  function inspect(){
    $('parcelInfo').textContent=region?M.names[region-1].replaceAll('_',' ')+' · '+window.statePercent[$('lead').value][region-1]+'% state':'Tap or hover over a region to inspect it';
  }
  canvas.onpointermove=canvas.onpointerdown=e=>{
    const rect=canvas.getBoundingClientRect();
    region=parcels[Math.floor((e.clientY-rect.top)*h/rect.height)*w+Math.floor((e.clientX-rect.left)*w/rect.width)];
    inspect();
  };
  window.drawShares=i=>{
    const pct=Math.round(100*series[i][1]),sec=series[i][0]+' s ahead';
    $('lead').setAttribute('aria-valuetext',sec);
    $('seconds').textContent=sec;
    $('shareS').textContent=pct+'% state';
    $('shareA').textContent=(100-pct)+'% stimulus';
    $('cursor').setAttribute('transform','translate('+x(i)+' 0)');
    $('cursor').lastElementChild.setAttribute('cy',y(i));
    const shares=window.statePercent[i];
    for(let p=0;p<w*h;p++){
      if(!shade[p])continue;
      const rgb=parcels[p]?colors[shares[parcels[p]-1]]:[175,176,175];
      for(let c=0;c<3;c++)pixels.data[4*p+c]=rgb[c]*shade[p];
      pixels.data[4*p+3]=255;
    }
    ctx.putImageData(pixels,0,0);
    inspect();
  };
})();
