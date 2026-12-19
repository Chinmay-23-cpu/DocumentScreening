import { findingText } from "./findingText";
import { t as tr } from "./Preferences";
import { useEffect, useLayoutEffect, useId, useMemo, useRef, useState } from "react";
import { Group, Object3D, PerspectiveCamera, Vector3, MathUtils } from "three";
import type { Evidence, Region } from "./api";

type Rect = [number, number, number, number];
type View = {pitch:number; yaw:number; zoom:number; x:number; y:number};

function annotations(doc:Evidence) {
  function bounds(region?:Region):Rect | undefined {
    if (!region || !doc.width || !doc.height) return;
    const [x,y,w,h]=Array.isArray(region)?region:[region.x,region.y,region.w??region.width,region.h??region.height];
    if (!w || !h) return;
    return [x/doc.width,y/doc.height,w/doc.width,h/doc.height];
  }
  const issues=doc.findings.filter(f=>f.outcome==="fail");
  const text=issues.find(f=>f.rule_id==="visual.text" || ["dob","yob","number","masked_id"].includes(f.field??""));
  const portrait=issues.find(f=>f.rule_id==="visual.portrait");
  const mrz=issues.find(f=>f.field==="mrz");
  const second=portrait??mrz;
  const rows=["number","dob","yob","masked_id"].map(k=>bounds(doc.fields[k]?.region)).filter((r):r is Rect=>!!r);
  let first:Rect=[.27,.276,.57,.11];
  if (rows.length) {
    const x=Math.min(...rows.map(r=>r[0])), y=Math.min(...rows.map(r=>r[1]));
    first=[x,y,Math.max(...rows.map(r=>r[0]+r[2]))-x,Math.max(...rows.map(r=>r[1]+r[3]))-y];
  }
  return [
    {rect:first,title:text?"Identity text flagged":"Document number / birth date",detail:text?.explanation??"Inspection area for the printed identity fields."},
    {rect:bounds(second?.region)??(mrz&&!portrait?[.045,.8,.91,.13]:[.046,.226,.192,.287]) as Rect,
      title:portrait?"Possible portrait alteration":mrz?"MRZ discrepancy":"Portrait inspection",
      detail:second?.explanation??"Inspection area for the document portrait."}
  ];
}

export function ForensicBoxes({doc}:{doc:Evidence}) {
  const notes=useMemo(()=>annotations(doc),[doc]);
  return <>{notes.map(({rect:[x,y,w,h]},i)=><div key={i} aria-hidden="true" className="forensic-box"
    style={{left:x*100+"%",top:y*100+"%",width:w*100+"%",height:h*100+"%"}}><b>#{i+1}</b></div>)}</>;
}

export function ForensicOverlay({doc,view,orbit}:{doc:Evidence;view:View;orbit:React.RefObject<HTMLDivElement|null>}) {
  const notes=useMemo(()=>annotations(doc),[doc]);
  const svg=useRef<SVGSVGElement>(null);
  const panels=useRef<(HTMLDivElement|null)[]>([]);
  const currentView=useRef(view);
  useLayoutEffect(()=>{currentView.current=view;},[view]);
  const [active,setActive]=useState<number|null>(null);
  const arrowId=useId().replace(/:/g,"");
  useEffect(()=>{
    const layer=svg.current, face=orbit.current;
    if (!layer || !face) return;
    const cardGroup=new Group();
    const regions=notes.map(({rect:[x,y,w,h]})=>{
      const box=new Group();
      cardGroup.add(box);
      return [[x,y],[x+w,y],[x+w,y+h],[x,y+h]].map(([u,v])=>{
        const corner=new Object3D();
        box.add(corner);
        return {corner,u,v};
      });
    });
    const marks=Array.from(layer.querySelectorAll<SVGGElement>(".forensic-mark"));
    const lines=layer.querySelectorAll(".forensic-leader");
    const camera=new PerspectiveCamera();
    const point=new Vector3();
    camera.position.z=1400;
    camera.updateMatrixWorld();
    let frame=0;
    function draw() {
      if (!layer || !face) return;
      const width=layer.clientWidth,height=layer.clientHeight;
      camera.aspect=width/Math.max(1,height);
      camera.fov=MathUtils.radToDeg(2*Math.atan(height/2800));
      camera.updateProjectionMatrix();
      const view=currentView.current;
      cardGroup.position.set(view.x,-view.y,0);
      cardGroup.rotation.set(-MathUtils.degToRad(view.pitch),MathUtils.degToRad(view.yaw),0);
      // CSS scale() magnifies the projected plane's x/y axes only.
      cardGroup.updateMatrixWorld(true);
      const normal=new Vector3(0,0,1).applyQuaternion(cardGroup.quaternion);
      const front=normal.dot(point.set(-view.x/view.zoom,view.y/view.zoom,1400))>0;
      marks.forEach((mark,i)=>{
        const points=regions[i].map(({corner,u,v})=>{
          corner.position.set((u-.5)*face.offsetWidth,(.5-v)*face.offsetHeight,1);
          corner.getWorldPosition(point);
          point.x=view.x+(point.x-view.x)*view.zoom;
          point.y=-view.y+(point.y+view.y)*view.zoom;
          point.project(camera);
          return [(point.x+1)*width/2,(1-point.y)*height/2];
        });
        mark.style.display=front?"":"none";
        mark.querySelector("polygon")!.setAttribute("points",points.map(p=>p.join(",")).join(" "));
        const [x,y]=points[i===0?0:2];
        mark.querySelector("g")!.setAttribute("transform",`translate(${x} ${y})`);
        const panel=panels.current[i];
        if (!panel) return;
        const shown=front && x>=0 && x<=width && y>=0 && y<=height;
        panel.style.visibility=shown?"visible":"hidden";
        const line=lines[i];
        line.setAttribute("visibility",shown?"visible":"hidden");
        const endX=panel.offsetLeft+panel.offsetWidth/2;
        const endY=i===0?panel.offsetTop+panel.offsetHeight+3:panel.offsetTop-3;
        line.setAttribute("d",`M ${x} ${y} L ${endX} ${endY}`);
      });
      frame=requestAnimationFrame(draw);
    }
    draw();
    return ()=>cancelAnimationFrame(frame);
  },[notes,orbit]);
  return <><svg ref={svg} className="forensic-overlay" aria-label={tr("Document inspection regions")}>
    <defs><marker id={arrowId} markerWidth="5" markerHeight="5" refX="5" refY="2.5" orient="auto"><path d="M0 0 L5 2.5 L0 5 Z" fill="currentColor"/></marker></defs>
    {notes.map((note,i)=><g key={i} className="forensic-mark" tabIndex={0} role="button" aria-label={`#${i+1} ${tr(note.title)}. ${findingText(note.detail)}`}
      onPointerEnter={()=>setActive(i)} onPointerLeave={()=>setActive(null)} onFocus={()=>setActive(i)} onBlur={()=>setActive(null)}
      onClick={()=>setActive(i)} onKeyDown={e=>{if(e.key==="Escape")setActive(null);if(e.key==="Enter"||e.key===" "){e.preventDefault();setActive(i);}}}>
      <polygon/><g><rect x="-10" y="-8" width="20" height="16" rx="3"/><text textAnchor="middle" y="4">#{i+1}</text></g>
    </g>)}
    {notes.map((_,i)=><path key={i} className="forensic-leader" markerEnd={`url(#${arrowId})`}/>)}
  </svg>{notes.map((note,i)=><div key={i} ref={el=>{panels.current[i]=el;}}
    className={"forensic-callout "+(i===0?"upper":"lower")}>
    <strong>#{i+1} {tr(note.title)}</strong>{active===i&&<span>{findingText(note.detail)}</span>}
  </div>)}</>;
}
