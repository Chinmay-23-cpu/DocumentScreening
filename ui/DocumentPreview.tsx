import { t as tr } from "./Preferences";
import { useEffect, useRef, useState, type ReactNode, type Dispatch, type SetStateAction, type PointerEvent } from "react";
import { ForensicOverlay, ForensicBoxes } from "./ForensicOverlay";
import { Icon } from "./Icon";
import type { Evidence } from "./api";

const layers = [
  ["original", "Submitted image", "The registered synthetic source image."],
  ["reference", "Clean reference", "The clean sample for this document layout."],
  ["aligned", "Aligned and resized image", "The submission aligned to the reference layout."],
  ["grayscale", "Grayscale image", "Brightness values used in the comparison."],
  ["edges", "Edge detection", "Bright lines trace intensity edges in the submitted image."],
  ["difference", "Display difference image", "Darker regions have lower local SSIM against the clean reference."],
  ["threshold", "Display threshold image", "White marks differences selected by Otsu thresholding. Black marks the remaining pixels."],
  ["contours", "Difference contours", "Outlines trace the boundaries of white regions in the threshold image."],
  ["boxes", "Bounding boxes on submission", "Rectangles enclose the detected difference contours."],
  ["reference-boxes", "Bounding boxes on reference", "The same rectangles shown on the clean reference."],
  ["preview", "Screened document", "Screened image with inspection regions."],
] as const;

const initial = { pitch: 17, yaw: -24, zoom: 1, x: 0, y: 0 };
const limit = (zoom: number) => Math.max(0.5, Math.min(4, zoom));
type Point = {x:number; y:number};
const distance = (a:Point,b:Point) => Math.hypot(a.x-b.x,a.y-b.y);

type StageProps = {
  doc?:Evidence;
  src:string;
  alt:string;
  label:string;
  view:typeof initial;
  setView:Dispatch<SetStateAction<typeof initial>>;
  onReady?:()=>void;
};
function DocumentStage({doc,src,alt,label,view,setView,onReady}:StageProps) {
  const [imageState,setImageState] = useState<"loading"|"ready"|"error">("loading");
  const surface = useRef<HTMLDivElement>(null);
  const orbit=useRef<HTMLDivElement>(null);
  const fingers = useRef(new Map<number,Point>());
  const ready = imageState==="ready";
  useEffect(()=>{
    const stage=surface.current;
    if (!stage || !ready) return;
    function wheel(e:WheelEvent) {
      e.preventDefault();
      const delta=e.deltaY*(e.deltaMode===1?16:e.deltaMode===2?400:1);
      setView(v=>({...v,zoom:limit(v.zoom*Math.exp(-delta*.002))}));
    }
    stage.addEventListener("wheel",wheel,{passive:false});
    return ()=>stage.removeEventListener("wheel",wheel);
  },[ready,setView]);

  function move(e:PointerEvent<HTMLDivElement>) {
    const points=fingers.current;
    const before=points.get(e.pointerId);
    if (!before) return;
    const after={x:e.clientX,y:e.clientY};
    points.set(e.pointerId,after);
    const other=[...points.entries()].find(([id])=>id!==e.pointerId)?.[1];
    const dx=after.x-before.x, dy=after.y-before.y;
    if (other) {
      const scale=distance(after,other)/Math.max(1,distance(before,other));
      setView(v=>({...v,zoom:limit(v.zoom*scale),x:v.x+dx/2,y:v.y+dy/2}));
    } else if (e.shiftKey) {
      setView(v=>({...v,x:v.x+dx,y:v.y+dy}));
    } else {
      setView(v=>({...v,pitch:(v.pitch-dy*.5)%360,yaw:(v.yaw+dx*.5)%360}));
    }
  }

  return <div className="document-stage" ref={surface} tabIndex={ready?0:-1} role="group"
      aria-label={tr(label)} aria-describedby="preview-help"
      onPointerDown={e=>{
        if (!ready || e.button!==0) return;
        e.currentTarget.focus({preventScroll:true});
        e.currentTarget.setPointerCapture(e.pointerId);
        fingers.current.set(e.pointerId,{x:e.clientX,y:e.clientY});
      }} onPointerMove={move} onLostPointerCapture={e=>fingers.current.delete(e.pointerId)}
      onKeyDown={e=>{
        if (!ready) return;
        const steps:Record<string,[number,number]>={ArrowLeft:[-10,0],ArrowRight:[10,0],ArrowUp:[0,-10],ArrowDown:[0,10]};
        const step=steps[e.key];
        if (!step) return;
        e.preventDefault();
        setView(v=>e.shiftKey?{...v,x:v.x+step[0],y:v.y+step[1]}:{...v,yaw:v.yaw+step[0],pitch:v.pitch-step[1]});
      }}>
      {imageState!=="ready"&&<span role="status">{tr(imageState==="error"?"The preview image could not be loaded.":"Loading document image…")}</span>}
      <div className="forensic-scene"><div ref={orbit} className="document-orbit" style={{visibility:ready?"visible":"hidden",transform:
        `translate(${view.x}px,${view.y}px) scale(${view.zoom}) rotateX(${view.pitch}deg) rotateY(${view.yaw}deg)`}}>
        <img src={src} alt={alt} draggable={false}
          onLoad={()=>{setImageState("ready");onReady?.();}} onError={()=>setImageState("error")}/>
        {doc&&<ForensicBoxes doc={doc}/>}
        <div className="document-edge top" aria-hidden="true"/>
        <div className="document-edge bottom" aria-hidden="true"/>
        <div className="document-edge left" aria-hidden="true"/>
        <div className="document-edge right" aria-hidden="true"/>
        <div className="document-reverse" aria-hidden="true"/>
      </div></div>
      {ready&&doc&&<ForensicOverlay doc={doc} view={view} orbit={orbit}/>}
    </div>;
}

export function DocumentPreview({caseId,doc,children}:{caseId:string;doc:Evidence;children:ReactNode}) {
  const [layerIndex,setLayerIndex] = useState(layers.length - 1);
  const [layer,title,description] = layers[layerIndex];
  const [compare,setCompare] = useState(false);
  const [view,setView] = useState(initial);
  const [ready,setReady] = useState(false);
  const base = "/api/cases/"+encodeURIComponent(caseId)+"/documents/"+encodeURIComponent(doc.id);
  const viewer=useRef<HTMLDivElement>(null);
  const resumeAt=useRef(0);
  function pauseIdle() { resumeAt.current=performance.now()+3500; }
  const [idleYaw,setIdleYaw]=useState(0);
  useEffect(()=>{
    if (!doc.has_preview) return;
    const motion=window.matchMedia("(prefers-reduced-motion: reduce)");
    let elapsed=0, previous=0, frame=0;
    function tick(now:number) {
      if (now-previous>=32) {
        if (motion.matches) setIdleYaw(0);
        else if (now>=resumeAt.current && previous && !viewer.current?.querySelector(".document-stage:active,.forensic-mark:hover,.forensic-mark:focus")) {
          elapsed+=Math.min(now-previous,80);
          setIdleYaw(5*Math.sin(elapsed/2250));
        }
        previous=now;
      }
      frame=requestAnimationFrame(tick);
    }
    frame=requestAnimationFrame(tick);
    return ()=>cancelAnimationFrame(frame);
  },[doc.has_preview]);
  const pose={...view,yaw:view.yaw+idleYaw};
  if (!doc.has_preview) return <><p role="status">{tr("A redacted image is unavailable for this document.")}</p>{children}</>;

  const source = layer==="preview" || layer==="original" ? layer : "layers/"+layer;
  return <div ref={viewer} className="document-viewer" onPointerMove={pauseIdle} onPointerDown={pauseIdle}
      onWheel={pauseIdle} onKeyDown={pauseIdle} onFocus={pauseIdle}>
    <div className="layer-canvas">
      <p className="layer-description" aria-live="polite">{tr(description)}{["difference","threshold","contours","boxes","reference-boxes"].includes(layer)
        &&" "+tr("The comparison uses redacted images. Personalization and capture quality can also cause differences.")}</p>
      <div className={compare?"preview-pair comparing":"preview-pair"}>
        <div>{compare&&<h3>{tr(title)}</h3>}
          <DocumentStage key={source} doc={layer==="preview"?doc:undefined} src={base+"/"+source+"?v="+doc.version}
            alt={layer==="preview"?doc.type+" redacted document front":doc.type+" "+title}
            label="Interactive document preview" view={pose} setView={setView} onReady={()=>setReady(true)}/>
        </div>
        {compare&&<div><h3>{tr("Original document")}</h3>
          <DocumentStage src={base+"/original"} alt={doc.type+" original document"}
            label="Interactive original preview" view={pose} setView={setView}/>
        </div>}
      </div>
      <div className="preview-controls">
        <button className="iconbtn" disabled={!ready||view.zoom<=.5} aria-label={tr("Zoom out")} onClick={()=>setView(v=>({...v,zoom:limit(v.zoom-.25)}))}><Icon n="minus"/></button>
        <output aria-label={tr("Zoom level")}>{Math.round(view.zoom*100)}%</output>
        <button className="iconbtn" disabled={!ready||view.zoom>=4} aria-label={tr("Zoom in")} onClick={()=>setView(v=>({...v,zoom:limit(v.zoom+.25)}))}><Icon n="add"/></button>
        <button className="btn" disabled={!ready} onClick={()=>setView(initial)}><Icon n="rotate" size={15}/>{tr("Reset view")}</button>
        <button className="btn" aria-pressed={compare} onClick={()=>setCompare(!compare)}>
          <Icon n="compare" size={15}/>{compare?"Hide original":"Compare with original document"}
        </button>
      </div>
      <p id="preview-help">{tr("Drag or use arrow keys to rotate. Scroll or pinch to zoom. Hold Shift and drag to pan.")}</p>
      {children}
    </div>
    <aside className="layer-steps" aria-label={tr("Detection steps")}>
      <h3>{tr("Detection steps")}</h3>
      <ol>
        {layers.map(([id,name],i)=><li key={id}>
          <button type="button" aria-current={i===layerIndex?"step":undefined}
            onClick={()=>{
              if (i===layerIndex) return;
              setReady(false);
              setLayerIndex(i);
            }}>
            <span className="layer-number" aria-hidden="true">{i+1}</span>
            <span>{tr(name)}</span>
          </button>
        </li>)}
      </ol>
    </aside>
  </div>;
}
