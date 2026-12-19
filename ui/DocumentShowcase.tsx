import { t as tr } from "./Preferences";
import { useRef, useState, type PointerEvent } from "react";
import "./showcase.css";

const specimens = [
  {label:"Aadhaar", image:new URL("./assets/showcase/aadhaar.jpg",import.meta.url).href},
  {label:"PAN", image:new URL("./assets/showcase/pan.jpg",import.meta.url).href},
  {label:"Visa", image:new URL("./assets/showcase/visa.png",import.meta.url).href},
];

export function DocumentShowcase() {
  const [index,setIndex] = useState(0);
  const [manual,setManual] = useState(false);
  const tilt = useRef<HTMLDivElement>(null);
  const specimen = specimens[index];

  function steer(event:PointerEvent<HTMLDivElement>) {
    if (event.pointerType==="touch" && !event.buttons) return;
    const box = event.currentTarget.getBoundingClientRect();
    const yaw = Math.max(-1,Math.min(1,2*(event.clientX-box.left)/box.width-1))*70;
    const pitch = Math.max(-1,Math.min(1,1-2*(event.clientY-box.top)/box.height))*38;
    setManual(true);
    if (tilt.current) tilt.current.style.transform = `rotateX(${pitch}deg) rotateY(${yaw}deg)`;
  }
  function release() {
    setManual(false);
    if (tilt.current) tilt.current.style.transform="";
  }
  return <div className="showcase" aria-label={tr("Document specimens")}>
    <div className="showcase-stage" onPointerMove={steer} onPointerEnter={steer}
      onPointerDown={e=>{if(e.pointerType==="touch") e.currentTarget.setPointerCapture(e.pointerId);steer(e);}}
      onPointerLeave={release} onPointerCancel={release} onLostPointerCapture={release}>
      <div className="artgrid" aria-hidden="true"/>
      <div className="showcase-tilt" data-document={specimen.label} ref={tilt}>
        <div className={"showcase-card"+(manual?" manual":"")}
          onAnimationIteration={()=>setIndex(i=>(i+1)%specimens.length)}>
          <img src={specimen.image} alt={specimen.label+" specimen"} draggable={false}/>
        </div>
      </div>
    </div>
  </div>;
}
