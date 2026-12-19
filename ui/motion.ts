import { useEffect, useLayoutEffect, useRef } from "react";
import { gsap } from "gsap";

const motionQuery="(prefers-reduced-motion: no-preference)";

export function useReveal<T extends HTMLElement>(selector:string, trigger?:unknown) {
  const root=useRef<T>(null);
  useLayoutEffect(()=>{
    if (!root.current) return;
    const media=gsap.matchMedia();
    media.add(motionQuery,()=>{
      const targets=root.current?.querySelectorAll(selector);
      if (targets?.length) gsap.from(targets,{y:7,opacity:0.25,duration:.32,stagger:.04,ease:"power2.out",clearProps:"transform,opacity"});
    });
    return ()=>media.revert();
  },[selector,trigger]);
  return root;
}

export function useLoadingPulse() {
  const root=useRef<HTMLDivElement>(null);
  useLayoutEffect(()=>{
    const media=gsap.matchMedia();
    media.add(motionQuery,()=>{
      const bars=root.current?.querySelectorAll(".preview-shapes i");
      if (bars?.length) gsap.fromTo(bars,{opacity:.45},{opacity:1,duration:.7,stagger:.09,yoyo:true,repeat:-1,ease:"sine.inOut"});
    });
    return ()=>media.revert();
  },[]);
  return root;
}

export function useButtonMotion() {
  useEffect(()=>{
    const media=gsap.matchMedia();
    media.add(motionQuery,()=>{
      const live=new Map<HTMLButtonElement,gsap.core.Tween>();
      function press(e:Event) {
        const button=e.target instanceof Element?e.target.closest("button"):null;
        if (!button || button.disabled) return;
        live.get(button)?.kill();
        live.set(button,gsap.fromTo(button,{scale:.97},{scale:1,duration:.22,ease:"power2.out",
          clearProps:"scale,transform",onComplete:()=>{live.delete(button);}}));
      }
      document.addEventListener("click",press);
      return ()=>{
        document.removeEventListener("click",press);
        live.forEach(tween=>tween.revert());
      };
    });
    return ()=>media.revert();
  },[]);
}
