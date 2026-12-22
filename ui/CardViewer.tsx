import { t } from "./Preferences";
import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { RoundedBoxGeometry } from "three/examples/jsm/geometries/RoundedBoxGeometry.js";
import { Icon } from "./Icon";

type Props = {
  front: string;
  back?: string;
  side: string;
  onSide: (s: string) => void;
  regions: number[][];
  regionNumbers?: number[];
  running: boolean;
  altered?: boolean;
};
const reduced = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
const clamp = (n: number, min: number, max: number) =>
  Math.max(min, Math.min(max, n));

export function CardViewer({
  front,
  back,
  side,
  onSide,
  regions,
  regionNumbers,
  running,
  altered,
}: Props) {
  const root = useRef<HTMLDivElement>(null),
    host = useRef<HTMLDivElement>(null);
  const [fallback, setFallback] = useState(false),
    [zoom, setZoom] = useState(1),
    [moving, setMoving] = useState(!reduced());
  const pose = useRef({ x: 0, y: 0, z: 1, auto: moving }),
    pointers = useRef(new Map<number, number[]>());
  const surfaces = useRef<THREE.MeshStandardMaterial[]>([]);
  const aspect = useRef(1.6);
  const isBack = side === "back";
  function scale(z: number) {
    pose.current.z = clamp(z, 0.6, 4);
    setZoom(pose.current.z);
  }
  function animate(value: boolean) {
    pose.current.auto = value;
    setMoving(value);
  }
  function turn(to: string) {
    onSide(to);
    pose.current.x = 0;
    pose.current.y = to === "back" ? Math.PI : 0;
  }
  useEffect(() => {
    pose.current.y = isBack ? Math.PI : 0;
  }, [isBack]);
  useEffect(() => {
    const el = host.current!;
    const wheel = (e: WheelEvent) => {
      e.preventDefault();
      scale(pose.current.z * Math.exp(-e.deltaY * 0.001));
    };
    el.addEventListener("wheel", wheel, { passive: false });
    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    } catch {
      setFallback(true);
      return () => el.removeEventListener("wheel", wheel);
    }
    const scene = new THREE.Scene(),
      camera = new THREE.PerspectiveCamera(34, 1, 0.05, 50);
    camera.position.z = 4;
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    el.appendChild(renderer.domElement);
    const edge = new THREE.MeshStandardMaterial({
      color: 0xd2dadd,
      roughness: 0.56,
    });
    const faces = [0, 1].map(
      () =>
        new THREE.MeshStandardMaterial({
          color: 0xc6d3d8,
          roughness: 0.8,
          metalness: 0.01,
        }),
    );
    surfaces.current = faces;
    const geometry = new RoundedBoxGeometry(2, 2, 0.045, 5, 0.022);
    const card = new THREE.Mesh(geometry, [edge, edge, edge, edge, ...faces]);
    scene.add(card, new THREE.AmbientLight(0xffffff, 2.45));
    const key = new THREE.DirectionalLight(0xfffafa, 1.05);
    key.position.set(-2, 3, 5);
    scene.add(key);
    const resize = new ResizeObserver(() => {
      const w = el.clientWidth,
        h = el.clientHeight;
      if (w && h) {
        renderer.setSize(w, h);
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
      }
    });
    resize.observe(el);
    let frame = 0;
    function render(t: number) {
      const p = pose.current,
        r = aspect.current;
      const size = Math.min(0.95, (0.99 * camera.aspect) / r) * p.z;
      card.scale.set(size * r, size, size);
      const drift = p.auto ? Math.sin(t / 1800) * 0.14 : 0;
      const ease = reduced() ? 1 : 0.14;
      card.rotation.y += (p.y + drift - card.rotation.y) * ease;
      card.rotation.x += (p.x + drift * 0.34 - card.rotation.x) * ease;
      renderer.render(scene, camera);
      frame = requestAnimationFrame(render);
    }
    frame = requestAnimationFrame(render);
    return () => {
      cancelAnimationFrame(frame);
      resize.disconnect();
      el.removeEventListener("wheel", wheel);
      geometry.dispose();
      edge.dispose();
      faces.forEach((m) => {
        m.map?.dispose();
        m.dispose();
      });
      renderer.dispose();
      renderer.forceContextLoss();
      renderer.domElement.remove();
    };
  }, []);
  useEffect(() => {
    let stale = false;
    async function paint() {
      const images = await Promise.all(
        [front, back].map(async (url) => {
          if (!url) return null;
          const img = new Image();
          img.src = url;
          await img.decode();
          return img;
        }),
      );
      if (stale) return;
      const main = images[isBack ? 1 : 0] || images[0]!;
      const ratio = (aspect.current = main.width / main.height);
      surfaces.current.forEach((surface, i) => {
        const img = images[i];
        surface.map?.dispose();
        surface.map = null;
        surface.color.set(0xc6d3d8);
        if (img) {
          const canvas = document.createElement("canvas");
          canvas.width = Math.min(3072, Math.round(3072 * ratio));
          canvas.height = Math.round(canvas.width / ratio);
          const ctx = canvas.getContext("2d")!;
          ctx.fillStyle = "#c6d3d8";
          ctx.fillRect(0, 0, canvas.width, canvas.height);
          const s = Math.min(
            canvas.width / img.width,
            canvas.height / img.height,
          );
          ctx.translate(
            (canvas.width - img.width * s) / 2,
            (canvas.height - img.height * s) / 2,
          );
          ctx.scale(s, s);
          ctx.drawImage(img, 0, 0);
          if (i === Number(isBack)) {
            const unit = img.width / 640;
            ctx.lineWidth = unit * 3;
            ctx.strokeStyle = altered ? "#ff4343" : "#ff963b";
            if (altered) ctx.setLineDash([8 * unit, 4 * unit]);
            regions.forEach(([x, y, x2, y2], idx) => {
              if (altered) {
                ctx.fillStyle = "rgba(255, 65, 65, 0.24)";
                ctx.fillRect(x, y, x2 - x, y2 - y);
              }
              ctx.strokeRect(x, y, x2 - x, y2 - y);
              if (altered) {
                const label = "#" + (regionNumbers?.[idx] ?? idx + 1);
                const bw = Math.max(24 * unit, (label.length * 8 + 10) * unit);
                const bh = 18 * unit;
                const bx = Math.max(0, Math.min(img.width - bw, x));
                const by = y > bh + 2 * unit ? y - bh - 2 * unit : Math.min(img.height - bh, y + 2 * unit);
                ctx.setLineDash([]);
                ctx.fillStyle = "#c81e2f";
                ctx.fillRect(bx, by, bw, bh);
                ctx.fillStyle = "#ffffff";
                ctx.font = `bold ${Math.round(11 * unit)}px system-ui, sans-serif`;
                ctx.textAlign = "center";
                ctx.textBaseline = "middle";
                ctx.fillText(label, bx + bw / 2, by + bh / 2);
                ctx.setLineDash([8 * unit, 4 * unit]);
              }
            });
          }
          const texture = new THREE.CanvasTexture(canvas);
          texture.colorSpace = THREE.SRGBColorSpace;
          texture.anisotropy = 4;
          surface.map = texture;
          surface.color.set(0xffffff);
        }
        surface.needsUpdate = true;
      });
    }
    paint().catch(() => {
      if (!stale) setFallback(true);
    });
    return () => {
      stale = true;
    };
  }, [front, back, isBack, regions, regionNumbers, altered]);
  const distance = () => {
    const [a, b] = [...pointers.current.values()];
    return b ? Math.hypot(a[0] - b[0], a[1] - b[1]) : 0;
  };
  const release = (id: number) => {
    pointers.current.delete(id);
    const next = Math.cos(pose.current.y) < 0 ? "back" : "front";
    if (next !== side) onSide(next);
  };
  return (
    <div className="cardviewer" ref={root}>
      <div
        className="texture"
        ref={host}
        tabIndex={0}
        role="group"
        aria-label={"Document " + side + " preview"}
        onKeyDown={(e) => {
          if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
            animate(false);
            pose.current.y += e.key === "ArrowRight" ? 0.18 : -0.18;
            release(-1);
          }
        }}
        onPointerDown={(e) => {
          e.currentTarget.setPointerCapture(e.pointerId);
          animate(false);
          pointers.current.set(e.pointerId, [e.clientX, e.clientY]);
        }}
        onPointerUp={(e) => release(e.pointerId)}
        onPointerCancel={(e) => release(e.pointerId)}
        onPointerMove={(e) => {
          const old = pointers.current.get(e.pointerId);
          if (!old) return;
          const before = distance();
          pointers.current.set(e.pointerId, [e.clientX, e.clientY]);
          if (before) scale((pose.current.z * distance()) / before);
          else {
            pose.current.y += (e.clientX - old[0]) * 0.012;
            pose.current.x = clamp(
              pose.current.x + (e.clientY - old[1]) * 0.008,
              -1.1,
              1.1,
            );
          }
        }}
      >
        {fallback &&
          (!isBack || back ? (
            <img
              alt={"Document " + side}
              style={{ transform: "scale(" + zoom + ")" }}
              src={isBack ? back : front}
            />
          ) : (
            <span>Blank reverse</span>
          ))}
        {running && moving && <i className="inspection-line" />}
      </div>
      <div className="viewerbar">
        <button onClick={() => turn("front")} aria-pressed={!isBack}>
          {t("Front")}
        </button>
        <button onClick={() => turn("back")} aria-pressed={isBack}>
          {t("Back")}
        </button>
        <button onClick={() => turn(isBack ? "front" : "back")}>
          <Icon n="rotate" />
          {t("Flip")}
        </button>
        <button aria-label="Zoom out" onClick={() => scale(zoom - 0.25)}>
          <Icon n="minus" />
        </button>
        <span aria-label="Zoom level">{Math.round(zoom * 100)}%</span>
        <button aria-label="Zoom in" onClick={() => scale(zoom + 0.25)}>
          <Icon n="add" />
        </button>
        {!fallback && (
          <button onClick={() => animate(!moving)}>
            {t(moving ? "Pause" : "Resume")}
          </button>
        )}
        <button
          onClick={() => {
            scale(1);
            turn("front");
            animate(false);
          }}
        >
          {t("Reset")}
        </button>
        <button
          onClick={() =>
            document.fullscreenElement
              ? document.exitFullscreen()
              : root.current?.requestFullscreen()
          }
          aria-label="Fullscreen"
        >
          <Icon n="scan" />
        </button>
      </div>
    </div>
  );
}
