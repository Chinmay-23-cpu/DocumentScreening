import { t } from "./Preferences";
import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { RoundedBoxGeometry } from "three/examples/jsm/geometries/RoundedBoxGeometry.js";
import { Icon } from "./Icon";

type Props = {
  front?: string;
  back?: string;
  side: string;
  onSide: (s: string) => void;
  regions: number[][];
  regionNumbers?: number[];
  onRegion?: (index: number) => void;
  originalSizes?: Record<string, { width: number; height: number }>;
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
  onRegion,
  originalSizes,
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
  const pickSurface = useRef<(x: number, y: number, back: boolean) => THREE.Vector2 | undefined>(() => undefined);
  const textureFrame = useRef<{ x: number; y: number; w: number; h: number }[]>([]);
  const gesture = useRef<{ x: number; y: number; dragged: boolean } | undefined>(undefined);
  const flatView = useRef<SVGSVGElement>(null);
  const [flatSize, setFlatSize] = useState<[number, number]>();
  const [previewFailed, setPreviewFailed] = useState(false);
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
    const ray = new THREE.Raycaster();
    pickSurface.current = (x, y, back) => {
      const bounds = renderer.domElement.getBoundingClientRect();
      if (!bounds.width || !bounds.height) return;
      ray.setFromCamera(new THREE.Vector2(
        2 * (x - bounds.left) / bounds.width - 1,
        1 - 2 * (y - bounds.top) / bounds.height,
      ), camera);
      const hit = ray.intersectObject(card)[0];
      const material = hit?.face?.materialIndex;
      if (material !== (back ? 5 : 4)) return;
      const frame = textureFrame.current[(material ?? 0) - 4];
      if (hit?.uv && frame)
        return new THREE.Vector2(
          (hit.uv.x - frame.x) / frame.w,
          (1 - hit.uv.y - frame.y) / frame.h,
        );
    };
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
      pickSurface.current = () => undefined;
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
          return img.decode().then(() => img, () => null);
        }),
      );
      if (stale) return;
      const active = images[isBack ? 1 : 0];
      const main = active || images[0] || images[1];
      setPreviewFailed(Boolean((isBack ? back : front) && !active));
      if (!main) return;
      const size = originalSizes?.[side] || main;
      if (fallback) setFlatSize([size.width, size.height]);
      const ratio = (aspect.current = main.width / main.height);
      surfaces.current.forEach((surface, i) => {
        const img = images[i];
        surface.map?.dispose();
        surface.map = null;
        surface.color.set(0xc6d3d8);
        if (img) {
          const coords = originalSizes?.[i ? "back" : "front"] || img;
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
          const x = (canvas.width - img.width * s) / 2;
          const y = (canvas.height - img.height * s) / 2;
          textureFrame.current[i] = {
            x: x / canvas.width,
            y: y / canvas.height,
            w: (s / canvas.width) * (img.width / coords.width),
            h: (s / canvas.height) * (img.height / coords.height),
          };
          ctx.translate(x, y);
          ctx.scale(s, s);
          ctx.drawImage(img, 0, 0);
          if (i === Number(isBack)) {
            ctx.scale(img.width / coords.width, img.height / coords.height);
            const unit = coords.width / 640;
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
                const bx = Math.max(0, Math.min(coords.width - bw, x));
                const by = y > bh + 2 * unit ? y - bh - 2 * unit : Math.min(coords.height - bh, y + 2 * unit);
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
    paint().catch(() => { if (!stale) setPreviewFailed(true); });
    return () => {
      stale = true;
    };
  }, [front, back, isBack, side, regions, regionNumbers, altered, fallback, originalSizes]);
  function activateRegion(x: number, y: number) {
    if (!onRegion) return;
    const matrix = flatView.current?.getScreenCTM();
    const point = matrix
      ? new DOMPoint(x, y).matrixTransform(matrix.inverse())
      : pickSurface.current(x, y, isBack);
    if (!point) return;
    const i = regions.findIndex(([l, t, r, b]) =>
      point.x >= l && point.x <= r && point.y >= t && point.y <= b,
    );
    if (i < 0) return;
    animate(false);
    onRegion(i);
  }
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
          if (!pointers.current.size)
            gesture.current = { x: e.clientX, y: e.clientY, dragged: false };
          else if (gesture.current) gesture.current.dragged = true;
          pointers.current.set(e.pointerId, [e.clientX, e.clientY]);
        }}
        onPointerUp={(e) => {
          if (gesture.current && !gesture.current.dragged)
            activateRegion(e.clientX, e.clientY);
          gesture.current = undefined;
          release(e.pointerId);
        }}
        onPointerCancel={(e) => release(e.pointerId)}
        onPointerMove={(e) => {
          const old = pointers.current.get(e.pointerId);
          if (!old) return;
          const press = gesture.current;
          if (press && !press.dragged) {
            if (Math.hypot(e.clientX - press.x, e.clientY - press.y) < 5) return;
            press.dragged = true;
          }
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
        {previewFailed && <p className="texture-message">The image preview could not be displayed.</p>}
        {fallback && !previewFailed &&
          ((isBack ? back : front) ? (
            <img
              alt={"Document " + side}
              style={{ transform: "scale(" + zoom + ")" }}
              src={isBack ? back : front}
            />
          ) : (
            <span>Blank reverse</span>
          ))}
        {fallback && flatSize && (isBack ? back : front) && regions.length > 0 && (
          <svg className="flat-regions" ref={flatView} aria-hidden="true"
            style={{ transform: "scale(" + zoom + ")" }}
            viewBox={`0 0 ${flatSize[0]} ${flatSize[1]}`}>
            {regions.map(([x, y, r, b], i) => (
              <rect key={i} x={x} y={y} width={r - x} height={b - y}
                fill={altered ? "#ff41413d" : "none"}
                stroke={altered ? "#ff4343" : "#ff963b"}
                strokeWidth="2" vectorEffect="non-scaling-stroke" />
            ))}
          </svg>
        )}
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
