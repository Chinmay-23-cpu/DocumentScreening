import { t } from "./Preferences";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { RoundedBoxGeometry } from "three/examples/jsm/geometries/RoundedBoxGeometry.js";
import { Icon } from "./Icon";
import {
  arrowHeadPoints,
  originalPrefix,
  truncateLabel,
  type CardMark,
  type RectBox,
} from "./TamperOverlay";

type Props = {
  front?: string;
  back?: string;
  side: string;
  onSide: (s: string) => void;
  regions: number[][];
  regionNumbers?: number[];
  frontMarks?: CardMark[];
  backMarks?: CardMark[];
  onRegion?: (index: number) => void;
  onSideRegion?: (side: "front" | "back", index: number) => void;
  originalSizes?: Record<string, { width: number; height: number }>;
  running: boolean;
  altered?: boolean;
};

type TonePalette = {
  stroke: string;
  fill: string;
  accent: string;
};

type Lane = "left" | "right" | "top" | "bottom";

type MarkAnchorSet = {
  w: number;
  h: number;
  center: [number, number];
  anchors: Record<Lane, [number, number]>;
};

type PlacedExternalCallout = {
  idx: number;
  visible: boolean;
  x: number;
  y: number;
  sx: number;
  sy: number;
  lineEndX: number;
  lineEndY: number;
  headPoints: [number, number][];
};

const CARD_HALF_THICKNESS = 0.0225;
// Roughly cos(75.5°): hide external callouts before the card turns edge-on or shows its back.
const FRONT_FACING_COS = 0.25;
const CARD_CORNERS: readonly [number, number, number][] = [
  [-1, -1, -CARD_HALF_THICKNESS],
  [1, -1, -CARD_HALF_THICKNESS],
  [-1, 1, -CARD_HALF_THICKNESS],
  [1, 1, -CARD_HALF_THICKNESS],
  [-1, -1, CARD_HALF_THICKNESS],
  [1, -1, CARD_HALF_THICKNESS],
  [-1, 1, CARD_HALF_THICKNESS],
  [1, 1, CARD_HALF_THICKNESS],
];

const TONE_PALETTES: Record<NonNullable<CardMark["tone"]>, TonePalette> = {
  alert: { stroke: "#ff4343", fill: "rgba(255, 65, 65, 0.22)", accent: "#ff5b62" },
  warn: { stroke: "#ff963b", fill: "rgba(255, 150, 59, 0.14)", accent: "#ffc067" },
  good: { stroke: "#2dd4bf", fill: "rgba(45, 212, 191, 0.12)", accent: "#5eead4" },
  info: { stroke: "#38bdf8", fill: "rgba(56, 189, 248, 0.12)", accent: "#7dd3fc" },
};

const reduced = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
const clamp = (n: number, min: number, max: number) =>
  Math.max(min, Math.min(max, n));

function resolveTone(mark: CardMark, altered?: boolean): NonNullable<CardMark["tone"]> {
  if (mark.tone) return mark.tone;
  return altered ? "alert" : "warn";
}

function markTexts(mark: CardMark, idx: number) {
  const badge = mark.badge || "#" + (mark.number ?? idx + 1);
  const primary = mark.originalValue
    ? `${originalPrefix(mark.originalSource)}: ${truncateLabel(mark.originalValue, 26)}`
    : mark.label
      ? truncateLabel(mark.label, 30)
      : "";
  const secondary =
    mark.originalValue && mark.label ? truncateLabel(mark.label, 28) : undefined;
  return { badge, primary, secondary };
}

function markAriaLabel(mark: CardMark, idx: number) {
  const { badge, primary, secondary } = markTexts(mark, idx);
  const parts = [badge, secondary, primary, mark.meta];
  if (mark.details?.length) {
    parts.push(mark.details.map((d) => `${d.label}: ${d.value}`).join(", "));
  }
  return parts.filter(Boolean).join(". ");
}

function layoutOutsideCard(
  cardRect: RectBox,
  items: MarkAnchorSet[],
  viewW: number,
  viewH: number,
): PlacedExternalCallout[] {
  const edgePad = 8;
  const pillGap = 8;
  const compact = viewW < 700 || viewW / Math.max(1, viewH) < 1.05;
  const gap = compact ? 14 : 22;

  const leftRoom = cardRect.x - gap - edgePad;
  const rightRoom = viewW - edgePad - (cardRect.x + cardRect.w + gap);
  const topRoom = cardRect.y - gap - edgePad;
  const bottomRoom = viewH - edgePad - (cardRect.y + cardRect.h + gap);
  const minSideRoom = 110;
  const minVertRoom = 44;

  const buckets: Record<Lane, { idx: number; item: MarkAnchorSet }[]> = {
    left: [],
    right: [],
    top: [],
    bottom: [],
  };

  const cardCenterX = cardRect.x + cardRect.w / 2;
  const cardCenterY = cardRect.y + cardRect.h / 2;

  items.forEach((item, idx) => {
    const preferLeft = item.center[0] <= cardCenterX;
    const preferTop = item.center[1] <= cardCenterY;
    let lane: Lane;
    if (!compact && (leftRoom >= minSideRoom || rightRoom >= minSideRoom)) {
      if (preferLeft && leftRoom >= minSideRoom) lane = "left";
      else if (!preferLeft && rightRoom >= minSideRoom) lane = "right";
      else lane = leftRoom >= rightRoom ? "left" : "right";
    } else if (topRoom >= minVertRoom || bottomRoom >= minVertRoom) {
      if (preferTop && topRoom >= minVertRoom) lane = "top";
      else if (!preferTop && bottomRoom >= minVertRoom) lane = "bottom";
      else lane = topRoom >= bottomRoom ? "top" : "bottom";
    } else {
      lane = preferLeft ? "left" : "right";
    }
    buckets[lane].push({ idx, item });
  });

  const placements = new Map<number, { lane: Lane; rect: RectBox }>();

  const placeVerticalLane = (lane: "left" | "right") => {
    const list = buckets[lane].sort((a, b) => a.item.center[1] - b.item.center[1]);
    if (!list.length) return;
    const maxY = Math.max(edgePad, viewH - edgePad);
    let cursor = edgePad;
    const entries = list.map((entry) => {
      const ideal = clamp(
        entry.item.center[1] - entry.item.h / 2,
        edgePad,
        Math.max(edgePad, maxY - entry.item.h),
      );
      const y = Math.max(cursor, ideal);
      cursor = y + entry.item.h + pillGap;
      return { ...entry, y };
    });
    const last = entries[entries.length - 1];
    const overflow = last.y + last.item.h - maxY;
    if (overflow > 0) {
      let ceiling = maxY;
      for (let i = entries.length - 1; i >= 0; i--) {
        const clampedY = Math.min(entries[i].y, ceiling - entries[i].item.h);
        entries[i].y = Math.max(edgePad, clampedY);
        ceiling = entries[i].y - pillGap;
      }
    }
    for (const entry of entries) {
      const rawX =
        lane === "left"
          ? cardRect.x - gap - entry.item.w
          : cardRect.x + cardRect.w + gap;
      const x = clamp(rawX, edgePad, Math.max(edgePad, viewW - edgePad - entry.item.w));
      placements.set(entry.idx, {
        lane,
        rect: { x, y: entry.y, w: entry.item.w, h: entry.item.h },
      });
    }
  };

  const placeHorizontalLane = (lane: "top" | "bottom") => {
    const list = buckets[lane].sort((a, b) => a.item.center[0] - b.item.center[0]);
    if (!list.length) return;
    const availW = Math.max(40, viewW - edgePad * 2);
    const rows: { idx: number; item: MarkAnchorSet; x: number }[][] = [];
    for (const entry of list) {
      const idealX = clamp(
        entry.item.center[0] - entry.item.w / 2,
        edgePad,
        Math.max(edgePad, viewW - edgePad - entry.item.w),
      );
      const current = rows[rows.length - 1];
      const usedW = current
        ? current.reduce((sum, e) => sum + e.item.w, 0) + pillGap * current.length
        : 0;
      if (!current || usedW + entry.item.w <= availW) {
        if (!current) rows.push([{ ...entry, x: idealX }]);
        else current.push({ ...entry, x: idealX });
      } else {
        rows.push([{ ...entry, x: idealX }]);
      }
    }

    let rowEdge = lane === "top" ? cardRect.y - gap : cardRect.y + cardRect.h + gap;
    rows.forEach((row) => {
      const maxRowH = Math.max(...row.map((e) => e.item.h));
      let cursor = edgePad;
      for (const entry of row) {
        entry.x = Math.max(cursor, entry.x);
        cursor = entry.x + entry.item.w + pillGap;
      }
      const last = row[row.length - 1];
      const maxX = Math.max(edgePad, viewW - edgePad);
      if (last.x + last.item.w > maxX) {
        let rightLimit = maxX;
        for (let i = row.length - 1; i >= 0; i--) {
          row[i].x = Math.max(edgePad, Math.min(row[i].x, rightLimit - row[i].item.w));
          rightLimit = row[i].x - pillGap;
        }
      }
      const rowY =
        lane === "top"
          ? Math.max(edgePad, rowEdge - maxRowH)
          : Math.min(Math.max(edgePad, viewH - edgePad - maxRowH), rowEdge);
      for (const entry of row) {
        placements.set(entry.idx, {
          lane,
          rect: { x: entry.x, y: rowY, w: entry.item.w, h: entry.item.h },
        });
      }
      rowEdge =
        lane === "top"
          ? Math.max(edgePad, rowY - pillGap)
          : Math.min(viewH - edgePad, rowY + maxRowH + pillGap);
    });
  };

  placeVerticalLane("left");
  placeVerticalLane("right");
  placeHorizontalLane("top");
  placeHorizontalLane("bottom");

  return items.map((item, idx) => {
    const placed = placements.get(idx)!;
    const { lane, rect } = placed;
    const [tx, ty] = item.anchors[lane];
    const onScreen = tx >= -20 && tx <= viewW + 20 && ty >= -20 && ty <= viewH + 20;
    const padX = Math.min(12, rect.w * 0.25);
    const padY = Math.min(10, rect.h * 0.25);
    let sx = rect.x + rect.w / 2;
    let sy = rect.y + rect.h / 2;
    if (lane === "left") {
      sx = rect.x + rect.w;
      sy = clamp(ty, rect.y + padY, rect.y + rect.h - padY);
    } else if (lane === "right") {
      sx = rect.x;
      sy = clamp(ty, rect.y + padY, rect.y + rect.h - padY);
    } else if (lane === "top") {
      sx = clamp(tx, rect.x + padX, rect.x + rect.w - padX);
      sy = rect.y + rect.h;
    } else {
      sx = clamp(tx, rect.x + padX, rect.x + rect.w - padX);
      sy = rect.y;
    }
    const dist = Math.hypot(tx - sx, ty - sy);
    const headLen = Math.min(11, Math.max(5, dist * 0.45));
    const headHalfW = Math.min(3.2, headLen * 0.34);
    const { lineEndX, lineEndY, headPoints } = arrowHeadPoints(
      sx,
      sy,
      tx,
      ty,
      headLen,
      headHalfW,
    );
    return {
      idx,
      visible: onScreen,
      x: rect.x,
      y: rect.y,
      sx,
      sy,
      lineEndX,
      lineEndY,
      headPoints,
    };
  });
}

function measureContainedImageRect(
  el: HTMLElement,
  imgW: number,
  imgH: number,
  zoom: number,
  maxPillH: number,
): RectBox | null {
  const vw = el.clientWidth;
  const vh = el.clientHeight;
  if (!vw || !vh || !imgW || !imgH) return null;
  const compact = el.dataset.compact === "true";
  const gutterX = compact ? 18 : clamp(vw * 0.25, 182, 256);
  const gutterY = compact
    ? clamp(Math.max(76, maxPillH + 22), 76, vh * 0.32)
    : clamp(vh * 0.14, 52, 88);
  const boxW = Math.max(80, vw - 2 * gutterX);
  const boxH = Math.max(80, vh - 2 * gutterY);
  const s = Math.min(boxW / imgW, boxH / imgH) * zoom;
  const w = imgW * s;
  const h = imgH * s;
  return { x: (vw - w) / 2, y: (vh - h) / 2, w, h };
}

export function CardViewer({
  front,
  back,
  side,
  onSide,
  regions,
  regionNumbers,
  frontMarks,
  backMarks,
  onRegion,
  onSideRegion,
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
  const manualTurn = useRef(false);
  const surfaces = useRef<THREE.MeshStandardMaterial[]>([]);
  const pickSurface = useRef<
    (x: number, y: number) => { point: THREE.Vector2; side: "front" | "back" } | undefined
  >(() => undefined);
  const textureFrame = useRef<{ x: number; y: number; w: number; h: number }[]>([]);
  const gesture = useRef<{ x: number; y: number; dragged: boolean } | undefined>(undefined);
  const flatView = useRef<SVGSVGElement>(null);
  const flatImgRef = useRef<HTMLImageElement>(null);
  const overlayRef = useRef<HTMLDivElement>(null);
  const calloutRefs = useRef<(HTMLButtonElement | null)[]>([]);
  const calloutSizesRef = useRef<{ w: number; h: number }[]>([]);
  const maxPillHRef = useRef(0);
  const scheduleRenderRef = useRef<() => void>(() => undefined);
  const lastOverlayShownRef = useRef<boolean | null>(null);
  const lineHaloRefs = useRef<(SVGLineElement | null)[]>([]);
  const lineRefs = useRef<(SVGLineElement | null)[]>([]);
  const headRefs = useRef<(SVGPolygonElement | null)[]>([]);
  const [flatSizes, setFlatSizes] = useState<Record<"front" | "back", [number, number] | undefined>>({
    front: undefined,
    back: undefined,
  });
  const [decodeFailed, setDecodeFailed] = useState<[boolean, boolean]>([false, false]);
  const aspect = useRef(1.6);
  const isBack = side === "back";
  const hasExplicitMarks = frontMarks !== undefined || backMarks !== undefined;
  const legacyMarks = useMemo<CardMark[]>(
    () =>
      regions.map((box, idx) => ({
        box,
        number: regionNumbers?.[idx] ?? idx + 1,
      })),
    [regions, regionNumbers],
  );
  const resolvedFrontMarks = useMemo<CardMark[]>(
    () => (hasExplicitMarks ? frontMarks || [] : !isBack ? legacyMarks : []),
    [hasExplicitMarks, frontMarks, isBack, legacyMarks],
  );
  const resolvedBackMarks = useMemo<CardMark[]>(
    () => (hasExplicitMarks ? backMarks || [] : isBack ? legacyMarks : []),
    [hasExplicitMarks, backMarks, isBack, legacyMarks],
  );
  const previewFailed = decodeFailed[isBack ? 1 : 0];
  const flatSize = flatSizes[isBack ? "back" : "front"];
  const flatMarks = isBack ? resolvedBackMarks : resolvedFrontMarks;
  const hasFrontCallouts = resolvedFrontMarks.length > 0 && Boolean(front) && !decodeFailed[0];
  const interactive = Boolean(onRegion || onSideRegion);

  const frontMarksRef = useRef<CardMark[]>(resolvedFrontMarks);
  const hasFrontCalloutsRef = useRef<boolean>(hasFrontCallouts);
  const alteredRef = useRef<boolean>(Boolean(altered));
  useEffect(() => {
    frontMarksRef.current = resolvedFrontMarks;
    hasFrontCalloutsRef.current = hasFrontCallouts;
    alteredRef.current = Boolean(altered);
    const measure = () => {
      let maxH = 0;
      const next: { w: number; h: number }[] = [];
      for (let i = 0; i < resolvedFrontMarks.length; i++) {
        const btn = calloutRefs.current[i];
        const w = btn?.offsetWidth || 160;
        const h = btn?.offsetHeight || 42;
        if (h > maxH) maxH = h;
        next.push({ w, h });
      }
      calloutSizesRef.current = next;
      maxPillHRef.current = maxH;
      scheduleRenderRef.current();
    };
    measure();
    if (!hasFrontCallouts || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(measure);
    for (let i = 0; i < resolvedFrontMarks.length; i++) {
      const btn = calloutRefs.current[i];
      if (btn) ro.observe(btn);
    }
    return () => ro.disconnect();
  }, [resolvedFrontMarks, hasFrontCallouts, altered]);

  const applyExternalLayout = useCallback((results: PlacedExternalCallout[], facingFront: boolean) => {
    const overlay = overlayRef.current;
    if (!overlay) return;
    const shown = facingFront && results.length > 0;
    if (!shown && lastOverlayShownRef.current === false) return;
    lastOverlayShownRef.current = shown;
    const nextAttr = shown ? "true" : "false";
    if (overlay.dataset.facingFront !== nextAttr) {
      overlay.dataset.facingFront = nextAttr;
    }
    overlay.style.opacity = shown ? "1" : "0";
    overlay.style.visibility = shown ? "visible" : "hidden";

    const marks = frontMarksRef.current;
    const alt = alteredRef.current;
    results.forEach((entry) => {
      const btn = calloutRefs.current[entry.idx];
      const halo = lineHaloRefs.current[entry.idx];
      const line = lineRefs.current[entry.idx];
      const head = headRefs.current[entry.idx];
      const mark = marks[entry.idx];
      if (!mark) return;
      const palette = TONE_PALETTES[resolveTone(mark, alt)];
      const vis = shown && entry.visible ? "visible" : "hidden";
      if (btn) {
        btn.style.transform = `translate3d(${entry.x.toFixed(1)}px, ${entry.y.toFixed(1)}px, 0)`;
        btn.style.visibility = vis;
        btn.style.pointerEvents = shown && entry.visible ? "auto" : "none";
      }
      if (halo) {
        halo.setAttribute("x1", entry.sx.toFixed(1));
        halo.setAttribute("y1", entry.sy.toFixed(1));
        halo.setAttribute("x2", entry.lineEndX.toFixed(1));
        halo.setAttribute("y2", entry.lineEndY.toFixed(1));
        halo.style.visibility = vis;
      }
      if (line) {
        line.setAttribute("x1", entry.sx.toFixed(1));
        line.setAttribute("y1", entry.sy.toFixed(1));
        line.setAttribute("x2", entry.lineEndX.toFixed(1));
        line.setAttribute("y2", entry.lineEndY.toFixed(1));
        line.setAttribute("stroke", palette.accent);
        line.style.visibility = vis;
      }
      if (head) {
        head.setAttribute(
          "points",
          entry.headPoints.map(([px, py]) => `${px.toFixed(1)},${py.toFixed(1)}`).join(" "),
        );
        head.setAttribute("fill", palette.accent);
        head.style.visibility = vis;
      }
    });
  }, []);

  function scale(z: number) {
    pose.current.z = clamp(z, 0.6, 4);
    setZoom(pose.current.z);
    scheduleRenderRef.current();
  }
  function animate(value: boolean) {
    pose.current.auto = value;
    setMoving(value);
    scheduleRenderRef.current();
  }
  function turn(to: string) {
    manualTurn.current = false;
    pose.current.x = 0;
    pose.current.y = to === "back" ? Math.PI : 0;
    scheduleRenderRef.current();
    onSide(to);
  }
  useEffect(() => {
    if (manualTurn.current) {
      manualTurn.current = false;
      return;
    }
    pose.current.y = isBack ? Math.PI : 0;
    scheduleRenderRef.current();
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
    const geometry = new RoundedBoxGeometry(2, 2, CARD_HALF_THICKNESS * 2, 5, 0.022);
    const card = new THREE.Mesh(geometry, [edge, edge, edge, edge, ...faces]);
    const ray = new THREE.Raycaster();
    pickSurface.current = (x, y) => {
      const bounds = renderer.domElement.getBoundingClientRect();
      if (!bounds.width || !bounds.height) return;
      ray.setFromCamera(
        new THREE.Vector2(
          (2 * (x - bounds.left)) / bounds.width - 1,
          1 - (2 * (y - bounds.top)) / bounds.height,
        ),
        camera,
      );
      const hit = ray.intersectObject(card)[0];
      const material = hit?.face?.materialIndex;
      if (material !== 4 && material !== 5) return;
      const idx = material - 4;
      const frame = textureFrame.current[idx];
      if (hit?.uv && frame)
        return {
          side: idx ? "back" : "front",
          point: new THREE.Vector2(
            (hit.uv.x - frame.x) / frame.w,
            (1 - hit.uv.y - frame.y) / frame.h,
          ),
        };
    };
    scene.add(card, new THREE.AmbientLight(0xffffff, 2.45));
    const key = new THREE.DirectionalLight(0xfffafa, 1.05);
    key.position.set(-2, 3, 5);
    scene.add(key);

    const frontNormal = new THREE.Vector3();
    const toCamera = new THREE.Vector3();
    const scratch = new THREE.Vector3();
    const halfFrustumH =
      camera.position.z * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));

    const projectLocal = (lx: number, ly: number, lz: number, vw: number, vh: number): [number, number] => {
      scratch.set(lx, ly, lz).applyMatrix4(card.matrixWorld).project(camera);
      return [((scratch.x + 1) * vw) / 2, ((1 - scratch.y) * vh) / 2];
    };

    let frame = 0;
    let disposed = false;
    function schedule() {
      if (disposed || frame) return;
      frame = requestAnimationFrame(render);
    }
    scheduleRenderRef.current = schedule;

    const resize = new ResizeObserver(() => {
      const w = el.clientWidth,
        h = el.clientHeight;
      if (w && h) {
        renderer.setSize(w, h);
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        schedule();
      }
    });
    resize.observe(el);

    function render(t: number) {
      frame = 0;
      const p = pose.current,
        r = aspect.current;
      const vw = el.clientWidth;
      const vh = el.clientHeight;
      const showCallouts = hasFrontCalloutsRef.current;

      let baseSize = Math.min(0.95, (0.99 * camera.aspect) / r);
      if (showCallouts && vw > 0 && vh > 0) {
        const compact = vw < 700 || vw / vh < 1.05;
        const compactAttr = compact ? "true" : "false";
        if (el.dataset.compact !== compactAttr) {
          el.dataset.compact = compactAttr;
        }
        const maxPillH = compact ? maxPillHRef.current : 0;
        const gutterX = compact ? 18 : clamp(vw * 0.25, 182, 256);
        const gutterY = compact
          ? clamp(Math.max(76, maxPillH + 22), 76, vh * 0.32)
          : clamp(vh * 0.14, 52, 88);
        const availWFrac = Math.max(0.36, (vw - 2 * gutterX) / vw);
        const availHFrac = Math.max(0.36, (vh - 2 * gutterY) / vh);
        const halfFrustumW = halfFrustumH * camera.aspect;
        baseSize = Math.min(halfFrustumH * availHFrac, (halfFrustumW * availWFrac) / r);
      }

      const size = baseSize * p.z;
      card.scale.set(size * r, size, size);
      const drift = p.auto ? Math.sin(t / 1800) * 0.14 : 0;
      const ease = reduced() ? 1 : 0.14;
      const targetY = p.y + drift;
      const targetX = p.x + drift * 0.34;
      const dy = targetY - card.rotation.y;
      const dx = targetX - card.rotation.x;
      card.rotation.y += dy * ease;
      card.rotation.x += dx * ease;
      const settled =
        !p.auto && Math.abs(dy * (1 - ease)) < 1e-4 && Math.abs(dx * (1 - ease)) < 1e-4;
      if (settled) {
        card.rotation.y = targetY;
        card.rotation.x = targetX;
      }
      card.updateMatrixWorld(true);
      renderer.render(scene, camera);

      const marks = frontMarksRef.current;
      const texFrame = textureFrame.current[0];
      if (showCallouts && marks.length && texFrame && vw > 0 && vh > 0) {
        frontNormal.set(0, 0, 1).applyQuaternion(card.quaternion).normalize();
        toCamera.copy(camera.position).sub(card.position).normalize();
        const facingFront = frontNormal.dot(toCamera) > FRONT_FACING_COS;
        if (!facingFront) {
          applyExternalLayout([], false);
        } else {
          let minX = Infinity,
            minY = Infinity,
            maxX = -Infinity,
            maxY = -Infinity;
          for (const [cx, cy, cz] of CARD_CORNERS) {
            const [sx, sy] = projectLocal(cx, cy, cz, vw, vh);
            if (sx < minX) minX = sx;
            if (sy < minY) minY = sy;
            if (sx > maxX) maxX = sx;
            if (sy > maxY) maxY = sy;
          }
          const cardRect: RectBox = {
            x: minX,
            y: minY,
            w: Math.max(0, maxX - minX),
            h: Math.max(0, maxY - minY),
          };
          const cachedSizes = calloutSizesRef.current;
          const anchorItems: MarkAnchorSet[] = marks.map((mark, idx) => {
            const [bx1, by1, bx2, by2] = mark.box;
            const lx1 = 2 * (texFrame.x + bx1 * texFrame.w) - 1;
            const lx2 = 2 * (texFrame.x + bx2 * texFrame.w) - 1;
            const ly1 = 1 - 2 * (texFrame.y + by1 * texFrame.h);
            const ly2 = 1 - 2 * (texFrame.y + by2 * texFrame.h);
            const lcx = (lx1 + lx2) / 2;
            const lcy = (ly1 + ly2) / 2;
            const sz = cachedSizes[idx];
            return {
              w: sz?.w || 160,
              h: sz?.h || 42,
              center: projectLocal(lcx, lcy, CARD_HALF_THICKNESS, vw, vh),
              anchors: {
                top: projectLocal(lcx, ly1, CARD_HALF_THICKNESS, vw, vh),
                bottom: projectLocal(lcx, ly2, CARD_HALF_THICKNESS, vw, vh),
                left: projectLocal(lx1, lcy, CARD_HALF_THICKNESS, vw, vh),
                right: projectLocal(lx2, lcy, CARD_HALF_THICKNESS, vw, vh),
              },
            };
          });
          applyExternalLayout(layoutOutsideCard(cardRect, anchorItems, vw, vh), true);
        }
      } else {
        applyExternalLayout([], false);
      }
      if (p.auto || !settled) {
        schedule();
      }
    }
    schedule();
    return () => {
      disposed = true;
      scheduleRenderRef.current = () => undefined;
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
  }, [applyExternalLayout]);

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
      setDecodeFailed([Boolean(front && !images[0]), Boolean(back && !images[1])]);
      const main = images[0] || images[1];
      if (!main) return;
      if (fallback) {
        const fSize = originalSizes?.front || images[0];
        const bSize = originalSizes?.back || images[1];
        setFlatSizes({
          front: fSize ? [fSize.width, fSize.height] : undefined,
          back: bSize ? [bSize.width, bSize.height] : undefined,
        });
      }
      const ratio = (aspect.current = main.width / main.height);
      const marksPerFace = [resolvedFrontMarks, resolvedBackMarks];
      surfaces.current.forEach((surface, i) => {
        const img = images[i];
        surface.map?.dispose();
        surface.map = null;
        surface.color.set(0xc6d3d8);
        if (img) {
          const coords = originalSizes?.[i ? "back" : "front"] || img;
          const canvas = document.createElement("canvas");
          const maxDim = Math.min(2048, Math.max(1024, img.width, img.height));
          if (ratio >= 1) {
            canvas.width = maxDim;
            canvas.height = Math.round(maxDim / ratio);
          } else {
            canvas.height = maxDim;
            canvas.width = Math.round(maxDim * ratio);
          }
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
          ctx.save();
          ctx.translate(x, y);
          ctx.scale(s, s);
          ctx.drawImage(img, 0, 0);
          const faceMarks = marksPerFace[i];
          if (faceMarks.length > 0) {
            // Paint only region bounding boxes on the card surface; callouts float outside.
            ctx.scale(img.width / coords.width, img.height / coords.height);
            const unit = coords.width / 640;
            ctx.lineWidth = unit * 3;
            faceMarks.forEach((mark) => {
              const [bx1, by1, bx2, by2] = mark.box;
              const tone = resolveTone(mark, altered);
              const palette = TONE_PALETTES[tone];
              ctx.setLineDash(
                tone === "alert" ? [8 * unit, 4 * unit] : [6 * unit, 3 * unit],
              );
              ctx.fillStyle = palette.fill;
              ctx.fillRect(bx1, by1, bx2 - bx1, by2 - by1);
              ctx.strokeStyle = palette.stroke;
              ctx.strokeRect(bx1, by1, bx2 - bx1, by2 - by1);
            });
            ctx.setLineDash([]);
          }
          ctx.restore();
          const texture = new THREE.CanvasTexture(canvas);
          texture.colorSpace = THREE.SRGBColorSpace;
          texture.anisotropy = 4;
          surface.map = texture;
          surface.color.set(0xffffff);
        }
        surface.needsUpdate = true;
      });
      scheduleRenderRef.current();
    }
    paint().catch(() => {
      if (!stale) setDecodeFailed([true, true]);
    });
    return () => {
      stale = true;
    };
  }, [front, back, resolvedFrontMarks, resolvedBackMarks, altered, fallback, originalSizes]);

  // Lay out external callout pills around the flat image in WebGL-disabled fallback mode.
  useEffect(() => {
    if (!fallback) return;
    const el = host.current;
    if (!el) return;
    let rafId = 0;
    const update = () => {
      const vw = el.clientWidth;
      const vh = el.clientHeight;
      const compact = vw < 700 || vw / Math.max(1, vh) < 1.05;
      el.dataset.compact = compact ? "true" : "false";
      if (!hasFrontCallouts || !flatSizes.front || !vw || !vh) {
        if (flatImgRef.current) {
          flatImgRef.current.style.width = "";
          flatImgRef.current.style.height = "";
        }
        if (flatView.current) {
          flatView.current.style.width = "";
          flatView.current.style.height = "";
        }
        applyExternalLayout([], false);
        return;
      }
      const [fw, fh] = flatSizes.front;
      let maxPillH = 0;
      if (compact) {
        for (let i = 0; i < resolvedFrontMarks.length; i++) {
          const h = calloutRefs.current[i]?.offsetHeight || 0;
          if (h > maxPillH) maxPillH = h;
        }
      }
      const cardRect = measureContainedImageRect(el, fw, fh, zoom, maxPillH);
      if (!cardRect) {
        applyExternalLayout([], false);
        return;
      }
      const cssW = `${(cardRect.w / zoom).toFixed(1)}px`;
      const cssH = `${(cardRect.h / zoom).toFixed(1)}px`;
      if (flatImgRef.current) {
        flatImgRef.current.style.width = cssW;
        flatImgRef.current.style.height = cssH;
      }
      if (flatView.current) {
        flatView.current.style.width = cssW;
        flatView.current.style.height = cssH;
      }
      if (isBack) {
        applyExternalLayout([], false);
        return;
      }
      const mapPt = (px: number, py: number): [number, number] => [
        cardRect.x + (px / fw) * cardRect.w,
        cardRect.y + (py / fh) * cardRect.h,
      ];
      const anchorItems: MarkAnchorSet[] = resolvedFrontMarks.map((mark, idx) => {
        const [bx1, by1, bx2, by2] = mark.box;
        const cx = (bx1 + bx2) / 2;
        const cy = (by1 + by2) / 2;
        const btn = calloutRefs.current[idx];
        return {
          w: btn?.offsetWidth || 160,
          h: btn?.offsetHeight || 42,
          center: mapPt(cx, cy),
          anchors: {
            top: mapPt(cx, by1),
            bottom: mapPt(cx, by2),
            left: mapPt(bx1, cy),
            right: mapPt(bx2, cy),
          },
        };
      });
      applyExternalLayout(layoutOutsideCard(cardRect, anchorItems, vw, vh), true);
    };
    update();
    rafId = requestAnimationFrame(update);
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
    };
  }, [fallback, isBack, hasFrontCallouts, flatSizes.front, zoom, resolvedFrontMarks, altered, applyExternalLayout]);

  function activateMarkIndex(targetSide: "front" | "back", index: number) {
    if (!interactive) return;
    animate(false);
    if (onSideRegion) onSideRegion(targetSide, index);
    else onRegion?.(index);
  }

  function activateRegion(x: number, y: number) {
    if (!interactive) return;
    const matrix = flatView.current?.getScreenCTM();
    const hit = matrix
      ? {
          side: (isBack ? "back" : "front") as "front" | "back",
          point: new DOMPoint(x, y).matrixTransform(matrix.inverse()),
        }
      : pickSurface.current(x, y);
    if (!hit) return;
    const targetMarks = hit.side === "back" ? resolvedBackMarks : resolvedFrontMarks;
    const i = targetMarks.findIndex(
      ({ box: [l, t, r, b] }) =>
        hit.point.x >= l && hit.point.x <= r && hit.point.y >= t && hit.point.y <= b,
    );
    if (i < 0) return;
    activateMarkIndex(hit.side, i);
  }
  const distance = () => {
    const [a, b] = [...pointers.current.values()];
    return b ? Math.hypot(a[0] - b[0], a[1] - b[1]) : 0;
  };
  const release = (id: number) => {
    pointers.current.delete(id);
    const next = Math.cos(pose.current.y) < 0 ? "back" : "front";
    if (next !== side) {
      manualTurn.current = true;
      onSide(next);
    }
  };

  return (
    <div
      className={"cardviewer" + (hasFrontCallouts ? " has-callouts" : "")}
      ref={root}
    >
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
            scheduleRenderRef.current();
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
            scheduleRenderRef.current();
          }
        }}
      >
        {previewFailed && <p className="texture-message">The image preview could not be displayed.</p>}
        {fallback && !previewFailed &&
          ((isBack ? back : front) ? (
            <img
              ref={flatImgRef}
              alt={"Document " + side}
              style={{ transform: "scale(" + zoom + ")" }}
              src={isBack ? back : front}
            />
          ) : (
            <span>Blank reverse</span>
          ))}
        {fallback && flatSize && (isBack ? back : front) && flatMarks.length > 0 && (
          <svg
            className="flat-regions"
            ref={flatView}
            aria-hidden="true"
            style={{ transform: "scale(" + zoom + ")" }}
            viewBox={`0 0 ${flatSize[0]} ${flatSize[1]}`}
          >
            {flatMarks.map((mark, i) => {
              const [x, y, r, b] = mark.box;
              const tone = resolveTone(mark, altered);
              const palette = TONE_PALETTES[tone];
              const u = flatSize[0] / 640;
              return (
                <rect
                  key={"box-" + i}
                  x={x}
                  y={y}
                  width={r - x}
                  height={b - y}
                  fill={palette.fill}
                  stroke={palette.stroke}
                  strokeDasharray={tone === "alert" ? `${8 * u} ${4 * u}` : `${6 * u} ${3 * u}`}
                  strokeWidth="2"
                  vectorEffect="non-scaling-stroke"
                />
              );
            })}
          </svg>
        )}
        {hasFrontCallouts && (
          <div
            className="card-annotation-layer"
            ref={overlayRef}
            data-facing-front="false"
            style={{ opacity: 0, visibility: "hidden" }}
          >
            <svg className="card-leader-svg" aria-hidden="true">
              {resolvedFrontMarks.map((mark, i) => {
                const palette = TONE_PALETTES[resolveTone(mark, altered)];
                return (
                  <g key={"leader-" + i}>
                    <line
                      ref={(el) => {
                        lineHaloRefs.current[i] = el;
                      }}
                      stroke="rgba(4, 19, 33, 0.85)"
                      strokeWidth="4"
                      strokeLinecap="round"
                    />
                    <line
                      ref={(el) => {
                        lineRefs.current[i] = el;
                      }}
                      stroke={palette.accent}
                      strokeWidth="2"
                      strokeLinecap="round"
                    />
                    <polygon
                      ref={(el) => {
                        headRefs.current[i] = el;
                      }}
                      fill={palette.accent}
                      stroke="rgba(4, 19, 33, 0.88)"
                      strokeWidth="0.9"
                      strokeLinejoin="round"
                    />
                  </g>
                );
              })}
            </svg>
            {resolvedFrontMarks.map((mark, i) => {
              const tone = resolveTone(mark, altered);
              const { badge, primary, secondary } = markTexts(mark, i);
              return (
                <button
                  key={"callout-" + i}
                  type="button"
                  ref={(el) => {
                    calloutRefs.current[i] = el;
                  }}
                  className={
                    `card-callout tone-${tone}` +
                    (mark.kind === "qr" ? " is-qr" : "")
                  }
                  aria-label={markAriaLabel(mark, i)}
                  onPointerDown={(e) => e.stopPropagation()}
                  onPointerUp={(e) => e.stopPropagation()}
                  onClick={() => activateMarkIndex("front", i)}
                >
                  <span className="card-callout-head">
                    <span className="card-callout-badge">{badge}</span>
                    <span className="card-callout-title">{primary}</span>
                  </span>
                  {secondary && (
                    <span className="card-callout-sub">{secondary}</span>
                  )}
                  {mark.meta && (
                    <span className="card-callout-meta">{mark.meta}</span>
                  )}
                  {!!mark.details?.length && (
                    <dl className="card-callout-kv">
                      {mark.details.map((row, j) => (
                        <div key={j} className={row.alert ? "kv-alert" : undefined}>
                          <dt>{row.label}</dt>
                          <dd>{row.value}</dd>
                        </div>
                      ))}
                    </dl>
                  )}
                </button>
              );
            })}
          </div>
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
