// The 3D hospital: a cutaway scale model driven by the same simulation state as the 2D plan.
// What is real: occupied, staffed and physical beds per ward, patients in the ED and their stage,
// the queue and its urgency, doctors and nurses on shift, placements, diversions, time of day.
// What is drawing only: which individual bed or spot somebody takes, walking routes, and where
// staff stand (the simulator tracks counts, not positions).

import { ED_CAPACITY, UNITS, advanceBeds, ease, isNight, mulberry, unstaffedBeds, type Beds, type FloorProps, type Placement, type Unit } from "./floor";
import { Group, Renderer, type Light, type RGB, type Vec3 } from "./gl";
import { PRIORITY_COLORS, UNIT_COLORS } from "./policies";

type Point = readonly [number, number]; // x, z on the floor

// ------------------------------------------------------------------------------------ layout
// x runs from the road (west) to the ward windows (east); z from the back wall to the viewer.
const WARD_X0 = 0, WARD_X1 = 32, ED_X0 = -20, ED_X1 = -4, CORRIDOR_X = -2, Z0 = -20, Z1 = 15, ROAD_X = -28;
const WARDS: Record<Unit, { z0: number; z1: number }> = { MED: { z0: -20, z1: -7 }, SURG: { z0: -7, z1: 6 }, ICU: { z0: 6, z1: 15 } };
const ED_DOOR: Point = [ED_X1, 1.5];
const ENTRANCE_Z = -1.5;
const BED_H = 0.5;
const MAX_QUEUE = 40;

interface Spot { x: number; z: number; /** which way the pillow points along z */ head: 1 | -1; aisle: number }

/** Four rows of beds on two aisles per ward; one row and one aisle in intensive care. */
function bedSpot(unit: Unit, i: number, n: number): Spot {
  const { z0, z1 } = WARDS[unit];
  const rows = unit === "ICU" ? 1 : 4;
  const cols = Math.max(unit === "ICU" ? 12 : 18, Math.ceil(n / rows));
  const x = WARD_X0 + 1.3 + ((i % cols) + 0.5) * ((WARD_X1 - WARD_X0 - 1.8) / cols);
  const row = Math.floor(i / cols);
  if (unit === "ICU") return { x, z: z0 + 1.9, head: -1, aisle: z0 + 5.2 };
  return { x, z: [z0 + 1.5, z0 + 5.3, z1 - 5.1, z1 - 1.5][row], head: row === 0 || row === 2 ? -1 : 1, aisle: row < 2 ? z0 + 3.4 : z1 - 3.3 };
}
const edSpot = (i: number): Point => [ED_X0 + 2 + (i % 6) * 2.45, Z0 + 2.4 + Math.floor(i / 6) * 3.1];
const queueSpot = (i: number): Point => [ED_X0 + 2 + (i % 8) * 1.75, 3.6 + Math.floor(i / 8) * 2.3];

// ------------------------------------------------------------------------------------ camera
interface Shot { at: Vec3; yaw: number; lift: number; dist: number }
export type ViewName = "all" | "ED" | "queue" | "door" | Unit;
const SHOTS: Record<ViewName, Shot> = {
  all: { at: [4, 0, -2], yaw: -0.42, lift: 0.78, dist: 84 },
  ED: { at: [-12, 0, -4.5], yaw: -0.3, lift: 0.85, dist: 46 },
  queue: { at: [-13.5, 0, 4.5], yaw: -0.5, lift: 0.5, dist: 27 },
  door: { at: [9, 0, -7], yaw: -0.62, lift: 0.68, dist: 36 },
  MED: { at: [16, 0, -13.5], yaw: 0.12, lift: 0.82, dist: 43 },
  SURG: { at: [16, 0, -0.5], yaw: 0.12, lift: 0.82, dist: 43 },
  ICU: { at: [16, 0, 9.5], yaw: 0.2, lift: 0.62, dist: 36 },
};
const mixShot = (a: Shot, b: Shot, k: number): Shot => {
  const m = (p: number, q: number) => p + (q - p) * k;
  return { at: [m(a.at[0], b.at[0]), m(a.at[1], b.at[1]), m(a.at[2], b.at[2])], yaw: m(a.yaw, b.yaw), lift: m(a.lift, b.lift), dist: m(a.dist, b.dist) };
};
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

// ------------------------------------------------------------------------------------ colours
/** Reads the site's CSS colours (any syntax, including var() and color-mix()) as linear RGB. */
function readColors(host: HTMLElement): (css: string) => RGB {
  const probe = host.appendChild(document.createElement("i"));
  const ctx = Object.assign(document.createElement("canvas"), { width: 1, height: 1 }).getContext("2d", { willReadFrequently: true })!;
  const cache = new Map<string, RGB>();
  return (css) => {
    const hit = cache.get(css);
    if (hit) return hit;
    host.append(probe);
    probe.style.color = css;
    ctx.clearRect(0, 0, 1, 1);
    ctx.fillStyle = getComputedStyle(probe).color;
    probe.remove();
    ctx.fillRect(0, 0, 1, 1);
    const [r, g, b] = ctx.getImageData(0, 0, 1, 1).data;
    const rgb: RGB = [(r / 255) ** 2.2, (g / 255) ** 2.2, (b / 255) ** 2.2];
    cache.set(css, rgb);
    return rgb;
  };
}
const blend = (a: RGB, b: RGB, k: number): RGB => [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k, a[2] + (b[2] - a[2]) * k];
const hex = (h: string): RGB => [1, 3, 5].map((i) => (parseInt(h.slice(i, i + 2), 16) / 255) ** 2.2) as unknown as RGB;

const WHITE: RGB = [0.92, 0.92, 0.92], RED = hex("#d03b3b"), LAMP = hex("#ffdf9e");
const LOOK = {
  light: { wall: hex("#ffffff"), floor: hex("#eef2f8"), ground: hex("#dbe4ee"), path: hex("#c9d3df"), road: hex("#8d99a9"), metal: hex("#b6c0cc"), off: hex("#a9b1bc"), leaf: hex("#7fb894"), dim: 1 },
  dark: { wall: hex("#6f83a3"), floor: hex("#24334b"), ground: hex("#101a2a"), path: hex("#1d2a3f"), road: hex("#0b1220"), metal: hex("#5d6d86"), off: hex("#2b3547"), leaf: hex("#2f6a58"), dim: 0.8 },
};
type Look = typeof LOOK.light;
type Paint = (css: string) => RGB;

// ----------------------------------------------------------------------------------- building
function wallWithGaps(g: Group, look: Look, axis: "x" | "z", at: number, from: number, to: number, height: number, gaps: number[], cap: RGB): void {
  const GAP = 1.5, T = 0.26;
  let start = from;
  for (const stop of [...gaps.sort((a, b) => a - b), Infinity]) {
    const end = Math.min(to, stop - GAP);
    const len = end - start, mid = (start + end) / 2;
    if (len > 0.1) {
      const [x, z, sx, sz] = axis === "x" ? [mid, at, len + T, T] : [at, mid, T, len + T];
      g.box.add(x, 0, z, sx, height, sz, look.wall);
      g.box.add(x, height, z, sx, 0.09, sz, cap);
    }
    start = stop + GAP;
  }
}

/** Everything that never moves. Rebuilt only when the theme changes. */
function build(g: Group, look: Look, paint: Paint): void {
  g.clear();
  const accent = paint("var(--accent)");
  g.box.add(6, -0.6, -2, 260, 0.5, 260, look.ground);
  g.box.add(ROAD_X, -0.14, -2, 7, 0.1, 260, look.road);
  for (let z = -60; z <= 60; z += 4) g.box.add(ROAD_X, -0.08, z, 0.16, 0.06, 1.8, look.wall);
  g.box.add(-22.2, -0.14, ENTRANCE_Z, 5, 0.12, 13, look.road);
  g.box.add(6, -0.3, -2.5, 54.5, 0.3, 37.5, look.path);
  // floors, tinted by ward so each room reads at a glance
  g.box.add((ED_X0 + ED_X1) / 2, -0.06, (Z0 + Z1) / 2, ED_X1 - ED_X0, 0.1, Z1 - Z0, look.floor);
  g.box.add((ED_X0 + ED_X1) / 2, -0.03, 7.9, 15, 0.1, 12, blend(look.floor, paint("var(--status-serious)"), 0.16));
  g.box.add(CORRIDOR_X, -0.06, (Z0 + Z1) / 2, 4, 0.1, Z1 - Z0, blend(look.floor, look.path, 0.6));
  for (const u of UNITS) {
    const { z0, z1 } = WARDS[u], color = paint(UNIT_COLORS[u]);
    g.box.add((WARD_X0 + WARD_X1) / 2, -0.06, (z0 + z1) / 2, WARD_X1 - WARD_X0, 0.1, z1 - z0, blend(look.floor, color, 0.13));
    const aisles = [...new Set([0, 18, 36, 54].map((i) => bedSpot(u, u === "ICU" ? 0 : i, 72).aisle))];
    for (const a of aisles) g.box.add((WARD_X0 + WARD_X1) / 2, -0.03, a, WARD_X1 - WARD_X0 - 1, 0.1, 1.1, blend(look.floor, color, 0.3));
    wallWithGaps(g, look, "z", WARD_X0, z0, z1, 0.8, aisles, color);
    wallWithGaps(g, look, "z", WARD_X1, z0, z1, 1.7, [], color);
    if (u !== "MED") wallWithGaps(g, look, "x", z0, WARD_X0, WARD_X1, 0.8, [], color);
  }
  // outer walls: high at the back, low towards the viewer
  wallWithGaps(g, look, "x", Z0, ED_X0, ED_X1, 2.1, [], accent);
  wallWithGaps(g, look, "x", Z0, WARD_X0, WARD_X1, 2.1, [], paint(UNIT_COLORS.MED));
  wallWithGaps(g, look, "x", Z1, ED_X0, WARD_X1, 0.6, [CORRIDOR_X], accent);
  wallWithGaps(g, look, "z", ED_X0, Z0, Z1, 0.8, [ENTRANCE_Z], accent);
  wallWithGaps(g, look, "z", ED_X1, Z0, Z1, 0.8, [ED_DOOR[1]], accent);
  // emergency entrance: canopy on posts, and the red cross sign
  for (const z of [-4.2, 4.2]) g.tube.add(-23.6, 0, ENTRANCE_Z + z, 0.22, 2.6, 0.22, look.metal);
  g.box.add(-22.1, 2.6, ENTRANCE_Z, 4, 0.3, 9.4, look.wall);
  g.box.add(-24.12, 2.5, ENTRANCE_Z, 0.12, 0.5, 9.4, RED, 0.85);
  g.box.add(-22.4, 0, -9.5, 2.6, 5.2, 0.5, look.wall);
  g.box.add(-22.4, 3.1, -9.2, 0.5, 1.6, 0.16, RED, 0.9);
  g.box.add(-22.4, 3.65, -9.2, 1.6, 0.5, 0.16, RED, 0.9);
  // street lamps and trees
  for (const z of [-34, -18, 10, 26]) {
    g.tube.add(-24.1, 0, z, 0.14, 4.2, 0.14, look.metal);
    g.ball.add(-24.1, 4.1, z, 0.6, 0.6, 0.6, LAMP, -1);
  }
  const rng = mulberry(7);
  for (const [x0, z0, x1, z1, n] of [[-36, -36, -33, 36, 9], [-18, -31, 34, -25, 11], [36, -24, 42, 20, 8], [22, 21, 38, 28, 4]]) {
    for (let i = 0; i < n; i++) {
      const x = x0 + (x1 - x0) * (x1 - x0 > z1 - z0 ? (i + rng()) / n : rng()), z = z0 + (z1 - z0) * (x1 - x0 > z1 - z0 ? rng() : (i + rng()) / n);
      const s = 1.5 + rng() * 1.1;
      g.tube.add(x, -0.1, z, 0.26, 1.4, 0.26, look.metal);
      g.ball.add(x, 0.8, z, s, s * 1.35, s, look.leaf);
      g.ball.add(x + 0.5, 0.7, z + 0.35, s * 0.7, s * 0.8, s * 0.7, look.leaf);
    }
  }
}

// ------------------------------------------------------------------------------ things that move
interface BedAnim { fill: number; fillAt: number; occupied: boolean }
interface Walker { route: Point[]; length: number; start: number; dur: number; color: RGB; off: boolean; tag?: HTMLElement }
interface Vehicle { start: number; away: boolean; tag?: HTMLElement }

const WALK_MS = 2300, PING_MS = 800, PASS_MS = 3200, DROP_MS = 4600;

function route(p: Placement, n: number): Point[] {
  const bed = bedSpot(p.unit, p.bed, n);
  const end: Point[] = [[CORRIDOR_X, bed.aisle], [bed.x, bed.aisle], [bed.x, bed.z - bed.head * 1.2]];
  if (p.from === "ED") return [[-9, 5], ED_DOOR, [CORRIDOR_X, ED_DOOR[1]], ...end];
  const { aisle } = bedSpot(p.from, 0, n);
  return [[8, aisle], [CORRIDOR_X, aisle], ...end];
}
function along(r: Point[], length: number, k: number): { x: number; z: number; yaw: number } {
  let d = clamp(k, 0, 1) * length;
  for (let i = 1; i < r.length; i++) {
    const dx = r[i][0] - r[i - 1][0], dz = r[i][1] - r[i - 1][1], l = Math.hypot(dx, dz);
    if (d <= l || i === r.length - 1) {
      const t = l ? Math.min(1, d / l) : 1;
      return { x: r[i - 1][0] + dx * t, z: r[i - 1][1] + dz * t, yaw: Math.atan2(dx, dz) };
    }
    d -= l;
  }
  return { x: r[0][0], z: r[0][1], yaw: 0 };
}

export interface HospitalOptions {
  /** Where the picture's centre sits, in half-widths/half-heights from the middle. */
  shift?: () => readonly [number, number];
  labels?: () => Iterable<[ViewName, HTMLElement]>;
  /** Show "Turned away" and "Other ward" next to the patients and ambulances concerned. */
  tags?: boolean;
  onLost: () => void;
}

const LABEL_AT: Partial<Record<ViewName, Vec3>> = {
  ED: [-12, 2.6, Z0], queue: [-12, 1.4, 14.5], MED: [16, 2.8, Z0], SURG: [16, 1.2, -6.6], ICU: [16, 1.2, 6.2],
};

export class Hospital3D {
  private canvas = document.createElement("canvas");
  private gfx: Renderer;
  private fixed = new Group();
  private live = new Group();
  private fixedDirty = true;
  private paint!: Paint;
  private look: Look = LOOK.light;
  private rng = mulberry(20261027);
  private beds: Beds | null = null;
  private anim: Record<Unit, BedAnim[]> = { MED: [], SURG: [], ICU: [] };
  private props: FloorProps | null = null;
  private walkers: Walker[] = [];
  private vehicles: Vehicle[] = [];
  private queue: { color: RGB; urgent: boolean }[] = [];
  private night = 0;
  private goal: Shot = SHOTS.all;
  private shot: Shot = { ...SHOTS.all, dist: 120, lift: 1.05, yaw: -0.95 };
  private drag = { yaw: 0, lift: 0, zoom: 1 };
  private lean = { x: 0, y: 0, tx: 0, ty: 0 };
  private raf = 0;
  private last = 0;
  private slow = 0;
  private quality = 1;
  private width = 1;
  private height = 1;
  private cleanups: (() => void)[] = [];

  constructor(private host: HTMLElement, private options: HospitalOptions) {
    this.gfx = new Renderer(this.canvas, { inside: [ED_X0, Z0, WARD_X1, Z1], fade: [4, -2, 34, 62], shadowRadius: 46 });
    this.canvas.setAttribute("aria-hidden", "true");
    host.prepend(this.canvas);
    this.repaint();
    this.listen();
  }

  // ---- inputs ------------------------------------------------------------------------------
  private listen(): void {
    const on = (target: EventTarget, type: string, fn: (e: never) => void, opts?: AddEventListenerOptions) => {
      target.addEventListener(type, fn as EventListener, opts);
      this.cleanups.push(() => target.removeEventListener(type, fn as EventListener, opts));
    };
    const size = new ResizeObserver(() => this.resize());
    size.observe(this.host);
    const theme = new MutationObserver(() => this.repaint());
    theme.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    const seen = new IntersectionObserver(([e]) => (e.isIntersecting ? this.resume() : this.pause()));
    seen.observe(this.host);
    this.cleanups.push(() => { size.disconnect(); theme.disconnect(); seen.disconnect(); });
    on(matchMedia("(prefers-color-scheme: dark)"), "change", () => this.repaint());
    on(this.canvas, "webglcontextlost", () => this.options.onLost());
    on(window, "pointermove", (e: PointerEvent) => {
      this.lean.tx = (e.clientX / innerWidth) * 2 - 1;
      this.lean.ty = (e.clientY / innerHeight) * 2 - 1;
    }, { passive: true });
  }

  /** Lets the visitor turn the model by dragging, and zoom by pinching or with Ctrl + wheel.
   *  A plain wheel or a vertical swipe still scrolls the page. */
  allowOrbit(): void {
    const c = this.canvas;
    const pointers = new Map<number, Point>();
    let pinch = 0;
    c.style.touchAction = "pan-y";
    c.style.cursor = "grab";
    c.onpointerdown = (e) => { pointers.set(e.pointerId, [e.clientX, e.clientY]); c.setPointerCapture(e.pointerId); c.style.cursor = "grabbing"; pinch = 0; };
    c.onpointermove = (e) => {
      const p = pointers.get(e.pointerId);
      if (!p) return;
      pointers.set(e.pointerId, [e.clientX, e.clientY]);
      if (pointers.size === 2) {
        const [a, b] = [...pointers.values()];
        const d = Math.hypot(a[0] - b[0], a[1] - b[1]);
        if (pinch) this.zoom(pinch / d);
        pinch = d;
        return;
      }
      this.drag.yaw -= (e.clientX - p[0]) * 0.006;
      this.drag.lift = clamp(this.drag.lift + (e.clientY - p[1]) * 0.004, 0.28 - this.goal.lift, 1.45 - this.goal.lift);
    };
    c.onpointerup = c.onpointercancel = (e) => { pointers.delete(e.pointerId); pinch = 0; c.style.cursor = "grab"; };
    const wheel = (e: WheelEvent) => { if (e.ctrlKey) { e.preventDefault(); this.zoom(Math.exp(e.deltaY * 0.004)); } };
    c.addEventListener("wheel", wheel, { passive: false });
  }

  zoom(factor: number): void { this.drag.zoom = clamp(this.drag.zoom * factor, 0.35, 1.5); }

  focus(view: ViewName): void {
    // keep the shortest way round after the visitor has turned the model several times
    this.shot.yaw = ((this.shot.yaw + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI;
    this.goal = SHOTS[view];
    this.drag = { yaw: 0, lift: 0, zoom: 1 };
  }

  /** Scroll-driven camera: 0 is the first shot, 1 the second, and so on. */
  glide(shots: readonly ViewName[], t: number): void {
    const k = clamp(t, 0, shots.length - 1), i = Math.min(shots.length - 2, Math.floor(k));
    this.goal = mixShot(SHOTS[shots[i]], SHOTS[shots[i + 1]], ease(k - i));
  }

  update(props: FloorProps): void {
    const changed = props.state.time !== this.props?.state.time;
    this.props = props;
    if (!changed) return;
    const now = performance.now(), { state } = props;
    const first = this.beds === null;
    const { beds, placements } = advanceBeds(this.beds, state, props.newDecisions, this.rng, 600, WALK_MS);
    this.beds = beds;
    for (const u of UNITS) {
      this.anim[u] = beds[u].map((b, i) => {
        const old = this.anim[u][i] ?? { fill: 0, fillAt: 0, occupied: false };
        if (b.state === "free") return { ...old, occupied: false };
        return old.occupied ? old : { ...old, occupied: true, fillAt: now + (b.arrive ?? (first ? i * 9 : 300)) };
      });
    }
    for (const p of placements) {
      const r = route(p, beds[p.unit].length);
      const length = r.slice(1).reduce((s, q, i) => s + Math.hypot(q[0] - r[i][0], q[1] - r[i][1]), 0);
      this.walkers.push({ route: r, length, start: now + p.delay, dur: WALK_MS, color: this.paint(PRIORITY_COLORS[p.priority]), off: p.off });
    }
    this.queue = [...state.waiting_requests].sort((a, b) => a.priority - b.priority || a.created_at - b.created_at).slice(0, MAX_QUEUE)
      .map((r) => ({ color: this.paint(PRIORITY_COLORS[r.priority]), urgent: r.priority <= 2 }));
    if (first) return;
    for (let i = 0; i < Math.min(5, props.newDiversions); i++) this.vehicles.push({ start: now + i * 520, away: true });
    if (props.playing && state.ed_count < ED_CAPACITY) this.vehicles.push({ start: now, away: false });
  }

  // ---- housekeeping ------------------------------------------------------------------------
  private get still(): boolean { return document.documentElement.classList.contains("reduce-motion"); }

  private repaint(): void {
    this.paint = readColors(this.host);
    const [r, g, b] = this.paint("var(--page)");
    this.look = r + g + b < 0.6 ? LOOK.dark : LOOK.light;
    build(this.fixed, this.look, this.paint);
    this.fixedDirty = true;
  }
  private resize(): void {
    const ratio = Math.min(devicePixelRatio || 1, 1.75) * this.quality;
    this.width = this.host.clientWidth;
    this.height = this.host.clientHeight;
    this.canvas.width = Math.max(1, Math.round(this.width * ratio));
    this.canvas.height = Math.max(1, Math.round(this.height * ratio));
    if (this.raf) this.draw(performance.now(), 0);
  }
  private resume(): void {
    if (this.raf) return;
    this.last = performance.now();
    const loop = (t: number) => {
      this.raf = requestAnimationFrame(loop);
      const ms = t - this.last;
      this.last = t;
      this.adapt(ms);
      this.draw(t, clamp(ms / 1000, 0, 0.05));
    };
    this.raf = requestAnimationFrame(loop);
  }
  private pause(): void { cancelAnimationFrame(this.raf); this.raf = 0; }

  /** Lowers the resolution step by step on computers that cannot keep up. */
  private adapt(ms: number): void {
    if (ms > 250) return; // the tab was in the background
    this.slow = Math.max(0, this.slow + (ms > 24 ? 1 : -1));
    if (this.slow > 40 && this.quality > 0.5) {
      this.quality *= 0.8;
      this.slow = 0;
      this.resize();
    }
  }

  dispose(): void {
    this.pause();
    this.cleanups.forEach((f) => f());
    [...this.walkers, ...this.vehicles].forEach((x) => x.tag?.remove());
    this.gfx.dispose();
    this.canvas.remove();
  }

  // ---- one frame ---------------------------------------------------------------------------
  private draw(now: number, dt: number): void {
    const p = this.props;
    if (!p) return;
    this.moveCamera(now, dt);
    const g = this.live;
    g.clear();
    this.night += ((isNight(p.hour) ? 1 : 0) - this.night) * (1 - Math.exp(-dt * 1.6));
    for (const u of UNITS) this.drawWard(g, u, p, now, dt);
    this.drawEmergency(g, p, now);
    this.drawLamps(g);
    this.walkers = this.walkers.filter((w) => this.drawWalker(g, w, now));
    this.vehicles = this.vehicles.filter((v) => this.drawVehicle(g, v, now));
    this.gfx.render([this.fixed, g], this.fixedDirty ? [this.fixed, g] : [g], this.view(), this.light());
    this.fixedDirty = false;
    for (const [name, el] of this.options.labels?.() ?? []) {
      const at = LABEL_AT[name];
      if (at) this.pin(el, at[0], at[1], at[2]);
    }
    for (const w of this.walkers) if (w.tag) { const e = w.route[w.route.length - 1]; this.pin(w.tag, e[0], 2.4, e[1]); }
    for (const v of this.vehicles) if (v.tag) this.pin(v.tag, ROAD_X - 1.8, 3.6, this.vehicleZ(v, now));
  }

  private moveCamera(now: number, dt: number): void {
    const goal = { ...this.goal, yaw: this.goal.yaw + this.drag.yaw, lift: this.goal.lift + this.drag.lift, dist: this.goal.dist * this.drag.zoom };
    this.shot = mixShot(this.shot, goal, this.still ? 1 : 1 - Math.exp(-dt * 3.2));
    const k = 1 - Math.exp(-dt * 2.5);
    this.lean.x += (this.lean.tx - this.lean.x) * k;
    this.lean.y += (this.lean.ty - this.lean.y) * k;
    if (this.still) return;
    this.sway = Math.sin(now * 0.00013) * 0.045;
  }
  private sway = 0;

  private view() {
    const { shot, lean } = this;
    const move = this.still ? 0 : 1;
    const yaw = shot.yaw + this.sway * move + lean.x * 0.05 * move, lift = clamp(shot.lift + lean.y * 0.03 * move, 0.2, 1.5);
    const aspect = this.canvas.width / Math.max(1, this.canvas.height);
    const dist = Math.min(180, shot.dist * Math.max(1, 1.4 / aspect));
    const eye: Vec3 = [shot.at[0] + Math.sin(yaw) * Math.cos(lift) * dist, Math.sin(lift) * dist, shot.at[2] + Math.cos(yaw) * Math.cos(lift) * dist];
    return { eye, at: shot.at, fov: 0.52, shift: this.options.shift?.() ?? ([0, 0] as const) };
  }

  private light(): Light {
    const n = this.night, d = this.look.dim, mix = (a: RGB, b: RGB): RGB => blend(a, b, n).map((v) => v * d) as unknown as RGB;
    return { sun: [-0.5, 0.74, 0.45], sunColor: mix([0.78, 0.73, 0.65], [0.1, 0.14, 0.3]), sky: mix([0.4, 0.44, 0.51], [0.1, 0.13, 0.25]),
      bounce: mix([0.36, 0.34, 0.33], [0.05, 0.06, 0.12]), warm: [0.62, 0.5, 0.36], night: n };
  }

  private pin(el: HTMLElement, x: number, y: number, z: number): void {
    const at = this.gfx.project(x, y, z);
    el.style.visibility = at ? "visible" : "hidden";
    if (at) el.style.transform = `translate(clamp(0px, calc(${(at[0] * this.width).toFixed(1)}px - 50%), calc(${this.width}px - 100%)), calc(${(at[1] * this.height).toFixed(1)}px - 100%))`;
  }

  private drawWard(g: Group, u: Unit, p: FloorProps, now: number, dt: number): void {
    const beds = this.beds![u], color = this.paint(UNIT_COLORS[u]), { look } = this;
    const none = unstaffedBeds(beds, p.state.staffed_capacity[u] ?? 0, p.state.occupied[u] ?? 0);
    const step = this.still ? 1 : 1 - Math.exp(-dt * 7);
    beds.forEach((_, i) => {
      const { x, z, head } = bedSpot(u, i, beds.length), a = this.anim[u][i];
      a.fill += ((a.occupied && now >= a.fillAt ? 1 : 0) - a.fill) * step;
      if (none.has(i)) { // nobody to staff it: a bare folded frame
        g.box.add(x, 0.02, z, 0.95, 0.16, 1.95, look.off);
        return;
      }
      g.box.add(x, 0.14, z, 1, 0.26, 2.05, look.metal);
      g.box.add(x, 0.14, z + head * 1.02, 1, 0.78, 0.1, look.wall);
      g.box.add(x, 0.36, z, 0.92, 0.16, 1.9, WHITE);
      g.box.add(x, BED_H, z + head * 0.66, 0.62, 0.12, 0.4, WHITE);
      if (u === "ICU") {
        g.tube.add(x + 0.85, 0, z + head * 0.8, 0.08, 1.35, 0.08, look.metal);
        g.box.add(x + 0.85, 1.3, z + head * 0.8, 0.62, 0.42, 0.1, blend(look.off, color, a.fill), a.fill * (0.75 + 0.25 * Math.sin(now * 0.005 + i)));
      }
      if (a.fill < 0.02) return;
      const f = a.fill;
      g.person.add(x, BED_H + 0.1, z - head * 0.78, 0.95, 0.98, 0.62 * f, blend(color, WHITE, 0.35), 0, head > 0 ? 0 : Math.PI, Math.PI / 2);
      g.box.add(x, BED_H, z - head * 0.36, 0.96, 0.3 * f, 1.24, color);
    });
    // nurses on shift, walking slowly along the aisles
    const nurses = p.state.nurses_on_shift[u] ?? 0, teal = this.paint("var(--teal)");
    for (let i = 0; i < nurses; i++) {
      const { aisle } = bedSpot(u, u === "ICU" ? 0 : (i % 2) * 36, beds.length);
      const swing = this.still ? 0 : Math.sin(now * 0.0004 + i * 2.1) * 1.3;
      g.person.add(WARD_X0 + 2.5 + ((i + 0.5) / nurses) * 27 + swing, 0.05, aisle + (i % 3 - 1) * 0.35, 1, 1, 1, teal);
    }
  }

  private drawEmergency(g: Group, p: FloorProps, now: number): void {
    const { state } = p, { look } = this;
    const treated = state.ed_in_treatment, seen = treated + state.ed_waiting_for_doctor;
    const tones = [this.paint("var(--series-3)"), this.paint("var(--status-warning)"), this.paint("var(--accent)")];
    for (let i = 0; i < ED_CAPACITY; i++) {
      const [x, z] = edSpot(i);
      g.box.add(x, 0.14, z, 0.85, 0.3, 1.95, look.metal);
      g.box.add(x, 0.4, z, 0.78, 0.12, 1.85, WHITE);
      if (i >= state.ed_count) continue;
      const tone = tones[i < treated ? 0 : i < seen ? 1 : 2];
      g.person.add(x, 0.62, z + 0.78, 0.95, 0.98, 0.62, tone, 0, Math.PI, Math.PI / 2);
      g.box.add(x, 0.52, z + 0.36, 0.82, 0.28, 1.14, tone);
    }
    for (let i = 0; i < state.doctors_on_shift; i++) { // at a bedside when treating, else at the desk
      const [x, z] = i < treated ? edSpot(i) : [ED_X0 + 2 + i * 1.3, -3.9];
      const px = i < treated ? x + 0.95 : x;
      g.person.add(px, 0.05, z, 1.05, 1.08, 1.05, WHITE);
      g.box.add(px, 0.85, z + 0.25, 0.16, 0.16, 0.06, tones[2], 0.6);
    }
    this.queue.forEach((q, i) => {
      const [x, z] = queueSpot(i);
      g.person.add(x, 0.07, z, 1.05, 1.05, 1.05, q.color);
      if (!q.urgent) return;
      const s = this.still ? 1.4 : 1.25 + 0.25 * Math.sin(now * 0.004 + i);
      g.fx.add(x, 0.1, z, s, 1, s, q.color, 0.75, 0, 1);
    });
  }

  private drawLamps(g: Group): void {
    if (this.night < 0.02) return;
    for (const z of [-34, -18, 10, 26]) g.fx.add(-24.5, 0.04, z, 13, 1, 13, LAMP, 0.5 * this.night);
    g.fx.add(-23, 0.06, ENTRANCE_Z, 12, 1, 14, RED, 0.35 * this.night);
  }

  private tag(text: string, kind: string): HTMLElement {
    const el = document.createElement("span");
    el.className = `h3-tag ${kind}`;
    el.textContent = text;
    el.style.visibility = "hidden";
    return this.host.appendChild(el);
  }

  /** Returns false once the patient has arrived and the arrival ring has faded. */
  private drawWalker(g: Group, w: Walker, now: number): boolean {
    const t = now - w.start;
    if (t < 0) return true;
    if (t > w.dur + PING_MS) { w.tag?.remove(); return false; }
    const k = this.still ? 1 : ease(Math.min(1, t / w.dur)), after = clamp((t - w.dur) / PING_MS, 0, 1);
    const { x, z, yaw } = along(w.route, w.length, k), violet = this.paint("var(--violet)");
    if (after > 0) {
      g.fx.add(x, 0.12, z, 1.5 + after * 4, 1, 1.5 + after * 4, w.off ? violet : w.color, 1 - after, 0, 1);
      if (w.off && !w.tag && this.options.tags && this.walkers.filter((o) => o.tag).length < 3) w.tag = this.tag("Other ward", "off");
      return true;
    }
    for (let i = 1; i <= 7; i++) {
      const b = along(w.route, w.length, k - i * 0.018);
      g.fx.add(b.x, 0.1, b.z, 1.5 - i * 0.12, 1, 1.5 - i * 0.12, w.color, 0.7 - i * 0.09);
    }
    g.fx.add(x, 0.11, z, 2.6, 1, 2.6, w.color, 0.8);
    if (w.off) g.fx.add(x, 0.13, z, 2.3, 1, 2.3, violet, 1, 0, 2);
    g.person.add(x, 0.06 + Math.abs(Math.sin(t * 0.012)) * 0.14, z, 1.35, 1.35, 1.35, w.color, 0.15, yaw);
    return true;
  }

  private vehicleZ(v: Vehicle, now: number): number {
    const k = (now - v.start) / (v.away ? PASS_MS : DROP_MS), s = 2 * k - 1;
    return v.away ? -52 + k * 104 : ENTRANCE_Z + 50 * s * Math.abs(s); // slows to a stop at the door
  }

  private drawVehicle(g: Group, v: Vehicle, now: number): boolean {
    const k = (now - v.start) / (v.away ? PASS_MS : DROP_MS);
    if (k < 0) return true;
    if (k > 1 || this.still) { v.tag?.remove(); return false; }
    if (v.away && !v.tag && this.options.tags) v.tag = this.tag("Turned away", "bad");
    const z = this.vehicleZ(v, now), near = v.away ? 0 : 1 / (1 + ((z - ENTRANCE_Z) / 7) ** 4);
    const x = v.away ? ROAD_X - 1.7 : ROAD_X + 1.7 + near * 3.6;
    const dark = hex("#2a3340"), stripe = v.away ? RED : this.paint("var(--accent)"), size = Math.min(1, k * 14, (1 - k) * 14);
    const part = (dx: number, dy: number, dz: number, sx: number, sy: number, sz: number, c: RGB, glow = 0) =>
      g.box.add(x + dx * size, dy * size, z + dz * size, sx * size, sy * size, sz * size, c, glow);
    part(0, 0.35, -0.5, 2, 2, 3.4, WHITE);
    part(0, 0.35, 1.75, 1.9, 1.35, 1.5, WHITE);
    part(0, 1.05, 1.85, 1.7, 0.6, 1.45, dark);
    part(0, 1, -0.5, 2.06, 0.34, 3.42, stripe);
    for (const [wx, wz] of [[-0.85, -1.4], [0.85, -1.4], [-0.85, 1.6], [0.85, 1.6]]) part(wx, 0, wz, 0.36, 0.7, 0.7, dark);
    part(0, 2.35, -0.5, 0.24, 0.07, 1, RED, 0.8);
    part(0, 2.35, -0.5, 1, 0.07, 0.24, RED, 0.8);
    const beat = 0.5 + 0.5 * Math.sin(now * 0.012); // about two pulses a second, below the flash limit
    part(0, 2.3, 1, 1.4, 0.2, 0.26, stripe, 0.4 + 0.6 * beat);
    g.fx.add(x, 0.05, z + 1, 8 * size, 1, 8 * size, stripe, 0.3 * beat + 0.15);
    return true;
  }
}
