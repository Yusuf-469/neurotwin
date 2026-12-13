// Bed bookkeeping shared by the 2D floor plan and the 3D hospital, so both always show the same
// counts. The simulator tracks how many beds are occupied, not which ones: individual beds are
// chosen here with a fixed-seed shuffle, for display only. Counts are always exact.

import type { DecisionRecord, HospitalState } from "./api";

export const ED_CAPACITY = 30;
export const UNITS = ["MED", "SURG", "ICU"] as const;
export type Unit = (typeof UNITS)[number];

export interface BedVisual { state: "occ" | "free"; /** ms until the new patient arrives */ arrive?: number; leave?: boolean }
export type Beds = Record<Unit, BedVisual[]>;
export interface Placement { unit: Unit; bed: number; delay: number; priority: number; off: boolean; from: "ED" | Unit }

/** What both hospital views need to draw one simulation step. */
export interface FloorProps {
  state: HospitalState;
  /** Decisions made since the previous frame (oldest first). */
  newDecisions: DecisionRecord[];
  newDiversions: number;
  playing: boolean;
  hour: number;
  tickMs: number;
}

/** Deterministic PRNG so bed choices are stable between renders. */
export function mulberry(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export const ease = (k: number): number => (k < 0.5 ? 2 * k * k : 1 - Math.pow(-2 * k + 2, 2) / 2);

export const isNight = (hour: number): boolean => hour < 7 || hour >= 20;

const indices = (beds: BedVisual[], state: BedVisual["state"]) =>
  beds.map((b, i) => (b.state === state ? i : -1)).filter((i) => i >= 0);

function origin(d: DecisionRecord): Placement["from"] {
  if (d.request_type === "step_down") return "ICU";
  if (d.request_type === "escalation") return d.primary_unit === "SURG" ? "SURG" : "MED";
  return "ED";
}

/** Moves the beds to a new simulation state. `prev` is null on the first frame, which fills the
 *  wards without animating anybody. Placements are the PLACE decisions, spread over `spreadMs`. */
export function advanceBeds(prev: Beds | null, state: HospitalState, decisions: DecisionRecord[],
  rng: () => number, spreadMs: number, moveMs: number): { beds: Beds; placements: Placement[] } {
  const placed = decisions.filter((d) => d.action === "PLACE" && d.unit).slice(-28);
  const beds = {} as Beds;
  const placements: Placement[] = [];
  const pick = (from: number[]) => from[Math.floor(rng() * from.length)];
  for (const unit of UNITS) {
    const target = state.occupied[unit] ?? 0;
    const n = Math.max(state.physical_beds[unit] ?? 0, target);
    const arr: BedVisual[] = Array.from({ length: n }, (_, i) => ({ state: prev?.[unit][i]?.state ?? "free" }));
    for (let occ = indices(arr, "occ"); occ.length > target; occ = indices(arr, "occ")) {
      arr[pick(occ)] = { state: "free", leave: prev !== null };
    }
    const arrived: number[] = [];
    for (let free = indices(arr, "free"); n - free.length < target; free = indices(arr, "free")) {
      const i = pick(free);
      arr[i] = { state: "occ" };
      arrived.push(i);
    }
    if (prev) {
      placed.filter((d) => d.unit === unit).forEach((d, j) => {
        // More placements than net new patients: somebody else left, so walk to an occupied bed.
        const bed = arrived[j] ?? pick(indices(arr, "occ")) ?? 0;
        const delay = (placed.indexOf(d) / placed.length) * spreadMs;
        placements.push({ unit, bed, delay, priority: d.priority ?? 5, off: !!d.off_service, from: origin(d) });
        if (j < arrived.length) arr[bed] = { state: "occ", arrive: delay + moveMs };
      });
    }
    beds[unit] = arr;
  }
  return { beds, placements };
}

/** Free beds beyond the staffed capacity have no nurse: the highest-index free beds. */
export function unstaffedBeds(beds: BedVisual[], staffed: number, occupied: number): Set<number> {
  const free = indices(beds, "free");
  return new Set(free.slice(free.length - Math.max(0, beds.length - Math.max(staffed, occupied))));
}
