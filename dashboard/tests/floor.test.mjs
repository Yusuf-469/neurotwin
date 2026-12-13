// Run with: npm test  (Node 22.18+ reads the TypeScript source directly)
import assert from "node:assert/strict";
import test from "node:test";
import { advanceBeds, mulberry, unstaffedBeds, UNITS } from "../src/lib/floor.ts";

const PHYSICAL = { MED: 72, SURG: 70, ICU: 12 };
const state = (MED, SURG, ICU, physical_beds = PHYSICAL) => ({ physical_beds, occupied: { MED, SURG, ICU } });
const place = (unit, extra = {}) => ({ action: "PLACE", unit, primary_unit: unit, request_type: "admission", priority: 2, off_service: false, ...extra });
const count = (beds) => Object.fromEntries(UNITS.map((u) => [u, beds[u].filter((b) => b.state === "occ").length]));

test("drawn beds always equal the simulator's counts, through random steps", () => {
  const rng = mulberry(1);
  const draw = mulberry(2);
  let beds = null;
  for (let k = 0; k < 300; k++) {
    const want = { MED: Math.floor(draw() * 73), SURG: Math.floor(draw() * 71), ICU: Math.floor(draw() * 13) };
    beds = advanceBeds(beds, state(want.MED, want.SURG, want.ICU), [], rng, 300, 1500).beds;
    assert.deepEqual(count(beds), want);
  }
});

test("the first frame fills the wards without moving anybody", () => {
  const { placements } = advanceBeds(null, state(10, 10, 2), [place("MED")], mulberry(1), 300, 1500);
  assert.equal(placements.length, 0);
});

test("a placement walks to a bed that was free and is now taken", () => {
  const rng = mulberry(3);
  const { beds } = advanceBeds(null, state(10, 10, 2), [], rng, 300, 1500);
  const next = advanceBeds(beds, state(10, 11, 2), [place("SURG", { primary_unit: "MED", off_service: true })], rng, 300, 1500);
  const [p] = next.placements;
  assert.equal(beds.SURG[p.bed].state, "free");
  assert.equal(next.beds.SURG[p.bed].state, "occ");
  assert.deepEqual([p.unit, p.off, p.from], ["SURG", true, "ED"]);
});

test("transfers start from the ward the patient is leaving; holds move nobody", () => {
  const rng = mulberry(4);
  const { beds } = advanceBeds(null, state(10, 10, 2), [], rng, 300, 1500);
  const { placements } = advanceBeds(beds, state(11, 10, 3), [
    place("MED", { request_type: "step_down" }),
    place("ICU", { request_type: "escalation", primary_unit: "SURG" }),
    place("MED", { action: "HOLD", unit: null }),
  ], rng, 300, 1500);
  assert.deepEqual(placements.map((p) => p.from), ["ICU", "SURG"]);
});

test("handles over-full wards and shrinking bed numbers", () => {
  const rng = mulberry(5);
  const { beds } = advanceBeds(null, state(72, 70, 12), [], rng, 300, 1500);
  const next = advanceBeds(beds, state(64, 62, 11, { MED: 63, SURG: 62, ICU: 11 }), [], rng, 300, 1500).beds;
  assert.deepEqual(count(next), { MED: 64, SURG: 62, ICU: 11 });
});

test("unstaffed beds are free beds above the staffed number", () => {
  const { beds } = advanceBeds(null, state(50, 0, 0), [], mulberry(6), 300, 1500);
  const un = unstaffedBeds(beds.MED, 60, 50);
  assert.equal(un.size, 12);
  for (const i of un) assert.equal(beds.MED[i].state, "free");
  assert.equal(unstaffedBeds(beds.MED, 72, 50).size, 0);
});
