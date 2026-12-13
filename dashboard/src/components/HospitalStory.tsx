"use client";

// Opening of the home page: the 3D hospital stays in place while the page scrolls and the camera
// moves from the whole building to the three places where a bed decision is made. The patients
// here are an illustration (fixed numbers, no simulation); the Live hospital page shows real runs.

import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import HeroScene from "@/components/HeroScene";
import HospitalStage from "@/components/HospitalStage";
import { Icon, type IconName } from "@/components/icons";
import type { DecisionRecord } from "@/lib/api";
import { mulberry, type FloorProps, type Unit } from "@/lib/floor";
import type { Hospital3D, ViewName } from "@/lib/hospital3d";

const STEPS: { shot: ViewName; icon: IconName; title: string; text: string }[] = [
  { shot: "queue", icon: "ambulance", title: "Who goes first?", text: "A critical patient, or the one who has waited six hours?" },
  { shot: "door", icon: "hospital", title: "Which ward?", text: "Only surgical beds are free for a medical patient. Place now, or wait?" },
  { shot: "ICU", icon: "bed", title: "Keep a bed free?", text: "Fill every bed now, or hold one for the next ambulance?" },
];
const SHOTS: ViewName[] = ["all", ...STEPS.map((s) => s.shot)];
const BEAT_MS = 2600;

const QUEUE = [1, 2, 3, 3, 3, 3, 4, 3, 4, 3, 4, 4, 5].map((priority, rid) => ({
  rid, type: "admission", priority, created_at: rid, primary_unit: "MED", eligible_units: ["MED"], from_ed: true }));

/** The illustration: medical ward full, a few surgical beds free, one intensive care bed kept. */
function illustration(beat: number, rng: () => number): FloorProps {
  const unit: Unit = beat % 5 === 4 ? "ICU" : beat % 2 ? "MED" : "SURG";
  const off = unit === "SURG" && beat % 4 === 0;
  const decision = { decision_id: beat, time: beat, policy: "", action: "PLACE", request_type: "admission", priority: 1 + Math.floor(rng() * 4),
    waited_hours: 0, unit, primary_unit: off ? "MED" : unit, off_service: off, n_waiting: QUEUE.length } as DecisionRecord;
  return {
    state: {
      time: beat, physical_beds: { MED: 72, SURG: 70, ICU: 12 }, staffed_capacity: { MED: 72, SURG: 70, ICU: 12 },
      occupied: { MED: 72, SURG: beat % 2 ? 62 : 63, ICU: 11 }, nurses_on_shift: { MED: 9, SURG: 9, ICU: 6 }, doctors_on_shift: 6,
      ed_count: 25, ed_waiting_for_doctor: 6, ed_in_treatment: 6, waiting_requests: QUEUE, off_service_in_beds: 0,
      cumulative_placements: 0, cumulative_diversions: 0, cumulative_off_service: 0,
    },
    newDecisions: beat ? [decision] : [], newDiversions: beat % 3 === 2 ? 1 : 0, playing: beat % 2 === 1, hour: 12, tickMs: BEAT_MS,
  };
}

export default function HospitalStory({ children }: { children: ReactNode }) {
  const section = useRef<HTMLElement>(null);
  const hospital = useRef<Hospital3D | null>(null);
  const [rng] = useState(() => mulberry(11));
  const [floor, setFloor] = useState(() => illustration(0, rng));
  const [flat, setFlat] = useState(false);

  useEffect(() => {
    if (flat) return;
    const timer = setInterval(() => { if (!document.hidden) setFloor((f) => illustration(f.state.time + 1, rng)); }, BEAT_MS);
    return () => clearInterval(timer);
  }, [flat, rng]);

  const follow = useCallback(() => {
    // Follow the panels themselves, which can be taller than the screen on phones.
    const tops = [...(section.current?.querySelectorAll(".story-step") ?? [])].map((el) => el.getBoundingClientRect().bottom - innerHeight);
    const next = tops.findIndex((y) => y > 0);
    if (next > 0) hospital.current?.glide(SHOTS, next - tops[next] / (tops[next] - tops[next - 1]));
    else hospital.current?.glide(SHOTS, next === 0 ? 0 : SHOTS.length - 1);
  }, []);
  useEffect(() => {
    window.addEventListener("scroll", follow, { passive: true });
    window.addEventListener("resize", follow);
    return () => { window.removeEventListener("scroll", follow); window.removeEventListener("resize", follow); };
  }, [follow]);

  return (
    <section ref={section} className={`story${flat ? " flat" : ""}`}>
      <div className="story-stage">
        {flat ? <HeroScene /> : (
          <HospitalStage floor={floor} label="Illustration of the simulated hospital: emergency department, two wards and intensive care"
            shift={() => (innerWidth > 900 ? [0.36, -0.02] : [0, 0.34])}
            onReady={(h) => { hospital.current = h; follow(); }} onUnavailable={() => setFlat(true)} />
        )}
        {!flat && <p className="story-note">Illustration. Real runs are on the Live hospital page.</p>}
      </div>
      <div className="story-text">
        <div className="story-step first">{children}</div>
        {STEPS.map((s, i) => (
          <div key={s.title} className="story-step">
            <div className="story-card">
              <p className="story-count">Decision {i + 1} of {STEPS.length}</p>
              <h2><Icon name={s.icon} size={30} />{s.title}</h2>
              <p>{s.text}</p>
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}
