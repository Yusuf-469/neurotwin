"use client";

import { useRef, useState } from "react";
import HospitalStage from "@/components/HospitalStage";
import { Icon } from "@/components/icons";
import { ED_CAPACITY, UNITS, type FloorProps } from "@/lib/floor";
import type { Hospital3D, ViewName } from "@/lib/hospital3d";
import { UNIT_COLORS, UNIT_LABELS } from "@/lib/policies";

const VIEWS: { name: ViewName; label: string }[] = [
  { name: "all", label: "Whole hospital" }, { name: "ED", label: "Emergency" },
  ...UNITS.map((u) => ({ name: u, label: UNIT_LABELS[u] })),
];

/** The live run in 3D: same data as the 2D floor plan, plus a camera. */
export default function LiveHospital3D({ onUnavailable, ...floor }: FloorProps & { onUnavailable: () => void }) {
  const hospital = useRef<Hospital3D | null>(null);
  const [view, setView] = useState<ViewName>("all");
  const { state } = floor;
  const full = state.ed_count >= ED_CAPACITY;
  const go = (name: ViewName) => { setView(name); hospital.current?.focus(name); };

  const pill = (name: string, value: string, color?: string) => (
    <div style={color ? { ["--c" as string]: color } : undefined}><b>{name}</b> <span>{value}</span></div>
  );
  const labels = view === "all" ? {
    ED: pill("Emergency", `${state.ed_count} / ${ED_CAPACITY}`, full ? "var(--status-critical)" : undefined),
    queue: pill("Waiting for a ward bed", String(state.waiting_requests.length)),
    ...Object.fromEntries(UNITS.map((u) => [u, pill(UNIT_LABELS[u], `${state.occupied[u] ?? 0} / ${state.staffed_capacity[u] ?? 0}`, UNIT_COLORS[u])])),
  } : {};
  const doctors = `${state.ed_in_treatment} of ${state.doctors_on_shift} doctors treating`;
  const detail = view === "all" ? "Patients / beds with staff (in Emergency: places)"
    : view === "ED" ? `${state.ed_count} of ${ED_CAPACITY} places taken · ${doctors} · ${state.ed_waiting_for_doctor} waiting for a doctor`
      : `${state.occupied[view] ?? 0} patients · ${state.staffed_capacity[view] ?? 0} beds with staff · ${state.nurses_on_shift[view] ?? 0} nurses`;

  return (
    <HospitalStage floor={floor} labels={labels} tags onUnavailable={onUnavailable}
      label={`3D hospital: ${state.ed_count} patients in the emergency department, ${state.waiting_requests.length} waiting for a bed`}
      onReady={(h) => { hospital.current = h; h.allowOrbit(); }}>
      <div className="h3-hud">
        {view !== "all" && <b>{VIEWS.find((v) => v.name === view)?.label}</b>}
        <span>{detail}</span>
        {full && <em>{state.ed_in_treatment < state.doctors_on_shift ? "Emergency full: doctors free, but no ward beds" : "Emergency full: turning ambulances away"}</em>}
      </div>
      <div className="h3-bar" role="group" aria-label="Camera">
        {VIEWS.map((v) => (
          <button key={v.name} type="button" aria-pressed={view === v.name} className={view === v.name ? "on" : ""} onClick={() => go(v.name)}>{v.label}</button>
        ))}
        <span className="h3-zoom">
          <button type="button" aria-label="Zoom out" onClick={() => hospital.current?.zoom(1.25)}><Icon name="minus" size={18} /></button>
          <button type="button" aria-label="Zoom in" onClick={() => hospital.current?.zoom(0.8)}><Icon name="plus" size={18} /></button>
        </span>
      </div>
    </HospitalStage>
  );
}
