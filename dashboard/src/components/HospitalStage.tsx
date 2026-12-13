"use client";

import { useEffect, useRef, useState, type ReactNode } from "react";
import type { FloorProps } from "@/lib/floor";
import type { Hospital3D, HospitalOptions, ViewName } from "@/lib/hospital3d";

interface StageProps {
  floor: FloorProps;
  label: string;
  /** Text pinned above parts of the model. */
  labels?: Partial<Record<ViewName, ReactNode>>;
  shift?: HospitalOptions["shift"];
  tags?: boolean;
  /** Called once the model is running, to set up the camera or controls. */
  onReady?: (hospital: Hospital3D) => void;
  /** No WebGL2, or the graphics driver gave up: the caller shows its 2D version instead. */
  onUnavailable: () => void;
  children?: ReactNode;
}

/** Hosts the 3D hospital. The renderer is loaded on demand, in the browser only. */
export default function HospitalStage({ floor, label, labels = {}, shift, tags = false, onReady, onUnavailable, children }: StageProps) {
  const host = useRef<HTMLDivElement>(null);
  const hospital = useRef<Hospital3D | null>(null);
  const pins = useRef(new Map<ViewName, HTMLElement>());
  const latest = useRef({ floor, shift, onReady, onUnavailable });
  const [ready, setReady] = useState(false);

  useEffect(() => {
    latest.current = { floor, shift, onReady, onUnavailable };
    hospital.current?.update(floor);
  });

  useEffect(() => {
    let gone = false;
    import("@/lib/hospital3d").then(({ Hospital3D }) => {
      if (gone || !host.current) return;
      const h = new Hospital3D(host.current, {
        shift: () => latest.current.shift?.() ?? [0, 0],
        labels: () => pins.current,
        tags,
        onLost: () => latest.current.onUnavailable(),
      });
      hospital.current = h;
      h.update(latest.current.floor);
      latest.current.onReady?.(h);
      setReady(true);
    }).catch(() => { if (!gone) latest.current.onUnavailable(); });
    return () => { gone = true; hospital.current?.dispose(); hospital.current = null; };
  }, [tags]);

  return (
    <div className={`h3${ready ? " ready" : ""}`}>
      <div ref={host} className="h3-view" role="img" aria-label={label}>
        {(Object.entries(labels) as [ViewName, ReactNode][]).map(([name, text]) => (
          <div key={name} className="h3-label" ref={(el) => { if (el) pins.current.set(name, el); return () => { pins.current.delete(name); }; }}>{text}</div>
        ))}
      </div>
      {children}
    </div>
  );
}
