"use client";

import { useState, type ReactNode } from "react";
import { usePlayback } from "@/state/playback";
import { selectDisplayState } from "@/state/display";
import { formatSimTime } from "@/lib/format";
import Panel from "@/components/ui/panel";
import DataNotice from "./DataNotice";
import EnergyChart from "./EnergyChart";
import PlayControls from "./PlayControls";
import RoomDetails from "./RoomDetails";
import RunTotals from "./RunTotals";
import SceneClient from "./SceneClient";
import type { CameraView } from "./Scene";
import TracePanel from "./TracePanel";

const VIEWS: { id: CameraView; label: string }[] = [
  { id: "top", label: "Top-down" },
  { id: "tilt", label: "Tilted" },
];

type Props = {
  toolbar?: ReactNode; // for example the scenario picker on /demo
};

/**
 * The simulator screen, shared by /demo and the evaluation run page:
 * the house on the left, the room panel on the right, charts and the trace below.
 */
export default function SimulatorView({ toolbar }: Props) {
  const state = usePlayback(selectDisplayState);
  const [view, setView] = useState<CameraView>("tilt");

  const sim = state?.simulation;

  const viewToggle = (
    <div className="flex gap-1" role="group" aria-label="Camera view">
      {VIEWS.map((v) => (
        <button
          key={v.id}
          aria-pressed={view === v.id}
          onClick={() => setView(v.id)}
          className={`rounded-md px-3 py-1 text-sm transition-colors ${
            view === v.id ? "bg-raised text-accent" : "text-muted hover:text-ink"
          }`}
        >
          {v.label}
        </button>
      ))}
    </div>
  );

  return (
    <div className="flex flex-col gap-6">
      {toolbar && <Panel>{toolbar}</Panel>}

      <div className="grid gap-6 xl:grid-cols-[minmax(0,1fr)_22rem]">
        <Panel
          title={sim ? formatSimTime(sim.timestamp, sim.timeZone) : "House simulator"}
          padded={false}
          aside={viewToggle}
        >
          {/* The canvas needs a parent with a real height. */}
          <div className="h-[55vh] min-h-80 w-full">
            <SceneClient state={state} view={view} />
          </div>
          <PlayControls />
        </Panel>
        <RoomDetails />
      </div>

      <RunTotals />

      <div className="grid gap-6 xl:grid-cols-2">
        <EnergyChart />
        <Panel title="What the policy did this step">
          <TracePanel />
        </Panel>
      </div>
      <DataNotice />
    </div>
  );
}
