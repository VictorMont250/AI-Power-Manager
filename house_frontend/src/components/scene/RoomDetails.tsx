"use client";

import { useState } from "react";
import {
  isEvaluationReplayStep,
  selectCurrent,
  usePlayback,
} from "@/state/playback";
import { field } from "@/components/ui/styles";
import Panel from "@/components/ui/panel";
import { ROOM_IDS } from "@/types/simulation";
import type { RoomId } from "@/types/simulation";

const ROOM_NAMES: Record<RoomId, string> = { living: "Living room", bedroom: "Bedroom" };

function comfortLabel(score: number): { text: string; color: string } {
  if (score >= 80) return { text: "Comfortable", color: "text-ok" };
  if (score >= 50) return { text: "Acceptable", color: "text-heat" };
  return { text: "Uncomfortable", color: "text-bad" };
}

function Row({ label, value, tone }: { label: string; value: string; tone?: string }) {
  return (
    <div className="flex items-center justify-between border-b border-line py-2.5 last:border-b-0">
      <dt className="text-sm text-muted">{label}</dt>
      <dd className={`text-sm font-medium ${tone ?? ""}`}>{value}</dd>
    </div>
  );
}

/** One room at the current hour: temperature, comfort, what is on, and this hour's energy. */
export default function RoomDetails() {
  const step = usePlayback(selectCurrent);
  const [roomId, setRoomId] = useState<RoomId>("living");

  const picker = (
    <select
      aria-label="Room"
      className={field}
      value={roomId}
      onChange={(e) => setRoomId(e.target.value as RoomId)}
    >
      {ROOM_IDS.map((id) => (
        <option key={id} value={id}>
          {ROOM_NAMES[id]}
        </option>
      ))}
    </select>
  );

  if (!step) {
    return (
      <Panel title="Room details" aside={picker}>
        <p className="text-sm text-muted">Start a run to see each room hour by hour.</p>
      </Panel>
    );
  }

  // The house after this hour's decision, the same state the 3D view shows.
  const room = step.nextState.rooms[roomId];
  const evaluation = isEvaluationReplayStep(step);
  const comfort = evaluation ? undefined : step.outcome.comfort[roomId];
  const label =
    comfort === null || comfort === undefined ? null : comfortLabel(comfort);
  const hvac = room.hvac;
  const hvacText = (kind: "heat" | "cool") =>
    hvac.running && (hvac.mode === kind || hvac.mode === "auto") && (kind === "heat") === (room.indoorTempC <= hvac.targetC)
      ? `On, target ${hvac.targetC.toFixed(0)} °C`
      : "Off";
  const energy = evaluation ? null : step.outcome.energy;
  const totalKwh = evaluation ? step.outcome.energyKwh : step.outcome.totalKwh;
  const cost = evaluation ? step.outcome.energyCostCad : step.outcome.costIncrementCad;

  return (
    <Panel title="Room details" aside={picker}>
      <p className="text-5xl font-semibold tracking-tight">{room.indoorTempC.toFixed(1)} °C</p>
      <p className={`mt-1 text-sm ${label?.color ?? "text-muted"}`}>
        {label ? label.text : "Nobody here, comfort not scored"}
      </p>
      {comfort !== null && comfort !== undefined && (
        <div className="mt-3">
          <div
            className="h-2 overflow-hidden rounded-full bg-raised"
            role="meter"
            aria-label="Comfort"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={Math.round(comfort)}
          >
            <div className="h-full rounded-full bg-accent" style={{ width: `${comfort}%` }} />
          </div>
          <p className="mt-1 text-xs text-muted">Comfort {Math.round(comfort)} of 100</p>
        </div>
      )}

      <dl className="mt-5">
        <Row label="Occupancy" value={room.occupied ? "Occupied" : "Empty"} />
        <Row label="Lighting" value={room.lightOn ? "On" : "Off"} tone={room.lightOn ? "text-glow" : "text-muted"} />
        <Row label="Heating" value={hvacText("heat")} tone={hvacText("heat") === "Off" ? "text-muted" : "text-heat"} />
        <Row label="Cooling" value={hvacText("cool")} tone={hvacText("cool") === "Off" ? "text-muted" : "text-cool"} />
      </dl>

      <div className="mt-5 grid grid-cols-2 gap-3 border-t border-line pt-4">
        <div>
          <p className="text-xs text-muted">Energy this step, whole house</p>
          <p className="mt-0.5 text-lg font-semibold">
            {totalKwh === null ? "n/a" : `${totalKwh.toFixed(2)} kWh`}
          </p>
        </div>
        <div>
          <p className="text-xs text-muted">Cost this step</p>
          <p className="mt-0.5 text-lg font-semibold">
            {cost === null ? "n/a" : `$${cost.toFixed(3)}`}
          </p>
        </div>
      </div>
      {energy ? (
        <p className="mt-2 text-xs text-muted">
          Heating {energy.heatingKwh.toFixed(2)}, cooling {energy.coolingKwh.toFixed(2)},
          lighting {energy.lightingKwh.toFixed(2)} kWh
        </p>
      ) : (
        <p className="mt-2 text-xs text-muted">
          Per-device energy breakdown is not recorded for this evaluation.
        </p>
      )}
      {evaluation && (
        <Row
          label="Simulator reward this step"
          value={step.outcome.reward.toFixed(3)}
        />
      )}
    </Panel>
  );
}
