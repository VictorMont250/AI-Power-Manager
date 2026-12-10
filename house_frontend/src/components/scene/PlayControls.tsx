"use client";

import { usePlayback } from "@/state/playback";

/** Play, pause, scrubber and speed. Shows nothing until a run is loaded. */
export default function PlayControls() {
  const { status, steps, cursor, playing, speed, session } = usePlayback();
  const { play, pause, setSpeed, seek } = usePlayback.getState();

  if (status !== "ready" || !session) return null;
  const total = session.totalSteps ?? steps.length;

  return (
    <div className="flex flex-wrap items-center gap-3 p-3 text-sm">
      <button className="rounded bg-blue-600 px-3 py-1 text-white" onClick={playing ? pause : play}>
        {playing ? "Pause" : "Play"}
      </button>
      <input
        type="range"
        min={0}
        max={Math.max(steps.length - 1, 0)}
        value={cursor}
        onChange={(e) => seek(Number(e.target.value))}
        className="w-64"
      />
      <span>
        step {cursor + 1} / {total}
      </span>
      <label className="flex items-center gap-2">
        speed
        <select value={speed} onChange={(e) => setSpeed(Number(e.target.value))}>
          {[1, 2, 4, 8].map((s) => (
            <option key={s} value={s}>
              {s} steps/s
            </option>
          ))}
        </select>
      </label>
    </div>
  );
}
