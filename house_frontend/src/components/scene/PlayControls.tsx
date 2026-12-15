"use client";

import { usePlayback } from "@/state/playback";
import { field } from "@/components/ui/styles";

const iconProps = {
  viewBox: "0 0 24 24",
  width: 18,
  height: 18,
  fill: "currentColor",
  "aria-hidden": true,
} as const;

const ctl =
  "flex h-9 w-9 items-center justify-center rounded-lg border border-line text-ink transition-colors hover:bg-raised disabled:opacity-40";

/** Previous, play/pause, next, a scrubber and speed. Shows nothing until a run is loaded. */
export default function PlayControls() {
  const { status, steps, cursor, playing, speed, session } = usePlayback();
  const { play, pause, setSpeed, seek, stepOnce } = usePlayback.getState();

  if (status === "loading") return <p className="p-4 text-sm text-muted">Loading run...</p>;
  // Show the controls as soon as there are steps to play, whatever the status says.
  if (!session || steps.length === 0) return null;
  const total = session.totalSteps ?? steps.length;

  return (
    <div className="flex flex-wrap items-center gap-3 border-t border-line px-4 py-3 text-sm">
      <button className={ctl} aria-label="Previous step" disabled={cursor === 0} onClick={() => seek(cursor - 1)}>
        <svg {...iconProps}><path d="M6 5h2v14H6zM20 5v14L9 12z" /></svg>
      </button>
      <button
        className="flex h-9 w-9 items-center justify-center rounded-full bg-accent text-canvas transition-colors hover:bg-accent/85"
        aria-label={playing ? "Pause" : "Play"}
        onClick={playing ? pause : play}
      >
        {playing ? (
          <svg {...iconProps}><path d="M7 5h4v14H7zM13 5h4v14h-4z" /></svg>
        ) : (
          <svg {...iconProps}><path d="M8 5v14l11-7z" /></svg>
        )}
      </button>
      <button className={ctl} aria-label="Next step" onClick={() => stepOnce()}>
        <svg {...iconProps}><path d="M16 5h2v14h-2zM4 5v14l11-7z" /></svg>
      </button>

      <input
        type="range"
        aria-label="Position in the run"
        min={0}
        max={Math.max(steps.length - 1, 0)}
        value={cursor}
        onChange={(e) => seek(Number(e.target.value))}
        className="min-w-32 flex-1 accent-accent"
      />
      <span className="whitespace-nowrap text-muted">
        <span className="text-ink">{cursor + 1}</span> / {total}
      </span>
      <select
        aria-label="Playback speed"
        value={speed}
        onChange={(e) => setSpeed(Number(e.target.value))}
        className={field}
      >
        {[0.5, 1, 2, 4].map((s) => (
          <option key={s} value={s}>
            {s} steps/s
          </option>
        ))}
      </select>
    </div>
  );
}
