"use client";

import Model from "./Model";

const DIR = "/models/building";
const PLAIN = `${DIR}/wall.glb`;
const WINDOW = `${DIR}/wall-window-wide-round-detailed.glb`;
const DOOR_INSIDE = `${DIR}/wall-doorway-wide-round.glb`;
const DOOR_OUTSIDE = `${DIR}/wall-doorway-square.glb`;

export const WALL_HEIGHT = 2.5;
export const WALL_THICKNESS = 0.15;
const TILE_WIDTH = 1.25; // target width of one wall piece; each run is divided into whole pieces

type Run = {
  from: [number, number]; // x, z where the wall starts
  to: [number, number]; // x, z where it ends
  height: number;
  pieces: { at: number; url: string }[]; // at: 0 is the start of the wall, 1 the end
};

// House outline: x from -4.5 to 5.5, z from -3 to 3. The wall between the rooms is at x = 1.
const RUNS: Run[] = [
  // back wall: a window in each room
  { from: [-4.5, -3], to: [5.5, -3], height: WALL_HEIGHT, pieces: [{ at: 0.27, url: WINDOW }, { at: 0.78, url: WINDOW }] },
  // left wall: the front door
  { from: [-4.5, 3], to: [-4.5, -3], height: WALL_HEIGHT, pieces: [{ at: 0.5, url: DOOR_OUTSIDE }] },
  // right wall: one window
  { from: [5.5, 3], to: [5.5, -3], height: WALL_HEIGHT, pieces: [{ at: 0.5, url: WINDOW }] },
  // wall between the rooms: a doorway in the middle
  { from: [1, 3], to: [1, -3], height: WALL_HEIGHT, pieces: [{ at: 0.5, url: DOOR_INSIDE }] },
  // front wall: kept low so you can see into the house from the front, like a dollhouse
  { from: [-4.5, 3], to: [5.5, 3], height: 0.5, pieces: [] },
];

function WallRun({ run }: { run: Run }) {
  const [x0, z0] = run.from;
  const [x1, z1] = run.to;
  const length = Math.hypot(x1 - x0, z1 - z0);
  const count = Math.max(1, Math.round(length / TILE_WIDTH));
  const slot = length / count;
  const ux = (x1 - x0) / length;
  const uz = (z1 - z0) / length;
  const yaw = Math.atan2(-uz, ux); // turns a piece so its width runs along the wall

  // Which piece in this run gets a special model (window, door)?
  const special = new Map<number, string>();
  for (const p of run.pieces) {
    special.set(Math.min(count - 1, Math.max(0, Math.floor(p.at * count))), p.url);
  }

  return (
    <>
      {Array.from({ length: count }, (_, i) => {
        const along = (i + 0.5) * slot;
        return (
          <Model
            key={i}
            url={special.get(i) ?? PLAIN}
            fit={{ box: [slot, run.height, WALL_THICKNESS] }}
            position={[x0 + ux * along, 0, z0 + uz * along]}
            yaw={yaw}
          />
        );
      })}
    </>
  );
}

/** Walls built from the building kit's pieces. If any piece fails to load, House shows plain box walls instead. */
export default function Walls() {
  return (
    <>
      {RUNS.map((run, i) => (
        <WallRun key={i} run={run} />
      ))}
    </>
  );
}
