"use client";

import Model from "./Model";

const DIR = "/models/building";

/*
  The building kit's pieces, measured from the files:
    - each is long along its own z axis, 0.1 m thick (x) and 2.4 m tall (y)
    - wall and the square doorway are 2 m long; the wide window and wide doorway are 4 m
  Because the house is 10 m x 6 m, whole pieces fit with no stretching.
*/
export const WALL_HEIGHT = 2.4;
export const WALL_THICKNESS = 0.1;

const PIECES = {
  wall: { url: `${DIR}/wall.glb`, length: 2 },
  door: { url: `${DIR}/wall-doorway-square.glb`, length: 2 },
  doorWide: { url: `${DIR}/wall-doorway-wide-round.glb`, length: 4 },
  window: { url: `${DIR}/wall-window-wide-round-detailed.glb`, length: 4 },
} as const;
type Piece = keyof typeof PIECES;

type Run = {
  from: [number, number]; // x, z where the wall starts
  to: [number, number]; // x, z where it ends
  pieces: Piece[]; // laid end to end; their lengths must add up to the wall's length
  height?: number; // shorter than WALL_HEIGHT for a low wall
};

// House outline: x from -5 to 5, z from -3 to 3 (the floors). The wall between the rooms is at x = 1.
const RUNS: Run[] = [
  // back wall: a wide window in the living room
  { from: [-5, -3], to: [5, -3], pieces: ["wall", "window", "wall", "wall"] },
  // left wall: the front door
  { from: [-5, 3], to: [-5, -3], pieces: ["wall", "door", "wall"] },
  // right wall: a wide window in the bedroom
  { from: [5, 3], to: [5, -3], pieces: ["wall", "window"] },
  // wall between the rooms: a doorway in the middle, centred on z = 0
  { from: [1, 3], to: [1, -3], pieces: ["wall", "door", "wall"] },
  // front wall: kept low so you can see into the house, like a dollhouse
  { from: [-5, 3], to: [5, 3], pieces: ["wall", "wall", "wall", "wall", "wall"], height: 0.5 },
];

function WallRun({ run }: { run: Run }) {
  const [x0, z0] = run.from;
  const [x1, z1] = run.to;
  const length = Math.hypot(x1 - x0, z1 - z0);
  const ux = (x1 - x0) / length;
  const uz = (z1 - z0) / length;
  // A piece is long along its own z axis, so turn it until that axis points along the wall.
  const yaw = Math.atan2(ux, uz);
  const squash = (run.height ?? WALL_HEIGHT) / WALL_HEIGHT;

  const total = run.pieces.reduce((sum, p) => sum + PIECES[p].length, 0);
  if (Math.abs(total - length) > 0.01) {
    console.warn(`Wall pieces add up to ${total} m but the wall is ${length} m long`);
  }

  let along = 0;
  return (
    <>
      {run.pieces.map((name, i) => {
        const piece = PIECES[name];
        const middle = along + piece.length / 2;
        along += piece.length;
        return (
          <Model
            key={i}
            url={piece.url}
            fit={{ scale: [1, squash, 1] }}
            position={[x0 + ux * middle, 0, z0 + uz * middle]}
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
