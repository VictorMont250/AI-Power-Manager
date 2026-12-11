"use client";

import type { RoomId } from "@/types/simulation";
import Model, { type Fit } from "./Model";
import { Safe } from "./ModelBoundary";

const DIR = "/models/furniture";

type Item = {
  file: string;
  fit: Fit;
  position: [number, number, number]; // x, y, z inside the room. -z is the back wall (top of the screen).
  yaw?: number; // 0 faces the front (+z). Math.PI turns it around.
  lift?: number;
  lamp?: boolean; // lights up when the room's light is on
};

/*
  THE PLACEMENT TABLE. Edit this to rearrange the house.
  Positions are in metres from the middle of each room. The living room is 6 m wide
  and the bedroom 4 m wide, and both are 6 m deep (z from -3 to 3).
*/
const ITEMS: Record<RoomId, Item[]> = {
  living: [
    { file: "rugRound.glb", fit: { longest: 2.8 }, position: [0, 0, -0.9], lift: 0.01 },
    { file: "loungeSofa.glb", fit: { longest: 2.4 }, position: [0, 0, -2.3] },
    { file: "tableCoffeeGlass.glb", fit: { longest: 1.2 }, position: [0, 0, -0.9] },
    { file: "pottedPlant.glb", fit: { longest: 1.0 }, position: [-2.5, 0, -2.5] },
    { file: "lampRoundFloor.glb", fit: { longest: 1.7 }, position: [2.5, 0, -2.5], lamp: true },
  ],
  bedroom: [
    // If the headboard ends up facing the room instead of the wall, set yaw: Math.PI.
    { file: "bedDouble.glb", fit: { longest: 2.3 }, position: [0, 0, -1.8] },
    { file: "cabinetBedDrawerTable.glb", fit: { longest: 0.6 }, position: [1.4, 0, -2.6] },
    { file: "lampRoundTable.glb", fit: { longest: 0.45 }, position: [1.4, 0, -2.6], lift: 0.55, lamp: true },
    { file: "cabinetBed.glb", fit: { longest: 1.2 }, position: [-1.4, 0, 2.5], yaw: Math.PI },
  ],
};

type Props = { room: RoomId; lightOn: boolean };

/** The furniture for one room. Each piece loads on its own, so one wrong filename only loses that piece. */
export default function Furniture({ room, lightOn }: Props) {
  return (
    <>
      {ITEMS[room].map((item) => (
        <Safe key={item.file}>
          <Model
            url={`${DIR}/${item.file}`}
            fit={item.fit}
            position={item.position}
            yaw={item.yaw}
            lift={item.lift}
            glow={item.lamp ? lightOn : undefined}
          />
        </Safe>
      ))}
    </>
  );
}
