"use client";

import { Html } from "@react-three/drei";
import type { HouseState, RoomId, RoomState } from "@/types/simulation";
import Furniture from "./Furniture";
import { Safe } from "./ModelBoundary";
import Occupant, { CapsuleOccupants } from "./Occupant";
import RoomLight from "./RoomLight";
import Walls, { WALL_HEIGHT, WALL_THICKNESS } from "./Walls";

// House layout on the floor plane (x to the right, z toward the camera). Units are metres.
const WALL = WALL_THICKNESS;
const ROOMS: Record<RoomId, { x: number; width: number; label: string }> = {
  living: { x: -2, width: 6, label: "Living room" },
  bedroom: { x: 3, width: 4, label: "Bedroom" },
};
const DEPTH = 6;

/** Floor colour: warm while heating, cool while cooling, neutral otherwise. */
function floorColor(room: RoomState): string {
  if (!room.hvac.running) return "#b89a78"; // bare wood
  return room.hvac.mode === "cool" ? "#8fb4d6" : "#e39a62";
}

/*
  There is deliberately no roof. An invisible roof that casts a shadow keeps the sun
  out of the whole interior, so the rooms stay dark even at noon. Without one, the sun
  reaches the floors and the walls cast the shadows, which reads as a cutaway house.
  To bring a roof back, use <meshBasicMaterial colorWrite={false} depthWrite={false} />
  so it is never drawn and never hides the rooms from the camera.
*/
function Wall({ position, size }: { position: [number, number, number]; size: [number, number, number] }) {
  return (
    <mesh position={position} castShadow receiveShadow>
      <boxGeometry args={size} />
      <meshStandardMaterial color="#e9e4da" />
    </mesh>
  );
}

function Room({ id, room }: { id: RoomId; room: RoomState }) {
  const { x, width, label } = ROOMS[id];
  return (
    <group position={[x, 0, 0]}>
      <mesh rotation-x={-Math.PI / 2} receiveShadow>
        <planeGeometry args={[width, DEPTH]} />
        <meshStandardMaterial color={floorColor(room)} />
      </mesh>

      <RoomLight on={room.lightOn} />

      <Furniture room={id} lightOn={room.lightOn} />

      <Html position={[0, 0.05, DEPTH / 2 - 1.2]} center transform={false} style={{ pointerEvents: "none" }}>
        <div className="whitespace-nowrap rounded-md border border-line bg-canvas/80 px-2 py-1 text-xs text-ink">
          {label} · {room.indoorTempC.toFixed(1)} °C · target {room.hvac.targetC.toFixed(0)} °C
        </div>
      </Html>
    </group>
  );
}

/** Plain box walls, used while the wall models load and if they cannot be loaded. */
function BoxWalls({ total }: { total: number }) {
  const half = total / 2; // the house spans x from -half to half
  return (
    <>
      <Wall position={[0, WALL_HEIGHT / 2, -DEPTH / 2]} size={[total, WALL_HEIGHT, WALL]} />
      <Wall position={[0, 0.25, DEPTH / 2]} size={[total, 0.5, WALL]} />
      <Wall position={[-half, WALL_HEIGHT / 2, 0]} size={[WALL, WALL_HEIGHT, DEPTH]} />
      <Wall position={[half, WALL_HEIGHT / 2, 0]} size={[WALL, WALL_HEIGHT, DEPTH]} />
      {/* the wall between the rooms, with a 2 m gap in the middle for the doorway */}
      <Wall position={[1, WALL_HEIGHT / 2, -2]} size={[WALL, WALL_HEIGHT, 2]} />
      <Wall position={[1, WALL_HEIGHT / 2, 2]} size={[WALL, WALL_HEIGHT, 2]} />
    </>
  );
}

export default function House({ state }: { state: HouseState }) {
  const total = ROOMS.living.width + ROOMS.bedroom.width;
  return (
    <group position={[0, 0, 0]}>
      <mesh rotation-x={-Math.PI / 2} position={[0.5, -0.02, 0]} receiveShadow>
        <planeGeometry args={[40, 40]} />
        <meshStandardMaterial color={state.household.anyoneHome ? "#2c3d36" : "#243229"} />
      </mesh>

      <Room id="living" room={state.rooms.living} />
      <Room id="bedroom" room={state.rooms.bedroom} />

      {/* Walls from the building kit. If those files are missing, plain boxes stand in. */}
      <Safe fallback={<BoxWalls total={total} />}>
        <Walls />
      </Safe>

      {/* The person. If the character files are missing, a capsule stands in. */}
      <Safe fallback={<CapsuleOccupants state={state} />}>
        <Occupant state={state} />
      </Safe>
    </group>
  );
}
