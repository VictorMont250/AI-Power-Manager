"use client";

import { Html } from "@react-three/drei";
import type { HouseState, RoomId, RoomState } from "@/types/simulation";
import RoomLight from "./RoomLight";

// House layout on the floor plane (x to the right, z toward the camera). Units are metres.
const WALL_HEIGHT = 2.5;
const WALL = 0.15;
const ROOMS: Record<RoomId, { x: number; width: number; label: string }> = {
  living: { x: -2, width: 6, label: "Living room" },
  bedroom: { x: 3, width: 4, label: "Bedroom" },
};
const DEPTH = 6;

/** Floor colour: warm while heating, cool while cooling, neutral otherwise. */
function floorColor(room: RoomState): string {
  if (!room.hvac.running) return "#cfc8bb";
  return room.hvac.mode === "cool" ? "#9cc4e4" : "#e8a77c";
}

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

      {room.occupied && (
        // A stand-in for a person. Replace with a model later.
        <mesh position={[0, 0.5, 0]} castShadow>
          <capsuleGeometry args={[0.25, 0.6, 6, 12]} />
          <meshStandardMaterial color="#3b6fb6" />
        </mesh>
      )}

      <Html position={[0, 0.05, DEPTH / 2 - 0.6]} center transform={false} style={{ pointerEvents: "none" }}>
        <div className="rounded bg-black/60 px-2 py-1 text-xs text-white whitespace-nowrap">
          {label} · {room.indoorTempC.toFixed(1)} °C · target {room.hvac.targetC.toFixed(0)} °C
        </div>
      </Html>
    </group>
  );
}

export default function House({ state }: { state: HouseState }) {
  const total = ROOMS.living.width + ROOMS.bedroom.width;
  return (
    <group position={[0, 0, 0]}>
      <mesh rotation-x={-Math.PI / 2} position={[0.5, -0.02, 0]} receiveShadow>
        <planeGeometry args={[40, 40]} />
        <meshStandardMaterial color={state.household.anyoneHome ? "#5d7a52" : "#4a5a44"} />
      </mesh>

      <Room id="living" room={state.rooms.living} />
      <Room id="bedroom" room={state.rooms.bedroom} />

      {/* outer walls and the wall between the rooms */}
      <Wall position={[0.5, WALL_HEIGHT / 2, -DEPTH / 2]} size={[total, WALL_HEIGHT, WALL]} />
      <Wall position={[0.5, WALL_HEIGHT / 2, DEPTH / 2]} size={[total, WALL_HEIGHT, WALL]} />
      <Wall position={[0.5 - total / 2, WALL_HEIGHT / 2, 0]} size={[WALL, WALL_HEIGHT, DEPTH]} />
      <Wall position={[0.5 + total / 2, WALL_HEIGHT / 2, 0]} size={[WALL, WALL_HEIGHT, DEPTH]} />
      <Wall position={[1, WALL_HEIGHT / 2, 0]} size={[WALL, WALL_HEIGHT, DEPTH]} />

      {/*
        HARD PART 1: the invisible roof. It must cast a shadow so the sun does not
        shine through it, but must not be drawn or hide the rooms from the camera.
        colorWrite={false} skips the colour, depthWrite={false} stops it covering what is below.
        The shadow pass ignores both, so the roof still shades the inside.
      */}
      <mesh position={[0.5, WALL_HEIGHT + 0.05, 0]} castShadow>
        <boxGeometry args={[total + 0.4, 0.1, DEPTH + 0.4]} />
        <meshBasicMaterial colorWrite={false} depthWrite={false} />
      </mesh>
    </group>
  );
}
