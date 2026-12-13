"use client";

import { useAnimations, useGLTF, useTexture } from "@react-three/drei";
import { useFrame } from "@react-three/fiber";
import { useEffect, useMemo, useRef } from "react";
import {
  Box3,
  Group,
  Mesh,
  MeshStandardMaterial,
  SRGBColorSpace,
  Vector3,
  type AnimationClip,
  type Material,
} from "three";
import { clone as cloneSkinned } from "three/examples/jsm/utils/SkeletonUtils.js";
import { usePlayback } from "@/state/playback";
import type { HouseState, RoomId } from "@/types/simulation";

/** Where the person can be: in a room, or outside the house. */
type Place = RoomId | "outside";

const DIR = "/models/character";
const MODEL = `${DIR}/character-medium.glb`;
const SKIN = `${DIR}/cyborg-feminine.png`;
const IDLE = `${DIR}/animations/idle.glb`;
const WALK = `${DIR}/animations/walk.glb`;

const HEIGHT = 1.7; // metres
const WALK_SPEED = 1.6; // metres per second at normal playback speed

// The doorways, from the outside in (world x, z): the main door, then the door between the rooms.
const DOORS: [number, number][] = [
  [-5, 0],
  [1, 0],
];

// Where the person stands in each place (world x, z). "outside" is just past the main door.
const SPOTS: Record<Place, [number, number]> = {
  outside: [-6.6, 0],
  living: [-1.6, 0.9],
  bedroom: [3.2, 1.0],
};

/** 0 = outside, 1 = living room, 2 = bedroom. Each doorway sits between two neighbouring zones. */
function zoneOf(x: number): number {
  if (x < DOORS[0][0]) return 0;
  return x < DOORS[1][0] ? 1 : 2;
}

/** Where the person is right now. Nobody home means they are outside. */
function whereIs(state: HouseState): Place {
  if (!state.household.anyoneHome) return "outside";
  if (state.rooms.bedroom.occupied) return "bedroom";
  return "living";
}

/**
 * Each animation file holds two clips: "0.Targeting Pose" (a T-pose, always first) and the real
 * motion ("Idle", "Walk", "Death"). Pick the real one by name, and call it `name` for useAnimations.
 */
function named(clips: AnimationClip[], motion: string, name: string): AnimationClip[] {
  const clip =
    clips.find((c) => c.name.toLowerCase() === motion) ??
    clips.find((c) => !c.name.toLowerCase().includes("pose"));
  if (!clip) return [];
  const copy = clip.clone();
  copy.name = name;
  return [copy];
}

function Character({ room }: { room: Place }) {
  const model = useGLTF(MODEL);
  const idle = useGLTF(IDLE);
  const walk = useGLTF(WALK);
  const skin = useTexture(SKIN);

  const body = useMemo(() => {
    const root = cloneSkinned(model.scene);
    // Work on a copy: the texture from useTexture is shared, and must not be changed.
    const map = skin.clone();
    map.flipY = false; // glTF textures are not flipped
    map.colorSpace = SRGBColorSpace;
    map.needsUpdate = true;
    root.traverse((o) => {
      const mesh = o as Mesh;
      if (!mesh.isMesh) return;
      mesh.castShadow = true;
      const swap = (m: Material) => {
        const copy = m.clone();
        if (copy instanceof MeshStandardMaterial) copy.map = map;
        return copy;
      };
      mesh.material = Array.isArray(mesh.material) ? mesh.material.map(swap) : swap(mesh.material);
    });
    const size = new Box3().setFromObject(root).getSize(new Vector3());
    return { root, scale: HEIGHT / size.y };
  }, [model.scene, skin]);

  const clips = useMemo(
    () => [...named(idle.animations, "idle", "idle"), ...named(walk.animations, "walk", "walk")],
    [idle.animations, walk.animations],
  );

  const holder = useRef<Group>(null);
  const { actions } = useAnimations(clips, holder);
  const position = useRef(new Vector3());
  const placed = useRef(false); // false while the person is out of sight
  const wasOutside = useRef(false); // true once they have left, so they come back in through the main door
  const current = useRef<"idle" | "walk">("idle");

  useEffect(() => {
    actions.idle?.reset().play();
  }, [actions]);

  useFrame((_, delta) => {
    const group = holder.current;
    if (!group) return;
    const [tx, tz] = SPOTS[room];
    const p = position.current;

    if (!placed.current) {
      if (room === "outside") {
        group.visible = false; // not home, and not in sight
        return;
      }
      // First appearance: stand in place. After having left: come in through the main door.
      const [sx, sz] = wasOutside.current ? SPOTS.outside : [tx, tz];
      p.set(sx, 0, sz);
      placed.current = true;
      wasOutside.current = false;
    }
    group.visible = true;

    // Going to another zone means going through the doorway between them first.
    const here = zoneOf(p.x);
    const there = zoneOf(tx);
    let gx = tx;
    let gz = tz;
    if (here !== there) {
      const door = there > here ? DOORS[here] : DOORS[here - 1]; // the next doorway on the way
      if (Math.hypot(door[0] - p.x, door[1] - p.z) < 0.08) {
        // Standing in the doorway: step across, so the next leg heads for the goal.
        p.x = door[0] + (there > here ? 0.1 : -0.1);
        p.z = door[1];
      } else {
        [gx, gz] = door;
      }
    }
    const dx = gx - p.x;
    const dz = gz - p.z;
    const distance = Math.hypot(dx, dz);
    const walking = distance > 0.05;

    if (walking) {
      const speed = WALK_SPEED * Math.max(1, usePlayback.getState().speed / 2);
      const step = Math.min(distance, speed * delta);
      p.x += (dx / distance) * step;
      p.z += (dz / distance) * step;
      group.rotation.y = Math.atan2(dx, dz); // face the way we are walking
    } else if (room === "outside") {
      // Reached the spot outside: out of sight until they come home.
      group.visible = false;
      placed.current = false;
      wasOutside.current = true;
      return;
    }
    group.position.copy(p);

    const want = walking ? "walk" : "idle";
    if (want !== current.current) {
      actions[current.current]?.fadeOut(0.2);
      actions[want]?.reset().fadeIn(0.2).play();
      current.current = want;
    }
  });

  return (
    <group ref={holder}>
      <group scale={body.scale}>
        <primitive object={body.root} />
      </group>
    </group>
  );
}

/** The old stand-in: a capsule in each occupied room. Shown if the character files are missing. */
export function CapsuleOccupants({ state }: { state: HouseState }) {
  return (
    <>
      {(["living", "bedroom"] as RoomId[]).map((id) =>
        state.rooms[id].occupied ? (
          <mesh key={id} position={[SPOTS[id][0], 0.5, SPOTS[id][1]]} castShadow>
            <capsuleGeometry args={[0.25, 0.6, 6, 12]} />
            <meshStandardMaterial color="#3b6fb6" />
          </mesh>
        ) : null,
      )}
    </>
  );
}

/** One person who stands in whichever room is occupied and walks through the doorway between hours. */
export default function Occupant({ state }: { state: HouseState }) {
  return <Character room={whereIs(state)} />;
}