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

const DIR = "/models/character";
const MODEL = `${DIR}/character-medium.glb`;
const SKIN = `${DIR}/cyborg-feminine.png`;
const IDLE = `${DIR}/animations/idle.glb`;
const WALK = `${DIR}/animations/walk.glb`;

const HEIGHT = 1.7; // metres
const WALK_SPEED = 1.6; // metres per second at normal playback speed
const DOOR: [number, number] = [1, 0]; // the doorway between the rooms (world x, z)

// Where the person stands in each room (world x, z).
const SPOTS: Record<RoomId, [number, number]> = {
  living: [-1.6, 0.9],
  bedroom: [3.2, 1.0],
};

/** Which room the person is in right now, or null when nobody is in either. */
function whereIs(state: HouseState): RoomId | null {
  if (state.rooms.living.occupied) return "living";
  if (state.rooms.bedroom.occupied) return "bedroom";
  return null;
}

function named(clip: AnimationClip | undefined, name: string): AnimationClip[] {
  if (!clip) return [];
  const copy = clip.clone();
  copy.name = name;
  return [copy];
}

function Character({ room }: { room: RoomId | null }) {
  const model = useGLTF(MODEL);
  const idle = useGLTF(IDLE);
  const walk = useGLTF(WALK);
  const skin = useTexture(SKIN);

  const body = useMemo(() => {
    const root = cloneSkinned(model.scene);
    skin.flipY = false; // glTF textures are not flipped
    skin.colorSpace = SRGBColorSpace;
    root.traverse((o) => {
      const mesh = o as Mesh;
      if (!mesh.isMesh) return;
      mesh.castShadow = true;
      const swap = (m: Material) => {
        const copy = m.clone();
        if (copy instanceof MeshStandardMaterial) copy.map = skin;
        return copy;
      };
      mesh.material = Array.isArray(mesh.material) ? mesh.material.map(swap) : swap(mesh.material);
    });
    const size = new Box3().setFromObject(root).getSize(new Vector3());
    return { root, scale: HEIGHT / size.y };
  }, [model.scene, skin]);

  const clips = useMemo(
    () => [...named(idle.animations[0], "idle"), ...named(walk.animations[0], "walk")],
    [idle.animations, walk.animations],
  );

  const holder = useRef<Group>(null);
  const { actions } = useAnimations(clips, holder);
  const position = useRef(new Vector3());
  const placed = useRef(false); // false until the person has appeared once
  const current = useRef<"idle" | "walk">("idle");

  useEffect(() => {
    actions.idle?.reset().play();
  }, [actions]);

  useFrame((_, delta) => {
    const group = holder.current;
    if (!group) return;
    if (room === null) {
      group.visible = false;
      placed.current = false; // reappearing later means appearing in place, not walking from the old spot
      return;
    }
    group.visible = true;
    const [tx, tz] = SPOTS[room];
    if (!placed.current) {
      position.current.set(tx, 0, tz);
      placed.current = true;
    }

    // Going to the other room means going through the doorway first.
    const p = position.current;
    const crossing = p.x < DOOR[0] !== tx < DOOR[0]; // the person and the goal are on opposite sides of the wall
    if (crossing && Math.hypot(DOOR[0] - p.x, DOOR[1] - p.z) < 0.08) {
      // Standing in the doorway: step across, so the next leg heads for the goal.
      p.x = DOOR[0] + (tx > DOOR[0] ? 0.1 : -0.1);
      p.z = DOOR[1];
    }
    const [gx, gz] = crossing ? DOOR : [tx, tz];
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
      {(Object.keys(SPOTS) as RoomId[]).map((id) =>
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
