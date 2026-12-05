import { useEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import { Html, OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import type { Graph, GraphNode } from "../lib/api";
import { usePrefersReducedMotion, useWebGL, type PerfMode } from "../lib/theme";
import { cx } from "./ui";

const PALETTE = ["#22d3ee", "#a855f7", "#34d399", "#fbbf24", "#fb7185", "#60a5fa", "#f472b6"];

function colorFor(label: string): string {
  let hash = 0;
  for (let i = 0; i < label.length; i += 1) hash = (hash * 31 + label.charCodeAt(i)) >>> 0;
  return PALETTE[hash % PALETTE.length];
}

function spherePosition(index: number, total: number, radius: number): [number, number, number] {
  const count = Math.max(1, total);
  const phi = Math.acos(1 - (2 * (index + 0.5)) / count);
  const theta = Math.PI * (1 + Math.sqrt(5)) * index;
  return [
    radius * Math.sin(phi) * Math.cos(theta),
    radius * Math.cos(phi) * 0.72,
    radius * Math.sin(phi) * Math.sin(theta),
  ];
}

function LinkLines({
  points,
  color,
  opacity,
}: {
  points: number[];
  color: string;
  opacity: number;
}) {
  const geometry = useMemo(() => {
    const buffer = new THREE.BufferGeometry();
    buffer.setAttribute("position", new THREE.Float32BufferAttribute(points, 3));
    return buffer;
  }, [points]);
  useEffect(() => () => geometry.dispose(), [geometry]);
  if (points.length === 0) return null;
  return (
    <lineSegments geometry={geometry}>
      <lineBasicMaterial color={color} transparent opacity={opacity} />
    </lineSegments>
  );
}

function Node({
  node,
  position,
  selected,
  onSelect,
}: {
  node: GraphNode;
  position: [number, number, number];
  selected: boolean;
  onSelect: (node: GraphNode) => void;
}) {
  const mesh = useRef<THREE.Mesh>(null);
  const [hovered, setHovered] = useState(false);
  const color = colorFor(node.label);
  const radius = 0.11 + Math.min(0.26, node.observations * 0.012);

  useFrame(() => {
    if (!mesh.current) return;
    const target = selected ? 1.55 : hovered ? 1.28 : 1;
    mesh.current.scale.setScalar(THREE.MathUtils.lerp(mesh.current.scale.x, target, 0.16));
  });

  useEffect(() => {
    document.body.style.cursor = hovered ? "pointer" : "auto";
    return () => {
      document.body.style.cursor = "auto";
    };
  }, [hovered]);

  return (
    <group position={position}>
      <mesh
        ref={mesh}
        onClick={(event) => {
          event.stopPropagation();
          onSelect(node);
        }}
        onPointerOver={(event) => {
          event.stopPropagation();
          setHovered(true);
        }}
        onPointerOut={() => setHovered(false)}
      >
        <sphereGeometry args={[radius, 20, 20]} />
        <meshStandardMaterial
          color={color}
          emissive={color}
          emissiveIntensity={selected || hovered ? 1.15 : 0.42}
          roughness={0.32}
          metalness={0.25}
        />
      </mesh>
      {selected || hovered ? (
        <Html center distanceFactor={11} zIndexRange={[20, 0]}>
          <div className="pointer-events-none whitespace-nowrap rounded-md border border-white/15 bg-black/80 px-2 py-1 text-[10px] font-medium text-white shadow-lg backdrop-blur">
            {node.name}
            <span className="ml-1 text-cyan/80">{node.observations} obs</span>
          </div>
        </Html>
      ) : null}
    </group>
  );
}

function ParticleField({ count }: { count: number }) {
  const points = useRef<THREE.Points>(null);
  const positions = useMemo(() => {
    const array = new Float32Array(count * 3);
    let seed = 7;
    const random = () => {
      seed = (seed * 16807) % 2147483647;
      return seed / 2147483647;
    };
    for (let i = 0; i < count; i += 1) {
      const radius = 6 + random() * 5;
      const theta = random() * Math.PI * 2;
      const phi = Math.acos(2 * random() - 1);
      array[i * 3] = radius * Math.sin(phi) * Math.cos(theta);
      array[i * 3 + 1] = radius * Math.cos(phi) * 0.6;
      array[i * 3 + 2] = radius * Math.sin(phi) * Math.sin(theta);
    }
    return array;
  }, [count]);

  useFrame((state) => {
    if (points.current) points.current.rotation.y = state.clock.elapsedTime * 0.02;
  });

  return (
    <points ref={points}>
      <bufferGeometry>
        <bufferAttribute attach="attributes-position" args={[positions, 3]} />
      </bufferGeometry>
      <pointsMaterial
        color="#7dd3fc"
        size={0.035}
        sizeAttenuation
        transparent
        opacity={0.55}
        depthWrite={false}
        blending={THREE.AdditiveBlending}
      />
    </points>
  );
}

function NetworkFallback({
  graph,
  selected,
  onSelect,
  note,
  className,
}: {
  graph: Graph;
  selected: number | null;
  onSelect: (node: GraphNode) => void;
  note: string;
  className?: string;
}) {
  const layout = useMemo(() => {
    const positions = new Map<string, { x: number; y: number }>();
    const radius = 42;
    graph.nodes.forEach((node, index) => {
      const angle = (index / Math.max(1, graph.nodes.length)) * Math.PI * 2 - Math.PI / 2;
      positions.set(node.id, {
        x: 50 + radius * Math.cos(angle),
        y: 50 + radius * Math.sin(angle) * 0.82,
      });
    });
    return positions;
  }, [graph.nodes]);

  return (
    <div className={cx("relative overflow-hidden rounded-2xl border border-white/10 bg-black/30", className)}>
      <svg viewBox="0 0 100 100" className="h-full w-full">
        {graph.links.map((link, index) => {
          const a = layout.get(link.source);
          const b = layout.get(link.target);
          if (!a || !b) return null;
          const hypothesis = link.kind === "hypothesis";
          return (
            <line
              key={`${link.source}-${link.target}-${index}`}
              x1={a.x}
              y1={a.y}
              x2={b.x}
              y2={b.y}
              stroke={hypothesis ? "#fbbf24" : link.state === "verified" ? "#22d3ee" : "#a855f7"}
              strokeWidth={0.22}
              strokeDasharray={hypothesis ? "1 1" : undefined}
              opacity={hypothesis ? 0.55 : 0.35}
            />
          );
        })}
        {graph.nodes.map((node) => {
          const point = layout.get(node.id);
          if (!point) return null;
          const active = selected === node.object_id;
          const radius = 0.9 + Math.min(2.1, node.observations * 0.09);
          return (
            <g key={node.id} onClick={() => onSelect(node)} className="cursor-pointer">
              <circle
                cx={point.x}
                cy={point.y}
                r={radius + (active ? 0.9 : 0)}
                fill={colorFor(node.label)}
                opacity={active ? 0.95 : 0.75}
              />
              {active ? (
                <text x={point.x + radius + 1} y={point.y + 1} fontSize={2.6} fill="#e2e8f0">
                  {node.name}
                </text>
              ) : null}
            </g>
          );
        })}
      </svg>
      <div className="absolute bottom-2 left-3 text-[10px] uppercase tracking-[0.16em] text-slate-500">
        {note}
      </div>
    </div>
  );
}

export function MemoryNetwork({
  graph,
  mode,
  selected,
  onSelect,
  className,
}: {
  graph: Graph;
  mode: PerfMode;
  selected: number | null;
  onSelect: (node: GraphNode) => void;
  className?: string;
}) {
  const reduced = usePrefersReducedMotion();
  const webgl = useWebGL();
  const animated = webgl && mode !== "efficient" && !reduced;

  const positions = useMemo(() => {
    const map = new Map<string, [number, number, number]>();
    graph.nodes.forEach((node, index) => {
      map.set(node.id, spherePosition(index, graph.nodes.length, 4.7));
    });
    return map;
  }, [graph.nodes]);

  const segments = useMemo(() => {
    const relation: number[] = [];
    const hypothesis: number[] = [];
    for (const link of graph.links) {
      const a = positions.get(link.source);
      const b = positions.get(link.target);
      if (!a || !b) continue;
      const bucket = link.kind === "hypothesis" ? hypothesis : relation;
      bucket.push(...a, ...b);
    }
    return { relation, hypothesis };
  }, [graph.links, positions]);

  if (!animated) {
    const note = !webgl
      ? "WebGL unavailable · 2D fallback"
      : reduced
        ? "Reduced motion · 2D fallback"
        : "Efficient mode · 2D fallback";
    return (
      <NetworkFallback
        graph={graph}
        selected={selected}
        onSelect={onSelect}
        note={note}
        className={className}
      />
    );
  }

  if (graph.nodes.length === 0) {
    return (
      <div
        className={cx(
          "flex items-center justify-center rounded-2xl border border-dashed border-white/10 text-sm text-slate-500",
          className
        )}
      >
        No objects in memory yet
      </div>
    );
  }

  return (
    <div className={cx("relative overflow-hidden rounded-2xl border border-white/10 bg-[#04070e]", className)}>
      <Canvas
        dpr={mode === "cinematic" ? [1, 2] : [1, 1.4]}
        camera={{ position: [0, 1.6, 10.5], fov: 48 }}
        gl={{ antialias: mode === "cinematic", alpha: true }}
      >
        <ambientLight intensity={0.55} />
        <pointLight position={[7, 8, 6]} intensity={90} color="#22d3ee" />
        <pointLight position={[-9, -5, -6]} intensity={60} color="#a855f7" />
        <group>
          <LinkLines points={segments.relation} color="#22d3ee" opacity={0.22} />
          <LinkLines points={segments.hypothesis} color="#fbbf24" opacity={0.5} />
          {graph.nodes.map((node) => {
            const position = positions.get(node.id);
            if (!position) return null;
            return (
              <Node
                key={node.id}
                node={node}
                position={position}
                selected={selected === node.object_id}
                onSelect={onSelect}
              />
            );
          })}
          <ParticleField count={mode === "cinematic" ? 900 : 320} />
        </group>
        <OrbitControls
          enablePan={false}
          autoRotate={mode === "cinematic"}
          autoRotateSpeed={0.45}
          minDistance={5}
          maxDistance={18}
          enableDamping={!reduced}
        />
      </Canvas>
      <div className="pointer-events-none absolute bottom-3 left-4 flex flex-wrap gap-3 text-[10px] uppercase tracking-[0.16em] text-slate-500">
        <span className="text-cyan/80">— verified relation</span>
        <span className="text-violet/80">— estimated relation</span>
        <span className="text-amber/80">— identity hypothesis</span>
      </div>
    </div>
  );
}
