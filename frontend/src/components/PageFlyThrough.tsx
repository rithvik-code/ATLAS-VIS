import { useEffect, useRef } from "react";

/**
 * Canvas-only section transition.
 *
 * A hyperspace corridor is drawn with the 2D canvas API (no WebGL, no DOM
 * capture): perspective-projected particles, a hex portal that expands past the
 * camera, and a horizon grid. The app swaps the route at the midpoint, while the
 * overlay is opaque, then the corridor fades out over the new page.
 */

interface Props {
  fromLabel: string;
  toLabel: string;
  toIndex: number;
  total: number;
  onMidpoint: () => void;
  onDone: () => void;
}

const DURATION = 940;

interface Star {
  x: number;
  y: number;
  z: number;
}

const smoothstep = (value: number, low: number, high: number): number => {
  const t = Math.max(0, Math.min(1, (value - low) / (high - low)));
  return t * t * (3 - 2 * t);
};

export default function PageFlyThrough({
  fromLabel,
  toLabel,
  toIndex,
  total,
  onMidpoint,
  onDone,
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const midpointRef = useRef(onMidpoint);
  const doneRef = useRef(onDone);
  midpointRef.current = onMidpoint;
  doneRef.current = onDone;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const context = canvas.getContext("2d");
    if (!context) {
      midpointRef.current();
      doneRef.current();
      return;
    }

    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (reduce) {
      midpointRef.current();
      doneRef.current();
      return;
    }

    const dpr = Math.min(2, window.devicePixelRatio || 1);
    let width = window.innerWidth;
    let height = window.innerHeight;
    const resize = () => {
      width = window.innerWidth;
      height = window.innerHeight;
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;
    };
    resize();
    window.addEventListener("resize", resize);

    const stars: Star[] = Array.from({ length: 420 }, () => ({
      x: (Math.random() - 0.5) * 2.4,
      y: (Math.random() - 0.5) * 1.6,
      z: 0.08 + Math.random() * 1.6,
    }));

    const start = performance.now();
    let previous = start;
    let swapped = false;
    let frame = 0;
    let removed = false;

    const project = (x: number, y: number, z: number) => {
      const focal = Math.min(width, height) * 0.92;
      return {
        px: width / 2 + (x / z) * focal,
        py: height * 0.5 + (y / z) * focal,
        scale: 1 / z,
      };
    };

    const draw = (now: number) => {
      const elapsed = now - start;
      const t = Math.min(1, elapsed / DURATION);
      const eased = t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
      const dt = Math.min(0.05, (now - previous) / 1000);
      previous = now;

      if (!swapped && t >= 0.44) {
        swapped = true;
        midpointRef.current();
      }

      const veil = Math.min(
        1,
        smoothstep(t, 0, 0.28) * (1 - smoothstep(t, 0.82, 1))
      );

      context.setTransform(dpr, 0, 0, dpr, 0, 0);
      context.clearRect(0, 0, width, height);

      // deep space backdrop
      const backdrop = context.createRadialGradient(
        width / 2,
        height * 0.5,
        0,
        width / 2,
        height * 0.5,
        Math.max(width, height) * 0.75
      );
      backdrop.addColorStop(0, `rgba(8, 16, 34, ${veil})`);
      backdrop.addColorStop(0.55, `rgba(5, 8, 18, ${veil})`);
      backdrop.addColorStop(1, `rgba(3, 4, 10, ${veil})`);
      context.fillStyle = backdrop;
      context.fillRect(0, 0, width, height);

      // horizon grid: lines converging on the vanishing point
      const horizon = height * 0.5;
      context.lineWidth = 1;
      context.strokeStyle = `rgba(34, 211, 238, ${0.10 * veil})`;
      for (let i = -10; i <= 10; i += 1) {
        const spread = (i / 10) * width * 0.85;
        context.beginPath();
        context.moveTo(width / 2 + spread * 0.06, horizon);
        context.lineTo(width / 2 + spread, height * 1.2);
        context.stroke();
      }
      for (let ring = 0; ring < 9; ring += 1) {
        const offset = ((ring / 9 + elapsed / DURATION * 1.4) % 1);
        const depth = 0.08 + offset * 1.5;
        const y = horizon + (height * 0.06) / depth;
        const half = (width * 0.06) / depth;
        context.strokeStyle = `rgba(168, 85, 247, ${0.10 * veil * (1 - offset)})`;
        context.beginPath();
        context.moveTo(width / 2 - half * 6, y);
        context.lineTo(width / 2 + half * 6, y);
        context.stroke();
      }

      // warp streaks
      for (const star of stars) {
        star.z -= dt * (0.7 + eased * 2.4);
        if (star.z <= 0.05) {
          star.x = (Math.random() - 0.5) * 2.4;
          star.y = (Math.random() - 0.5) * 1.6;
          star.z = 1.6;
        }
        const head = project(star.x, star.y, star.z);
        const tail = project(star.x, star.y, star.z + 0.11 + eased * 0.15);
        const alpha = Math.min(1, (1 - star.z / 1.6)) * 0.75 * veil;
        if (alpha <= 0.01) continue;
        if (head.px < -80 || head.px > width + 80 || head.py < -80 || head.py > height + 80) {
          continue;
        }
        const tint = star.x + star.y > 0 ? "34, 211, 238" : "168, 85, 247";
        const gradient = context.createLinearGradient(tail.px, tail.py, head.px, head.py);
        gradient.addColorStop(0, `rgba(${tint}, 0)`);
        gradient.addColorStop(1, `rgba(${tint}, ${alpha})`);
        context.strokeStyle = gradient;
        context.lineWidth = Math.min(2.4, 0.6 + head.scale * 0.35);
        context.beginPath();
        context.moveTo(tail.px, tail.py);
        context.lineTo(head.px, head.py);
        context.stroke();
      }

      // hex portal flying past the camera
      const radius = (0.16 + eased * 1.5) * Math.min(width, height) * 0.9;
      const rotation = elapsed * 0.0009;
      context.lineWidth = 2;
      const portal = context.createLinearGradient(
        width / 2 - radius,
        height / 2,
        width / 2 + radius,
        height / 2
      );
      portal.addColorStop(0, `rgba(34, 211, 238, ${0.7 * veil * (1 - eased * 0.6)})`);
      portal.addColorStop(1, `rgba(168, 85, 247, ${0.7 * veil * (1 - eased * 0.6)})`);
      context.strokeStyle = portal;
      context.beginPath();
      for (let corner = 0; corner <= 6; corner += 1) {
        const angle = rotation + (corner / 6) * Math.PI * 2;
        const px = width / 2 + Math.cos(angle) * radius;
        const py = height / 2 + Math.sin(angle) * radius * 0.62;
        if (corner === 0) context.moveTo(px, py);
        else context.lineTo(px, py);
      }
      context.stroke();

      // labels
      const textAlpha = smoothstep(t, 0.22, 0.5) * (1 - smoothstep(t, 0.84, 0.98));
      if (textAlpha > 0.01) {
        context.textAlign = "center";
        context.fillStyle = `rgba(148, 163, 184, ${textAlpha})`;
        context.font = "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
        context.fillText(
          `SECTION ${String(toIndex + 1).padStart(2, "0")} / ${String(total).padStart(2, "0")}`,
          width / 2,
          height / 2 - 78
        );
        context.fillStyle = `rgba(255, 255, 255, ${textAlpha})`;
        context.font = `700 ${Math.min(44, width * 0.05)}px Inter, system-ui, sans-serif`;
        context.fillText(toLabel, width / 2, height / 2 - 34);
        context.fillStyle = `rgba(148, 163, 184, ${textAlpha * 0.8})`;
        context.font = "400 12px Inter, system-ui, sans-serif";
        context.fillText(`from ${fromLabel}`, width / 2, height / 2 - 10);

        const barWidth = Math.min(240, width * 0.4);
        const barY = height / 2 + 34;
        context.fillStyle = `rgba(255, 255, 255, ${0.08 * textAlpha})`;
        context.fillRect(width / 2 - barWidth / 2, barY, barWidth, 2);
        const progress = context.createLinearGradient(
          width / 2 - barWidth / 2,
          0,
          width / 2 + barWidth / 2,
          0
        );
        progress.addColorStop(0, `rgba(34, 211, 238, ${0.85 * textAlpha})`);
        progress.addColorStop(1, `rgba(168, 85, 247, ${0.85 * textAlpha})`);
        context.fillStyle = progress;
        context.fillRect(width / 2 - barWidth / 2, barY, barWidth * eased, 2);
      }

      if (t < 1) {
        frame = requestAnimationFrame(draw);
        return;
      }
      if (!swapped) {
        swapped = true;
        midpointRef.current();
      }
      removed = true;
      doneRef.current();
    };

    frame = requestAnimationFrame(draw);
    return () => {
      window.removeEventListener("resize", resize);
      cancelAnimationFrame(frame);
      if (!removed) doneRef.current();
    };
  }, [fromLabel, toLabel, toIndex, total]);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className="pointer-events-none fixed inset-0 z-[70]"
    />
  );
}
