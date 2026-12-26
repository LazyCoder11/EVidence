"use client";

import { motion } from "framer-motion";
import type { ReactNode } from "react";

// Critically damped Apple-style springs (no gratuitous bounce)
export const SPRING_FLUID = {
  type: "spring" as const,
  stiffness: 360,
  damping: 34,
  mass: 0.9,
};

export const SPRING_SNAPPY = {
  type: "spring" as const,
  stiffness: 460,
  damping: 36,
  mass: 0.75,
};

export const EASE_APPLE = [0.22, 1, 0.36, 1] as const;

interface BlurRevealProps {
  children: ReactNode;
  delay?: number;
  y?: number;
  blur?: number;
  className?: string;
}

/** Apple-style materialized reveal: soft vertical lift + opacity + motion blur clearing. */
export function BlurReveal({
  children,
  delay = 0,
  y = 14,
  blur = 10,
  className,
}: BlurRevealProps) {
  return (
    <motion.div
      initial={{ opacity: 0, y, filter: `blur(${blur}px)`, scale: 0.988 }}
      animate={{ opacity: 1, y: 0, filter: "blur(0px)", scale: 1 }}
      transition={{ duration: 0.52, delay, ease: EASE_APPLE }}
      className={className}
      style={{ willChange: "transform, opacity, filter" }}
    >
      {children}
    </motion.div>
  );
}

/** Crisp Apple-style orbital activity spinner. */
export function AppleSpinner({ className = "h-4 w-4" }: { className?: string }) {
  return (
    <svg
      className={`${className} animate-spin`}
      viewBox="0 0 24 24"
      fill="none"
      aria-hidden="true"
    >
      <circle
        cx="12"
        cy="12"
        r="9"
        stroke="currentColor"
        strokeOpacity="0.22"
        strokeWidth="2.4"
      />
      <path
        d="M21 12a9 9 0 0 0-9-9"
        stroke="currentColor"
        strokeWidth="2.4"
        strokeLinecap="round"
      />
    </svg>
  );
}
