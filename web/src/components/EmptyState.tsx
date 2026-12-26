"use client";

import { motion } from "framer-motion";
import { ArrowUpRight, BarChart3, ShieldCheck, Zap } from "lucide-react";
import type { VehicleInfo } from "@/lib/types";
import { BlurReveal, EASE_APPLE } from "./MotionPrimitives";

interface EmptyStateProps {
  vehicles: VehicleInfo[];
  onPickPrompt: (question: string) => void;
}

const PROMPTS = [
  {
    icon: Zap,
    title: "Loss of power & recalls",
    question:
      "Has anyone's 2022 Ioniq 5 lost power while driving? Is there a recall?",
  },
  {
    icon: BarChart3,
    title: "ICCU complaints by year",
    question: "How many ICCU complaints does the Hyundai Ioniq 5 have by year?",
  },
  {
    icon: ShieldCheck,
    title: "Battery fire recall check",
    question:
      "Is there a high voltage battery fire or park outside recall for the 2024 Hyundai Ioniq 5?",
  },
  {
    icon: ShieldCheck,
    title: "Check an unloaded recall",
    question: "Are there any recalls on the 2025 Hyundai Ioniq 5 N?",
  },
];

export function EmptyState({ vehicles, onPickPrompt }: EmptyStateProps) {
  return (
    <div className="mx-auto flex max-w-[780px] flex-col items-center px-2 pt-5 pb-6 text-center sm:pt-8">
      <BlurReveal delay={0.04} blur={14} y={18}>
        <h1 className="max-w-[600px] text-[clamp(2.1rem,4.6vw,3rem)] font-semibold leading-[1.08] tracking-[-0.02em] text-[#1d1d1f]">
          EV answers you can verify.
        </h1>
      </BlurReveal>

      <BlurReveal delay={0.1} blur={10} y={14}>
        <p className="mt-3 max-w-[540px] text-[16px] leading-[1.55] tracking-[0.012em] text-[#515154]">
          Public US NHTSA complaints and recalls with exact record-ID citations.
          Official recalls stay separate from unverified owner reports.
        </p>
      </BlurReveal>

      {vehicles.length > 0 && (
        <BlurReveal delay={0.16} blur={8} y={10}>
          <div className="mt-4 flex max-w-[760px] flex-wrap items-center justify-center gap-1.5">
            {vehicles.map((v) => {
              const span =
                v.years.length > 1
                  ? `${v.years[0]}–${v.years[v.years.length - 1]}`
                  : v.years[0];
              return (
                <span
                  key={`${v.make}::${v.model}`}
                  title={`${v.complaint_count.toLocaleString()} complaints, ${v.recall_count} recalls`}
                  className="inline-flex items-center gap-1.5 rounded-full border border-black/[0.08] bg-white/85 px-3 py-1 text-[12.5px] tracking-[0.01em] text-[#515154] tabular-nums"
                >
                  <span className="font-semibold text-[#1d1d1f]">
                    {v.make} {v.model}
                  </span>
                  <span className="text-[#6e6e73]">· {span}</span>
                </span>
              );
            })}
          </div>
        </BlurReveal>
      )}

      <div className="mt-6 grid w-full max-w-[740px] grid-cols-1 gap-3 text-left sm:grid-cols-2">
        {PROMPTS.map((item, idx) => {
          const Icon = item.icon;
          return (
            <motion.button
              key={item.title}
              type="button"
              initial={{ opacity: 0, y: 14, filter: "blur(9px)" }}
              animate={{ opacity: 1, y: 0, filter: "blur(0px)" }}
              transition={{
                duration: 0.48,
                delay: 0.2 + idx * 0.05,
                ease: EASE_APPLE,
              }}
              whileHover={{ y: -2 }}
              whileTap={{ scale: 0.975 }}
              onClick={() => onPickPrompt(item.question)}
              className="apple-card apple-focus group flex flex-col justify-between rounded-2xl p-4 transition-colors hover:border-black/[0.13]"
            >
              <div className="flex items-center justify-between">
                <span className="inline-flex h-7 w-7 items-center justify-center rounded-full bg-[#f5f5f7] text-[#0071e3] transition-colors group-hover:bg-[#eff6ff]">
                  <Icon className="h-3.5 w-3.5" aria-hidden="true" />
                </span>
                <ArrowUpRight
                  className="h-4 w-4 text-[#86868b] transition-transform group-hover:translate-x-0.5 group-hover:-translate-y-0.5 group-hover:text-[#0071e3]"
                  aria-hidden="true"
                />
              </div>
              <p className="mt-2.5 text-[14.5px] font-semibold tracking-[0.008em] text-[#1d1d1f]">
                {item.title}
              </p>
              <p className="mt-1 text-[13.5px] leading-[1.48] tracking-[0.012em] text-[#515154]">
                {item.question}
              </p>
            </motion.button>
          );
        })}
      </div>
    </div>
  );
}
