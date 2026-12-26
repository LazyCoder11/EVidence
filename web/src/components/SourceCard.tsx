"use client";

import { AnimatePresence, motion } from "framer-motion";
import {
  AlertTriangle,
  ChevronDown,
  Download,
  FileText,
  Flame,
  ShieldCheck,
} from "lucide-react";
import { useEffect, useRef } from "react";
import type { SourceRecord } from "@/lib/types";
import { EASE_APPLE, SPRING_FLUID } from "./MotionPrimitives";

interface SourceCardProps {
  record: SourceRecord;
  expanded: boolean;
  highlighted: boolean;
  onToggle: () => void;
  delay?: number;
}

export function SourceCard({
  record,
  expanded,
  highlighted,
  onToggle,
  delay = 0,
}: SourceCardProps) {
  const isRecall = record.source_type === "recall";
  const parkAlert = Boolean(record.flags.park_outside || record.flags.park_it);
  const yearLabel =
    isRecall && record.model_years.length > 0
      ? record.model_years.join(", ")
      : String(record.model_year);

  // The card scrolls itself, so a citation always opens the card in its own answer.
  const cardRef = useRef<HTMLElement>(null);
  useEffect(() => {
    if (!highlighted) return;
    // Wait for the card to finish opening: a layout change cancels smooth scrolling.
    const timer = window.setTimeout(() => {
      cardRef.current?.scrollIntoView({ behavior: "smooth", block: "center" });
    }, 380);
    return () => window.clearTimeout(timer);
  }, [highlighted]);

  return (
    <motion.article
      ref={cardRef}
      layout="position"
      initial={{ opacity: 0, y: 12, filter: "blur(8px)", scale: 0.99 }}
      animate={{ opacity: 1, y: 0, filter: "blur(0px)", scale: 1 }}
      exit={{ opacity: 0, y: -6, filter: "blur(6px)", scale: 0.99 }}
      transition={{ duration: 0.4, delay, ease: EASE_APPLE }}
      className={`overflow-hidden rounded-2xl border bg-white transition-shadow ${
        highlighted
          ? "citation-pulse border-[#0071e3] ring-2 ring-[#0071e3]/20"
          : isRecall
            ? "border-[#bfdbfe]/80 shadow-[0_1px_3px_rgba(10,88,202,0.06)] hover:border-[#93c5fd]"
            : "border-black/[0.07] shadow-[0_1px_2px_rgba(0,0,0,0.03)] hover:border-black/[0.14]"
      }`}
    >
      <motion.button
        type="button"
        whileTap={{ scale: 0.992 }}
        onClick={onToggle}
        aria-expanded={expanded}
        className="apple-focus flex w-full items-start justify-between gap-3 px-4 py-3 text-left"
      >
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-1.5">
            {isRecall ? (
              <span className="inline-flex items-center gap-1 rounded-full border border-[#bfdbfe] bg-[#eff6ff] px-2.5 py-0.5 text-[12px] font-medium tracking-[0.01em] text-[#0a58ca]">
                <ShieldCheck className="h-3.5 w-3.5" aria-hidden="true" />
                Official Recall
              </span>
            ) : (
              <span className="inline-flex items-center gap-1 rounded-full border border-[#fde68a] bg-[#fffbeb] px-2.5 py-0.5 text-[12px] font-medium tracking-[0.01em] text-[#92400e]">
                <FileText className="h-3.5 w-3.5" aria-hidden="true" />
                Owner Report · Unverified
              </span>
            )}

            <span className="font-mono text-[13px] font-semibold text-[#1d1d1f] tabular-nums">
              {record.record_id}
            </span>

            <span className="text-[13px] text-[#6e6e73] tabular-nums">
              · {yearLabel}
              {record.record_date ? ` · ${record.record_date}` : ""}
            </span>

            {record.flags.replaced_by && (
              <span className="inline-flex items-center rounded-full border border-black/[0.12] bg-[#f5f5f7] px-2 py-0.5 text-[11px] font-semibold text-[#515154]">
                Replaced by {record.flags.replaced_by}
              </span>
            )}
            {parkAlert && (
              <span className="inline-flex items-center gap-1 rounded-full border border-[#fecaca] bg-[#fef2f2] px-2 py-0.5 text-[11px] font-semibold text-[#b91c1c]">
                <AlertTriangle className="h-3 w-3" aria-hidden="true" />
                {record.flags.park_it ? "Park / Do Not Drive" : "Park Outside"}
              </span>
            )}
            {Boolean(record.flags.ota_update) && (
              <span className="inline-flex items-center gap-1 rounded-full border border-[#bbf7d0] bg-[#f0fdf4] px-2 py-0.5 text-[11px] font-medium text-[#166534]">
                <Download className="h-3 w-3" aria-hidden="true" />
                OTA Update
              </span>
            )}
            {Boolean(record.flags.crash) && (
              <span className="inline-flex items-center gap-1 rounded-full border border-[#fecaca] bg-[#fef2f2] px-2 py-0.5 text-[11px] font-medium text-[#b91c1c]">
                <AlertTriangle className="h-3 w-3" aria-hidden="true" />
                Crash
              </span>
            )}
            {Boolean(record.flags.fire) && (
              <span className="inline-flex items-center gap-1 rounded-full border border-[#fecaca] bg-[#fef2f2] px-2 py-0.5 text-[11px] font-medium text-[#b91c1c]">
                <Flame className="h-3 w-3" aria-hidden="true" />
                Fire
              </span>
            )}
          </div>

          <p className="mt-1.5 truncate text-[13px] font-medium tracking-[0.015em] text-[#515154]">
            {record.component}
          </p>

          {record.match_note && (
            <p className="mt-1 text-[13px] leading-[1.5] text-[#92400e]">
              {record.match_note}
            </p>
          )}

          {!expanded && (
            <p className="mt-1 line-clamp-2 text-[14.5px] leading-[1.54] tracking-[0.012em] text-[#515154]">
              {record.excerpt}
            </p>
          )}
        </div>

        <motion.span
          animate={{ rotate: expanded ? 180 : 0 }}
          transition={SPRING_FLUID}
          className="mt-1 flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-black/[0.04] text-[#6e6e73]"
        >
          <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
        </motion.span>
      </motion.button>

      <AnimatePresence initial={false}>
        {expanded && (
          <motion.div
            key="details"
            initial={{ height: 0, opacity: 0, filter: "blur(6px)" }}
            animate={{ height: "auto", opacity: 1, filter: "blur(0px)" }}
            exit={{ height: 0, opacity: 0, filter: "blur(4px)" }}
            transition={{ duration: 0.34, ease: EASE_APPLE }}
            className="overflow-hidden"
          >
            <div className="border-t border-black/[0.05] bg-[#fbfbfd] px-4 py-3.5 text-[15px] leading-[1.64] tracking-[0.012em] text-[#1d1d1f]">
              <p className="whitespace-pre-line">{record.excerpt}</p>
              {isRecall && record.flags.action_number && (
                <p className="mt-2 text-[12px] text-[#6e6e73]">
                  NHTSA Action Number:{" "}
                  <span className="font-mono font-medium text-[#1d1d1f]">
                    {record.flags.action_number}
                  </span>
                </p>
              )}
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </motion.article>
  );
}
