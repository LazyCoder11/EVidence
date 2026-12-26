"use client";

import { AnimatePresence, motion } from "framer-motion";
import { FileText, Info, ShieldCheck } from "lucide-react";
import { useEffect, useState } from "react";
import type { SourceRecord } from "@/lib/types";
import { EASE_APPLE, SPRING_SNAPPY } from "./MotionPrimitives";
import { SourceCard } from "./SourceCard";

type TabKey = "all" | "recalls" | "complaints";

interface SourcesSectionProps {
  turnId: string;
  recalls: SourceRecord[];
  complaints: SourceRecord[];
  recallNotice: string | null;
  expandedIds: Set<string>;
  highlightedId: string | null;
  onToggleId: (recordId: string) => void;
}

export function SourcesSection({
  turnId,
  recalls,
  complaints,
  recallNotice,
  expandedIds,
  highlightedId,
  onToggleId,
}: SourcesSectionProps) {
  const [tab, setTab] = useState<TabKey>("all");

  // A cited record may be hidden by the current tab, so show everything first.
  useEffect(() => {
    if (highlightedId) setTab("all");
  }, [highlightedId]);

  if (recalls.length === 0 && complaints.length === 0 && !recallNotice) {
    return null;
  }

  const tabs: { key: TabKey; label: string; count: number }[] = [
    { key: "all", label: "All Sources", count: recalls.length + complaints.length },
    { key: "recalls", label: "Official Recalls", count: recalls.length },
    { key: "complaints", label: "Owner Reports", count: complaints.length },
  ];

  const showRecalls = tab === "all" || tab === "recalls";
  const showComplaints = tab === "all" || tab === "complaints";

  return (
    <div className="mt-5 border-t border-black/[0.06] pt-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div
          role="tablist"
          aria-label="Filter retrieved NHTSA sources"
          className="inline-flex items-center rounded-full bg-black/[0.045] p-1"
        >
          {tabs.map((t) => {
            const active = tab === t.key;
            return (
              <button
                key={t.key}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => setTab(t.key)}
                className={`apple-focus relative rounded-full px-3.5 py-1.5 text-[13px] font-medium tracking-[0.01em] transition-colors ${
                  active ? "text-[#1d1d1f]" : "text-[#6e6e73] hover:text-[#1d1d1f]"
                }`}
              >
                {active && (
                  <motion.span
                    layoutId={`source-pill-${turnId}`}
                    transition={SPRING_SNAPPY}
                    className="absolute inset-0 rounded-full bg-white shadow-[0_1px_3px_rgba(0,0,0,0.08)]"
                  />
                )}
                <span className="relative z-10 flex items-center gap-1.5">
                  {t.label}
                  <span className="tabular-nums text-[11px] opacity-70">
                    {t.count}
                  </span>
                </span>
              </button>
            );
          })}
        </div>
      </div>

      <AnimatePresence mode="wait">
        <motion.div
          key={tab}
          initial={{ opacity: 0, y: 8, filter: "blur(6px)" }}
          animate={{ opacity: 1, y: 0, filter: "blur(0px)" }}
          exit={{ opacity: 0, y: -4, filter: "blur(5px)" }}
          transition={{ duration: 0.28, ease: EASE_APPLE }}
          className="space-y-4"
        >
          {showRecalls && (
            <section aria-label="Official NHTSA recalls" className="space-y-2">
              <div className="flex items-center gap-1.5 text-[13px] font-semibold tracking-[0.01em] text-[#0a58ca]">
                <ShieldCheck className="h-3.5 w-3.5" aria-hidden="true" />
                Official NHTSA Recalls ({recalls.length})
              </div>
              {recalls.length > 0 ? (
                <div className="space-y-2">
                  {recalls.map((rec, i) => (
                    <SourceCard
                      key={rec.record_id}
                      record={rec}
                      expanded={expandedIds.has(rec.record_id)}
                      highlighted={highlightedId === rec.record_id}
                      onToggle={() => onToggleId(rec.record_id)}
                      delay={Math.min(i * 0.04, 0.2)}
                    />
                  ))}
                </div>
              ) : (
                <div className="flex items-start gap-2 rounded-2xl border border-black/[0.06] bg-[#fbfbfd] px-3.5 py-2.5 text-[12.5px] leading-[1.45] text-[#515154]">
                  <Info
                    className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#6e6e73]"
                    aria-hidden="true"
                  />
                  <span>
                    {recallNotice ||
                      "No recall found in the loaded NHTSA data."}
                  </span>
                </div>
              )}
            </section>
          )}

          {showComplaints && complaints.length > 0 && (
            <section
              aria-label="Unverified owner complaints"
              className="space-y-2"
            >
              <div className="flex items-center gap-1.5 text-[13px] font-semibold tracking-[0.01em] text-[#92400e]">
                <FileText className="h-3.5 w-3.5" aria-hidden="true" />
                Unverified Owner Complaints ({complaints.length})
              </div>
              <div className="space-y-2">
                {complaints.map((comp, i) => (
                  <SourceCard
                    key={comp.record_id}
                    record={comp}
                    expanded={expandedIds.has(comp.record_id)}
                    highlighted={highlightedId === comp.record_id}
                    onToggle={() => onToggleId(comp.record_id)}
                    delay={Math.min(i * 0.035, 0.28)}
                  />
                ))}
              </div>
            </section>
          )}
        </motion.div>
      </AnimatePresence>
    </div>
  );
}
