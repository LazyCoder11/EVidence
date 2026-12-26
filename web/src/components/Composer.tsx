"use client";

import { AnimatePresence, motion } from "framer-motion";
import { ArrowUp, Car, Square } from "lucide-react";
import { useEffect, useRef } from "react";
import type { VehicleInfo } from "@/lib/types";
import { AppleSpinner, SPRING_SNAPPY } from "./MotionPrimitives";

interface ComposerProps {
  value: string;
  onChange: (value: string) => void;
  onSubmit: () => void;
  onCancel: () => void;
  loading: boolean;
  vehicles: VehicleInfo[];
  selectedVehicleKey: string;
  selectedYear: string;
  onVehicleChange: (key: string) => void;
  onYearChange: (year: string) => void;
}

export function Composer({
  value,
  onChange,
  onSubmit,
  onCancel,
  loading,
  vehicles,
  selectedVehicleKey,
  selectedYear,
  onVehicleChange,
  onYearChange,
}: ComposerProps) {
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 148)}px`;
  }, [value]);

  const activeVehicle = vehicles.find(
    (v) => `${v.make}::${v.model}` === selectedVehicleKey
  );
  const canSend = value.trim().length > 0 && !loading;

  return (
    <div className="pointer-events-none fixed inset-x-0 bottom-0 z-30 bg-gradient-to-t from-[#f5f5f7] via-[#f5f5f7]/85 to-transparent px-4 pb-5 pt-8 sm:px-6">
      <form
        onSubmit={(e) => {
          e.preventDefault();
          if (loading) {
            onCancel();
            return;
          }
          if (canSend) onSubmit();
        }}
        className="apple-glass pointer-events-auto mx-auto max-w-[760px] rounded-[26px] p-2.5 pl-4 transition-shadow focus-within:shadow-[0_1px_0_rgba(255,255,255,0.95)_inset,0_16px_48px_-14px_rgba(0,113,227,0.18),0_2px_8px_rgba(0,0,0,0.06)]"
      >
        {/* Optional vehicle override bar */}
        <div className="mb-1.5 flex flex-wrap items-center gap-1.5">
          <span className="inline-flex items-center gap-1 text-[12.5px] font-medium text-[#6e6e73]">
            <Car className="h-3.5 w-3.5" aria-hidden="true" />
            Filter:
          </span>

          <select
            aria-label="Vehicle model filter"
            value={selectedVehicleKey}
            onChange={(e) => {
              onVehicleChange(e.target.value);
              onYearChange("");
            }}
            className="apple-focus cursor-pointer rounded-full border border-black/[0.08] bg-white px-3 py-1 text-[13px] font-medium tracking-[0.01em] text-[#1d1d1f] transition-colors hover:bg-[#f5f5f7]"
          >
            <option value="">Auto-detect from question</option>
            {vehicles.map((v) => (
              <option key={`${v.make}::${v.model}`} value={`${v.make}::${v.model}`}>
                {v.make} {v.model}
              </option>
            ))}
          </select>

          <AnimatePresence>
            {activeVehicle && (
              <motion.select
                key="year-select"
                aria-label="Model year filter"
                initial={{ opacity: 0, scale: 0.92, filter: "blur(4px)" }}
                animate={{ opacity: 1, scale: 1, filter: "blur(0px)" }}
                exit={{ opacity: 0, scale: 0.92, filter: "blur(4px)" }}
                transition={SPRING_SNAPPY}
                value={selectedYear}
                onChange={(e) => onYearChange(e.target.value)}
                className="apple-focus cursor-pointer rounded-full border border-black/[0.08] bg-white px-3 py-1 text-[13px] font-medium tracking-[0.01em] text-[#1d1d1f] tabular-nums transition-colors hover:bg-[#f5f5f7]"
              >
                <option value="">All years</option>
                {activeVehicle.years.map((yr) => (
                  <option key={yr} value={String(yr)}>
                    {yr}
                  </option>
                ))}
              </motion.select>
            )}
          </AnimatePresence>
        </div>

        <div className="flex items-end gap-2">
          <textarea
            ref={textareaRef}
            rows={1}
            value={value}
            onChange={(e) => onChange(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                if (canSend) onSubmit();
              }
            }}
            placeholder="Ask about an EV defect, recall, or count by year…"
            aria-label="Ask a question about NHTSA EV complaints and recalls"
            className="max-h-[148px] min-h-[40px] flex-1 resize-none bg-transparent py-1.5 text-[16px] leading-[1.5] tracking-[0.012em] text-[#1d1d1f] placeholder:text-[#86868b] focus:outline-none"
          />

          {/* Morphing Send ↔ Checking pill button */}
          <motion.button
            layout
            type="submit"
            disabled={!loading && !canSend}
            whileTap={{ scale: 0.94 }}
            transition={SPRING_SNAPPY}
            aria-label={loading ? "Cancel request" : "Send question"}
            className={`apple-focus relative inline-flex h-[38px] shrink-0 items-center justify-center overflow-hidden rounded-full text-[13px] font-medium transition-colors ${
              loading
                ? "bg-[#1d1d1f] px-3.5 text-white hover:bg-[#3a3a3c]"
                : canSend
                  ? "w-[38px] bg-[#0071e3] text-white shadow-[0_2px_10px_rgba(0,113,227,0.32)] hover:bg-[#0077ed]"
                  : "w-[38px] cursor-not-allowed bg-black/[0.08] text-[#86868b]"
            }`}
          >
            <AnimatePresence mode="wait" initial={false}>
              {loading ? (
                <motion.span
                  key="loading"
                  initial={{ opacity: 0, filter: "blur(4px)", scale: 0.9 }}
                  animate={{ opacity: 1, filter: "blur(0px)", scale: 1 }}
                  exit={{ opacity: 0, filter: "blur(4px)", scale: 0.9 }}
                  transition={{ duration: 0.18 }}
                  className="flex items-center gap-2 whitespace-nowrap"
                >
                  <AppleSpinner className="h-3.5 w-3.5" />
                  <span>Checking</span>
                  <Square className="h-2.5 w-2.5 fill-current opacity-80" />
                </motion.span>
              ) : (
                <motion.span
                  key="send"
                  initial={{ opacity: 0, scale: 0.7, rotate: -15 }}
                  animate={{ opacity: 1, scale: 1, rotate: 0 }}
                  exit={{ opacity: 0, scale: 0.7, rotate: 15 }}
                  transition={{ duration: 0.18 }}
                  className="flex items-center justify-center"
                >
                  <ArrowUp className="h-[18px] w-[18px] stroke-[2.2]" />
                </motion.span>
              )}
            </AnimatePresence>
          </motion.button>
        </div>
      </form>
      <p className="mt-2 text-center text-[12.5px] tracking-[0.01em] text-[#6e6e73]">
        US NHTSA data only · Owner reports are unverified · Counts are not failure rates
      </p>
    </div>
  );
}
