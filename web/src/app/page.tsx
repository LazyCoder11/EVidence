"use client";

import { AnimatePresence, motion } from "framer-motion";
import {
  AlertCircle,
  HelpCircle,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { AnswerBody } from "@/components/AnswerBody";
import { Composer } from "@/components/Composer";
import { CountsPanel } from "@/components/CountsPanel";
import { EmptyState } from "@/components/EmptyState";
import {
  AppleSpinner,
  BlurReveal,
  EASE_APPLE,
  SPRING_FLUID,
} from "@/components/MotionPrimitives";
import { SourcesSection } from "@/components/SourcesSection";
import { askQuestion, fetchVehicles, formatSyncDate } from "@/lib/api";
import type { ChatTurn, VehicleInfo } from "@/lib/types";

export default function HomePage() {
  const [vehicles, setVehicles] = useState<VehicleInfo[]>([]);
  const [globalSyncDate, setGlobalSyncDate] = useState<string | null>(null);
  const [apiOffline, setApiOffline] = useState(false);

  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [input, setInput] = useState("");
  const [selectedVehicleKey, setSelectedVehicleKey] = useState("");
  const [selectedYear, setSelectedYear] = useState("");

  const [expandedByTurn, setExpandedByTurn] = useState<
    Record<string, Set<string>>
  >({});
  const [highlighted, setHighlighted] = useState<{
    turnId: string;
    recordId: string;
  } | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const bottomRef = useRef<HTMLDivElement>(null);

  const isLoading = turns.some((t) => t.loading);

  useEffect(() => {
    let cancelled = false;
    fetchVehicles()
      .then((data) => {
        if (cancelled) return;
        setVehicles(data.vehicles);
        setGlobalSyncDate(data.last_synced_at);
        setApiOffline(false);
      })
      .catch(() => {
        if (!cancelled) setApiOffline(true);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [turns.length, isLoading]);

  const submitQuestion = useCallback(
    async (rawQuestion?: string, ignoreFilters = false) => {
      const q = (rawQuestion ?? input).trim();
      if (!q || isLoading) return;

      const useOverride = !ignoreFilters;
      const [make, model] =
        useOverride && selectedVehicleKey
          ? selectedVehicleKey.split("::")
          : [undefined, undefined];
      const modelYear =
        useOverride && selectedYear ? Number(selectedYear) : undefined;
      const vehicleLabel =
        make && model
          ? `${modelYear ? `${modelYear} ` : ""}${make} ${model}`
          : null;

      if (ignoreFilters && (selectedVehicleKey || selectedYear)) {
        setSelectedVehicleKey("");
        setSelectedYear("");
      }

      const turnId = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
      const newTurn: ChatTurn = {
        id: turnId,
        question: q,
        vehicleLabel,
        response: null,
        error: null,
        loading: true,
        createdAt: Date.now(),
      };

      setTurns((prev) => [...prev, newTurn]);
      if (!rawQuestion) setInput("");

      const controller = new AbortController();
      abortRef.current = controller;

      try {
        const response = await askQuestion(
          {
            question: q,
            make: make ?? null,
            model: model ?? null,
            model_year: modelYear ?? null,
          },
          controller.signal
        );
        setTurns((prev) =>
          prev.map((t) =>
            t.id === turnId ? { ...t, response, loading: false } : t
          )
        );
        if (response.last_synced_at && !globalSyncDate) {
          setGlobalSyncDate(response.last_synced_at);
        }
        setApiOffline(false);
      } catch (err) {
        const message =
          err instanceof DOMException && err.name === "AbortError"
            ? "Request cancelled."
            : err instanceof Error
              ? err.message
              : "Something went wrong while contacting the API.";
        setTurns((prev) =>
          prev.map((t) =>
            t.id === turnId ? { ...t, error: message, loading: false } : t
          )
        );
      } finally {
        abortRef.current = null;
      }
    },
    [input, isLoading, selectedVehicleKey, selectedYear, globalSyncDate]
  );

  const handleCancel = useCallback(() => {
    abortRef.current?.abort();
  }, []);

  const toggleSource = useCallback((turnId: string, recordId: string) => {
    setExpandedByTurn((prev) => {
      const next = new Set(prev[turnId] ?? []);
      if (next.has(recordId)) next.delete(recordId);
      else next.add(recordId);
      return { ...prev, [turnId]: next };
    });
  }, []);

  const jumpToCitation = useCallback((turnId: string, recordId: string) => {
    setExpandedByTurn((prev) => {
      const next = new Set(prev[turnId] ?? []);
      next.add(recordId);
      return { ...prev, [turnId]: next };
    });
    setHighlighted({ turnId, recordId });
    window.setTimeout(() => {
      setHighlighted((cur) =>
        cur?.turnId === turnId && cur?.recordId === recordId ? null : cur
      );
    }, 2600);
  }, []);

  return (
    <div className="apple-canvas-glow relative flex min-h-screen flex-col">
      {/* Minimal, quiet top bar */}
      <header className="apple-glass-chrome sticky top-0 z-30">
        <div className="mx-auto flex h-14 max-w-[920px] items-center justify-between gap-4 px-5 sm:px-6">
          <button
            type="button"
            onClick={() => {
              handleCancel();
              setTurns([]);
              setExpandedByTurn({});
            }}
            className="apple-focus text-[17px] font-semibold tracking-[-0.012em] text-[#1d1d1f]"
          >
            EVidence
          </button>

          <div className="flex items-center gap-4">
            {apiOffline ? (
              <span className="inline-flex items-center gap-1.5 text-[13px] font-medium text-[#b91c1c]">
                <AlertCircle className="h-3.5 w-3.5" aria-hidden="true" />
                API offline
              </span>
            ) : !globalSyncDate ? (
              <span className="inline-flex items-center gap-1.5 text-[13px] text-[#6e6e73]">
                <AppleSpinner className="h-3.5 w-3.5 text-[#0071e3]" />
                Connecting…
              </span>
            ) : (
              <span className="text-[13px] text-[#6e6e73] tabular-nums">
                Updated {formatSyncDate(globalSyncDate)}
              </span>
            )}

            <AnimatePresence>
              {turns.length > 0 && (
                <motion.button
                  key="reset"
                  type="button"
                  initial={{ opacity: 0, scale: 0.94 }}
                  animate={{ opacity: 1, scale: 1 }}
                  exit={{ opacity: 0, scale: 0.94 }}
                  whileTap={{ scale: 0.95 }}
                  transition={SPRING_FLUID}
                  onClick={() => {
                    handleCancel();
                    setTurns([]);
                    setExpandedByTurn({});
                  }}
                  className="apple-focus inline-flex items-center gap-1.5 rounded-full border border-black/[0.08] bg-white px-3 py-1 text-[13px] font-medium text-[#1d1d1f] transition-colors hover:bg-[#f5f5f7]"
                >
                  <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                  New Chat
                </motion.button>
              )}
            </AnimatePresence>
          </div>
        </div>
      </header>

      {/* Main scrolling conversation area */}
      <main className="mx-auto w-full max-w-[820px] flex-1 px-4 pb-44 pt-4 sm:px-6">
        <AnimatePresence mode="wait">
          {turns.length === 0 ? (
            <motion.div
              key="empty"
              initial={{ opacity: 0, y: 12, filter: "blur(10px)" }}
              animate={{ opacity: 1, y: 0, filter: "blur(0px)" }}
              exit={{ opacity: 0, y: -12, filter: "blur(8px)", scale: 0.985 }}
              transition={{ duration: 0.36, ease: EASE_APPLE }}
            >
              <EmptyState
                vehicles={vehicles}
                onPickPrompt={(q) => submitQuestion(q, true)}
              />
            </motion.div>
          ) : (
            <motion.div
              key="chat"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              className="space-y-8 pt-2"
            >
              {turns.map((turn) => {
                const resp = turn.response;
                const recallIds = new Set(
                  resp?.recalls.map((r) => r.record_id) ?? []
                );
                const expandedSet = expandedByTurn[turn.id] ?? new Set<string>();

                return (
                  <div key={turn.id} className="space-y-3.5">
                    {/* User question bubble */}
                    <div className="flex flex-col items-end gap-1">
                      {turn.vehicleLabel && (
                        <span className="px-2 text-[11px] font-medium text-[#6e6e73]">
                          Filter: {turn.vehicleLabel}
                        </span>
                      )}
                      <motion.div
                        initial={{
                          opacity: 0,
                          y: 14,
                          scale: 0.96,
                          filter: "blur(8px)",
                        }}
                        animate={{
                          opacity: 1,
                          y: 0,
                          scale: 1,
                          filter: "blur(0px)",
                        }}
                        transition={{ duration: 0.4, ease: EASE_APPLE }}
                        className="max-w-[85%] rounded-[22px] rounded-br-[8px] bg-[#0071e3] px-4.5 py-3 text-[16px] leading-[1.5] tracking-[0.01em] text-white shadow-[0_4px_16px_-6px_rgba(0,113,227,0.45)]"
                      >
                        {turn.question}
                      </motion.div>
                    </div>

                    {/* Assistant answer / loading / error */}
                    <AnimatePresence mode="wait">
                      {turn.loading && (
                        <motion.div
                          key="loading-card"
                          initial={{
                            opacity: 0,
                            y: 14,
                            filter: "blur(10px)",
                            scale: 0.985,
                          }}
                          animate={{
                            opacity: 1,
                            y: 0,
                            filter: "blur(0px)",
                            scale: 1,
                          }}
                          exit={{
                            opacity: 0,
                            y: -6,
                            filter: "blur(8px)",
                            scale: 0.99,
                          }}
                          transition={{ duration: 0.34, ease: EASE_APPLE }}
                          className="apple-card rounded-[24px] p-5"
                        >
                          <div className="mb-4 flex items-center gap-2 text-[13px] font-medium text-[#515154]">
                            <AppleSpinner className="h-3.5 w-3.5 text-[#0071e3]" />
                            <span>
                              Searching NHTSA records &amp; checking sources…
                            </span>
                          </div>
                          <div className="space-y-2.5">
                            <div className="apple-shimmer h-3.5 w-11/12 rounded-full" />
                            <div className="apple-shimmer h-3.5 w-4/5 rounded-full" />
                            <div className="apple-shimmer h-3.5 w-3/5 rounded-full" />
                          </div>
                        </motion.div>
                      )}

                      {!turn.loading && turn.error && (
                        <motion.div
                          key="error-card"
                          initial={{ opacity: 0, y: 12, filter: "blur(8px)" }}
                          animate={{ opacity: 1, y: 0, filter: "blur(0px)" }}
                          transition={{ duration: 0.38, ease: EASE_APPLE }}
                          className="flex items-start gap-2.5 rounded-[22px] border border-[#fecaca] bg-[#fef2f2] px-4 py-3.5 text-[14px] text-[#b91c1c]"
                        >
                          <AlertCircle
                            className="mt-0.5 h-4 w-4 shrink-0"
                            aria-hidden="true"
                          />
                          <div>
                            <p className="font-semibold">
                              EVidence couldn't answer
                            </p>
                            <p className="mt-0.5 text-[13px] opacity-90">
                              {turn.error}
                            </p>
                          </div>
                        </motion.div>
                      )}

                      {!turn.loading && resp && (
                        <BlurReveal
                          key="answer-card"
                          blur={12}
                          y={16}
                          className="apple-card rounded-[26px] p-5 sm:p-6"
                        >
                          {/* Status / verification header */}
                          <div className="mb-3.5 flex flex-wrap items-center justify-between gap-2">
                            <div className="flex flex-wrap items-center gap-2">
                              {resp.status === "answered" && (
                                <span className="inline-flex items-center gap-1.5 rounded-full border border-[#bbf7d0] bg-[#f0fdf4] px-3 py-1 text-[12.5px] font-medium text-[#166534]">
                                  <ShieldCheck
                                    className="h-3.5 w-3.5"
                                    aria-hidden="true"
                                  />
                                  {resp.intent === "count"
                                    ? "Counted from NHTSA Records"
                                    : resp.cited_ids.length > 0
                                      ? `${resp.cited_ids.length} Source${resp.cited_ids.length === 1 ? "" : "s"} Cited`
                                      : "Answered"}
                                </span>
                              )}
                              {resp.status === "needs_vehicle" && (
                                <span className="inline-flex items-center gap-1.5 rounded-full border border-[#fde68a] bg-[#fffbeb] px-3 py-1 text-[12.5px] font-medium text-[#92400e]">
                                  <HelpCircle
                                    className="h-3.5 w-3.5"
                                    aria-hidden="true"
                                  />
                                  Vehicle Needed
                                </span>
                              )}
                              {resp.status === "no_evidence" && (
                                <span className="inline-flex items-center gap-1.5 rounded-full border border-black/[0.08] bg-[#f5f5f7] px-3 py-1 text-[12.5px] font-medium text-[#515154]">
                                  <Sparkles
                                    className="h-3.5 w-3.5"
                                    aria-hidden="true"
                                  />
                                  No Matching Records
                                </span>
                              )}
                              {resp.status === "rejected" && (
                                <span className="inline-flex items-center gap-1.5 rounded-full border border-[#fecaca] bg-[#fef2f2] px-3 py-1 text-[12.5px] font-medium text-[#b91c1c]">
                                  <ShieldAlert
                                    className="h-3.5 w-3.5"
                                    aria-hidden="true"
                                  />
                                  Answer Not Shown
                                </span>
                              )}

                              {resp.extracted_query.make &&
                                resp.extracted_query.model && (
                                  <span className="rounded-full bg-[#f5f5f7] px-3 py-1 text-[12.5px] font-medium text-[#515154] tabular-nums">
                                    {resp.extracted_query.model_year
                                      ? `${resp.extracted_query.model_year} `
                                      : ""}
                                    {resp.extracted_query.make}{" "}
                                    {resp.extracted_query.model}
                                  </span>
                                )}
                            </div>

                            {resp.last_synced_at && (
                              <span className="text-[12.5px] text-[#6e6e73] tabular-nums">
                                Updated {formatSyncDate(resp.last_synced_at)}
                              </span>
                            )}
                          </div>

                          {/* Answer text with staggered motion-blur reveal */}
                          <AnswerBody
                            text={resp.answer}
                            recallIds={recallIds}
                            onCitationClick={(rid) =>
                              jumpToCitation(turn.id, rid)
                            }
                          />

                          {/* Rejection audit warnings */}
                          {resp.warnings.length > 0 && (
                            <div
                              className={`mt-3 rounded-xl border px-3.5 py-2 text-[12.5px] ${
                                resp.status === "rejected"
                                  ? "border-[#fecaca]/80 bg-[#fef2f2] text-[#b91c1c]"
                                  : "border-black/[0.06] bg-[#fbfbfd] text-[#515154]"
                              }`}
                            >
                              {resp.warnings.join(" · ")}
                            </div>
                          )}

                          {/* Exact SQL count table */}
                          {resp.counts && <CountsPanel counts={resp.counts} />}

                          {/* Strictly separated Official Recalls & Owner Complaints */}
                          <SourcesSection
                            turnId={turn.id}
                            recalls={resp.recalls}
                            complaints={resp.complaints}
                            recallNotice={resp.recall_notice}
                            expandedIds={expandedSet}
                            highlightedId={
                              highlighted?.turnId === turn.id
                                ? highlighted.recordId
                                : null
                            }
                            onToggleId={(rid) => toggleSource(turn.id, rid)}
                          />
                        </BlurReveal>
                      )}
                    </AnimatePresence>
                  </div>
                );
              })}
            </motion.div>
          )}
        </AnimatePresence>
        <div ref={bottomRef} />
      </main>

      {/* Floating frosted-glass bottom composer */}
      <Composer
        value={input}
        onChange={setInput}
        onSubmit={() => submitQuestion()}
        onCancel={handleCancel}
        loading={isLoading}
        vehicles={vehicles}
        selectedVehicleKey={selectedVehicleKey}
        selectedYear={selectedYear}
        onVehicleChange={setSelectedVehicleKey}
        onYearChange={setSelectedYear}
      />
    </div>
  );
}
