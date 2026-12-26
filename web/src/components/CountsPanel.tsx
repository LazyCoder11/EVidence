"use client";

import { motion } from "framer-motion";
import { BarChart3, Info } from "lucide-react";
import type { CountResponse } from "@/lib/types";
import { EASE_APPLE, BlurReveal } from "./MotionPrimitives";

export function CountsPanel({ counts }: { counts: CountResponse }) {
  const maxComplaints = Math.max(
    1,
    ...counts.rows.map((r) => r.complaint_count)
  );

  return (
    <BlurReveal delay={0.1} className="mt-4">
      <div className="overflow-hidden rounded-2xl border border-black/[0.07] bg-[#fbfbfd]">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-black/[0.06] px-4 py-3">
          <div className="flex items-center gap-2">
            <BarChart3 className="h-4 w-4 text-[#0071e3]" aria-hidden="true" />
            <span className="text-[14px] font-semibold text-[#1d1d1f]">
              Counts by Model Year
            </span>
          </div>
          <span className="rounded-full bg-black/[0.045] px-3 py-0.5 text-[12.5px] font-medium text-[#515154]">
            Exact SQL · {counts.make} {counts.model}
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full min-w-[460px] text-left text-[14.5px] tabular-nums">
            <thead>
              <tr className="border-b border-black/[0.05] text-[12.5px] font-medium tracking-[0.015em] text-[#6e6e73]">
                <th className="px-4 py-2.5">Year</th>
                <th className="px-4 py-2.5">Complaints</th>
                <th className="hidden px-4 py-2.5 sm:table-cell">Distribution</th>
                <th className="px-4 py-2.5 text-right">Crashes</th>
                <th className="px-4 py-2.5 text-right">Fires</th>
                <th className="px-4 py-2.5 text-right">Recalls</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-black/[0.045]">
              {counts.rows.map((row, idx) => {
                const pct = (row.complaint_count / maxComplaints) * 100;
                return (
                  <tr
                    key={row.model_year}
                    className="transition-colors hover:bg-black/[0.02]"
                  >
                    <td className="px-4 py-2.5 font-medium text-[#1d1d1f]">
                      {row.model_year}
                    </td>
                    <td className="px-4 py-2.5 font-semibold text-[#1d1d1f]">
                      {row.complaint_count.toLocaleString()}
                    </td>
                    <td className="hidden px-4 py-2.5 sm:table-cell">
                      <div className="h-2 w-36 overflow-hidden rounded-full bg-black/[0.06]">
                        <motion.div
                          initial={{ width: 0 }}
                          animate={{ width: `${pct}%` }}
                          transition={{
                            duration: 0.65,
                            delay: 0.14 + idx * 0.05,
                            ease: EASE_APPLE,
                          }}
                          className="h-full rounded-full bg-[#0071e3]"
                        />
                      </div>
                    </td>
                    <td className="px-4 py-2.5 text-right text-[#515154]">
                      {row.crash_count}
                    </td>
                    <td className="px-4 py-2.5 text-right text-[#515154]">
                      {row.fire_count}
                    </td>
                    <td className="px-4 py-2.5 text-right">
                      <span className="inline-flex rounded-full bg-[#eff6ff] px-2 py-0.5 text-[12px] font-medium text-[#0a58ca]">
                        {row.recall_count}
                      </span>
                    </td>
                  </tr>
                );
              })}
            </tbody>
            <tfoot>
              <tr className="border-t border-black/[0.08] bg-white font-semibold text-[#1d1d1f]">
                <td className="px-4 py-2.5">Total</td>
                <td className="px-4 py-2.5">
                  {counts.total_complaints.toLocaleString()}
                </td>
                <td className="hidden px-4 py-2.5 text-[12px] font-normal text-[#6e6e73] sm:table-cell">
                  distinct owner reports
                </td>
                <td className="px-4 py-2.5 text-right">
                  {counts.total_crashes}
                </td>
                <td className="px-4 py-2.5 text-right">
                  {counts.total_fires}
                </td>
                <td className="px-4 py-2.5 text-right text-[#0a58ca]">
                  {counts.total_distinct_recalls}
                </td>
              </tr>
            </tfoot>
          </table>
        </div>

        <div className="flex items-start gap-2 border-t border-black/[0.05] bg-[#f5f5f7]/70 px-4 py-3 text-[13px] leading-[1.5] text-[#515154]">
          <Info
            className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#6e6e73]"
            aria-hidden="true"
          />
          <span>
            <strong className="font-semibold text-[#1d1d1f]">
              {counts.disclaimer}
            </strong>{" "}
            {counts.scope_note}
          </span>
        </div>
      </div>
    </BlurReveal>
  );
}
