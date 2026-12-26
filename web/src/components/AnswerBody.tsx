"use client";

import { motion } from "framer-motion";
import type { ReactNode } from "react";
import { EASE_APPLE } from "./MotionPrimitives";

interface AnswerBodyProps {
  text: string;
  recallIds: Set<string>;
  onCitationClick?: (recordId: string) => void;
}

const TOKEN_RE = /(\*\*[^*]+\*\*|\[[A-Za-z0-9,\s-]+\])/g;
const ID_RE = /\b(?:\d{7,9}|\d{2}[A-Z]\d{6})\b/g;

function renderInline(
  line: string,
  recallIds: Set<string>,
  onCitationClick?: (recordId: string) => void
): ReactNode[] {
  const parts = line.split(TOKEN_RE);
  return parts.map((part, idx) => {
    if (part.startsWith("**") && part.endsWith("**")) {
      return (
        <strong key={idx} className="font-semibold text-[#1d1d1f]">
          {part.slice(2, -2)}
        </strong>
      );
    }
    if (part.startsWith("[") && part.endsWith("]")) {
      const inner = part.slice(1, -1).toUpperCase();
      const ids = inner.match(ID_RE) ?? [];
      if (ids.length > 0) {
        return ids.map((rid) => {
          const isRecall = recallIds.has(rid);
          return (
            <motion.button
              key={`${idx}-${rid}`}
              type="button"
              whileHover={{ scale: 1.04 }}
              whileTap={{ scale: 0.95 }}
              onClick={() => onCitationClick?.(rid)}
              title={
                isRecall
                  ? `Jump to Official Recall ${rid}`
                  : `Jump to Owner Report ${rid}`
              }
              className={`apple-focus mx-0.5 inline-flex items-center rounded-full border px-2.5 py-0.5 align-baseline text-[12.5px] font-medium tracking-[0.02em] tabular-nums transition-colors ${
                isRecall
                  ? "border-[#bfdbfe] bg-[#eff6ff] text-[#0a58ca] hover:bg-[#dbeafe]"
                  : "border-[#fde68a] bg-[#fffbeb] text-[#92400e] hover:bg-[#fef3c7]"
              }`}
            >
              {rid}
            </motion.button>
          );
        });
      }
    }
    return <span key={idx}>{part}</span>;
  });
}

export function AnswerBody({
  text,
  recallIds,
  onCitationClick,
}: AnswerBodyProps) {
  const lines = text.split("\n");
  const blocks: { kind: "heading" | "bullet" | "para"; content: string }[] = [];

  for (const raw of lines) {
    const line = raw.trim();
    if (!line) continue;
    if (/^#{1,3}\s+/.test(line)) {
      blocks.push({ kind: "heading", content: line.replace(/^#{1,3}\s+/, "") });
    } else if (/^\*\*[^*]+\*\*:?$/.test(line)) {
      blocks.push({
        kind: "heading",
        content: line.replace(/^\*\*|\*\*:?$/g, ""),
      });
    } else if (/^[-*•]\s+/.test(line)) {
      blocks.push({ kind: "bullet", content: line.replace(/^[-*•]\s+/, "") });
    } else {
      blocks.push({ kind: "para", content: line });
    }
  }

  return (
    <div className="space-y-3 text-[16.5px] leading-[1.64] tracking-[0.012em] text-[#1d1d1f]">
      {blocks.map((block, i) => {
        const delay = Math.min(i * 0.045, 0.5);
        const motionProps = {
          initial: { opacity: 0, y: 10, filter: "blur(7px)" },
          animate: { opacity: 1, y: 0, filter: "blur(0px)" },
          transition: { duration: 0.44, delay, ease: EASE_APPLE },
          style: { willChange: "transform, opacity, filter" as const },
        };

        if (block.kind === "heading") {
          return (
            <motion.h4
              key={i}
              {...motionProps}
              className="pt-2.5 text-[14px] font-semibold tracking-[0.012em] text-[#515154] first:pt-0"
            >
              {block.content}
            </motion.h4>
          );
        }

        if (block.kind === "bullet") {
          return (
            <motion.div
              key={i}
              {...motionProps}
              className="flex items-start gap-2.5 pl-1"
            >
              <span
                className="mt-[9px] h-1.5 w-1.5 shrink-0 rounded-full bg-[#86868b]"
                aria-hidden="true"
              />
              <p className="flex-1 text-[#1d1d1f]">
                {renderInline(block.content, recallIds, onCitationClick)}
              </p>
            </motion.div>
          );
        }

        return (
          <motion.p key={i} {...motionProps} className="text-[#1d1d1f]">
            {renderInline(block.content, recallIds, onCitationClick)}
          </motion.p>
        );
      })}
    </div>
  );
}
