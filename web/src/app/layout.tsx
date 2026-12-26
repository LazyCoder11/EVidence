import type { Metadata } from "next";
import { MotionConfig } from "framer-motion";
import "./globals.css";

export const metadata: Metadata = {
  title: "EVidence — EV recalls and complaints from NHTSA",
  description:
    "Ask questions about US EV defects, owner complaints, and official NHTSA recalls with links to each source record.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body className="antialiased selection:bg-[#0071e3]/15 selection:text-[#1d1d1f]">
        <MotionConfig reducedMotion="user">{children}</MotionConfig>
      </body>
    </html>
  );
}
