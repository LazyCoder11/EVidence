import type { Metadata } from "next";
import localFont from "next/font/local";
import { MotionConfig } from "framer-motion";
import "./globals.css";

const sfPro = localFont({
  src: "../../public/fonts/SF-Pro-Display-Regular.otf",
  variable: "--font-sf-pro",
  display: "swap",
  weight: "400",
});

export const metadata: Metadata = {
  title: "EVidence — Trusted NHTSA Insights",
  description:
    "Ask questions about US EV defects, owner complaints, and official NHTSA recalls with verified citations.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" className={sfPro.variable}>
      <body className="antialiased selection:bg-[#0071e3]/15 selection:text-[#1d1d1f]">
        <MotionConfig reducedMotion="user">{children}</MotionConfig>
      </body>
    </html>
  );
}
