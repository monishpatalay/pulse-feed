import type { Metadata } from "next";
import { JetBrains_Mono, Space_Grotesk } from "next/font/google";
import Link from "next/link";
import "./globals.css";

const display = Space_Grotesk({ variable: "--font-display", subsets: ["latin"] });
const mono = JetBrains_Mono({ variable: "--font-mono", subsets: ["latin"] });

export const metadata: Metadata = {
  title: "Pulse Feed — a real-time short-video recommender",
  description:
    "Two-tower retrieval, a ranker and online updates on KuaiRand-Pure: every swipe changes the next card within seconds.",
};

const NAV = [
  { href: "/", label: "Feed" },
  { href: "/dashboard", label: "Live" },
  { href: "/results", label: "Results" },
];

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className={`${display.variable} ${mono.variable} h-full antialiased`}>
      <body className="flex min-h-full flex-col">
        <header className="sticky top-0 z-20 border-b border-ink-3 bg-ink/85 backdrop-blur">
          <nav
            aria-label="Main navigation"
            className="mx-auto flex max-w-6xl items-center gap-3 px-4 py-3 sm:gap-6 sm:px-5"
          >
            <Link
              href="/"
              className="flex items-center gap-2 font-semibold tracking-tight whitespace-nowrap"
            >
              <span aria-hidden className="beat inline-block size-2 rounded-full bg-pulse" />
              Pulse Feed
            </Link>
            <ul className="ml-auto flex gap-0 font-mono text-[11px] uppercase tracking-wider sm:gap-1 sm:text-xs sm:tracking-widest">
              {NAV.map((n) => (
                <li key={n.href}>
                  <Link
                    href={n.href}
                    className="rounded px-2 py-2 whitespace-nowrap text-muted sm:px-3 transition-colors hover:bg-ink-2 hover:text-paper focus-visible:outline-2 focus-visible:outline-pulse"
                  >
                    {n.label}
                  </Link>
                </li>
              ))}
            </ul>
          </nav>
        </header>
        <main className="flex flex-1 flex-col">{children}</main>
      </body>
    </html>
  );
}
