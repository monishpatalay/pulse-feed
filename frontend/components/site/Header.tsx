"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { motion } from "motion/react";

const NAV = [
  { href: "/", n: "01", label: "Feed" },
  { href: "/dashboard", n: "02", label: "System" },
  { href: "/results", n: "03", label: "Results" },
];

export function Header() {
  const path = usePathname();
  return (
    <header className="relative z-40 h-[var(--header-h)] border-b border-rule">
      <nav
        aria-label="Main navigation"
        className="mx-auto flex h-full max-w-[1440px] items-center px-5 lg:px-10"
      >
        <Link href="/" className="group flex items-baseline gap-1.5" aria-label="Pulse Feed, home">
          <span className="serif text-[28px] leading-none italic">Pulse</span>
          <span className="eyebrow hidden transition-colors group-hover:text-ink sm:inline">
            feed · kuairand
          </span>
        </Link>
        <ul className="ml-auto flex items-center gap-1 sm:gap-2">
          {NAV.map((item) => {
            const active = item.href === "/" ? path === "/" : path.startsWith(item.href);
            return (
              <li key={item.href} className="relative">
                <Link
                  href={item.href}
                  aria-current={active ? "page" : undefined}
                  className="relative flex items-baseline gap-1.5 rounded-full px-3 py-1.5 text-sm transition-colors hover:text-accent focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
                >
                  {active && (
                    <motion.span
                      layoutId="nav-pill"
                      className="absolute inset-0 -z-10 rounded-full bg-ink"
                      transition={{ type: "spring", stiffness: 380, damping: 32 }}
                    />
                  )}
                  <span
                    className={`hidden font-mono text-[10px] min-[360px]:inline ${active ? "text-paper/60" : "text-muted"}`}
                  >
                    {item.n}
                  </span>
                  <span className={active ? "text-paper" : ""}>{item.label}</span>
                </Link>
              </li>
            );
          })}
        </ul>
      </nav>
    </header>
  );
}
