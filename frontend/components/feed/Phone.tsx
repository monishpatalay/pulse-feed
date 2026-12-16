"use client";

import { motion } from "motion/react";
import { StatusIcons } from "./icons";

const TITANIUM =
  "linear-gradient(140deg, #f7b083 0%, #d9662b 18%, #a8441a 38%, #f09a63 55%, #c45620 75%, #f5ad80 100%)";

/** An iPhone 17 Pro Max in Cosmic Orange, drawn in CSS. Below lg it becomes the bare screen. */
export function Phone({ children }: { children: React.ReactNode }) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 60, rotateX: 12 }}
      animate={{ opacity: 1, y: 0, rotateX: 0 }}
      transition={{ duration: 1.1, ease: [0.16, 1, 0.3, 1] }}
      style={{ transformPerspective: 1600 }}
      className="relative mx-auto w-full lg:w-auto"
    >
      <div
        aria-hidden
        className="absolute -bottom-6 left-1/2 hidden h-10 w-[80%] -translate-x-1/2 rounded-[50%] bg-[#3b2414]/30 blur-2xl lg:block"
      />
      <div
        className="phone relative lg:p-[4px] lg:shadow-[0_50px_90px_-30px_rgba(60,30,10,0.55),inset_0_0_0_1px_rgba(255,255,255,0.35)]"
        style={{ background: TITANIUM }}
      >
        {/* buttons: action + volume on the left, power + camera control on the right */}
        <span
          aria-hidden
          className="absolute top-[17%] -left-[3px] hidden h-[4.5%] w-[3px] rounded-l bg-[#c25a24] lg:block"
        />
        <span
          aria-hidden
          className="absolute top-[24%] -left-[3px] hidden h-[7%] w-[3px] rounded-l bg-[#c25a24] lg:block"
        />
        <span
          aria-hidden
          className="absolute top-[32.5%] -left-[3px] hidden h-[7%] w-[3px] rounded-l bg-[#c25a24] lg:block"
        />
        <span
          aria-hidden
          className="absolute top-[26%] -right-[3px] hidden h-[10%] w-[3px] rounded-r bg-[#c25a24] lg:block"
        />
        <span
          aria-hidden
          className="absolute top-[58%] -right-[2px] hidden h-[6.5%] w-[2px] rounded-r bg-[#8f3c15] lg:block"
        />

        <div className="phone-screen-wrap h-full w-full bg-black lg:rounded-[13.6%/6.5%] lg:p-[2.3%]">
          <div className="phone-screen relative h-full w-full overflow-hidden bg-black [container-type:inline-size]">
            {children}
            <div className="pointer-events-none absolute inset-x-0 top-0 z-30 hidden h-[6%] items-center justify-between px-[9%] pt-[1%] text-[13px] font-semibold text-white lg:flex">
              <span>9:41</span>
              <span
                aria-hidden
                className="absolute top-[22%] left-1/2 h-[58%] w-[31%] -translate-x-1/2 rounded-full bg-black"
              />
              <StatusIcons />
            </div>
            <span
              aria-hidden
              className="pointer-events-none absolute bottom-[0.8%] left-1/2 z-30 hidden h-[4px] w-[34%] -translate-x-1/2 rounded-full bg-white/80 lg:block"
            />
          </div>
        </div>
      </div>
    </motion.div>
  );
}
