"use client";

import { motion, useSpring, useTransform } from "motion/react";
import { useEffect } from "react";

/** A number that springs to each new value instead of jumping. */
export function AnimatedNumber({ value, digits = 0 }: { value: number; digits?: number }) {
  const mv = useSpring(value, { stiffness: 90, damping: 20 });
  const text = useTransform(mv, (v) => v.toFixed(digits));
  useEffect(() => mv.set(value), [mv, value]);
  return <motion.span>{text}</motion.span>;
}
