/** The shape of a Poster while the first ranking loads: caption, play bar and a passing sheen. */
export function Skeleton({ message }: { message: string }) {
  return (
    <div data-testid="skeleton" className="absolute inset-0 overflow-hidden bg-[#1b1916]">
      <div
        aria-hidden
        className="shimmer absolute inset-0 bg-gradient-to-b from-transparent via-white/10 to-transparent"
      />
      <p
        aria-live="polite"
        className="absolute inset-x-[14%] top-[28%] text-center text-sm text-balance text-white/70"
      >
        {message}
      </p>
      {/* Same box as the Poster's caption, so the real one lands where its placeholder was. */}
      <div aria-hidden className="absolute right-[22%] bottom-[7%] left-[6%]">
        <div className="mb-4 h-[clamp(2.5rem,15cqw,4.5rem)] w-4/5 rounded-2xl bg-white/15" />
        <div className="h-3 w-1/2 rounded-full bg-white/15" />
        <div className="mt-2.5 h-3 w-2/3 rounded-full bg-white/10" />
        <div className="mt-2.5 h-2.5 w-3/5 rounded-full bg-white/10" />
      </div>
      <div
        aria-hidden
        className="absolute right-[5%] bottom-[3.2%] left-[5%] h-[3px] rounded-full bg-white/20"
      />
    </div>
  );
}
