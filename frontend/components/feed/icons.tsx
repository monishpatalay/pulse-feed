type P = { className?: string; filled?: boolean };

export const Heart = ({ className, filled }: P) => (
  <svg viewBox="0 0 24 24" className={className} aria-hidden>
    <path
      d="M12 20.5s-7.5-4.6-9.3-9.4C1.5 7.8 3.6 4.5 7 4.5c2 0 3.5 1.1 5 3 1.5-1.9 3-3 5-3 3.4 0 5.5 3.3 4.3 6.6-1.8 4.8-9.3 9.4-9.3 9.4z"
      fill={filled ? "currentColor" : "none"}
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinejoin="round"
    />
  </svg>
);

export const Spark = ({ className }: P) => (
  <svg
    viewBox="0 0 24 24"
    className={className}
    aria-hidden
    fill="none"
    stroke="currentColor"
    strokeWidth="1.8"
  >
    <circle cx="12" cy="12" r="9" />
    <path d="M12 16.5v-5M12 8v-.5" strokeLinecap="round" />
  </svg>
);

export const ChevronDown = ({ className }: P) => (
  <svg
    viewBox="0 0 24 24"
    className={className}
    aria-hidden
    fill="none"
    stroke="currentColor"
    strokeWidth="2"
  >
    <path d="M6 9.5l6 6 6-6" strokeLinecap="round" strokeLinejoin="round" />
  </svg>
);

export const StatusIcons = () => (
  <svg viewBox="0 0 68 12" className="h-[11px] w-auto" aria-hidden fill="currentColor">
    <rect x="0" y="8" width="3" height="4" rx="0.8" />
    <rect x="4.5" y="6" width="3" height="6" rx="0.8" />
    <rect x="9" y="3.5" width="3" height="8.5" rx="0.8" />
    <rect x="13.5" y="1" width="3" height="11" rx="0.8" />
    <path d="M30 3.2a9.5 9.5 0 0 1 12.8 0l-1.4 1.5a7.4 7.4 0 0 0-10 0zM32.4 5.9a6 6 0 0 1 8 0L39 7.4a3.9 3.9 0 0 0-5.2 0zM36.4 11.4l-1.9-2a2.7 2.7 0 0 1 3.8 0z" />
    <rect
      x="47"
      y="1"
      width="18"
      height="10"
      rx="3"
      fill="none"
      stroke="currentColor"
      strokeWidth="1"
      opacity="0.45"
    />
    <rect x="48.8" y="2.8" width="12.5" height="6.4" rx="1.6" />
    <rect x="66" y="4" width="1.6" height="4" rx="0.8" opacity="0.45" />
  </svg>
);
