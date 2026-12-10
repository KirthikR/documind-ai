"use client";

import type { ButtonHTMLAttributes, ReactNode, Ref } from "react";

// Shared interactive feel: short, transform/colour-only transitions (reduced-motion is
// handled globally in globals.css) and a visible ice-blue focus ring on every surface.
const INTERACTIVE =
  "transition-[background-color,color,box-shadow,transform] duration-150 ease-glass active:scale-[.98] disabled:active:scale-100 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ice-600";

type Variant = "primary" | "secondary" | "ghost" | "danger";
type Size = "sm" | "md";

const VARIANT: Record<Variant, string> = {
  primary: "bg-ice-600 text-white shadow-e1 hover:bg-ice-700 disabled:bg-ice-200 disabled:text-ice-700/70 disabled:shadow-none",
  secondary:
    "border border-line bg-white/80 text-ink-700 shadow-e1 hover:bg-ice-50 hover:text-ink-900 disabled:bg-white/60 disabled:text-ink-500/60 disabled:shadow-none",
  ghost: "text-ink-500 hover:bg-ink-900/5 hover:text-ink-900 disabled:text-ink-500/50 disabled:hover:bg-transparent",
  danger: "bg-rose-600 text-white shadow-e1 hover:bg-rose-700 disabled:bg-rose-300 disabled:shadow-none",
};
const SIZE: Record<Size, string> = {
  sm: "h-8 gap-1.5 rounded-control px-3 text-footnote",
  md: "h-10 gap-2 rounded-control px-4 text-body",
};

export function Button({
  variant = "secondary",
  size = "md",
  className = "",
  ...rest
}: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: Variant; size?: Size; ref?: Ref<HTMLButtonElement> }) {
  return (
    <button
      type="button"
      className={`inline-flex shrink-0 items-center justify-center font-medium disabled:cursor-not-allowed ${INTERACTIVE} ${VARIANT[variant]} ${SIZE[size]} ${className}`}
      {...rest}
    />
  );
}

type IconButtonVariant = "ghost" | "secondary" | "danger";
const ICON_VARIANT: Record<IconButtonVariant, string> = {
  ghost: "text-ink-500 hover:bg-ink-900/5 hover:text-ink-900",
  secondary: "border border-line bg-white/80 text-ink-700 shadow-e1 hover:bg-ice-50 hover:text-ink-900",
  danger: "text-ink-500 hover:bg-rose-50 hover:text-rose-700",
};
const ICON_SIZE: Record<Size, string> = {
  sm: "size-8",
  md: "size-9",
};

/** Icon-only button. `label` is required and becomes the accessible name. Touch (coarse
 *  pointer) devices get a 44px target. */
export function IconButton({
  label,
  variant = "ghost",
  size = "sm",
  className = "",
  children,
  ...rest
}: Omit<ButtonHTMLAttributes<HTMLButtonElement>, "aria-label"> & {
  label: string;
  variant?: IconButtonVariant;
  size?: Size;
  children: ReactNode;
  ref?: Ref<HTMLButtonElement>; // React 19: ref is a regular prop
}) {
  return (
    <button
      type="button"
      aria-label={label}
      className={`inline-flex shrink-0 items-center justify-center rounded-control pointer-coarse:size-11 disabled:cursor-not-allowed disabled:opacity-50 ${INTERACTIVE} ${ICON_VARIANT[variant]} ${ICON_SIZE[size]} ${className}`}
      {...rest}
    >
      {children}
    </button>
  );
}

type Tone = "neutral" | "success" | "warning" | "danger" | "info";
const TONE: Record<Tone, string> = {
  neutral: "bg-ink-900/5 text-ink-700 ring-ink-900/10",
  success: "bg-mint-50 text-mint-700 ring-mint-700/15",
  warning: "bg-champ-50 text-champ-700 ring-champ-700/15",
  danger: "bg-rose-50 text-rose-700 ring-rose-700/15",
  info: "bg-ice-50 text-ice-700 ring-ice-700/15",
};

/** Status pill. Text is always present, so tone is never the only signal. */
export function Pill({ tone = "neutral", children }: { tone?: Tone; children: ReactNode }) {
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-caption font-medium tabular-nums ring-1 ring-inset ${TONE[tone]}`}
    >
      {children}
    </span>
  );
}

/** Kept for existing imports; identical to Pill. */
export function Badge({ tone = "neutral", children }: { tone?: Tone; children: ReactNode }) {
  return <Pill tone={tone}>{children}</Pill>;
}

export function Spinner({ className = "" }: { className?: string }) {
  return (
    <span
      aria-hidden="true"
      className={`inline-block size-4 animate-spin rounded-full border-2 border-current border-r-transparent ${className}`}
    />
  );
}
