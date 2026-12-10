"use client";

import type { ElementType, HTMLAttributes, ReactNode } from "react";

// Layout primitives built on the Phase 0 materials (globals.css). The material recipe lives
// in CSS (`glass-*`, `surface-card`) so reduced-transparency, missing backdrop-filter and
// forced-colors fallbacks apply everywhere automatically.

type SurfaceVariant = "chrome" | "panel" | "elevated" | "card";
const SURFACE: Record<SurfaceVariant, string> = {
  chrome: "glass-chrome",
  panel: "glass-panel rounded-panel",
  elevated: "glass-elevated rounded-panel",
  card: "surface-card rounded-card",
};

/** A material surface. Use `card` (opaque) behind body text; blurred variants only where
 *  content moves underneath (chrome) or for overlays (elevated). */
export function Surface({
  as: Tag = "div",
  variant = "card",
  className = "",
  children,
  ...rest
}: HTMLAttributes<HTMLElement> & { as?: ElementType; variant?: SurfaceVariant; children?: ReactNode }) {
  return (
    <Tag className={`${SURFACE[variant]} ${className}`} {...rest}>
      {children}
    </Tag>
  );
}

/** Consistent panel header: an <h2> title (optionally id'd for aria-labelledby), a subtitle
 *  and right-aligned actions. */
export function PanelHeader({
  id,
  title,
  subtitle,
  actions,
  className = "",
}: {
  id?: string;
  title: ReactNode;
  subtitle?: ReactNode;
  actions?: ReactNode;
  className?: string;
}) {
  return (
    // Wraps the actions onto a second line when the title and actions don't fit (e.g. 375px).
    <header className={`flex flex-wrap items-center justify-between gap-x-3 gap-y-2 border-b border-line px-5 py-3.5 ${className}`}>
      <div className="min-w-0 flex-1 basis-40">
        <h2 id={id} className="text-footnote font-semibold text-ink-900">
          {title}
        </h2>
        {subtitle && <div className="truncate text-caption text-ink-500">{subtitle}</div>}
      </div>
      {actions && <div className="ml-auto flex shrink-0 items-center gap-2">{actions}</div>}
    </header>
  );
}

type NoticeTone = "neutral" | "info" | "success" | "warning" | "danger";
const NOTICE: Record<NoticeTone, string> = {
  neutral: "bg-white text-ink-700 ring-line",
  info: "bg-ice-50 text-ice-700 ring-ice-700/15",
  success: "bg-mint-50 text-mint-700 ring-mint-700/15",
  warning: "bg-champ-50 text-champ-700 ring-champ-700/15",
  danger: "bg-rose-50 text-rose-700 ring-rose-700/15",
};

/** A status message card (icon + title + body). Opaque, so text contrast doesn't depend on
 *  what's behind it. Pass `role` only where the caller needs one (e.g. "alert"). */
export function Notice({
  icon,
  title,
  tone = "neutral",
  role,
  children,
}: {
  icon?: ReactNode;
  title: ReactNode;
  tone?: NoticeTone;
  role?: string;
  children?: ReactNode;
}) {
  return (
    <div role={role} className={`rounded-card p-4 text-footnote ring-1 shadow-e1 ${NOTICE[tone]}`}>
      <div className="flex items-center gap-2 font-medium">
        {icon}
        {title}
      </div>
      {children && <div className="mt-1.5 leading-6 opacity-90">{children}</div>}
    </div>
  );
}

/** Centred empty or error state with one optional action. */
export function EmptyState({
  icon,
  title,
  description,
  action,
  className = "",
}: {
  icon?: ReactNode;
  title: ReactNode;
  description?: ReactNode;
  action?: ReactNode;
  className?: string;
}) {
  return (
    <div className={`flex flex-col items-center gap-3 px-6 py-10 text-center ${className}`}>
      {icon && (
        <span className="flex size-12 items-center justify-center rounded-card bg-ice-50 text-ice-700 ring-1 ring-ice-700/10">
          {icon}
        </span>
      )}
      <h3 className="text-headline font-semibold text-ink-900">{title}</h3>
      {description && <p className="max-w-sm text-footnote leading-6 text-ink-500">{description}</p>}
      {action}
    </div>
  );
}
