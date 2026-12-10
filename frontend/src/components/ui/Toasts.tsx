"use client";

import { createContext, useCallback, useContext, useMemo, useRef, useState } from "react";

import { AlertIcon, CheckIcon, CloseIcon } from "./Icons";
import { IconButton } from "./primitives";

type Toast = { id: number; tone: "success" | "error" | "info"; title: string; detail?: string };
type Notify = (toast: Omit<Toast, "id">) => void;

const ToastContext = createContext<Notify>(() => {});

export function useToast(): Notify {
  return useContext(ToastContext);
}

export function ToastProvider({ children }: { children: React.ReactNode }) {
  const [toasts, setToasts] = useState<Toast[]>([]);
  const counter = useRef(0);

  const dismiss = useCallback((id: number) => setToasts((t) => t.filter((x) => x.id !== id)), []);
  const notify = useCallback<Notify>(
    (toast) => {
      const id = ++counter.current;
      setToasts((t) => [...t.slice(-3), { ...toast, id }]);
      setTimeout(() => dismiss(id), toast.tone === "error" ? 8000 : 5000);
    },
    [dismiss],
  );
  const value = useMemo(() => notify, [notify]);

  return (
    <ToastContext.Provider value={value}>
      {children}
      <div
        aria-live="polite"
        className="pointer-events-none fixed inset-x-0 bottom-20 z-50 flex flex-col items-center gap-2 px-4 md:bottom-6 lg:items-end"
      >
        {toasts.map((t) => (
          <div
            key={t.id}
            role={t.tone === "error" ? "alert" : "status"}
            className="glass-elevated pointer-events-auto flex w-full max-w-sm items-start gap-3 rounded-card p-3.5 text-footnote"
          >
            <span
              className={
                t.tone === "error"
                  ? "mt-px text-rose-600"
                  : t.tone === "success"
                    ? "mt-px text-mint-700"
                    : "mt-px text-ice-600"
              }
            >
              {t.tone === "error" ? <AlertIcon /> : <CheckIcon />}
            </span>
            <div className="min-w-0 flex-1 [overflow-wrap:anywhere]">
              <p className="font-medium text-ink-900">{t.title}</p>
              {t.detail && <p className="mt-0.5 text-ink-700">{t.detail}</p>}
            </div>
            <IconButton label="Dismiss notification" onClick={() => dismiss(t.id)} className="-mr-1 -mt-1">
              <CloseIcon size={16} />
            </IconButton>
          </div>
        ))}
      </div>
    </ToastContext.Provider>
  );
}
