"use client";

import { useEffect, useRef } from "react";

import { Button, Spinner } from "./primitives";

// Accessible confirmation built on the native <dialog> element (focus trapping, Escape
// and inert background come from the browser's modal dialog implementation).
export function ConfirmDialog({
  open,
  title,
  description,
  confirmLabel,
  busy,
  onConfirm,
  onCancel,
}: {
  open: boolean;
  title: string;
  description: React.ReactNode;
  confirmLabel: string;
  busy?: boolean;
  onConfirm: () => void;
  onCancel: () => void;
}) {
  const ref = useRef<HTMLDialogElement>(null);

  useEffect(() => {
    const dialog = ref.current;
    if (!dialog) return;
    if (open && !dialog.open) dialog.showModal();
    if (!open && dialog.open) dialog.close();
  }, [open]);

  return (
    <dialog
      ref={ref}
      aria-labelledby="confirm-title"
      aria-describedby="confirm-description"
      onCancel={(e) => {
        e.preventDefault();
        if (!busy) onCancel();
      }}
      className="glass-elevated m-auto w-[min(92vw,28rem)] rounded-sheet p-0 text-ink-900 backdrop:bg-ink-900/25 backdrop:backdrop-blur-[2px]"
    >
      <div className="p-6">
        <h2 id="confirm-title" className="text-headline font-semibold text-ink-900">
          {title}
        </h2>
        <div id="confirm-description" className="mt-2 text-footnote leading-6 text-ink-700">
          {description}
        </div>
      </div>
      <div className="flex justify-end gap-2 border-t border-line px-6 py-4">
        <Button onClick={onCancel} disabled={busy}>
          Cancel
        </Button>
        <Button variant="danger" onClick={onConfirm} disabled={busy} autoFocus>
          {busy && <Spinner />}
          {confirmLabel}
        </Button>
      </div>
    </dialog>
  );
}
