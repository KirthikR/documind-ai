"use client";

import { useRef, useState } from "react";

import type { UploadItem } from "@/hooks/useDocuments";
import { describeError } from "@/lib/errors";
import { ACCEPT_ATTRIBUTE } from "@/lib/files";
import { displayTitle, fileKind, formatBytes, formatDate, pluralise } from "@/lib/format";
import type { DocumentRecord } from "@/lib/types";

import { ConfirmDialog } from "../ui/ConfirmDialog";
import { AlertIcon, CloseIcon, LibraryIcon, RefreshIcon, TrashIcon, UploadIcon } from "../ui/Icons";
import { EmptyState, Notice, PanelHeader } from "../ui/layout";
import { Button, IconButton, Pill, Spinner } from "../ui/primitives";

const STATUS: Record<DocumentRecord["status"], { label: string; tone: "success" | "info" | "danger" | "warning" }> = {
  ready: { label: "Ready", tone: "success" },
  processing: { label: "Processing", tone: "info" },
  failed: { label: "Failed", tone: "danger" },
  deleting: { label: "Deleting", tone: "warning" },
};

export function DocumentPanel({
  documents,
  loading,
  loadError,
  uploads,
  selected,
  highlighted,
  onToggleSelect,
  onClearSelection,
  onUpload,
  onDismissUpload,
  onDelete,
  onRetryLoad,
}: {
  documents: DocumentRecord[];
  loading: boolean;
  loadError: unknown;
  uploads: UploadItem[];
  selected: Set<string>;
  highlighted: string | null;
  onToggleSelect: (id: string) => void;
  onClearSelection: () => void;
  onUpload: (files: File[]) => void;
  onDismissUpload: (id: string) => void;
  onDelete: (doc: DocumentRecord) => Promise<void>;
  onRetryLoad: () => void;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const [pendingDelete, setPendingDelete] = useState<DocumentRecord | null>(null);
  const [deleting, setDeleting] = useState(false);
  const ready = documents.filter((d) => d.status === "ready").length;

  const handleFiles = (list: FileList | null) => {
    if (list && list.length) onUpload(Array.from(list));
  };

  return (
    <section aria-labelledby="library-title" className="flex h-full min-h-0 flex-col">
      <PanelHeader
        id="library-title"
        title="Document library"
        subtitle={loading ? "Loading…" : `${pluralise(documents.length, "document")} · ${ready} ready`}
        actions={
          <IconButton label="Refresh document library" onClick={onRetryLoad}>
            <RefreshIcon size={15} />
          </IconButton>
        }
      />

      <div className="px-4 pt-4">
        <div
          role="button"
          tabIndex={0}
          aria-label="Upload documents: drop PDF or TXT files here, or press Enter to browse"
          data-dragging={dragging || undefined}
          onClick={() => inputRef.current?.click()}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              inputRef.current?.click();
            }
          }}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={(e) => {
            // Ignore leave events fired while moving between the zone's own children.
            if (e.relatedTarget instanceof Node && e.currentTarget.contains(e.relatedTarget)) return;
            setDragging(false);
          }}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            handleFiles(e.dataTransfer.files);
          }}
          className={`group flex cursor-pointer flex-col items-center gap-2 rounded-card border border-dashed px-4 py-5 text-center transition-[background-color,border-color,box-shadow] duration-150 ease-glass focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ice-600 ${
            dragging
              ? "border-ice-600 bg-ice-50 shadow-[inset_0_0_0_3px_rgb(47_111_184_/_0.12)]"
              : "border-ink-900/15 bg-white/60 hover:border-ice-600/50 hover:bg-ice-50/60"
          }`}
        >
          <span
            className={`flex size-10 items-center justify-center rounded-control bg-white text-ice-600 shadow-e1 ring-1 ring-line transition-transform duration-150 ease-glass ${
              dragging ? "-translate-y-0.5" : ""
            }`}
          >
            <UploadIcon />
          </span>
          <span className="text-footnote font-medium text-ink-900">
            {dragging ? (
              "Release to upload"
            ) : (
              <>
                Drop files or <span className="text-ice-700">browse</span>
              </>
            )}
          </span>
          <span className="text-caption text-ink-500">PDF or TXT · up to 10 MB each</span>
          <input
            ref={inputRef}
            type="file"
            accept={ACCEPT_ATTRIBUTE}
            multiple
            className="sr-only"
            tabIndex={-1}
            data-testid="file-input"
            onChange={(e) => {
              handleFiles(e.target.files);
              e.target.value = "";
            }}
          />
        </div>
      </div>

      {selected.size > 0 && (
        <div className="mx-4 mt-3 flex items-center justify-between gap-2 rounded-control bg-champ-50 px-3 py-2 text-caption text-champ-700 ring-1 ring-champ-700/15">
          <span>Questions limited to {pluralise(selected.size, "selected document")}</span>
          <button
            type="button"
            onClick={onClearSelection}
            className="shrink-0 rounded-md px-1.5 py-0.5 font-semibold underline-offset-2 hover:underline focus-visible:outline-2 focus-visible:outline-ice-600 pointer-coarse:inline-flex pointer-coarse:min-h-11 pointer-coarse:items-center pointer-coarse:px-2"
          >
            Search all
          </button>
        </div>
      )}

      <div className="mt-3 min-h-0 flex-1 overflow-y-auto px-3 pb-5">
        <ul className="space-y-2" aria-label="Documents">
          {uploads.map((u) => (
            <li
              key={u.id}
              data-testid="upload-row"
              className={`rounded-card px-3 py-2.5 ring-1 ${
                u.state === "error" ? "bg-rose-50 ring-rose-700/15" : "bg-white ring-line shadow-e1"
              }`}
            >
              <div className="flex items-center gap-3">
                <span className="flex size-5 items-center justify-center">
                  {u.state === "uploading" ? <Spinner className="text-ice-600" /> : <AlertIcon className="text-rose-600" />}
                </span>
                <div className="min-w-0 flex-1">
                  <p className="truncate text-footnote font-medium text-ink-900">{u.name}</p>
                  <p className={`text-caption ${u.state === "error" ? "font-medium text-rose-700" : "text-ink-500"}`}>
                    {u.state === "uploading"
                      ? `Uploading and indexing · ${formatBytes(u.size)}`
                      : describeError(u.error).title}
                  </p>
                </div>
                {u.state === "error" && (
                  <IconButton label={`Dismiss failed upload ${u.name}`} onClick={() => onDismissUpload(u.id)}>
                    <CloseIcon size={15} />
                  </IconButton>
                )}
              </div>
              {u.state === "error" && (
                <p className="mt-1.5 pl-8 text-caption text-rose-700">{describeError(u.error).detail}</p>
              )}
            </li>
          ))}

          {loading &&
            documents.length === 0 &&
            [0, 1, 2].map((i) => (
              <li key={`skeleton-${i}`} aria-hidden="true" className="rounded-card bg-white/70 px-3 py-3 ring-1 ring-line">
                <div className="h-3 w-2/3 animate-pulse rounded bg-ink-900/8" />
                <div className="mt-2 h-2.5 w-1/3 animate-pulse rounded bg-ink-900/6" />
              </li>
            ))}

          {documents.map((doc) => {
            const status = STATUS[doc.status];
            const isSelected = selected.has(doc.id);
            const selectable = doc.status === "ready";
            const kind = fileKind(doc.content_type);
            return (
              <li
                key={doc.id}
                data-testid="document-row"
                data-status={doc.status}
                className={`group rounded-card bg-white px-3 py-2.5 ring-1 transition-[box-shadow,background-color] duration-150 ease-glass ${
                  highlighted === doc.id
                    ? "bg-ice-50 ring-2 ring-ice-600/40 shadow-e1 forced-colors:outline-2 forced-colors:outline-offset-2 forced-colors:outline-[Highlight]"
                    : isSelected
                      ? "ring-ice-600/35 shadow-e1"
                      : "ring-line hover:shadow-e1"
                }`}
              >
                <div className="flex items-start gap-2.5">
                  <label className="-m-1.5 flex size-8 shrink-0 cursor-pointer items-center justify-center rounded-control has-[:disabled]:cursor-not-allowed">
                    <input
                      type="checkbox"
                      checked={isSelected}
                      disabled={!selectable}
                      onChange={() => onToggleSelect(doc.id)}
                      aria-label={`Limit questions to ${doc.filename}`}
                      className="size-4 rounded accent-ice-600 disabled:opacity-40"
                    />
                  </label>
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2">
                      <span
                        className={`rounded-[6px] px-1.5 py-0.5 text-caption font-semibold tracking-wide ${
                          kind === "PDF" ? "bg-ice-50 text-ice-700" : "bg-lav-50 text-lav-600"
                        }`}
                      >
                        {kind}
                      </span>
                      <p className="truncate text-footnote font-medium text-ink-900" title={doc.filename}>
                        {displayTitle(doc.filename)}
                      </p>
                    </div>
                    <div className="mt-1.5 flex flex-wrap items-center gap-x-1.5 gap-y-1 text-caption tabular-nums text-ink-500">
                      <Pill tone={status.tone}>
                        {doc.status === "processing" || doc.status === "deleting" ? <Spinner className="size-2.5" /> : null}
                        {status.label}
                      </Pill>
                      <span>{formatBytes(doc.size_bytes)}</span>
                      {doc.page_count != null && <span>· {pluralise(doc.page_count, "page")}</span>}
                      {doc.chunk_count != null && <span>· {pluralise(doc.chunk_count, "chunk")}</span>}
                    </div>
                    {doc.status === "failed" && doc.error_message && (
                      <p className="mt-1.5 text-caption text-rose-700">{doc.error_message}</p>
                    )}
                    <p className="mt-1 text-caption text-ink-500">Added {formatDate(doc.created_at)}</p>
                  </div>
                  <IconButton
                    label={`Delete ${doc.filename}`}
                    variant="danger"
                    onClick={() => setPendingDelete(doc)}
                    disabled={doc.status === "processing" || doc.status === "deleting"}
                    // Hover-reveal only where hover exists; touch tablets at >=1024px always see the button.
                    className="-mr-1 [@media(hover:hover)]:lg:opacity-0 [@media(hover:hover)]:lg:group-hover:opacity-100 [@media(hover:hover)]:lg:focus-visible:opacity-100 [@media(hover:hover)]:lg:disabled:opacity-30"
                  >
                    <TrashIcon size={16} />
                  </IconButton>
                </div>
              </li>
            );
          })}
        </ul>

        {!loading && loadError != null && (
          <div className="mx-1 mt-4">
            <Notice icon={<AlertIcon size={16} />} title={describeError(loadError).title} tone="danger" role="alert">
              <p>{describeError(loadError).detail}</p>
              <Button size="sm" className="mt-3" onClick={onRetryLoad}>
                <RefreshIcon size={14} /> Try again
              </Button>
            </Notice>
          </div>
        )}

        {!loading && loadError == null && documents.length === 0 && uploads.length === 0 && (
          <EmptyState
            className="mt-2"
            icon={<LibraryIcon />}
            title="No documents yet"
            description={
              <>Upload a PDF or TXT file. It&apos;s indexed automatically and becomes searchable when it shows Ready.</>
            }
          />
        )}
      </div>

      <ConfirmDialog
        open={pendingDelete != null}
        title="Delete document?"
        description={
          <>
            <span className="font-medium text-ink-900">{pendingDelete?.filename}</span> and its search index
            entries will be permanently removed. Answers can no longer cite it.
          </>
        }
        confirmLabel="Delete"
        busy={deleting}
        onCancel={() => setPendingDelete(null)}
        onConfirm={async () => {
          if (!pendingDelete) return;
          setDeleting(true);
          try {
            await onDelete(pendingDelete);
          } finally {
            setDeleting(false);
            setPendingDelete(null);
          }
        }}
      />
    </section>
  );
}
