"use client";

import { useCallback, useEffect, useRef, useState } from "react";

import { api } from "@/lib/api";
import { checkFile } from "@/lib/files";
import type { DocumentRecord } from "@/lib/types";

export type UploadItem = {
  id: string;
  name: string;
  size: number;
  state: "uploading" | "error";
  error?: unknown;
  message?: string;
};

export type UploadOutcome =
  | { name: string; result: "created" | "duplicate"; document: DocumentRecord }
  | { name: string; result: "rejected"; message: string }
  | { name: string; result: "failed"; error: unknown };

const POLL_MS = 3000;

export function useDocuments() {
  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<unknown>(null);
  const [uploads, setUploads] = useState<UploadItem[]>([]);
  const counter = useRef(0);

  const refresh = useCallback(async (signal?: AbortSignal) => {
    try {
      const { documents: list } = await api.listDocuments(signal);
      setDocuments(list);
      setLoadError(null);
    } catch (err) {
      if (signal?.aborted) return;
      setLoadError(err);
    } finally {
      if (!signal?.aborted) setLoading(false);
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void refresh(controller.signal);
    return () => controller.abort();
  }, [refresh]);

  // Poll only while something is in a transitional state.
  const transitional = documents.some((d) => d.status === "processing" || d.status === "deleting");
  useEffect(() => {
    if (!transitional) return;
    const timer = setInterval(() => void refresh(), POLL_MS);
    return () => clearInterval(timer);
  }, [transitional, refresh]);

  const upload = useCallback(
    async (files: File[]): Promise<UploadOutcome[]> => {
      const outcomes: UploadOutcome[] = [];
      for (const file of files) {
        const id = `u${++counter.current}`;
        const check = checkFile(file);
        if (!check.ok) {
          outcomes.push({ name: file.name, result: "rejected", message: check.reason });
          continue;
        }
        setUploads((u) => [...u, { id, name: file.name, size: file.size, state: "uploading" }]);
        try {
          const doc = await api.uploadDocument(file);
          setUploads((u) => u.filter((x) => x.id !== id));
          outcomes.push({ name: file.name, result: doc.duplicate ? "duplicate" : "created", document: doc });
        } catch (error) {
          setUploads((u) => u.map((x) => (x.id === id ? { ...x, state: "error", error } : x)));
          outcomes.push({ name: file.name, result: "failed", error });
        }
        await refresh();
      }
      return outcomes;
    },
    [refresh],
  );

  const dismissUpload = useCallback((id: string) => {
    setUploads((u) => u.filter((x) => x.id !== id));
  }, []);

  const remove = useCallback(
    async (id: string) => {
      try {
        await api.deleteDocument(id);
      } finally {
        await refresh();
      }
    },
    [refresh],
  );

  return { documents, loading, loadError, uploads, refresh, upload, dismissUpload, remove };
}
