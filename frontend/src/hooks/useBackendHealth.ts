"use client";

import { useEffect, useState } from "react";

import { api } from "@/lib/api";

export type Health = "checking" | "online" | "degraded" | "offline";

const POLL_MS = 15000;

export function useBackendHealth(): Health {
  const [health, setHealth] = useState<Health>("checking");
  useEffect(() => {
    let active = true;
    const check = async () => {
      try {
        const ready = await api.ready();
        if (active) setHealth(ready.status === "ready" ? "online" : "degraded");
      } catch {
        if (active) setHealth("offline");
      }
    };
    void check();
    const timer = setInterval(() => void check(), POLL_MS);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, []);
  return health;
}
