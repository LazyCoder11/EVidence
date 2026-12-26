import type { AskRequest, AskResponse, VehiclesResponse } from "./types";

const API_BASE =
  process.env.NEXT_PUBLIC_API_BASE_URL?.replace(/\/$/, "") ||
  "http://127.0.0.1:8000";

export async function fetchVehicles(): Promise<VehiclesResponse> {
  const res = await fetch(`${API_BASE}/vehicles`, {
    method: "GET",
    cache: "no-store",
  });
  if (!res.ok) {
    throw new Error(`Could not load available vehicles (HTTP ${res.status}).`);
  }
  return (await res.json()) as VehiclesResponse;
}

export async function askQuestion(
  payload: AskRequest,
  signal?: AbortSignal
): Promise<AskResponse> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal,
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") throw err;
    throw new Error("Can't reach the EVidence server. Check that it is running.");
  }
  if (!res.ok) {
    let detail = `Request failed (HTTP ${res.status}).`;
    try {
      const body = (await res.json()) as { detail?: string };
      if (body?.detail) detail = body.detail;
    } catch {
      // keep fallback detail
    }
    throw new Error(detail);
  }
  return (await res.json()) as AskResponse;
}

export function formatSyncDate(iso: string | null | undefined): string {
  if (!iso) return "Sync date unavailable";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso.slice(0, 10);
  return new Intl.DateTimeFormat("en-US", {
    month: "short",
    day: "numeric",
    year: "numeric",
  }).format(d);
}
