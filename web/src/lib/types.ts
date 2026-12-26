export interface ExtractedQuery {
  make: string | null;
  model: string | null;
  model_year: number | null;
  component: string | null;
  keyword: string | null;
  intent: "search" | "count";
}

export interface SourceRecord {
  source_type: "complaint" | "recall";
  record_id: string;
  make: string;
  model: string;
  model_year: number;
  model_years: number[];
  component: string;
  record_date: string | null;
  excerpt: string;
  match_note: string | null;
  flags: {
    park_it?: boolean;
    park_outside?: boolean;
    ota_update?: boolean;
    action_number?: string | null;
    replaced_by?: string | null;
    crash?: boolean;
    fire?: boolean;
    injuries?: number;
    deaths?: number;
  };
}

export interface YearCountDTO {
  model_year: number;
  complaint_count: number;
  crash_count: number;
  fire_count: number;
  recall_count: number;
}

export interface CountResponse {
  make: string;
  model: string;
  model_year: number | null;
  component_filter: string | null;
  keyword_filter: string | null;
  rows: YearCountDTO[];
  total_complaints: number;
  total_crashes: number;
  total_fires: number;
  total_distinct_recalls: number;
  possible_recalls: number;
  disclaimer: string;
  scope_note: string;
}

export interface AskRequest {
  question: string;
  make?: string | null;
  model?: string | null;
  model_year?: number | null;
}

export interface AskResponse {
  status: "answered" | "needs_vehicle" | "no_evidence" | "rejected";
  intent: "search" | "count" | null;
  answer: string;
  extracted_query: ExtractedQuery;
  recalls: SourceRecord[];
  complaints: SourceRecord[];
  recall_notice: string | null;
  counts: CountResponse | null;
  cited_ids: string[];
  invalid_cited_ids: string[];
  last_synced_at: string | null;
  warnings: string[];
}

export interface VehicleInfo {
  make: string;
  model: string;
  years: number[];
  complaint_count: number;
  recall_count: number;
  last_synced_at: string | null;
}

export interface VehiclesResponse {
  vehicles: VehicleInfo[];
  last_synced_at: string | null;
}

export interface ChatTurn {
  id: string;
  question: string;
  vehicleLabel: string | null;
  response: AskResponse | null;
  error: string | null;
  loading: boolean;
  createdAt: number;
}
