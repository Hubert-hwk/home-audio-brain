export type Lang = 'zh' | 'en' | 'ja';
export type ViewName =
  | 'day'
  | 'search'
  | 'commitments'
  | 'discover'
  | 'digest'
  | 'person'
  | 'hotwords';

export type CommitmentStatus = 'open' | 'done' | 'dismissed' | 'all';

export interface MoodSummary {
  total_utterances: number;
  dominant: string;
  dominant_emoji: string;
  ratios?: Record<string, number>;
}

export interface MemoryItemDto {
  id: number;
  date: string;
  time: string;
  scene: string;
  source_name: string;
  source_kind?: string;
  source_kind_label?: string;
  duration_sec: number;
  speakers?: string[];
  summary?: string;
  transcript?: string;
}

export interface IgnoredProfileDto {
  name: string;
  sample_count: number;
  prototype_count: number;
}

export interface StatsResponse {
  total_memories: number;
  total_duration_sec: number;
  latest_date: string | null;
  open_commitments?: number;
  by_scene?: Record<string, number>;
  known_speakers?: string[];
  ignored_speakers?: string[];
  ignored_profiles?: IgnoredProfileDto[];
  demo_mode?: boolean;
}

export interface CalendarDayInfo {
  count: number;
}

export interface CalendarResponse {
  days?: Record<string, CalendarDayInfo>;
}

export interface DayResponse {
  date: string;
  count: number;
  total_duration_sec: number;
  speakers?: string[];
  daily_journal?: string;
  memories?: MemoryItemDto[];
  mood?: {
    overall?: MoodSummary;
  };
}

export interface SearchResponse {
  count: number;
  results: MemoryItemDto[];
}

export interface CommitmentDto {
  id: number;
  owner: string;
  counterparty?: string;
  content: string;
  due_date?: string | null;
  due_hint?: string | null;
  recorded_date?: string | null;
  status: string;
  overdue_days?: number;
  age_days?: number;
}

export interface CommitmentsResponse {
  count: number;
  commitments: CommitmentDto[];
}

export interface PersonProfileResponse {
  name: string;
  last_seen?: string | null;
  interaction_count: number;
  total_duration_sec: number;
  open_commitments: CommitmentDto[];
  recent_memories: MemoryItemDto[];
}

export interface DigestHighlight {
  memory_id: number;
  recorded_date: string;
  timestamp: string;
  start_sec: number;
  speaker: string;
  mood: string;
  text: string;
}

export interface DigestDayRow {
  date: string;
  count: number;
  mood: MoodSummary;
}

export interface DigestHourRow {
  hour: number;
  count: number;
  minutes: number;
}

export interface DigestPersonPulse {
  name: string;
  episodes: number;
  active_days: number;
}

export interface DigestResponse {
  period: {
    label: string;
    start_date: string;
    end_date: string;
    span_days: number;
  };
  overview: {
    total_memories: number;
    active_days: number;
    total_duration_sec: number;
    peak_hour: number | null;
  };
  mood: {
    overall: MoodSummary;
    highlights?: DigestHighlight[];
  };
  daily_breakdown?: DigestDayRow[];
  commitment_radar: {
    open_total: number;
    overdue_count: number;
    aging_count: number;
    stale_threshold_days: number;
    done_in_period: number;
    overdue?: CommitmentDto[];
    aging?: CommitmentDto[];
  };
  hourly_rhythm?: DigestHourRow[];
  people_pulse?: DigestPersonPulse[];
}

export interface DiscoverRepresentative {
  memory_id: number;
  recorded_date: string;
  start_sec: number;
  text: string;
}

export interface DiscoverCluster {
  cluster_id: string;
  sample_count: number;
  consistency: number;
  sample_ids: number[];
  representatives?: DiscoverRepresentative[];
}

export interface DiscoverResponse {
  days: number;
  clusters?: DiscoverCluster[];
  ignored_speakers?: string[];
  ignored_profiles?: IgnoredProfileDto[];
}

export interface HotwordEntryDto {
  canonical: string;
  aliases?: string[];
}

export interface HotwordsListResponse {
  count: number;
  entries?: HotwordEntryDto[];
}

export interface HotwordPreviewRow {
  recorded_date: string;
  source_name: string;
  replacements: number;
  sample_before: string;
  sample_after: string;
}

export interface HotwordBackfillResponse {
  dry_run?: boolean;
  scanned_memories: number;
  affected_memories: number;
  total_replacements: number;
  commitments_updated: number;
  episode_files_updated?: number;
  daily_files_updated?: number;
  previews?: HotwordPreviewRow[];
}

export interface HotwordSaveResponse {
  entry: HotwordEntryDto;
  backfill?: HotwordBackfillResponse;
}

export interface HealthResponse {
  status: string;
  warnings?: string[];
  memories: {
    total: number;
    embedded: number;
    last_ingest_at?: string | null;
  };
  queue: {
    PENDING?: number;
    FAILED?: number;
  };
  voiceprints_count: number;
  disk_free_gb: {
    inbox: number | null;
  };
}

export interface PackScope {
  q?: string;
  person?: string;
  scene?: string;
  date?: string;
  date_from?: string;
  date_to?: string;
  days?: number | string;
}

export interface ContextPackResponse {
  rendered_text: string;
  estimated_tokens: number;
  max_tokens: number;
  episodes_count: number;
  commitments_count: number;
  redacted_private_memories: number;
}

export interface ExportResponse {
  rendered_text: string;
  suggested_filename: string;
  episodes_count: number;
  commitments_count: number;
  total_redactions: number;
  withheld_private_memories: number;
}

export interface AppState {
  lang: Lang;
  currentMonth: string;
  selectedDate: string | null;
  latestDate: string | null;
  calendarDays: Record<string, CalendarDayInfo>;
  activeScene: string;
  activeSpeaker: string;
  activeView: ViewName;
  digestMode: string;
  commitStatus: CommitmentStatus;
  query: string;
  stats: StatsResponse | null;
  drawerOpen: boolean;
  discoverCount?: number;
  hotwordsCount?: number;
}
