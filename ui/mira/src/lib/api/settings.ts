import { fetchJson, putJson } from "./http"

export type IndexingTemperature = number | "omit"

export interface T3CodeModelOption {
  id: string
  values: (string | boolean)[]
  default?: string | boolean | null
}

export interface T3CodeDiscoveredModel {
  id: string
  spec: string
  label: string
  model_label: string
  options: T3CodeModelOption[]
}

export interface T3CodeDiscoveredProvider {
  id: string
  driver: string
  display_name: string
  available: boolean
  constraints: string[]
  runtime_modes: string[]
  omitted_models: number
  models: T3CodeDiscoveredModel[]
}

export interface T3CodeSessionRecord {
  thread_id: string
  run_id?: string | null
  link?: string | null
  provider_instance_id: string
  model: string
  executed_model?: string | null
  purpose: string
  status: string
  duration_ms: number
  error?: string | null
}

export interface T3CodeStatusResponse {
  enabled: boolean
  connected: boolean
  endpoint: string
  environment_id?: string | null
  runtime_mode: string
  interaction_mode: string
  runtime_mode_ceiling?: string | null
  interaction_mode_ceiling?: string | null
  workspace_mode: string
  active_threads: number
  max_concurrent_threads: number
  error?: string | null
  providers: T3CodeDiscoveredProvider[]
  routing: Record<string, string>
  config_routing?: Record<string, string>
  fallback: {
    enabled: boolean
    targets: string[]
    on_usage_limit: boolean
    on_error: boolean
  }
  profile: string
  profiles: Record<string, { description: string; security_only: boolean }>
  recent_reviews: {
    repo: string
    pr_number: number
    pr_title: string
    pr_url: string
    status: string
    t3_sessions: T3CodeSessionRecord[]
  }[]
}

export interface T3CodeSettingsUpdate {
  routing?: Record<string, string>
  fallback_enabled?: boolean
  fallback_targets?: string[]
  fallback_on_usage_limit?: boolean
  fallback_on_error?: boolean
  max_concurrent_threads?: number
  profile?: string
}

// Model selection, cost estimate, and admin review-config overrides.
export const settingsApi = {
  getModels: () =>
    fetchJson<{
      indexing_model: string
      indexing_temperature: IndexingTemperature
      indexing_temperature_source: "dashboard" | "config"
      config_indexing_temperature: IndexingTemperature
      review_model: string
      security_model: string
      backend: string
      indexing_source: "dashboard" | "config"
      review_source: "dashboard" | "config"
      security_source: "dashboard" | "config"
      config_indexing_model: string
      config_review_model: string
      config_security_model: string
      indexing_options: {
        value: string
        label: string
        recommended?: boolean
      }[]
      review_options: { value: string; label: string; recommended?: boolean }[]
      security_options: {
        value: string
        label: string
        recommended?: boolean
      }[]
      review_thinking_mode: string
      thinking_options: {
        value: string
        label: string
        recommended?: boolean
      }[]
      api_style: string
      api_style_options: {
        value: string
        label: string
        recommended?: boolean
      }[]
    }>("/api/settings/models"),

  saveModels: (
    indexing_model: string,
    review_model: string,
    security_model: string,
    review_thinking_mode: string = "off",
    api_style: string = "chat",
    indexing_temperature?: IndexingTemperature | null
  ) =>
    putJson<{ ok: boolean }>("/api/settings/models", {
      indexing_model,
      review_model,
      security_model,
      review_thinking_mode,
      api_style,
      indexing_temperature,
    }),

  getCostEstimate: () =>
    fetchJson<{
      estimated_usd: number
      input_tokens: number
      output_tokens: number
      model: string
      file_count: number
    }>("/api/indexing/estimate"),

  getGlobalSettings: () =>
    fetchJson<{
      overrides: {
        filter?: Record<string, number | boolean | string | string[]>
        review?: Record<string, number | boolean | string | string[]>
      }
      effective: Record<string, unknown>
    }>("/api/admin/settings"),

  saveGlobalSettings: (
    overrides: Record<string, Record<string, number | boolean | string | string[]>>
  ) => putJson<{ ok: boolean }>("/api/admin/settings", { overrides }),

  getT3CodeStatus: (refresh: boolean = false, search?: string) => {
    const params = new URLSearchParams()
    if (refresh) params.set("refresh", "true")
    if (search && search.trim()) params.set("search", search.trim())
    const qs = params.toString()
    return fetchJson<T3CodeStatusResponse>(
      `/api/settings/t3code/status${qs ? `?${qs}` : ""}`
    )
  },

  saveT3CodeSettings: (body: T3CodeSettingsUpdate) =>
    putJson<{ ok: boolean }>("/api/settings/t3code", body),
}
