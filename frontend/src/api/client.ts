export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL?.replace(/\/$/, '') || 'http://localhost:8000'

export interface HealthResponse {
  status: string
  version: string
  uptime_seconds: number
  hardware_target: string
  models_loaded: string[]
  predictor_loaded: boolean
  active_model_key: string | null
  active_model_name: string | null
  dataset_cached: boolean
  model_error?: string | null
}

export interface ModelSummaryOption {
  model_key: string
  display_name: string
  paradigm: string
  test_macro_f1: number | null
  test_oa: number | null
  val_to_test_f1_gap: number | null
}

export interface ModelMetadataResponse {
  model_name: string
  version: string
  active_model_key: string | null
  paradigm: string | null
  spectral_channels: number
  spectral_range_nm: number[]
  supported_classes: string[]
  class_names: Record<string, string>
  biophysical_indices: string[]
  val_metrics: Record<string, number>
  test_metrics: Record<string, number>
  selection_rationale: string
  available_single_spectrum_models: ModelSummaryOption[]
  scientific_limitations: string[]
  disease_stages: Record<string, string>
}

export interface TopKPrediction {
  class_id: number
  class_name: string
  probability: number
}

export interface PixelInferenceResponse {
  predicted_class_id: number
  predicted_class_name: string
  confidence: number
  top_k_predictions: TopKPrediction[]
  model_key: string
  model_display_name: string
  input_unit_resolved: string
  ground_truth_class_id: number | null
  ground_truth_class_name: string | null
  stress_indicator_summary: {
    canopy_vigor_indicator: string
    canopy_water_indicator: string
    scientific_scope_note: string
  }
  biophysical_indices: Record<string, number>
  predicted_stage_id: number
  predicted_stage_name: string
  disease_severity_index: number
  conformal_95_ci: number[]
  action_recommendation: string
  vra_spray_dosage_lha: number
  inference_latency_ms: number
  safety_audit_passed: boolean
}

export interface BatchInferenceResponse {
  total_pixels_processed: number
  model_key: string
  model_display_name: string
  class_distribution: Record<string, number>
  mean_dsi: number
  stage_distribution: Record<string, number>
  total_recommended_spray_liters: number
  mean_latency_per_pixel_us: number
  results: Array<{
    id: number
    predicted_class_id: number
    predicted_class_name: string
    confidence: number
    ground_truth_class_id: number | null
    ground_truth_class_name: string | null
    stage: string
    dsi: number
    dosage_lha: number
  }>
}

export interface DatasetOverviewResponse {
  dataset_cached: boolean
  scene_shape: number[]
  wavelengths_nm: number[]
  metadata: {
    dataset_name?: string
    sensor?: string
    platform?: string
    acquisition_date?: string
    location?: string
    spatial_resolution_meters?: number
    ground_truth?: {
      total_classes: number
      labeled_pixels: number
      background_pixels: number
      labeled_percentage: number
    }
  }
  class_distribution: Array<{
    class_id: number
    class_name: string
    pixel_count: number
    pct_total_image: number
    pct_labeled_samples: number
  }>
  data_quality_audit: {
    indian_pines_summary?: {
      labeled_pixels: number
      background_pixels: number
      num_classes: number
      class_imbalance_ratio: number
      total_8conn_per_class_parcels: number
      classes_with_ge_3_parcels: number
      classes_needing_spatial_subblocking: string[]
    }
    scientific_limitations?: string[]
  }
  scientific_limitations: string[]
}

export interface ScenePreviewResponse {
  available: boolean
  height: number
  width: number
  gt_flat?: number[]
  ndvi_flat?: number[]
  rgb_u8_b64?: string
  class_names: string[]
  sample_coords_by_class?: Record<string, [number, number]>
  detail?: string
}

export interface PixelSpectrumResponse {
  x: number
  y: number
  wavelengths_nm: number[]
  reflectance: number[]
  ground_truth_class_id: number
  ground_truth_class_name: string
  biophysical_indices: Record<string, number>
}

export interface LeaderboardRow {
  model_key: string
  display_name: string
  paradigm: string
  model_source: string
  single_spectrum_compatible: boolean
  train_oa: number
  train_macro_f1: number
  val_oa: number
  val_macro_f1: number
  test_oa: number
  test_aa: number
  test_kappa: number
  test_macro_f1: number
  test_weighted_f1: number
  minority_test_mean_f1: number
  val_to_test_f1_gap: number
  random_test_oa: number
  random_test_macro_f1: number
  random_to_disjoint_f1_leakage_gap: number
  test_ms_per_sample: number
}

export interface ModelBenchmarksResponse {
  dataset: string
  split_name: string
  selected_model_key: string
  fallback_model_key: string
  selection_rationale: string
  class_ids: number[]
  class_names: Record<string, string>
  leaderboard: LeaderboardRow[]
  inspected_model_key: string
  inspected_model_detail: {
    model_key: string
    display_name: string
    paradigm: string
    test: {
      overall_accuracy_oa: number
      average_accuracy_aa: number
      cohens_kappa: number
      macro_f1: number
      weighted_f1: number
      confusion_matrix: number[][]
      per_class_metrics: Record<
        string,
        { class_id: number; precision: number; recall: number; f1_score: number; support: number }
      >
    }
    top_test_confusions?: Array<{
      true_class_id: number
      true_class_name: string
      pred_class_id: number
      pred_class_name: string
      count: number
      rate_of_true_class: number
    }>
  } | null
}

export interface TrajectoryForecastResponse {
  days: number[]
  cumulative_gdd: number[]
  phenology_stage: string[]
  forecasted_dsi: number[]
  dominant_disease_stage: string[]
  final_yield_retention_pct: number
  economic_loss_usd_ha: number
  intervention_applied: boolean
  net_savings_usd_ha: number
}

export interface ScoutingRouteResponse {
  total_parcels_prioritized: number
  optimal_inspection_route: Array<{
    rank: number
    parcel_id: number
    crop_name: string
    area_ha: number
    mean_dsi: number
    epistemic_uncertainty: number
    conformal_95_ci: string
    priority_score: number
    action_recommendation: string
    centroid_xy: [number, number]
  }>
  estimated_survey_time_hours: number
  total_high_risk_acreage_ha: number
}

export interface DriftAuditResponse {
  mean_psi: number
  max_psi: number
  wasserstein_distance: number
  drift_alert_level: string
  recalibration_required: boolean
  governance_status: string
}

async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE_URL}${path}`, {
    headers: { 'Content-Type': 'application/json', ...(init?.headers || {}) },
    ...init,
  })
  if (!res.ok) {
    let detail = `HTTP ${res.status}`
    try {
      const errBody = await res.json()
      detail = errBody.detail || JSON.stringify(errBody)
    } catch {
      detail = await res.text()
    }
    throw new Error(detail)
  }
  return res.json() as Promise<T>
}

export const apiClient = {
  getHealth: () => apiFetch<HealthResponse>('/health'),
  getModelMetadata: () => apiFetch<ModelMetadataResponse>('/model/metadata'),
  getDatasetOverview: () => apiFetch<DatasetOverviewResponse>('/dataset/overview'),
  getScenePreview: () => apiFetch<ScenePreviewResponse>('/dataset/scene-preview'),
  getPixelSpectrum: (x: number, y: number) =>
    apiFetch<PixelSpectrumResponse>(`/dataset/pixel-spectrum?x=${x}&y=${y}`),
  getModelBenchmarks: (modelKey?: string) =>
    apiFetch<ModelBenchmarksResponse>(
      modelKey ? `/models/benchmarks?model_key=${encodeURIComponent(modelKey)}` : '/models/benchmarks',
    ),
  predictPixel: (payload: {
    reflectance?: number[]
    pixel_coord?: [number, number]
    input_unit?: 'reflectance' | 'dn' | 'auto'
    top_k?: number
    model_key?: string
  }) => apiFetch<PixelInferenceResponse>('/predict/pixel', { method: 'POST', body: JSON.stringify(payload) }),
  predictBatch: (payload: {
    pixels: Array<{ id: number; reflectance?: number[]; coord?: [number, number] }>
    input_unit?: 'reflectance' | 'dn' | 'auto'
    top_k?: number
    model_key?: string
  }) => apiFetch<BatchInferenceResponse>('/predict/batch', { method: 'POST', body: JSON.stringify(payload) }),
  forecastTrajectory: (payload: {
    initial_dsi: number
    days_ahead: number
    intervention_day: number | null
    daily_gdd: number
    mean_vpd_kpa: number
    crop_type: string
  }) => apiFetch<TrajectoryForecastResponse>('/forecast/trajectory', { method: 'POST', body: JSON.stringify(payload) }),
  optimizeScouting: (maxCheckpoints = 5) =>
    apiFetch<ScoutingRouteResponse>(`/scouting/optimize?max_checkpoints=${maxCheckpoints}`, { method: 'POST' }),
  auditDrift: (sampledReflectance: number[][]) =>
    apiFetch<DriftAuditResponse>('/governance/drift-audit', {
      method: 'POST',
      body: JSON.stringify({ sampled_reflectance: sampledReflectance }),
    }),
}
