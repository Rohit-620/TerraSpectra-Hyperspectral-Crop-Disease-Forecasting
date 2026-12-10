import React from 'react'
import { PixelInferenceResponse } from '../api/client'

interface PredictionPanelProps {
  result: PixelInferenceResponse | null
  loading: boolean
  error: string | null
}

export const PredictionPanel: React.FC<PredictionPanelProps> = ({ result, loading, error }) => {
  if (error) {
    return <div className="banner-error">{error}</div>
  }
  if (loading) {
    return <div className="card">Running trained model inference...</div>
  }
  if (!result) {
    return <div className="card" style={{ color: 'var(--muted)' }}>Select a pixel or upload a 200-band spectrum to run inference.</div>
  }

  const gtMatch =
    result.ground_truth_class_id !== null &&
    result.ground_truth_class_id !== 0 &&
    result.ground_truth_class_id === result.predicted_class_id

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      <div className="card">
        <div className="card-title">
          <span>Model Classification Result</span>
          <span className="badge badge-primary">{result.model_display_name}</span>
        </div>

        <div className="grid-3">
          <div className="metric-card">
            <div className="metric-label">Predicted Crop / Class</div>
            <div className="metric-value" style={{ fontSize: '1.15rem' }}>{result.predicted_class_name}</div>
            <div className="metric-sub mono">Class ID #{result.predicted_class_id}</div>
          </div>
          <div className="metric-card">
            <div className="metric-label">Confidence</div>
            <div className="metric-value">{(result.confidence * 100).toFixed(1)}%</div>
            <div className="metric-sub mono">{result.inference_latency_ms.toFixed(2)} ms latency</div>
          </div>
          <div className="metric-card">
            <div className="metric-label">Ground Truth (Scene)</div>
            <div className="metric-value" style={{ fontSize: '1.05rem' }}>
              {result.ground_truth_class_name ?? 'External Spectrum'}
            </div>
            <div className="metric-sub">
              {result.ground_truth_class_id !== null && result.ground_truth_class_id !== 0 ? (
                <span className={`badge ${gtMatch ? 'badge-success' : 'badge-warning'}`}>
                  {gtMatch ? 'Matches Ground Truth' : 'Differs from Ground Truth'}
                </span>
              ) : (
                'No labeled ground truth'
              )}
            </div>
          </div>
        </div>

        <div style={{ marginTop: 16 }}>
          <div style={{ fontSize: '0.84rem', fontWeight: 700, marginBottom: 8 }}>Top-K Class Probabilities</div>
          {result.top_k_predictions.map((item) => (
            <div className="prob-bar-row" key={item.class_id}>
              <div className="prob-bar-header">
                <span>
                  #{item.class_id} {item.class_name}
                </span>
                <span className="mono">{(item.probability * 100).toFixed(1)}%</span>
              </div>
              <div className="prob-bar-track">
                <div className="prob-bar-fill" style={{ width: `${Math.min(100, item.probability * 100)}%` }} />
              </div>
            </div>
          ))}
        </div>
      </div>

      <div className="card">
        <div className="card-title">
          <span>Auxiliary Narrowband Biophysical Indicators</span>
          <span className="badge badge-warning">Auxiliary Indicators Only</span>
        </div>

        <div className="grid-4" style={{ marginBottom: 12 }}>
          {Object.entries(result.biophysical_indices).map(([key, val]) => (
            <div className="metric-card" key={key} style={{ padding: '10px 12px' }}>
              <div className="metric-label">{key}</div>
              <div className="metric-value" style={{ fontSize: '1.1rem' }}>
                {val.toFixed(4)}
              </div>
            </div>
          ))}
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 10, fontSize: '0.84rem' }}>
          <div style={{ padding: 10, borderRadius: 8, background: 'var(--surface-alt)', border: '1px solid var(--border)' }}>
            <strong>Canopy Vigor Signal:</strong> {result.stress_indicator_summary.canopy_vigor_indicator}
            <br />
            <strong>Canopy Water Signal:</strong> {result.stress_indicator_summary.canopy_water_indicator}
          </div>
          <div style={{ padding: 10, borderRadius: 8, background: 'var(--surface-alt)', border: '1px solid var(--border)' }}>
            <strong>Heuristic DSI:</strong> {result.disease_severity_index.toFixed(4)} ({result.predicted_stage_name})
            <br />
            <strong>VRA Heuristic:</strong> {result.vra_spray_dosage_lha.toFixed(1)} L/ha
          </div>
        </div>

        <div className="banner-note" style={{ marginTop: 12 }}>
          {result.stress_indicator_summary.scientific_scope_note}
        </div>
      </div>
    </div>
  )
}
