import React from 'react'
import { DatasetOverviewResponse, HealthResponse, ModelMetadataResponse } from '../api/client'

interface OverviewPageProps {
  health: HealthResponse | null
  metadata: ModelMetadataResponse | null
  dataset: DatasetOverviewResponse | null
}

export const OverviewPage: React.FC<OverviewPageProps> = ({ health, metadata, dataset }) => {
  const testMetrics = metadata?.test_metrics || {}
  const valMetrics = metadata?.val_metrics || {}
  const audit = dataset?.data_quality_audit?.indian_pines_summary
  const gtInfo = dataset?.metadata?.ground_truth

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <div className="grid-4">
        <div className="metric-card">
          <div className="metric-label">Selected Production Model</div>
          <div className="metric-value" style={{ fontSize: '1.1rem' }}>
            {metadata?.model_name ?? 'Loading...'}
          </div>
          <div className="metric-sub mono">{metadata?.active_model_key ?? '—'}</div>
        </div>
        <div className="metric-card">
          <div className="metric-label">Disjoint Test Macro-F1</div>
          <div className="metric-value">
            {testMetrics.macro_f1 !== undefined ? testMetrics.macro_f1.toFixed(4) : '—'}
          </div>
          <div className="metric-sub">
            Val Macro-F1: {valMetrics.macro_f1 !== undefined ? valMetrics.macro_f1.toFixed(4) : '—'}
          </div>
        </div>
        <div className="metric-card">
          <div className="metric-label">Disjoint Test OA / Kappa</div>
          <div className="metric-value">
            {testMetrics.overall_accuracy_oa !== undefined
              ? `${(testMetrics.overall_accuracy_oa * 100).toFixed(2)}%`
              : '—'}
          </div>
          <div className="metric-sub">
            Cohen&apos;s Kappa: {testMetrics.cohens_kappa !== undefined ? testMetrics.cohens_kappa.toFixed(4) : '—'}
          </div>
        </div>
        <div className="metric-card">
          <div className="metric-label">AVIRIS Scene Tensor</div>
          <div className="metric-value">
            {dataset?.scene_shape ? dataset.scene_shape.join(' × ') : '145 × 145 × 200'}
          </div>
          <div className="metric-sub">
            {gtInfo ? `${gtInfo.labeled_pixels.toLocaleString()} labeled px (${gtInfo.total_classes} classes)` : 'Indian Pines'}
          </div>
        </div>
      </div>

      <div className="banner-note">
        <strong>Scientific Scope &amp; Dataset Integrity Notice:</strong>
        <ul style={{ margin: '6px 0 0 18px', padding: 0 }}>
          {(metadata?.scientific_limitations || dataset?.scientific_limitations || []).map((line, i) => (
            <li key={i}>{line}</li>
          ))}
        </ul>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-title">
            <span>Production Selection Rationale</span>
            <span className={`badge ${health?.predictor_loaded ? 'badge-success' : 'badge-warning'}`}>
              {health?.predictor_loaded ? 'Predictor Ready' : 'Predictor Unavailable'}
            </span>
          </div>
          <p style={{ margin: '0 0 12px', fontSize: '0.88rem' }}>
            {metadata?.selection_rationale || 'Loading selection manifest...'}
          </p>
          <div className="grid-2" style={{ gap: 10 }}>
            <div style={{ padding: 10, borderRadius: 8, background: 'var(--surface-alt)', border: '1px solid var(--border)', fontSize: '0.82rem' }}>
              <strong>Spectral Range:</strong>{' '}
              {metadata?.spectral_range_nm ? `${metadata.spectral_range_nm[0]} – ${metadata.spectral_range_nm[1]} nm` : '400 – 2450 nm'}
              <br />
              <strong>Channels:</strong> {metadata?.spectral_channels ?? 200} clean bands
            </div>
            <div style={{ padding: 10, borderRadius: 8, background: 'var(--surface-alt)', border: '1px solid var(--border)', fontSize: '0.82rem' }}>
              <strong>Sensor:</strong> {dataset?.metadata?.sensor ?? 'NASA AVIRIS'}
              <br />
              <strong>Acquisition:</strong> {dataset?.metadata?.acquisition_date ?? 'June 12, 1992'} (20m GSD)
            </div>
          </div>
        </div>

        <div className="card">
          <div className="card-title">
            <span>Disjoint Parcel Partitioning &amp; Class Imbalance</span>
            <span className="badge badge-primary">Leakage-Free 3-Way Split</span>
          </div>
          {audit ? (
            <div style={{ fontSize: '0.86rem', display: 'flex', flexDirection: 'column', gap: 8 }}>
              <div>
                <strong>Imbalance Ratio (Max / Min):</strong> {audit.class_imbalance_ratio}:1 (Soybean-mintill 2,455 px vs Oats 20 px)
              </div>
              <div>
                <strong>8-Connected Parcels:</strong> {audit.total_8conn_per_class_parcels} per-class parcels ({audit.classes_with_ge_3_parcels} classes have ≥3 independent parcels)
              </div>
              <div>
                <strong>Spatial Sub-Blocking Applied To:</strong>{' '}
                <span style={{ color: 'var(--muted)' }}>{audit.classes_needing_spatial_subblocking.join(', ')}</span>
              </div>
            </div>
          ) : (
            <div style={{ color: 'var(--muted)' }}>Loading audit summary...</div>
          )}
        </div>
      </div>

      <div className="card">
        <div className="card-title">
          <span>Indian Pines 16-Class Ground-Truth Distribution</span>
          <span style={{ fontSize: '0.78rem', color: 'var(--muted)' }}>10,249 labeled + 10,776 background pixels</span>
        </div>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>ID</th>
                <th>Class Name</th>
                <th>Pixels</th>
                <th>% of Scene</th>
                <th>% of Labeled</th>
              </tr>
            </thead>
            <tbody>
              {(dataset?.class_distribution || [])
                .filter((row) => row.class_id !== 0)
                .map((row) => (
                  <tr key={row.class_id}>
                    <td className="mono">{row.class_id}</td>
                    <td style={{ fontWeight: 600 }}>{row.class_name}</td>
                    <td>{row.pixel_count.toLocaleString()}</td>
                    <td>{row.pct_total_image.toFixed(2)}%</td>
                    <td>{row.pct_labeled_samples.toFixed(2)}%</td>
                  </tr>
                ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  )
}
