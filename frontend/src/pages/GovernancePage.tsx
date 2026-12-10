import React, { useState } from 'react'
import {
  apiClient,
  DriftAuditResponse,
  ScoutingRouteResponse,
  TrajectoryForecastResponse,
} from '../api/client'

export const GovernancePage: React.FC = () => {
  const [initialDsi, setInitialDsi] = useState(0.35)
  const [daysAhead, setDaysAhead] = useState(28)
  const [interventionDay, setInterventionDay] = useState<string>('14')
  const [forecast, setForecast] = useState<TrajectoryForecastResponse | null>(null)

  const [maxCheckpoints, setMaxCheckpoints] = useState(5)
  const [scouting, setScouting] = useState<ScoutingRouteResponse | null>(null)

  const [driftShift, setDriftShift] = useState(0.02)
  const [driftResult, setDriftResult] = useState<DriftAuditResponse | null>(null)

  const [error, setError] = useState<string | null>(null)

  const runForecast = async () => {
    setError(null)
    try {
      const res = await apiClient.forecastTrajectory({
        initial_dsi: initialDsi,
        days_ahead: daysAhead,
        intervention_day: interventionDay === '' ? null : Number(interventionDay),
        daily_gdd: 12.5,
        mean_vpd_kpa: 1.6,
        crop_type: 'Soybean',
      })
      setForecast(res)
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    }
  }

  const runScouting = async () => {
    setError(null)
    try {
      const res = await apiClient.optimizeScouting(maxCheckpoints)
      setScouting(res)
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    }
  }

  const runDriftAudit = async () => {
    setError(null)
    try {
      const base = Array.from({ length: 200 }, (_, i) =>
        Math.max(0.01, Math.min(0.95, (i < 60 ? 0.08 : i < 120 ? 0.36 : 0.18) + driftShift)),
      )
      const batch = Array.from({ length: 6 }, () => [...base])
      const res = await apiClient.auditDrift(batch)
      setDriftResult(res)
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    }
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <div className="banner-note">
        <strong>Simulation &amp; MLOps Modules:</strong> Trajectory forecasting and scouting prioritization run parameterized epidemiological and risk heuristics over auxiliary indices. Sensor drift auditing computes live Population Stability Index (PSI) and Wasserstein distance against the Indian Pines baseline spectrum.
      </div>

      {error && <div className="banner-error">{error}</div>}

      <div className="grid-2">
        <div className="card">
          <div className="card-title">
            <span>Epidemic Trajectory Simulator</span>
            <button type="button" className="btn btn-primary" onClick={runForecast}>
              Simulate Trajectory
            </button>
          </div>
          <div className="grid-3" style={{ marginBottom: 12 }}>
            <div>
              <label className="field-label">Initial DSI (0–1)</label>
              <input
                type="number"
                step="0.05"
                min={0}
                max={1}
                className="input"
                value={initialDsi}
                onChange={(e) => setInitialDsi(Number(e.target.value))}
              />
            </div>
            <div>
              <label className="field-label">Horizon (Days)</label>
              <input
                type="number"
                min={7}
                max={56}
                step={7}
                className="input"
                value={daysAhead}
                onChange={(e) => setDaysAhead(Number(e.target.value))}
              />
            </div>
            <div>
              <label className="field-label">Intervention Day</label>
              <input
                type="number"
                min={0}
                max={56}
                placeholder="None"
                className="input"
                value={interventionDay}
                onChange={(e) => setInterventionDay(e.target.value)}
              />
            </div>
          </div>

          {forecast && (
            <div>
              <div className="grid-3" style={{ marginBottom: 10 }}>
                <div className="metric-card" style={{ padding: 10 }}>
                  <div className="metric-label">Yield Retention</div>
                  <div className="metric-value" style={{ fontSize: '1.15rem' }}>{forecast.final_yield_retention_pct}%</div>
                </div>
                <div className="metric-card" style={{ padding: 10 }}>
                  <div className="metric-label">Simulated Loss</div>
                  <div className="metric-value" style={{ fontSize: '1.15rem' }}>${forecast.economic_loss_usd_ha}/ha</div>
                </div>
                <div className="metric-card" style={{ padding: 10 }}>
                  <div className="metric-label">Net Savings</div>
                  <div className="metric-value" style={{ fontSize: '1.15rem' }}>${forecast.net_savings_usd_ha}/ha</div>
                </div>
              </div>
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Day</th>
                      <th>GDD</th>
                      <th>Phenology</th>
                      <th>Forecast DSI</th>
                      <th>Stage</th>
                    </tr>
                  </thead>
                  <tbody>
                    {forecast.days.map((d, idx) => (
                      <tr key={d}>
                        <td className="mono">Day {d}</td>
                        <td className="mono">{forecast.cumulative_gdd[idx]}</td>
                        <td>{forecast.phenology_stage[idx]}</td>
                        <td className="mono" style={{ fontWeight: 700 }}>{forecast.forecasted_dsi[idx].toFixed(4)}</td>
                        <td>{forecast.dominant_disease_stage[idx]}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>

        <div className="card">
          <div className="card-title">
            <span>MLOps Spectrometer Drift Audit (PSI)</span>
            <button type="button" className="btn btn-primary" onClick={runDriftAudit}>
              Run PSI Audit
            </button>
          </div>
          <div style={{ marginBottom: 12 }}>
            <label className="field-label">Simulated Radiometric Offset Shift: +{driftShift.toFixed(2)}</label>
            <input
              type="range"
              min={0}
              max={0.35}
              step={0.01}
              value={driftShift}
              onChange={(e) => setDriftShift(Number(e.target.value))}
              style={{ width: '100%' }}
            />
          </div>

          {driftResult && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
              <div className="grid-3">
                <div className="metric-card" style={{ padding: 10 }}>
                  <div className="metric-label">Mean PSI</div>
                  <div className="metric-value" style={{ fontSize: '1.15rem' }}>{driftResult.mean_psi.toFixed(4)}</div>
                </div>
                <div className="metric-card" style={{ padding: 10 }}>
                  <div className="metric-label">Max Band PSI</div>
                  <div className="metric-value" style={{ fontSize: '1.15rem' }}>{driftResult.max_psi.toFixed(4)}</div>
                </div>
                <div className="metric-card" style={{ padding: 10 }}>
                  <div className="metric-label">Wasserstein-1</div>
                  <div className="metric-value" style={{ fontSize: '1.15rem' }}>{driftResult.wasserstein_distance.toFixed(4)}</div>
                </div>
              </div>
              <div style={{ padding: 12, borderRadius: 8, background: 'var(--surface-alt)', border: '1px solid var(--border)', fontSize: '0.85rem' }}>
                <strong>Alert:</strong> {driftResult.drift_alert_level}
                <br />
                <strong>Status:</strong> {driftResult.governance_status}
                <br />
                <strong>Recalibration Required:</strong>{' '}
                <span className={`badge ${driftResult.recalibration_required ? 'badge-warning' : 'badge-success'}`}>
                  {driftResult.recalibration_required ? 'Yes' : 'No'}
                </span>
              </div>
            </div>
          )}
        </div>
      </div>

      <div className="card">
        <div className="card-title">
          <span>Prioritized Field Scouting Checkpoints</span>
          <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
            <input
              type="number"
              min={1}
              max={15}
              className="input"
              style={{ width: 70 }}
              value={maxCheckpoints}
              onChange={(e) => setMaxCheckpoints(Number(e.target.value))}
            />
            <button type="button" className="btn btn-primary" onClick={runScouting}>
              Optimize Route
            </button>
          </div>
        </div>
        {scouting && (
          <div>
            <div style={{ fontSize: '0.84rem', marginBottom: 10, color: 'var(--muted)' }}>
              Checkpoints: <strong>{scouting.total_parcels_prioritized}</strong> | High-Risk Area:{' '}
              <strong>{scouting.total_high_risk_acreage_ha} ha</strong> | Est. Survey:{' '}
              <strong>{scouting.estimated_survey_time_hours} hrs</strong>
            </div>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Rank</th>
                    <th>Parcel</th>
                    <th>Crop Class</th>
                    <th>Area (ha)</th>
                    <th>Mean DSI</th>
                    <th>Uncertainty</th>
                    <th>Priority</th>
                    <th>Recommendation</th>
                  </tr>
                </thead>
                <tbody>
                  {scouting.optimal_inspection_route.map((cp) => (
                    <tr key={cp.parcel_id}>
                      <td className="mono">#{cp.rank}</td>
                      <td className="mono">{cp.parcel_id}</td>
                      <td style={{ fontWeight: 600 }}>{cp.crop_name}</td>
                      <td>{cp.area_ha}</td>
                      <td className="mono">{cp.mean_dsi.toFixed(3)}</td>
                      <td className="mono">{cp.epistemic_uncertainty.toFixed(4)}</td>
                      <td className="mono">{cp.priority_score}</td>
                      <td>{cp.action_recommendation}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
