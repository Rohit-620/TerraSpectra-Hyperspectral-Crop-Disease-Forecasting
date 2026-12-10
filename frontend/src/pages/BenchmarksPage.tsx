import React, { useEffect, useState } from 'react'
import { apiClient, ModelBenchmarksResponse } from '../api/client'
import { ConfusionMatrixHeatmap } from '../components/ConfusionMatrixHeatmap'

export const BenchmarksPage: React.FC = () => {
  const [data, setData] = useState<ModelBenchmarksResponse | null>(null)
  const [selectedKey, setSelectedKey] = useState<string>('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const loadBenchmarks = async (modelKey?: string) => {
    setLoading(true)
    setError(null)
    try {
      const res = await apiClient.getModelBenchmarks(modelKey)
      setData(res)
      setSelectedKey(res.inspected_model_key)
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    loadBenchmarks()
  }, [])

  if (error) return <div className="banner-error">{error}</div>
  if (!data) return <div className="card">Loading unified evaluation benchmarks...</div>

  const detail = data.inspected_model_detail

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <div className="card">
        <div className="card-title">
          <span>Unified Disjoint Parcel vs. Random Split Benchmark (13 Saved Models)</span>
          <span className="badge badge-primary">Selected: {data.selected_model_key}</span>
        </div>
        <p style={{ margin: '0 0 12px', fontSize: '0.85rem', color: 'var(--muted)' }}>
          {data.selection_rationale}
        </p>

        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Model</th>
                <th>Paradigm</th>
                <th>Single Spec</th>
                <th>Val Macro-F1</th>
                <th>Test Macro-F1</th>
                <th>Test OA</th>
                <th>Test AA</th>
                <th>Kappa</th>
                <th>Random F1</th>
                <th>Leakage Gap</th>
                <th>Latency</th>
              </tr>
            </thead>
            <tbody>
              {data.leaderboard.map((row) => (
                <tr
                  key={row.model_key}
                  className={row.model_key === selectedKey ? 'selected-row' : ''}
                  style={{ cursor: 'pointer' }}
                  onClick={() => loadBenchmarks(row.model_key)}
                >
                  <td style={{ fontWeight: 600 }}>
                    {row.display_name}
                    {row.model_key === data.selected_model_key && (
                      <span className="badge badge-success" style={{ marginLeft: 6 }}>Primary</span>
                    )}
                  </td>
                  <td>{row.paradigm}</td>
                  <td>{row.single_spectrum_compatible ? 'Yes' : '9×9 Patch'}</td>
                  <td>{row.val_macro_f1.toFixed(4)}</td>
                  <td style={{ fontWeight: 700 }}>{row.test_macro_f1.toFixed(4)}</td>
                  <td>{(row.test_oa * 100).toFixed(2)}%</td>
                  <td>{(row.test_aa * 100).toFixed(2)}%</td>
                  <td>{row.test_kappa.toFixed(4)}</td>
                  <td style={{ color: 'var(--muted)' }}>{row.random_test_macro_f1.toFixed(4)}</td>
                  <td>
                    <span className="badge badge-danger">+{row.random_to_disjoint_f1_leakage_gap.toFixed(3)}</span>
                  </td>
                  <td className="mono">{row.test_ms_per_sample.toFixed(4)} ms</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div style={{ marginTop: 8, fontSize: '0.78rem', color: 'var(--muted)' }}>
          Click any row to inspect its 16-class Disjoint Parcel Test confusion matrix and per-class F1 scores below.
        </div>
      </div>

      {detail && (
        <div className="grid-2">
          <div className="card">
            <div className="card-title">
              <span>{detail.display_name} — Confusion Matrix</span>
              {loading && <span className="badge badge-primary">Updating...</span>}
            </div>
            <ConfusionMatrixHeatmap
              matrix={detail.test.confusion_matrix}
              classIds={data.class_ids}
              classNames={data.class_names}
            />
          </div>

          <div className="card">
            <div className="card-title">
              <span>Per-Class Test Performance &amp; Top Confusions</span>
              <span className="badge badge-primary">{detail.paradigm}</span>
            </div>
            <div className="table-wrap" style={{ maxHeight: 340, overflowY: 'auto' }}>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Class</th>
                    <th>Precision</th>
                    <th>Recall</th>
                    <th>F1-Score</th>
                    <th>Support</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(detail.test.per_class_metrics).map(([cname, m]) => (
                    <tr key={cname}>
                      <td style={{ fontWeight: 600 }}>{cname}</td>
                      <td>{m.precision.toFixed(3)}</td>
                      <td>{m.recall.toFixed(3)}</td>
                      <td style={{ fontWeight: 700 }}>{m.f1_score.toFixed(3)}</td>
                      <td>{m.support}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {detail.top_test_confusions && detail.top_test_confusions.length > 0 && (
              <div style={{ marginTop: 12 }}>
                <div style={{ fontSize: '0.8rem', fontWeight: 700, marginBottom: 6 }}>Top Misclassification Pairs:</div>
                {detail.top_test_confusions.slice(0, 4).map((c, idx) => (
                  <div key={idx} style={{ fontSize: '0.78rem', color: 'var(--muted)' }}>
                    • {c.true_class_name} → {c.pred_class_name}: {c.count} px ({(c.rate_of_true_class * 100).toFixed(1)}%)
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  )
}
