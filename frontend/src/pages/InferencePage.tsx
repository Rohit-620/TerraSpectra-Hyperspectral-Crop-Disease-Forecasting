import React, { useEffect, useState } from 'react'
import {
  apiClient,
  BatchInferenceResponse,
  ModelMetadataResponse,
  PixelInferenceResponse,
  ScenePreviewResponse,
} from '../api/client'
import { PredictionPanel } from '../components/PredictionPanel'
import { SceneExplorerCanvas } from '../components/SceneExplorerCanvas'
import { SpectrumPlot } from '../components/SpectrumPlot'

interface InferencePageProps {
  metadata: ModelMetadataResponse | null
  scenePreview: ScenePreviewResponse | null
}

export const InferencePage: React.FC<InferencePageProps> = ({ metadata, scenePreview }) => {
  const [coord, setCoord] = useState<[number, number]>([72, 72])
  const [modelKey, setModelKey] = useState<string>('')
  const [wavelengths, setWavelengths] = useState<number[]>([])
  const [reflectance, setReflectance] = useState<number[]>([])
  const [prediction, setPrediction] = useState<PixelInferenceResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const [customJson, setCustomJson] = useState('')
  const [inputUnit, setInputUnit] = useState<'reflectance' | 'dn' | 'auto'>('reflectance')

  const [batchResult, setBatchResult] = useState<BatchInferenceResponse | null>(null)
  const [batchLoading, setBatchLoading] = useState(false)
  const [batchError, setBatchError] = useState<string | null>(null)

  useEffect(() => {
    if (metadata?.active_model_key && !modelKey) {
      setModelKey(metadata.active_model_key)
    }
  }, [metadata, modelKey])

  const runCoordinateInference = async (x: number, y: number, overrideModelKey?: string) => {
    setCoord([x, y])
    setLoading(true)
    setError(null)
    try {
      const selectedModel = overrideModelKey ?? (modelKey || undefined)
      const [specRes, predRes] = await Promise.all([
        apiClient.getPixelSpectrum(x, y),
        apiClient.predictPixel({ pixel_coord: [x, y], top_k: 5, model_key: selectedModel }),
      ])
      setWavelengths(specRes.wavelengths_nm)
      setReflectance(specRes.reflectance)
      setPrediction(predRes)
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    if (scenePreview?.available) {
      const defaultCoord = scenePreview.sample_coords_by_class?.['11'] ?? [72, 72]
      runCoordinateInference(defaultCoord[0], defaultCoord[1])
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [scenePreview?.available])

  const handleRunCustomSpectrum = async () => {
    setLoading(true)
    setError(null)
    try {
      const parsed = customJson
        .replace(/[\[\]]/g, '')
        .split(/[\s,]+/)
        .filter(Boolean)
        .map(Number)
      const res = await apiClient.predictPixel({
        reflectance: parsed,
        input_unit: inputUnit,
        top_k: 5,
        model_key: modelKey || undefined,
      })
      setReflectance(
        inputUnit === 'dn' || (inputUnit === 'auto' && parsed.some((v) => v > 1.0))
          ? parsed.map((v) => Math.max(0, Math.min(1, v / 10000)))
          : parsed,
      )
      setPrediction(res)
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setLoading(false)
    }
  }

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (!file) return
    const reader = new FileReader()
    reader.onload = () => {
      if (typeof reader.result === 'string') {
        setCustomJson(reader.result.trim())
      }
    }
    reader.readAsText(file)
  }

  const handleRunSampleBatch = async () => {
    if (!scenePreview?.sample_coords_by_class) return
    setBatchLoading(true)
    setBatchError(null)
    try {
      const entries = Object.entries(scenePreview.sample_coords_by_class).slice(0, 8)
      const pixels = entries.map(([cid, [x, y]]) => ({ id: Number(cid), coord: [x, y] as [number, number] }))
      const res = await apiClient.predictBatch({
        pixels,
        top_k: 3,
        model_key: modelKey || undefined,
      })
      setBatchResult(res)
    } catch (err) {
      setBatchError(err instanceof Error ? err.message : String(err))
    } finally {
      setBatchLoading(false)
    }
  }

  const sampleClasses = scenePreview?.sample_coords_by_class ? Object.entries(scenePreview.sample_coords_by_class) : []

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <div className="card" style={{ display: 'flex', flexWrap: 'wrap', gap: 12, alignItems: 'flex-end', justifyContent: 'space-between' }}>
        <div style={{ minWidth: 260, flex: '1 1 260px' }}>
          <label className="field-label" htmlFor="model-select">
            Active Single-Spectrum Classifier
          </label>
          <select
            id="model-select"
            className="select"
            value={modelKey}
            onChange={(e) => {
              const next = e.target.value
              setModelKey(next)
              if (scenePreview?.available) {
                runCoordinateInference(coord[0], coord[1], next)
              }
            }}
          >
            {(metadata?.available_single_spectrum_models || []).map((m) => (
              <option key={m.model_key} value={m.model_key}>
                {m.display_name} ({m.paradigm} — Test Macro-F1: {m.test_macro_f1?.toFixed(4) ?? '—'})
              </option>
            ))}
          </select>
        </div>

        <div style={{ display: 'flex', gap: 8, alignItems: 'flex-end', flexWrap: 'wrap' }}>
          <div>
            <label className="field-label" htmlFor="coord-x">X (Col 0–144)</label>
            <input
              id="coord-x"
              type="number"
              className="input"
              style={{ width: 95 }}
              min={0}
              max={144}
              value={coord[0]}
              onChange={(e) => setCoord([Number(e.target.value), coord[1]])}
            />
          </div>
          <div>
            <label className="field-label" htmlFor="coord-y">Y (Row 0–144)</label>
            <input
              id="coord-y"
              type="number"
              className="input"
              style={{ width: 95 }}
              min={0}
              max={144}
              value={coord[1]}
              onChange={(e) => setCoord([coord[0], Number(e.target.value)])}
            />
          </div>
          <button
            type="button"
            className="btn btn-primary"
            onClick={() => runCoordinateInference(coord[0], coord[1])}
            disabled={loading}
          >
            Classify Pixel
          </button>
        </div>
      </div>

      <div className="grid-2">
        <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          <div className="card-title">
            <span>Indian Pines Scene Picker (145 × 145)</span>
            <span className="mono" style={{ fontSize: '0.78rem', color: 'var(--muted)' }}>
              Click any pixel
            </span>
          </div>
          <SceneExplorerCanvas
            preview={scenePreview}
            selectedCoord={coord}
            onSelectCoord={(x, y) => runCoordinateInference(x, y)}
          />

          {sampleClasses.length > 0 && (
            <div>
              <div style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--muted)', marginBottom: 6 }}>
                Jump to Labeled Crop Parcel Centroid:
              </div>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                {sampleClasses.map(([cid, [sx, sy]]) => (
                  <button
                    key={cid}
                    type="button"
                    className="btn"
                    style={{ padding: '4px 8px', fontSize: '0.73rem' }}
                    onClick={() => runCoordinateInference(sx, sy)}
                  >
                    {scenePreview?.class_names[Number(cid)]}
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>

        <PredictionPanel result={prediction} loading={loading} error={error} />
      </div>

      <div className="card">
        <SpectrumPlot wavelengths={wavelengths} reflectance={reflectance} />
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-title">
            <span>Custom 200-Band Spectrum Input / Upload</span>
            <select
              className="select"
              style={{ width: 140 }}
              value={inputUnit}
              onChange={(e) => setInputUnit(e.target.value as 'reflectance' | 'dn' | 'auto')}
            >
              <option value="reflectance">Reflectance [0–1]</option>
              <option value="dn">Raw DN [0–10000]</option>
              <option value="auto">Auto-Detect</option>
            </select>
          </div>
          <p style={{ margin: '0 0 8px', fontSize: '0.82rem', color: 'var(--muted)' }}>
            Paste 200 comma/space-separated reflectance values (or upload a `.txt`/`.csv`/`.json` file), or copy the active pixel spectrum to modify and test edge validation.
          </p>
          <textarea
            className="textarea"
            rows={4}
            placeholder="0.12, 0.13, 0.14, ... (200 bands)"
            value={customJson}
            onChange={(e) => setCustomJson(e.target.value)}
          />
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, marginTop: 10 }}>
            <button type="button" className="btn btn-primary" onClick={handleRunCustomSpectrum} disabled={loading}>
              Run Spectrum Inference
            </button>
            <button
              type="button"
              className="btn"
              onClick={() => setCustomJson(reflectance.map((v) => v.toFixed(4)).join(', '))}
              disabled={!reflectance.length}
            >
              Load Current Pixel
            </button>
            <label className="btn" style={{ cursor: 'pointer' }}>
              Upload File
              <input type="file" accept=".txt,.csv,.json" hidden onChange={handleFileUpload} />
            </label>
          </div>
        </div>

        <div className="card">
          <div className="card-title">
            <span>Multi-Pixel Batch Inference Verification</span>
            <button type="button" className="btn btn-primary" onClick={handleRunSampleBatch} disabled={batchLoading || !scenePreview?.available}>
              {batchLoading ? 'Running...' : 'Run 8-Class Parcel Batch'}
            </button>
          </div>
          {batchError && <div className="banner-error">{batchError}</div>}
          {batchResult ? (
            <div>
              <div style={{ fontSize: '0.82rem', marginBottom: 8 }}>
                <strong>Model:</strong> {batchResult.model_display_name} |{' '}
                <strong>Processed:</strong> {batchResult.total_pixels_processed} px |{' '}
                <strong>Mean Latency:</strong> {batchResult.mean_latency_per_pixel_us.toFixed(1)} µs/px
              </div>
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>ID</th>
                      <th>Ground Truth</th>
                      <th>Predicted</th>
                      <th>Conf.</th>
                      <th>Aux DSI</th>
                    </tr>
                  </thead>
                  <tbody>
                    {batchResult.results.map((r) => (
                      <tr key={r.id}>
                        <td className="mono">{r.id}</td>
                        <td>{r.ground_truth_class_name ?? '—'}</td>
                        <td style={{ fontWeight: 600 }}>{r.predicted_class_name}</td>
                        <td className="mono">{(r.confidence * 100).toFixed(1)}%</td>
                        <td className="mono">{r.dsi.toFixed(3)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          ) : (
            <p style={{ margin: 0, fontSize: '0.84rem', color: 'var(--muted)' }}>
              Run a batch sweep across 8 distinct Indian Pines crop parcels via `POST /predict/batch` to verify throughput and per-class predictions.
            </p>
          )}
        </div>
      </div>
    </div>
  )
}
