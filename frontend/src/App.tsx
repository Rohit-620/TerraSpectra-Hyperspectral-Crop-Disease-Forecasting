import React, { useEffect, useState } from 'react'
import { Activity, BarChart3, Crosshair, Layers, ShieldAlert } from 'lucide-react'
import {
  apiClient,
  DatasetOverviewResponse,
  HealthResponse,
  ModelMetadataResponse,
  ScenePreviewResponse,
} from './api/client'
import { BenchmarksPage } from './pages/BenchmarksPage'
import { GovernancePage } from './pages/GovernancePage'
import { InferencePage } from './pages/InferencePage'
import { OverviewPage } from './pages/OverviewPage'

type TabId = 'overview' | 'inference' | 'benchmarks' | 'governance'

export const App: React.FC = () => {
  const [tab, setTab] = useState<TabId>('inference')
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [metadata, setMetadata] = useState<ModelMetadataResponse | null>(null)
  const [dataset, setDataset] = useState<DatasetOverviewResponse | null>(null)
  const [scenePreview, setScenePreview] = useState<ScenePreviewResponse | null>(null)
  const [connError, setConnError] = useState<string | null>(null)

  useEffect(() => {
    const init = async () => {
      try {
        const [h, m, d, s] = await Promise.all([
          apiClient.getHealth(),
          apiClient.getModelMetadata(),
          apiClient.getDatasetOverview(),
          apiClient.getScenePreview(),
        ])
        setHealth(h)
        setMetadata(m)
        setDataset(d)
        setScenePreview(s)
        setConnError(null)
      } catch (err) {
        setConnError(err instanceof Error ? err.message : 'Unable to reach TerraSpectra FastAPI backend.')
      }
    }
    init()
  }, [])

  const dotClass = connError ? 'dot error' : health?.status === 'healthy' ? 'dot' : 'dot degraded'

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-icon">
            <Layers size={20} />
          </div>
          <div>
            <h1>TerraSpectra</h1>
            <p>Hyperspectral Crop Classification &amp; Spectral Stress Analytics</p>
          </div>
        </div>

        <div className="health-pill">
          <span className={dotClass} />
          <span>
            {connError
              ? 'Backend Offline'
              : health
                ? `${health.status.toUpperCase()} • ${health.active_model_name ?? 'No Model'}`
                : 'Connecting...'}
          </span>
        </div>
      </header>

      <nav className="nav-tabs" aria-label="Primary Navigation">
        <button
          type="button"
          className={`nav-tab ${tab === 'overview' ? 'active' : ''}`}
          onClick={() => setTab('overview')}
        >
          <Activity size={16} />
          Overview &amp; Dataset
        </button>
        <button
          type="button"
          className={`nav-tab ${tab === 'inference' ? 'active' : ''}`}
          onClick={() => setTab('inference')}
        >
          <Crosshair size={16} />
          Pixel &amp; Scene Inference
        </button>
        <button
          type="button"
          className={`nav-tab ${tab === 'benchmarks' ? 'active' : ''}`}
          onClick={() => setTab('benchmarks')}
        >
          <BarChart3 size={16} />
          Model Benchmarks &amp; Leakage Audit
        </button>
        <button
          type="button"
          className={`nav-tab ${tab === 'governance' ? 'active' : ''}`}
          onClick={() => setTab('governance')}
        >
          <ShieldAlert size={16} />
          Agronomic DSS &amp; Drift Audit
        </button>
      </nav>

      <main className="main-content">
        {connError && (
          <div className="banner-error">
            <strong>Backend Connection Error:</strong> {connError}. Start FastAPI via{' '}
            <code>uvicorn app.api:app --host 0.0.0.0 --port 8000</code>.
          </div>
        )}

        {tab === 'overview' && <OverviewPage health={health} metadata={metadata} dataset={dataset} />}
        {tab === 'inference' && <InferencePage metadata={metadata} scenePreview={scenePreview} />}
        {tab === 'benchmarks' && <BenchmarksPage />}
        {tab === 'governance' && <GovernancePage />}
      </main>
    </div>
  )
}

export default App
