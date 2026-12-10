import React, { useEffect, useRef, useState } from 'react'
import { ScenePreviewResponse } from '../api/client'

interface SceneExplorerCanvasProps {
  preview: ScenePreviewResponse | null
  selectedCoord: [number, number]
  onSelectCoord: (x: number, y: number) => void
}

const CLASS_PALETTE: [number, number, number][] = [
  [24, 32, 28],
  [230, 25, 75],
  [60, 180, 75],
  [255, 225, 25],
  [0, 130, 200],
  [245, 130, 48],
  [145, 30, 180],
  [70, 240, 240],
  [240, 50, 230],
  [210, 245, 60],
  [250, 190, 212],
  [0, 128, 128],
  [220, 190, 255],
  [170, 110, 40],
  [255, 250, 200],
  [128, 0, 0],
  [170, 255, 195],
]

type LayerMode = 'gt' | 'rgb' | 'ndvi'

export const SceneExplorerCanvas: React.FC<SceneExplorerCanvasProps> = ({
  preview,
  selectedCoord,
  onSelectCoord,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const [layer, setLayer] = useState<LayerMode>('gt')
  const [hoverInfo, setHoverInfo] = useState<{ x: number; y: number; classId: number } | null>(null)

  useEffect(() => {
    if (!preview?.available || !canvasRef.current) return
    const canvas = canvasRef.current
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    const { width, height, gt_flat, ndvi_flat, rgb_u8_b64 } = preview
    const imgData = ctx.createImageData(width, height)
    const data = imgData.data

    if (layer === 'rgb' && rgb_u8_b64) {
      const binStr = atob(rgb_u8_b64)
      for (let i = 0; i < width * height; i++) {
        data[i * 4] = binStr.charCodeAt(i * 3)
        data[i * 4 + 1] = binStr.charCodeAt(i * 3 + 1)
        data[i * 4 + 2] = binStr.charCodeAt(i * 3 + 2)
        data[i * 4 + 3] = 255
      }
    } else if (layer === 'ndvi' && ndvi_flat) {
      for (let i = 0; i < width * height; i++) {
        const v = Math.max(0, Math.min(1, (ndvi_flat[i] + 0.1) / 0.9))
        data[i * 4] = Math.round(215 * (1 - v) + 20 * v)
        data[i * 4 + 1] = Math.round(90 * (1 - v) + 170 * v)
        data[i * 4 + 2] = Math.round(60 * (1 - v) + 60 * v)
        data[i * 4 + 3] = 255
      }
    } else if (gt_flat) {
      for (let i = 0; i < width * height; i++) {
        const cid = gt_flat[i] ?? 0
        const [r, g, b] = CLASS_PALETTE[cid] || [120, 120, 120]
        data[i * 4] = r
        data[i * 4 + 1] = g
        data[i * 4 + 2] = b
        data[i * 4 + 3] = 255
      }
    }

    ctx.putImageData(imgData, 0, 0)
  }, [preview, layer])

  if (!preview?.available) {
    return (
      <div className="banner-note">
        Interactive scene raster is unavailable because raw Indian Pines `.mat` files are not cached on the server.
      </div>
    )
  }

  const getCoordFromEvent = (e: React.MouseEvent<HTMLCanvasElement>): [number, number] => {
    const rect = e.currentTarget.getBoundingClientRect()
    const x = Math.max(0, Math.min(preview.width - 1, Math.floor(((e.clientX - rect.left) / rect.width) * preview.width)))
    const y = Math.max(0, Math.min(preview.height - 1, Math.floor(((e.clientY - rect.top) / rect.height) * preview.height)))
    return [x, y]
  }

  const selLeftPct = ((selectedCoord[0] + 0.5) / preview.width) * 100
  const selTopPct = ((selectedCoord[1] + 0.5) / preview.height) * 100

  return (
    <div>
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
        <div style={{ display: 'flex', gap: 6 }}>
          {(['gt', 'rgb', 'ndvi'] as LayerMode[]).map((m) => (
            <button
              key={m}
              type="button"
              className={`btn ${layer === m ? 'btn-primary' : ''}`}
              onClick={() => setLayer(m)}
              style={{ padding: '5px 10px', fontSize: '0.78rem' }}
            >
              {m === 'gt' ? 'Ground Truth (16 Classes)' : m === 'rgb' ? 'False/True RGB' : 'NDVI Biomass'}
            </button>
          ))}
        </div>
        <span className="mono" style={{ fontSize: '0.78rem', color: 'var(--muted)' }}>
          {hoverInfo
            ? `(${hoverInfo.x}, ${hoverInfo.y}): ${preview.class_names[hoverInfo.classId] || 'Unknown'}`
            : `Selected: (${selectedCoord[0]}, ${selectedCoord[1]})`}
        </span>
      </div>

      <div style={{ position: 'relative', width: '100%', maxWidth: 360, aspectRatio: '1 / 1', margin: '0 auto', borderRadius: 8, overflow: 'hidden', border: '1px solid var(--border)' }}>
        <canvas
          ref={canvasRef}
          width={preview.width}
          height={preview.height}
          style={{ width: '100%', height: '100%', imageRendering: 'pixelated', cursor: 'crosshair', display: 'block' }}
          onClick={(e) => {
            const [x, y] = getCoordFromEvent(e)
            onSelectCoord(x, y)
          }}
          onMouseMove={(e) => {
            const [x, y] = getCoordFromEvent(e)
            const cid = preview.gt_flat ? preview.gt_flat[y * preview.width + x] ?? 0 : 0
            setHoverInfo({ x, y, classId: cid })
          }}
          onMouseLeave={() => setHoverInfo(null)}
        />
        {/* Crosshair on selected pixel */}
        <div
          style={{
            position: 'absolute',
            left: `${selLeftPct}%`,
            top: `${selTopPct}%`,
            width: 14,
            height: 14,
            transform: 'translate(-50%, -50%)',
            border: '2px solid #ffffff',
            boxShadow: '0 0 0 1.5px #0f172a',
            borderRadius: '50%',
            pointerEvents: 'none',
          }}
        />
      </div>
    </div>
  )
}
