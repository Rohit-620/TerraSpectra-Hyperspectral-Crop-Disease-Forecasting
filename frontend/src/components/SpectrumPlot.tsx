import React, { useMemo, useState } from 'react'

interface SpectrumPlotProps {
  wavelengths: number[]
  reflectance: number[]
  title?: string
}

const KEY_MARKERS = [
  { nm: 531, label: 'PRI 531', color: '#0ea5e9' },
  { nm: 670, label: 'Red 670', color: '#ef4444' },
  { nm: 720, label: 'RedEdge 720', color: '#f97316' },
  { nm: 800, label: 'NIR 800', color: '#10b981' },
  { nm: 1240, label: 'SWIR 1240', color: '#8b5cf6' },
]

export const SpectrumPlot: React.FC<SpectrumPlotProps> = ({
  wavelengths,
  reflectance,
  title = '200-Band Calibrated Reflectance Profile (400–2450 nm)',
}) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null)

  const width = 760
  const height = 270
  const pad = { top: 24, right: 20, bottom: 38, left: 50 }
  const plotW = width - pad.left - pad.right
  const plotH = height - pad.top - pad.bottom

  const minWl = wavelengths.length ? wavelengths[0] : 400
  const maxWl = wavelengths.length ? wavelengths[wavelengths.length - 1] : 2450

  const maxRefl = useMemo(() => {
    if (!reflectance.length) return 1
    const mx = Math.max(...reflectance)
    return Math.min(1.0, Math.max(0.45, Math.ceil(mx * 10) / 10))
  }, [reflectance])

  const xScale = (nm: number) => pad.left + ((nm - minWl) / Math.max(1, maxWl - minWl)) * plotW
  const yScale = (val: number) => pad.top + plotH - (Math.max(0, Math.min(maxRefl, val)) / maxRefl) * plotH

  const pathData = useMemo(() => {
    if (!wavelengths.length || wavelengths.length !== reflectance.length) return ''
    return wavelengths
      .map((wl, i) => `${i === 0 ? 'M' : 'L'} ${xScale(wl).toFixed(1)} ${yScale(reflectance[i]).toFixed(1)}`)
      .join(' ')
  }, [wavelengths, reflectance, maxRefl])

  const areaData = useMemo(() => {
    if (!pathData || !wavelengths.length) return ''
    const xEnd = xScale(wavelengths[wavelengths.length - 1]).toFixed(1)
    const xStart = xScale(wavelengths[0]).toFixed(1)
    const yBase = (pad.top + plotH).toFixed(1)
    return `${pathData} L ${xEnd} ${yBase} L ${xStart} ${yBase} Z`
  }, [pathData, wavelengths])

  const handleMouseMove = (e: React.MouseEvent<SVGSVGElement>) => {
    if (!wavelengths.length) return
    const rect = e.currentTarget.getBoundingClientRect()
    const svgX = ((e.clientX - rect.left) / rect.width) * width
    const targetNm = minWl + ((svgX - pad.left) / plotW) * (maxWl - minWl)
    let best = 0
    let bestDist = Infinity
    for (let i = 0; i < wavelengths.length; i++) {
      const d = Math.abs(wavelengths[i] - targetNm)
      if (d < bestDist) {
        bestDist = d
        best = i
      }
    }
    setHoverIdx(best)
  }

  return (
    <div>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
        <span style={{ fontWeight: 700, fontSize: '0.92rem' }}>{title}</span>
        {hoverIdx !== null && wavelengths[hoverIdx] !== undefined ? (
          <span className="badge badge-primary mono">
            Band {hoverIdx + 1}: {wavelengths[hoverIdx].toFixed(1)} nm | Refl: {reflectance[hoverIdx].toFixed(4)}
          </span>
        ) : (
          <span style={{ fontSize: '0.78rem', color: 'var(--muted)' }}>Hover curve to inspect band</span>
        )}
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        style={{ width: '100%', height: 'auto', display: 'block', background: '#fbfdfc', borderRadius: 8, border: '1px solid var(--border)' }}
        onMouseMove={handleMouseMove}
        onMouseLeave={() => setHoverIdx(null)}
      >
        {/* Spectral Domain Shading: VIS (400-700), NIR (700-1300), SWIR (1300-2450) */}
        <rect x={xScale(400)} y={pad.top} width={Math.max(0, xScale(700) - xScale(400))} height={plotH} fill="#fef9c3" opacity={0.28} />
        <rect x={xScale(700)} y={pad.top} width={Math.max(0, xScale(1300) - xScale(700))} height={plotH} fill="#dcfce7" opacity={0.32} />
        <rect x={xScale(1300)} y={pad.top} width={Math.max(0, xScale(maxWl) - xScale(1300))} height={plotH} fill="#e0f2fe" opacity={0.28} />

        {/* Water vapor absorption bands removed in 200-band corrected product */}
        <rect x={xScale(1355)} y={pad.top} width={Math.max(2, xScale(1420) - xScale(1355))} height={plotH} fill="#94a3b8" opacity={0.22} />
        <rect x={xScale(1800)} y={pad.top} width={Math.max(2, xScale(1940) - xScale(1800))} height={plotH} fill="#94a3b8" opacity={0.22} />

        {/* Y grid lines */}
        {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
          const val = frac * maxRefl
          const y = yScale(val)
          return (
            <g key={frac}>
              <line x1={pad.left} x2={width - pad.right} y1={y} y2={y} stroke="#e2e8f0" strokeDasharray="3 3" />
              <text x={pad.left - 8} y={y + 4} textAnchor="end" fontSize="10" fill="#64748b">
                {val.toFixed(2)}
              </text>
            </g>
          )
        })}

        {/* X ticks */}
        {[400, 700, 1000, 1300, 1600, 1900, 2200, 2450].map((nm) => {
          const x = xScale(nm)
          return (
            <g key={nm}>
              <line x1={x} x2={x} y1={pad.top + plotH} y2={pad.top + plotH + 4} stroke="#94a3b8" />
              <text x={x} y={height - 12} textAnchor="middle" fontSize="10" fill="#64748b">
                {nm} nm
              </text>
            </g>
          )
        })}

        {/* Key diagnostic index markers */}
        {KEY_MARKERS.map((m) => (
          <g key={m.nm}>
            <line x1={xScale(m.nm)} x2={xScale(m.nm)} y1={pad.top} y2={pad.top + plotH} stroke={m.color} strokeWidth={1} strokeDasharray="2 3" opacity={0.7} />
            <text x={xScale(m.nm) + 3} y={pad.top + 11} fontSize="9" fontWeight="600" fill={m.color}>
              {m.label}
            </text>
          </g>
        ))}

        {/* Spectrum area and line */}
        {areaData && <path d={areaData} fill="#0f766e" opacity={0.12} />}
        {pathData && <path d={pathData} fill="none" stroke="#0f766e" strokeWidth={2.2} />}

        {/* Hover crosshair */}
        {hoverIdx !== null && wavelengths[hoverIdx] !== undefined && (
          <g>
            <line
              x1={xScale(wavelengths[hoverIdx])}
              x2={xScale(wavelengths[hoverIdx])}
              y1={pad.top}
              y2={pad.top + plotH}
              stroke="#0f172a"
              strokeWidth={1}
              strokeDasharray="3 2"
            />
            <circle
              cx={xScale(wavelengths[hoverIdx])}
              cy={yScale(reflectance[hoverIdx])}
              r={4.5}
              fill="#0f766e"
              stroke="#ffffff"
              strokeWidth={1.5}
            />
          </g>
        )}

        <text x={14} y={pad.top + plotH / 2} fontSize="10" fill="#475569" transform={`rotate(-90, 14, ${pad.top + plotH / 2})`} textAnchor="middle">
          Reflectance
        </text>
      </svg>

      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 14, marginTop: 8, fontSize: '0.75rem', color: 'var(--muted)' }}>
        <span>VIS (400–700 nm)</span>
        <span>NIR Red-Edge &amp; Plateau (700–1300 nm)</span>
        <span>SWIR (1300–2450 nm)</span>
        <span>Shaded Gray: Atmospheric H₂O absorption gaps</span>
      </div>
    </div>
  )
}
