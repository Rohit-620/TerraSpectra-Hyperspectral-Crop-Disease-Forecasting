import React, { useState } from 'react'

interface ConfusionMatrixHeatmapProps {
  matrix: number[][]
  classIds: number[]
  classNames: Record<string, string>
}

export const ConfusionMatrixHeatmap: React.FC<ConfusionMatrixHeatmapProps> = ({
  matrix,
  classIds,
  classNames,
}) => {
  const [hovered, setHovered] = useState<{ r: number; c: number; val: number } | null>(null)

  if (!matrix.length) {
    return <div style={{ color: 'var(--muted)' }}>Confusion matrix not available for this model.</div>
  }

  const rowSums = matrix.map((row) => Math.max(1, row.reduce((a, b) => a + b, 0)))

  return (
    <div>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
        <span style={{ fontSize: '0.84rem', fontWeight: 700 }}>16-Class Disjoint Parcel Test Confusion Matrix</span>
        <span className="mono" style={{ fontSize: '0.78rem', color: 'var(--muted)' }}>
          {hovered
            ? `True: ${classNames[String(classIds[hovered.r])]} → Pred: ${classNames[String(classIds[hovered.c])]} (${hovered.val} px)`
            : 'Rows = True Class, Cols = Predicted Class'}
        </span>
      </div>

      <div style={{ overflowX: 'auto' }}>
        <table style={{ borderCollapse: 'collapse', fontSize: '0.72rem', width: '100%' }}>
          <thead>
            <tr>
              <th style={{ padding: '4px 6px', textAlign: 'left', color: 'var(--muted)' }}>True \ Pred</th>
              {classIds.map((cid) => (
                <th key={cid} title={classNames[String(cid)]} style={{ padding: '4px 3px', textAlign: 'center', color: 'var(--muted)' }}>
                  C{cid}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row, r) => (
              <tr key={r}>
                <td style={{ padding: '3px 6px', whiteSpace: 'nowrap', fontWeight: 600 }}>
                  C{classIds[r]} {classNames[String(classIds[r])]?.slice(0, 14)}
                </td>
                {row.map((val, c) => {
                  const norm = val / rowSums[r]
                  const bg =
                    r === c
                      ? `rgba(15, 118, 110, ${Math.max(0.08, norm * 0.9)})`
                      : val > 0
                        ? `rgba(220, 38, 38, ${Math.min(0.75, norm * 0.85)})`
                        : '#f8fafc'
                  const textColor = norm > 0.45 ? '#ffffff' : '#1e293b'
                  return (
                    <td
                      key={c}
                      onMouseEnter={() => setHovered({ r, c, val })}
                      onMouseLeave={() => setHovered(null)}
                      style={{
                        background: bg,
                        color: textColor,
                        textAlign: 'center',
                        padding: '4px 2px',
                        border: '1px solid #e2e8f0',
                        minWidth: 26,
                        cursor: 'default',
                      }}
                    >
                      {val > 0 ? val : ''}
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}
