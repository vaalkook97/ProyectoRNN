import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'

const EMOJI_MAP = {
  joy: '😊',
  anger: '😠',
  sadness: '😢',
  fear: '😨',
  love: '😍',
  surprise: '😲',
}

function EmotionResult({ result }) {
  const chartData = Object.entries(result.all_scores || {}).map(([emotion, score]) => ({
    emotion,
    score: Number(score),
  }))

  return (
    <section className="result-panel" aria-live="polite">
      <div className="result-summary">
        <div>
          <span className="result-label">Emoción detectada</span>
          <h2>
            <span className="result-emoji">{EMOJI_MAP[result.emotion] || result.emoji || '✨'}</span>
            {result.emotion}
          </h2>
        </div>
        <div className="confidence-pill">
          {Math.round(result.confidence * 100)}% de confianza
        </div>
      </div>

      <div className="chart-card">
        <h3>Puntajes por emoción</h3>
        <ResponsiveContainer width="100%" height={280}>
          <BarChart data={chartData}>
            <CartesianGrid strokeDasharray="3 3" vertical={false} />
            <XAxis dataKey="emotion" tickLine={false} axisLine={false} />
            <YAxis tickLine={false} axisLine={false} domain={[0, 1]} />
            <Tooltip formatter={(value) => [Number(value).toFixed(3), 'Score']} />
            <Bar dataKey="score" fill="#d97706" radius={[8, 8, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </div>
    </section>
  )
}

export default EmotionResult
