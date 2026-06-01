import { useState } from 'react'
import EmotionResult from './components/EmotionResult'

const API_BASE_URL = 'http://localhost:8000'
const MYMEMORY_API_URL = 'https://api.mymemory.translated.net/get'

const translateToEnglish = async (sourceText) => {
  const url = `${MYMEMORY_API_URL}?q=${encodeURIComponent(sourceText)}&langpair=es|en`
  const response = await fetch(url)

  if (!response.ok) {
    throw new Error('No fue posible traducir el texto antes del análisis.')
  }

  const data = await response.json()
  const translatedText = data?.responseData?.translatedText?.trim()

  if (!translatedText) {
    throw new Error('La traducción no devolvió un texto válido.')
  }

  return translatedText
}

function App() {
  const [text, setText] = useState('')
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const handleSubmit = async (event) => {
    event.preventDefault()
    setError('')
    setLoading(true)
    setResult(null)

    try {
      const translatedText = await translateToEnglish(text)

      const response = await fetch(`${API_BASE_URL}/predict`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ text: translatedText }),
      })

      if (!response.ok) {
        const detail = await response.json().catch(() => null)
        throw new Error(detail?.detail || 'No fue posible analizar el texto.')
      }

      const data = await response.json()
      setResult(data)
    } catch (requestError) {
      setError(requestError.message || 'Error inesperado al consultar la API.')
    } finally {
      setLoading(false)
    }
  }

  return (
    <main className="app-shell">
      <section className="hero-card">
        <div className="hero-copy">
          <span className="eyebrow">LSTM + FastAPI + React</span>
          <h1>Analizador de Emociones</h1>
          <p>
            Escribe una oración y el modelo detectará la emoción predominante con
            su nivel de confianza y el desglose completo por categoría.
          </p>
        </div>

        <form className="analyzer-form" onSubmit={handleSubmit}>
          <label htmlFor="emotion-text">Texto a analizar</label>
          <textarea
            id="emotion-text"
            value={text}
            onChange={(event) => setText(event.target.value)}
            placeholder="Ejemplo: Me siento muy feliz de verte hoy..."
            rows={6}
          />
          <button type="submit" disabled={loading || !text.trim()}>
            {loading ? 'Analizando...' : 'Analizar'}
          </button>
        </form>

        {error ? <div className="error-banner">{error}</div> : null}
        {loading ? <div className="loading-state">Consultando el modelo...</div> : null}
        {result ? <EmotionResult result={result} /> : null}
      </section>
    </main>
  )
}

export default App
