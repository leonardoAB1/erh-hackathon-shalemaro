import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import App from './App'
import { Board } from './views/Board'
import './index.css'

const root = document.getElementById('root')
if (root) {
  createRoot(root).render(
    <StrictMode>
      {new URLSearchParams(location.search).has('board') ? <Board />
        : <App />}
    </StrictMode>,
  )
}
