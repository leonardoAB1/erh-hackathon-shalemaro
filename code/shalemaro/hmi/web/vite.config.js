import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// The HMI server (FastAPI) listens on 8000; dev and preview proxy to it.
const SERVER = 'http://localhost:8000'
const proxy = {
  '/ws': { target: SERVER, ws: true },
  '/stream': { target: SERVER },
  '/api': { target: SERVER },
}

export default defineConfig({
  plugins: [react()],
  server: { proxy },
  preview: { proxy },
})
