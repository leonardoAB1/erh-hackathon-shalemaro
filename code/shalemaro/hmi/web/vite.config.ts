import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// The HMI server (FastAPI, `pixi run hmi --fake`) listens on 8000.
// HMI_SERVER overrides it, for example http://127.0.0.1:8765.
const SERVER = process.env.HMI_SERVER ?? 'http://127.0.0.1:8000'
const proxy = {
  '/ws': { target: SERVER, ws: true },
  '/stream': { target: SERVER },
  '/api': { target: SERVER },
}

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: { proxy },
  preview: { proxy },
})
