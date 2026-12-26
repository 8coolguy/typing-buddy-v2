import basicSsl from '@vitejs/plugin-basic-ssl'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// Cross-origin isolation lets onnxruntime-web use multithreaded WASM.
const isolation = { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp' }

// HTTPS=1 serves over https with a self-signed certificate, so the camera works when the page is
// opened from another computer by IP (browsers only allow the camera on localhost or https).
const https = process.env.HTTPS === '1'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react(), ...(https ? [basicSsl()] : [])],
  // onnxruntime-web loads its .wasm files relative to its own module; pre-bundling breaks that path.
  optimizeDeps: { exclude: ['onnxruntime-web'] },
  // The auth/API server (../server) runs on its own port; proxying keeps it same-origin, so the
  // session cookie is first-party and OAuth callbacks land on this origin.
  server: { headers: isolation, proxy: { '/api': 'http://localhost:8787' } },
  preview: { headers: isolation },
})
