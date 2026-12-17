import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  // onnxruntime-web loads its .wasm files relative to its own module; pre-bundling breaks that path.
  optimizeDeps: { exclude: ['onnxruntime-web'] },
  // Cross-origin isolation lets onnxruntime-web use multithreaded WASM.
  server: {
    headers: { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp' },
  },
  preview: {
    headers: { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp' },
  },
})
