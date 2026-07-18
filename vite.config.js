import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

import { cloudflare } from "@cloudflare/vite-plugin";

export default defineConfig({
  plugins: [react(), cloudflare()],
  // NEW cache dir — completely bypasses the stale mobilenet vite cache
  // that causes: "does not provide an export named 'default'"
  cacheDir: '.vite-cache-v3',
  optimizeDeps: {
    force: true,
    exclude: ['@tensorflow-models/mobilenet'],
  },
  server: {
    hmr: {
      // Fix: WebSocket HMR connection failed (code 400) when accessing
      // dev server from another device on the same network
      clientPort: 5173,
    },
    headers: {
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'require-corp',
    }
  },
  preview: {
    headers: {
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'require-corp',
    }
  }
})