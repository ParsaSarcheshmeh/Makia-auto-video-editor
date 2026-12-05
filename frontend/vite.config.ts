import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [
    react(),
    tailwindcss(),
  ],
  build: {
    // Two pages: the studio, and the phone app the pairing code opens (`/phone/`).
    rollupOptions: {
      input: {
        main: 'index.html',
        phone: 'phone/index.html',
      },
    },
  },
  server: {
    port: 5173,
    host: true,
    proxy: {
      // xfwd passes the real client address on, so the backend's home-network
      // gate still sees Wi-Fi visitors as guests when they come through Vite.
      '/api': {
        target: 'http://localhost:8000',
        changeOrigin: true,
        xfwd: true,
      },
      '/watch': {
        target: 'http://localhost:8000',
        changeOrigin: true,
        xfwd: true,
      },
      '/ws': {
        target: 'ws://localhost:8000',
        ws: true,
        xfwd: true,
      }
    }
  }
})
