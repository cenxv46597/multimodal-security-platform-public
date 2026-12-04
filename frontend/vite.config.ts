import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import path from 'node:path';

export default defineConfig({
  plugins: [react()],
  publicDir: false,
  build: {
    outDir: path.resolve(__dirname, '../platform_app/web_dist'),
    emptyOutDir: true,
    sourcemap: false,
  },
  server: {
    host: '127.0.0.1',
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8765',
        changeOrigin: false,
      },
      '/sar-coast.webp': 'http://127.0.0.1:8765',
      '/sar-airfield.webp': 'http://127.0.0.1:8765',
      '/sar-bridge.webp': 'http://127.0.0.1:8765',
      '/sar-tankfarm.webp': 'http://127.0.0.1:8765',
    },
  },
});
