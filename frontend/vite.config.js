import { defineConfig } from 'vite'

export default defineConfig({
  server: {
    proxy: { '/api': process.env.RECAP_API_TARGET || 'http://127.0.0.1:8000' },
  },
  preview: {
    proxy: { '/api': process.env.RECAP_API_TARGET || 'http://127.0.0.1:8000' },
  },
})
