import { defineConfig } from 'vite'

export default defineConfig(({ mode }) => {
  if (mode === 'loader') {
    return {
      build: {
        emptyOutDir: true,
        lib: {
          entry: 'src/loader.ts',
          name: 'ShoppingAssistant',
          formats: ['iife'],
          fileName: () => 'widget.js',
        },
      },
    }
  }

  return {
    base: '/widget/',
    build: {
      emptyOutDir: false,
      rolldownOptions: { input: 'chat.html' },
    },
  }
})
