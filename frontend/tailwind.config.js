/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      colors: {
        canvas: '#F4F5F2',
        surface: '#FFFFFF',
        subtle: '#F9FAF8',
        ink: '#202923',
        muted: '#69736D',
        accent: '#315B4B',
        hairline: '#DDE2DC',
        failure: '#B5473C',
        warning: '#B98532',
        normal: '#47785C',
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', '-apple-system', 'Segoe UI', 'Roboto', 'sans-serif'],
        mono: ['ui-monospace', 'SFMono-Regular', 'Menlo', 'Monaco', 'Consolas', 'monospace'],
      },
    },
  },
  plugins: [],
}
