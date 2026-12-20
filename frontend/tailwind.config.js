/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  darkMode: 'class',
  theme: {
    extend: {
      colors: {
        // VoltSense brand palette — engineering blue-green
        brand: {
          50:  '#f0faf9',
          100: '#d3f1ee',
          200: '#a8e3de',
          300: '#72cec8',
          400: '#43b5ae',
          500: '#2a9994',
          600: '#217a76',
          700: '#1c6260',
          800: '#1a4f4d',
          900: '#194241',
          950: '#092625',
        },
        surface: {
          DEFAULT: '#ffffff',
          dark: '#0f1117',
        },
        panel: {
          DEFAULT: '#f8fafc',
          dark: '#1a1d27',
        },
        border: {
          DEFAULT: '#e2e8f0',
          dark: '#2d3148',
        },
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', 'sans-serif'],
        mono: ['JetBrains Mono', 'monospace'],
      },
    },
  },
  plugins: [],
}
