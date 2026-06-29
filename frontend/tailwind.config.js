/** @type {import('tailwindcss').Config} */
module.exports = {
  content: [
    './src/pages/**/*.{js,ts,jsx,tsx,mdx}',
    './src/components/**/*.{js,ts,jsx,tsx,mdx}',
  ],
  theme: {
    extend: {
      colors: {
        dark: {
          900: '#f8f9fc',
          800: '#f0f2f7',
          700: '#e8eaf0',
          600: '#d8dbe3',
          500: '#c0c4d0',
        },
        accent: {
          blue: '#4a90d9',
          green: '#27ae60',
          red: '#e74c3c',
          orange: '#f39c12',
          purple: '#8e44ad',
        },
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', 'sans-serif'],
        mono: ['JetBrains Mono', 'monospace'],
      },
    },
  },
  plugins: [],
};
