import type { Metadata } from 'next';
import './globals.css';

export const metadata: Metadata = {
  title: 'Movie Recommendation System',
  description: 'Hybrid movie rating prediction and recommendation system',
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen text-gray-800">{children}</body>
    </html>
  );
}
