const API_BASE = '/api';

async function fetchAPI<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${url}`, {
    headers: { 'Content-Type': 'application/json' },
    ...options,
  });
  if (!res.ok) throw new Error(`API error: ${res.status}`);
  return res.json();
}

export interface ModelMetric {
  id: string;
  name: string;
  metrics: Record<string, number>;
}

export interface Movie {
  MovieID: number;
  Title: string;
  Genres: string;
}

export interface Recommendation {
  movie_id: number;
  title: string;
  genres: string;
  predicted_rating: number;
  model_used: string;
  svd_pred: number;
  mlp_pred: number | null;
  act_pred: number | null;
  cf_pred: number | null;
}

export interface UserProfile {
  user_id: number;
  gender: string;
  age: number;
  rating_count: number;
  avg_rating: number;
  activity_index: number;
}

export const api = {
  getMetrics: () => fetchAPI<{ models: ModelMetric[] }>('/models/metrics'),
  getSummary: () => fetchAPI<any>('/project/summary'),
  getMovies: (limit = 100) => fetchAPI<{ movies: Movie[] }>(`/movies?limit=${limit}`),
  searchMovies: (q: string, genre?: string) => {
    const params = new URLSearchParams({ q });
    if (genre) params.set('genre', genre);
    return fetchAPI<{ movies: Movie[] }>(`/movies/search?${params}`);
  },
  getUsers: () => fetchAPI<{ users: any[] }>('/users'),
  getUserProfile: (id: number) => fetchAPI<UserProfile>(`/users/${id}/profile`),
  recommend: (userId: number, modelType = 'auto', topK = 10, preferredGenres?: string[]) =>
    fetchAPI<{ recommendations: Recommendation[] }>('/recommend', {
      method: 'POST',
      body: JSON.stringify({ user_id: userId, model_type: modelType, top_k: topK, preferred_genres: preferredGenres }),
    }),
  predictRating: (userId: number, movieId: number) =>
    fetchAPI<{ predictions: Record<string, number> }>('/predict-rating', {
      method: 'POST',
      body: JSON.stringify({ user_id: userId, movie_id: movieId }),
    }),
};
