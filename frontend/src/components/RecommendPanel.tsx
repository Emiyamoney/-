'use client';

import { useState, useEffect } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { api, Recommendation, UserProfile } from '@/lib/api';
import { ScrollReveal } from './ScrollReveal';
import ReactECharts from 'echarts-for-react';

const MODEL_OPTIONS = [
  { value: 'auto', label: 'Auto (SVD+MLP)' },
  { value: 'svd', label: 'SVD Baseline' },
  { value: 'mlp', label: 'SVD + MLP Residual' },
  { value: 'activity', label: 'Activity-Weighted MLP' },
  { value: 'cf', label: 'UserCF KNN' },
];

const GENRES = [
  'Action', 'Comedy', 'Drama', 'Romance', 'Sci-Fi', 'Thriller',
  'Animation', 'Adventure', 'Horror', 'Crime', 'Documentary',
];

const MODEL_COLORS: Record<string, string> = {
  svd_baseline: '#f39c12',
  mlp_residual: '#27ae60',
  activity_mlp: '#e74c3c',
  cf_userknn: '#4a90d9',
};

const GENRE_COLORS: Record<string, string> = {
  Action: 'bg-red-100 text-red-600',
  Comedy: 'bg-yellow-100 text-yellow-700',
  Drama: 'bg-blue-100 text-blue-600',
  Romance: 'bg-pink-100 text-pink-600',
  'Sci-Fi': 'bg-purple-100 text-purple-600',
  Thriller: 'bg-gray-200 text-gray-700',
  Animation: 'bg-green-100 text-green-600',
  Adventure: 'bg-orange-100 text-orange-600',
  Horror: 'bg-red-50 text-red-700',
  Crime: 'bg-indigo-100 text-indigo-600',
  Documentary: 'bg-teal-100 text-teal-600',
};

export function RecommendPanel() {
  const [userId, setUserId] = useState<number>(1);
  const [modelType, setModelType] = useState('auto');
  const [topK, setTopK] = useState(10);
  const [selectedGenres, setSelectedGenres] = useState<string[]>([]);
  const [recommendations, setRecommendations] = useState<Recommendation[]>([]);
  const [loading, setLoading] = useState(false);
  const [userProfile, setUserProfile] = useState<UserProfile | null>(null);

  useEffect(() => {
    api.getUserProfile(userId)
      .then(setUserProfile)
      .catch(() => setUserProfile(null));
  }, [userId]);

  const handleRecommend = async () => {
    setLoading(true);
    try {
      const data = await api.recommend(userId, modelType, topK, selectedGenres.length ? selectedGenres : undefined);
      setRecommendations(data.recommendations);
    } catch (e) {
      console.error(e);
    } finally {
      setLoading(false);
    }
  };

  const toggleGenre = (g: string) => {
    setSelectedGenres((prev) =>
      prev.includes(g) ? prev.filter((x) => x !== g) : [...prev, g]
    );
  };

  const ratingBarOption = recommendations.length > 0 ? {
    backgroundColor: 'transparent',
    tooltip: { trigger: 'axis' },
    grid: { left: '3%', right: '4%', bottom: '10%', top: '5%', containLabel: true },
    xAxis: {
      type: 'category',
      data: recommendations.map((r, i) => `#${i + 1}`),
      axisLabel: { color: '#666', fontSize: 12 },
      axisLine: { lineStyle: { color: '#ddd' } },
    },
    yAxis: {
      type: 'value',
      min: 1,
      max: 5,
      axisLabel: { color: '#666' },
      splitLine: { lineStyle: { color: '#f0f0f0' } },
    },
    series: [
      {
        name: 'SVD',
        type: 'bar',
        data: recommendations.map((r) => r.svd_pred || 0),
        itemStyle: { color: MODEL_COLORS.svd_baseline, borderRadius: [3, 3, 0, 0] },
        barWidth: '15%',
      },
      {
        name: 'MLP',
        type: 'bar',
        data: recommendations.map((r) => r.mlp_pred || 0),
        itemStyle: { color: MODEL_COLORS.mlp_residual, borderRadius: [3, 3, 0, 0] },
        barWidth: '15%',
      },
    ],
    legend: {
      data: ['SVD', 'MLP'],
      textStyle: { color: '#666' },
      bottom: 0,
    },
  } : null;

  return (
    <div className="space-y-8">
      <ScrollReveal>
        <div className="glass-card rounded-2xl p-8 glow-border">
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
            <div>
              <label className="block text-sm font-medium text-gray-500 mb-2">User ID</label>
              <input
                type="number"
                value={userId}
                onChange={(e) => setUserId(Number(e.target.value))}
                className="w-full bg-white border border-gray-200 rounded-xl px-4 py-3 text-gray-800 focus:border-accent-blue focus:ring-2 focus:ring-accent-blue/20 outline-none transition-all text-lg"
              />
              {userProfile && (
                <div className="mt-3 text-xs text-gray-400 space-y-1 bg-gray-50 rounded-lg p-3">
                  <p><span className="text-gray-500">Gender:</span> <span className="text-gray-700 font-medium">{userProfile.gender}</span> &nbsp; <span className="text-gray-500">Age:</span> <span className="text-gray-700 font-medium">{userProfile.age}</span></p>
                  <p><span className="text-gray-500">Ratings:</span> <span className="text-gray-700 font-medium">{userProfile.rating_count}</span> &nbsp; <span className="text-gray-500">Activity:</span> <span className="text-gray-700 font-medium">{userProfile.activity_index.toFixed(3)}</span></p>
                </div>
              )}
            </div>

            <div>
              <label className="block text-sm font-medium text-gray-500 mb-2">Model</label>
              <select
                value={modelType}
                onChange={(e) => setModelType(e.target.value)}
                className="w-full bg-white border border-gray-200 rounded-xl px-4 py-3 text-gray-800 focus:border-accent-blue focus:ring-2 focus:ring-accent-blue/20 outline-none transition-all"
              >
                {MODEL_OPTIONS.map((o) => (
                  <option key={o.value} value={o.value}>{o.label}</option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-sm font-medium text-gray-500 mb-2">Top K</label>
              <input
                type="number"
                value={topK}
                min={1}
                max={50}
                onChange={(e) => setTopK(Number(e.target.value))}
                className="w-full bg-white border border-gray-200 rounded-xl px-4 py-3 text-gray-800 focus:border-accent-blue focus:ring-2 focus:ring-accent-blue/20 outline-none transition-all text-lg"
              />
            </div>

            <div className="flex items-end">
              <button
                onClick={handleRecommend}
                disabled={loading}
                className="w-full bg-accent-blue hover:bg-blue-600 text-white font-semibold py-3 rounded-xl transition-all disabled:opacity-50 shadow-lg shadow-accent-blue/20 text-lg"
              >
                {loading ? (
                  <span className="flex items-center justify-center gap-2">
                    <svg className="animate-spin h-5 w-5" viewBox="0 0 24 24"><circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" fill="none"/><path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z"/></svg>
                    Generating...
                  </span>
                ) : 'Generate'}
              </button>
            </div>
          </div>

          <div className="mt-6">
            <label className="block text-sm font-medium text-gray-500 mb-3">Preferred Genres (optional filter)</label>
            <div className="flex flex-wrap gap-2">
              {GENRES.map((g) => (
                <button
                  key={g}
                  onClick={() => toggleGenre(g)}
                  className={`px-4 py-2 rounded-full text-sm font-medium transition-all ${
                    selectedGenres.includes(g)
                      ? 'bg-accent-blue text-white shadow-md'
                      : 'bg-gray-100 text-gray-500 hover:bg-gray-200 hover:text-gray-700'
                  }`}
                >
                  {g}
                </button>
              ))}
            </div>
          </div>
        </div>
      </ScrollReveal>

      <AnimatePresence>
        {recommendations.length > 0 && (
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0 }}
            className="space-y-6"
          >
            <ScrollReveal>
              <h3 className="text-2xl font-bold text-gray-800">
                Top {recommendations.length} Recommendations for User #{userId}
              </h3>
            </ScrollReveal>

            {ratingBarOption && (
              <ScrollReveal delay={0.05}>
                <div className="glass-card rounded-2xl p-6 glow-border">
                  <h4 className="text-lg font-semibold text-gray-700 mb-2">Predicted Ratings by Model</h4>
                  <ReactECharts option={ratingBarOption} style={{ height: 300 }} />
                </div>
              </ScrollReveal>
            )}

            <div className="space-y-3">
              {recommendations.map((rec, i) => (
                <motion.div
                  key={rec.movie_id}
                  initial={{ opacity: 0, x: -30 }}
                  animate={{ opacity: 1, x: 0 }}
                  transition={{ delay: i * 0.06, duration: 0.4 }}
                  className="glass-card rounded-xl p-5 hover:shadow-lg hover:border-accent-blue/30 transition-all group"
                >
                  <div className="flex items-center gap-4">
                    <div className="flex-shrink-0 w-14 h-14 rounded-xl bg-gradient-to-br from-accent-blue/10 to-accent-purple/10 flex items-center justify-center">
                      <span className="text-2xl font-bold text-accent-blue">#{i + 1}</span>
                    </div>

                    <div className="flex-1 min-w-0">
                      <div className="flex items-center gap-2 mb-1">
                        <h4 className="text-lg font-bold text-gray-800 truncate group-hover:text-accent-blue transition-colors">
                          {rec.title}
                        </h4>
                        <span className="text-xs text-gray-400 flex-shrink-0">ID: {rec.movie_id}</span>
                      </div>
                      <div className="flex items-center gap-3">
                        <span className="text-sm text-gray-500">{rec.genres}</span>
                        <div className="flex items-center gap-1.5 flex-wrap">
                          {rec.genres.split('|').map((g) => (
                            <span key={g} className={`px-2 py-0.5 rounded text-[10px] font-medium ${GENRE_COLORS[g] || 'bg-gray-100 text-gray-500'}`}>
                              {g}
                            </span>
                          ))}
                        </div>
                      </div>
                    </div>

                    <div className="flex-shrink-0 text-right">
                      <div className="text-3xl font-bold text-accent-green">{rec.predicted_rating.toFixed(2)}</div>
                      <div className="text-[10px] text-gray-400 mt-0.5">predicted rating</div>
                    </div>
                  </div>

                  <div className="mt-3 pt-3 border-t border-gray-100 grid grid-cols-2 md:grid-cols-4 gap-2">
                    {[
                      { label: 'SVD', value: rec.svd_pred, color: MODEL_COLORS.svd_baseline },
                      { label: 'MLP', value: rec.mlp_pred, color: MODEL_COLORS.mlp_residual },
                      { label: 'Act MLP', value: rec.act_pred, color: MODEL_COLORS.activity_mlp },
                      { label: 'UserCF', value: rec.cf_pred, color: MODEL_COLORS.cf_userknn },
                    ].map((p) => (
                      <div key={p.label} className="flex items-center justify-between bg-gray-50 rounded-lg px-3 py-2">
                        <span className="text-xs text-gray-400">{p.label}</span>
                        {p.value !== null ? (
                          <span className="text-sm font-semibold" style={{ color: p.color }}>
                            {p.value.toFixed(2)}
                          </span>
                        ) : (
                          <span className="text-xs text-gray-300">—</span>
                        )}
                      </div>
                    ))}
                  </div>
                </motion.div>
              ))}
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
