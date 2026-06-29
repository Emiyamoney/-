'use client';

import { useState, useEffect } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { api, ModelMetric } from '@/lib/api';
import { MetricsDashboard } from '@/components/MetricsDashboard';
import { RecommendPanel } from '@/components/RecommendPanel';
import { ModelOverview } from '@/components/ModelOverview';
import { FeatureEngineering } from '@/components/FeatureEngineering';
import { ColdStartAnalysis } from '@/components/ColdStartAnalysis';
import { LongtailAnalysis } from '@/components/LongtailAnalysis';
import { ScrollReveal } from '@/components/ScrollReveal';

const NAV_ITEMS = [
  { id: 'home', label: 'Home' },
  { id: 'overview', label: 'Overview' },
  { id: 'metrics', label: 'Metrics' },
  { id: 'recommend', label: 'Recommend' },
  { id: 'features', label: 'Features' },
  { id: 'analysis', label: 'Analysis' },
];

export default function Home() {
  const [metrics, setMetrics] = useState<ModelMetric[]>([]);
  const [loading, setLoading] = useState(true);
  const [activeNav, setActiveNav] = useState('home');

  useEffect(() => {
    api.getMetrics()
      .then((data) => setMetrics(data.models))
      .catch(() => {})
      .finally(() => setLoading(false));
  }, []);

  const renderSection = () => {
    switch (activeNav) {
      case 'home':
        return <HomeSection onNavigate={setActiveNav} metrics={metrics} />;
      case 'overview':
        return <SectionWrapper title="Model Performance Overview"><ModelOverview metrics={metrics} /></SectionWrapper>;
      case 'metrics':
        return <SectionWrapper title="Model Metrics Dashboard">
          {loading ? <div className="text-center py-20 text-gray-400">Loading metrics...</div> : <MetricsDashboard metrics={metrics} />}
        </SectionWrapper>;
      case 'recommend':
        return <SectionWrapper title="Recommendation Demo"><RecommendPanel /></SectionWrapper>;
      case 'features':
        return <SectionWrapper title="Feature Engineering"><FeatureEngineering /></SectionWrapper>;
      case 'analysis':
        return <SectionWrapper title="Analysis">
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
            <ColdStartAnalysis />
            <LongtailAnalysis />
          </div>
        </SectionWrapper>;
      default:
        return null;
    }
  };

  return (
    <div className="min-h-screen">
      <nav className="sticky top-0 z-50 bg-white/80 backdrop-blur-xl border-b border-gray-100 shadow-sm">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="flex items-center justify-between h-14">
            <div className="flex items-center gap-2">
              <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-accent-blue to-accent-purple flex items-center justify-center">
                <span className="text-white text-xs font-bold">MR</span>
              </div>
              <span className="font-semibold text-gray-800 text-sm hidden sm:block">MovieRec</span>
            </div>
            <div className="flex items-center gap-1">
              {NAV_ITEMS.map((item) => (
                <button
                  key={item.id}
                  onClick={() => setActiveNav(item.id)}
                  className={`px-3 py-1.5 rounded-lg text-sm font-medium transition-all ${
                    activeNav === item.id
                      ? 'bg-accent-blue text-white shadow-md shadow-accent-blue/20'
                      : 'text-gray-500 hover:text-gray-800 hover:bg-gray-100'
                  }`}
                >
                  {item.label}
                </button>
              ))}
            </div>
          </div>
        </div>
      </nav>

      <AnimatePresence mode="wait">
        <motion.div
          key={activeNav}
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0, y: -10 }}
          transition={{ duration: 0.3 }}
        >
          {renderSection()}
        </motion.div>
      </AnimatePresence>

      <footer className="border-t border-gray-200 py-8 text-center text-gray-400 text-sm mt-12">
        <p>Movie Rating Prediction System &mdash; SVD + MLP Residual Hybrid Model</p>
      </footer>
    </div>
  );
}

function SectionWrapper({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-12">
      <ScrollReveal>
        <h2 className="text-3xl font-bold text-gray-800 mb-8">{title}</h2>
      </ScrollReveal>
      {children}
    </div>
  );
}

function HomeSection({ onNavigate, metrics }: { onNavigate: (s: string) => void; metrics: ModelMetric[] }) {
  return (
    <div>
      <div className="relative overflow-hidden">
        <div className="absolute inset-0 bg-gradient-to-b from-accent-blue/5 via-transparent to-transparent" />
        <div className="absolute top-0 left-1/2 -translate-x-1/2 w-[800px] h-[400px] bg-accent-blue/5 rounded-full blur-[120px]" />

        <div className="relative max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-24 text-center">
          <motion.div
            initial={{ opacity: 0, y: 30 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.8 }}
          >
            <h1 className="text-6xl md:text-7xl font-bold mb-6">
              <span className="bg-gradient-to-r from-accent-blue via-accent-purple to-accent-blue bg-clip-text text-transparent">
                Movie Rating
              </span>
              <br />
              <span className="text-gray-800">Prediction System</span>
            </h1>
            <p className="text-xl text-gray-500 max-w-2xl mx-auto mb-8">
              A hybrid recommendation system combining SVD matrix factorization with
              MLP residual learning for accurate movie rating prediction.
            </p>

            <div className="flex flex-wrap justify-center gap-4 mb-16">
              {['SVD + MLP Residual', 'Activity-Weighted MLP', 'UserCF KNN'].map((model, i) => (
                <motion.span
                  key={model}
                  initial={{ opacity: 0, scale: 0.8 }}
                  animate={{ opacity: 1, scale: 1 }}
                  transition={{ delay: 0.3 + i * 0.1 }}
                  className="px-5 py-2.5 rounded-full glass-card text-sm font-medium text-accent-blue"
                >
                  {model}
                </motion.span>
              ))}
            </div>

            <div className="grid grid-cols-2 md:grid-cols-4 gap-6 max-w-4xl mx-auto mb-16">
              {[
                { label: 'RMSE', value: '1.0887', sub: 'Best Model' },
                { label: 'NDCG@10', value: '0.9853', sub: 'UserCF' },
                { label: 'Coverage', value: '67.3%', sub: 'UserCF' },
                { label: 'Models', value: '4', sub: 'Compared' },
              ].map((stat, i) => (
                <motion.div
                  key={stat.label}
                  initial={{ opacity: 0, y: 20 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ delay: 0.5 + i * 0.1 }}
                  className="glass-card rounded-xl p-5 glow-border"
                >
                  <div className="text-3xl font-bold text-gray-800">{stat.value}</div>
                  <div className="text-sm text-accent-blue mt-1">{stat.label}</div>
                  <div className="text-xs text-gray-400">{stat.sub}</div>
                </motion.div>
              ))}
            </div>

            <motion.button
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              transition={{ delay: 1 }}
              onClick={() => onNavigate('recommend')}
              className="bg-accent-blue hover:bg-blue-600 text-white font-semibold px-8 py-3.5 rounded-xl text-lg transition-all shadow-lg shadow-accent-blue/20 hover:shadow-xl hover:shadow-accent-blue/30"
            >
              Try Recommendations Now
            </motion.button>
          </motion.div>
        </div>
      </div>

      {metrics.length > 0 && (
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 pb-20">
          <ScrollReveal>
            <div className="text-center mb-12">
              <h2 className="text-3xl font-bold text-gray-800 mb-3">Quick Overview</h2>
              <p className="text-gray-500">Four models compared on regression and ranking metrics</p>
            </div>
          </ScrollReveal>
          <ScrollReveal delay={0.1}>
            <ModelOverview metrics={metrics} />
          </ScrollReveal>
          <div className="text-center mt-10">
            <button
              onClick={() => onNavigate('metrics')}
              className="text-accent-blue hover:text-blue-600 font-medium text-sm transition-colors"
            >
              View detailed metrics &rarr;
            </button>
          </div>
        </div>
      )}

      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 pb-20">
        <ScrollReveal>
          <div className="text-center mb-12">
            <h2 className="text-3xl font-bold text-gray-800 mb-3">Model Comparison</h2>
            <p className="text-gray-500">See how each model performs across different metrics</p>
          </div>
        </ScrollReveal>
        <ScrollReveal delay={0.15}>
          <ColdStartAnalysis />
        </ScrollReveal>
        <ScrollReveal delay={0.2}>
          <div className="mt-8">
            <LongtailAnalysis />
          </div>
        </ScrollReveal>
      </div>
    </div>
  );
}
