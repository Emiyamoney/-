'use client';

import { motion } from 'framer-motion';
import { ScrollReveal } from './ScrollReveal';

const features = [
  {
    block: 'Movie Audience Vector',
    dims: 5,
    desc: 'Gender (Male/Female) + Age Group (1-34, 35-55, 56+) per-movie audience attitude',
    color: '#4a90d9',
  },
  {
    block: 'User Genre Preference',
    dims: 18,
    desc: 'Per-user genre preference distribution across 18 genres (Action, Comedy, Drama...)',
    color: '#27ae60',
  },
  {
    block: 'User Demographics',
    dims: 5,
    desc: 'One-hot encoded gender (2) + age group (3)',
    color: '#f39c12',
  },
  {
    block: 'Group-Average Rating',
    dims: 1,
    desc: 'Mean rating of the user\'s KMeans cluster for this movie',
    color: '#e74c3c',
  },
  {
    block: 'SVD Latent Features',
    dims: 100,
    desc: 'User latent vector (50) + Movie latent vector (50) from SVD',
    color: '#8e44ad',
  },
];

export function FeatureEngineering() {
  const totalDims = features.reduce((sum, f) => sum + f.dims, 0);

  return (
    <div className="space-y-8">
      <ScrollReveal>
        <div className="glass-card rounded-2xl p-8 glow-border">
          <div className="flex items-center justify-between mb-6">
            <div>
              <h3 className="text-xl font-semibold text-gray-700">SVD + MLP Residual Model Input</h3>
              <p className="text-sm text-gray-400 mt-1">129-dimensional feature vector per (user, movie) pair</p>
            </div>
            <span className="text-accent-blue font-mono text-lg font-bold">{totalDims} dims</span>
          </div>

          <div className="space-y-4">
            {features.map((f, i) => (
              <motion.div
                key={f.block}
                initial={{ opacity: 0, x: -30 }}
                whileInView={{ opacity: 1, x: 0 }}
                viewport={{ once: true }}
                transition={{ delay: i * 0.1 }}
                className="flex items-center gap-4"
              >
                <div className="w-24 text-right flex-shrink-0">
                  <span className="text-sm font-mono text-gray-400">{f.dims} dims</span>
                </div>
                <div className="flex-1 bg-gray-100 rounded-xl overflow-hidden h-12 relative">
                  <motion.div
                    initial={{ width: 0 }}
                    whileInView={{ width: `${(f.dims / totalDims) * 100}%` }}
                    viewport={{ once: true }}
                    transition={{ duration: 0.8, delay: 0.2 + i * 0.1 }}
                    className="absolute inset-y-0 left-0 flex items-center px-4"
                    style={{ backgroundColor: f.color, minWidth: '140px' }}
                  >
                    <span className="text-sm font-semibold text-white whitespace-nowrap">{f.block}</span>
                  </motion.div>
                </div>
                <div className="w-72 flex-shrink-0">
                  <p className="text-xs text-gray-400">{f.desc}</p>
                </div>
              </motion.div>
            ))}
          </div>
        </div>
      </ScrollReveal>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <ScrollReveal delay={0.1}>
          <div className="glass-card rounded-2xl p-8 glow-border">
            <h3 className="text-xl font-semibold text-gray-700 mb-4">Activity-Weighted MLP Input</h3>
            <p className="text-sm text-gray-500 mb-4">
              Same as above <span className="text-accent-red font-medium">minus</span> SVD pair features, <span className="text-accent-green font-medium">plus</span> activity index
            </p>
            <div className="space-y-3 text-sm">
              <div className="flex justify-between">
                <span className="text-gray-500">Base features (movie + user + demo + group)</span>
                <span className="text-gray-700 font-mono font-medium">29</span>
              </div>
              <div className="flex justify-between">
                <span className="text-gray-500">Activity index</span>
                <span className="text-gray-700 font-mono font-medium">1</span>
              </div>
              <div className="border-t border-gray-200 pt-3 flex justify-between font-semibold">
                <span className="text-gray-600">Total</span>
                <span className="text-accent-blue font-mono">30 dims</span>
              </div>
            </div>
          </div>
        </ScrollReveal>

        <ScrollReveal delay={0.15}>
          <div className="glass-card rounded-2xl p-8 glow-border">
            <h3 className="text-xl font-semibold text-gray-700 mb-4">Activity Index Formula</h3>
            <div className="bg-gray-50 rounded-xl p-5 font-mono text-sm text-accent-blue mb-4 text-center border border-gray-100">
              activity(u) = log₂(1 + n/20) / max_u log₂(1 + n/20)
            </div>
            <p className="text-sm text-gray-500">
              For each user with <span className="text-gray-700 font-medium">n</span> ratings. Higher values indicate more active (warm) users;
              lower values indicate cold-start users.
            </p>
          </div>
        </ScrollReveal>
      </div>

      <ScrollReveal delay={0.2}>
        <div className="glass-card rounded-2xl p-8 glow-border">
          <h3 className="text-xl font-semibold text-gray-700 mb-4">Leakage Prevention</h3>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            {[
              { title: 'Group-Average Feature', desc: 'Computed from training set only; test ratings never enter input features' },
              { title: 'Train/Test Split', desc: 'Non-overlapping 90/10 split with no common ratings' },
              { title: 'Activity Index', desc: 'Computed from full dataset for normalization, used only as feature/weight' },
            ].map((item, i) => (
              <motion.div
                key={i}
                initial={{ opacity: 0, y: 20 }}
                whileInView={{ opacity: 1, y: 0 }}
                viewport={{ once: true }}
                transition={{ delay: 0.3 + i * 0.1 }}
                className="bg-gray-50 rounded-xl p-5 border border-gray-100"
              >
                <div className="flex items-center gap-2 mb-2">
                  <div className="w-2.5 h-2.5 rounded-full bg-accent-green" />
                  <span className="font-semibold text-gray-700">{item.title}</span>
                </div>
                <p className="text-sm text-gray-400">{item.desc}</p>
              </motion.div>
            ))}
          </div>
        </div>
      </ScrollReveal>
    </div>
  );
}
