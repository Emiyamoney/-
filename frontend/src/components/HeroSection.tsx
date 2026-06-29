'use client';

import { motion } from 'framer-motion';

export function HeroSection() {
  return (
    <div className="relative overflow-hidden">
      <div className="absolute inset-0 bg-gradient-to-b from-accent-blue/5 via-transparent to-transparent" />
      <div className="absolute top-0 left-1/2 -translate-x-1/2 w-[800px] h-[400px] bg-accent-blue/5 rounded-full blur-[120px]" />

      <div className="relative max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-20 text-center">
        <motion.div
          initial={{ opacity: 0, y: 30 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.8 }}
        >
          <h1 className="text-5xl md:text-6xl font-bold mb-6">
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

          <div className="flex flex-wrap justify-center gap-4 mb-12">
            {['SVD + MLP Residual', 'Activity-Weighted MLP', 'UserCF KNN'].map((model, i) => (
              <motion.span
                key={model}
                initial={{ opacity: 0, scale: 0.8 }}
                animate={{ opacity: 1, scale: 1 }}
                transition={{ delay: 0.3 + i * 0.1 }}
                className="px-4 py-2 rounded-full glass-card text-sm font-medium text-accent-blue"
              >
                {model}
              </motion.span>
            ))}
          </div>

          <div className="grid grid-cols-2 md:grid-cols-4 gap-6 max-w-3xl mx-auto">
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
                className="glass-card rounded-xl p-4 glow-border"
              >
                <div className="text-2xl font-bold text-gray-800">{stat.value}</div>
                <div className="text-sm text-accent-blue">{stat.label}</div>
                <div className="text-xs text-gray-400">{stat.sub}</div>
              </motion.div>
            ))}
          </div>
        </motion.div>
      </div>
    </div>
  );
}
