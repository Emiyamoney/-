'use client';

import { motion } from 'framer-motion';
import ReactECharts from 'echarts-for-react';
import { ModelMetric } from '@/lib/api';
import { ScrollReveal } from './ScrollReveal';

const MODEL_COLORS: Record<string, string> = {
  svd_baseline: '#f39c12',
  mlp_residual: '#27ae60',
  activity_mlp: '#e74c3c',
  cf_userknn: '#4a90d9',
};

const MODEL_NAMES: Record<string, string> = {
  svd_baseline: 'SVD Baseline',
  mlp_residual: 'SVD + MLP Residual',
  activity_mlp: 'Activity MLP',
  cf_userknn: 'UserCF',
};

export function ModelOverview({ metrics }: { metrics: ModelMetric[] }) {
  const radarOption = {
    backgroundColor: 'transparent',
    tooltip: { trigger: 'item' },
    legend: {
      data: metrics.map((m) => m.name),
      textStyle: { color: '#555', fontSize: 12 },
      bottom: 0,
    },
    radar: {
      indicator: [
        { name: 'NDCG@10', max: 1 },
        { name: 'Recall@10', max: 1 },
        { name: 'Coverage', max: 1 },
        { name: 'Diversity', max: 1 },
        { name: 'Precision@10', max: 1 },
      ],
      radius: '65%',
      shape: 'polygon',
      axisName: { color: '#666', fontSize: 12 },
      splitArea: { areaStyle: { color: ['rgba(74,144,217,0.02)', 'rgba(74,144,217,0.04)'] } },
      axisLine: { lineStyle: { color: 'rgba(0,0,0,0.1)' } },
      splitLine: { lineStyle: { color: 'rgba(0,0,0,0.08)' } },
    },
    series: [{
      type: 'radar',
      data: metrics.map((m) => ({
        value: [
          m.metrics['NDCG@10'] || 0,
          m.metrics['Recall@10'] || 0,
          m.metrics['Coverage'] || 0,
          m.metrics['Diversity'] || 0,
          m.metrics['Precision@10'] || 0,
        ],
        name: m.name,
        areaStyle: { opacity: 0.15 },
        lineStyle: { width: 2 },
      })),
    }],
  };

  const barOption = {
    backgroundColor: 'transparent',
    tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
    legend: {
      data: ['RMSE', 'MAE'],
      textStyle: { color: '#555', fontSize: 12 },
      top: 0,
    },
    grid: { left: '3%', right: '4%', bottom: '3%', containLabel: true },
    xAxis: {
      type: 'category',
      data: metrics.map((m) => MODEL_NAMES[m.id] || m.name),
      axisLabel: { color: '#666', rotate: 15, fontSize: 12 },
      axisLine: { lineStyle: { color: '#ddd' } },
    },
    yAxis: {
      type: 'value',
      axisLabel: { color: '#666' },
      splitLine: { lineStyle: { color: '#f0f0f0' } },
    },
    series: [
      {
        name: 'RMSE',
        type: 'bar',
        data: metrics.map((m) => m.metrics.rmse || 0),
        itemStyle: { color: '#e74c3c', borderRadius: [4, 4, 0, 0] },
        barWidth: '30%',
      },
      {
        name: 'MAE',
        type: 'bar',
        data: metrics.map((m) => m.metrics.mae || 0),
        itemStyle: { color: '#f39c12', borderRadius: [4, 4, 0, 0] },
        barWidth: '30%',
      },
    ],
  };

  const diversityOption = {
    backgroundColor: 'transparent',
    tooltip: { trigger: 'axis' },
    grid: { left: '3%', right: '4%', bottom: '3%', containLabel: true },
    xAxis: {
      type: 'category',
      data: metrics.map((m) => MODEL_NAMES[m.id] || m.name),
      axisLabel: { color: '#666', rotate: 15, fontSize: 12 },
      axisLine: { lineStyle: { color: '#ddd' } },
    },
    yAxis: {
      type: 'value',
      max: 1,
      axisLabel: { color: '#666' },
      splitLine: { lineStyle: { color: '#f0f0f0' } },
    },
    series: [{
      type: 'bar',
      data: metrics.map((m) => ({
        value: m.metrics['Diversity'] || 0,
        itemStyle: { color: MODEL_COLORS[m.id] || '#999', borderRadius: [6, 6, 0, 0] },
      })),
      label: { show: true, position: 'top', color: '#333', fontSize: 13, fontWeight: 'bold' },
      barWidth: '40%',
    }],
  };

  const coverageOption = {
    backgroundColor: 'transparent',
    tooltip: { trigger: 'axis' },
    grid: { left: '3%', right: '4%', bottom: '3%', containLabel: true },
    xAxis: {
      type: 'category',
      data: metrics.map((m) => MODEL_NAMES[m.id] || m.name),
      axisLabel: { color: '#666', rotate: 15, fontSize: 12 },
      axisLine: { lineStyle: { color: '#ddd' } },
    },
    yAxis: {
      type: 'value',
      max: 1,
      axisLabel: { color: '#666' },
      splitLine: { lineStyle: { color: '#f0f0f0' } },
    },
    series: [{
      type: 'bar',
      data: metrics.map((m) => ({
        value: m.metrics['Coverage'] || 0,
        itemStyle: { color: MODEL_COLORS[m.id] || '#999', borderRadius: [6, 6, 0, 0] },
      })),
      label: { show: true, position: 'top', color: '#333', fontSize: 13, fontWeight: 'bold' },
      barWidth: '40%',
    }],
  };

  return (
    <div className="space-y-8">
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
        <ScrollReveal>
          <div className="glass-card rounded-2xl p-8 glow-border">
            <h3 className="text-xl font-semibold mb-4 text-gray-700">Ranking Performance Radar</h3>
            <ReactECharts option={radarOption} style={{ height: 420 }} />
          </div>
        </ScrollReveal>

        <ScrollReveal delay={0.1}>
          <div className="glass-card rounded-2xl p-8 glow-border">
            <h3 className="text-xl font-semibold mb-4 text-gray-700">Regression Error Comparison</h3>
            <ReactECharts option={barOption} style={{ height: 420 }} />
          </div>
        </ScrollReveal>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
        <ScrollReveal delay={0.15}>
          <div className="glass-card rounded-2xl p-8 glow-border">
            <h3 className="text-xl font-semibold mb-4 text-gray-700">Diversity Score</h3>
            <p className="text-sm text-gray-400 mb-4">Higher diversity means recommendations cover more varied genres</p>
            <ReactECharts option={diversityOption} style={{ height: 350 }} />
          </div>
        </ScrollReveal>

        <ScrollReveal delay={0.2}>
          <div className="glass-card rounded-2xl p-8 glow-border">
            <h3 className="text-xl font-semibold mb-4 text-gray-700">Coverage Score</h3>
            <p className="text-sm text-gray-400 mb-4">Fraction of total items that appear in any user's recommendations</p>
            <ReactECharts option={coverageOption} style={{ height: 350 }} />
          </div>
        </ScrollReveal>
      </div>

      <ScrollReveal delay={0.25}>
        <div className="grid grid-cols-2 md:grid-cols-4 gap-5">
          {metrics.map((m, i) => (
            <motion.div
              key={m.id}
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: 0.3 + i * 0.1 }}
              className="glass-card rounded-xl p-6"
            >
              <div
                className="w-4 h-4 rounded-full mb-4"
                style={{ backgroundColor: MODEL_COLORS[m.id] || '#999' }}
              />
              <div className="text-sm font-semibold text-gray-700 mb-3">{m.name}</div>
              <div className="space-y-2 text-xs text-gray-400">
                <div className="flex justify-between">
                  <span>RMSE</span>
                  <span className="text-gray-700 font-medium">{m.metrics.rmse?.toFixed(4)}</span>
                </div>
                <div className="flex justify-between">
                  <span>NDCG@10</span>
                  <span className="text-gray-700 font-medium">{m.metrics['NDCG@10']?.toFixed(4)}</span>
                </div>
                <div className="flex justify-between">
                  <span>Coverage</span>
                  <span className="text-gray-700 font-medium">{m.metrics.Coverage?.toFixed(4)}</span>
                </div>
                <div className="flex justify-between">
                  <span>Diversity</span>
                  <span className="text-gray-700 font-medium">{m.metrics.Diversity?.toFixed(4)}</span>
                </div>
              </div>
            </motion.div>
          ))}
        </div>
      </ScrollReveal>
    </div>
  );
}
