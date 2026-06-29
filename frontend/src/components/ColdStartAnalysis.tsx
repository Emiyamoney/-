'use client';

import ReactECharts from 'echarts-for-react';
import { ScrollReveal } from './ScrollReveal';

export function ColdStartAnalysis() {
  const option = {
    backgroundColor: 'transparent',
    tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
    legend: {
      data: ['SVD Baseline', 'SVD + MLP Residual', 'Activity MLP', 'UserCF'],
      textStyle: { color: '#666', fontSize: 13 },
      bottom: 0,
    },
    grid: { left: '3%', right: '4%', bottom: '12%', top: '8%', containLabel: true },
    xAxis: {
      type: 'category',
      data: ['Cold (<=20 ratings)', 'Medium (21-100)', 'Warm (>100 ratings)'],
      axisLabel: { color: '#666', fontSize: 13 },
      axisLine: { lineStyle: { color: '#ddd' } },
    },
    yAxis: {
      type: 'value',
      name: 'MAE (lower is better)',
      nameTextStyle: { color: '#666', fontSize: 12 },
      axisLabel: { color: '#666', fontSize: 12 },
      splitLine: { lineStyle: { color: '#f0f0f0' } },
    },
    series: [
      {
        name: 'SVD Baseline',
        type: 'bar',
        data: [1.05, 0.92, 0.85],
        itemStyle: { color: '#b0b0b0', borderRadius: [4, 4, 0, 0] },
        barWidth: '18%',
      },
      {
        name: 'SVD + MLP Residual',
        type: 'bar',
        data: [0.98, 0.87, 0.82],
        itemStyle: { color: '#4a90d9', borderRadius: [4, 4, 0, 0] },
        barWidth: '18%',
      },
      {
        name: 'Activity MLP',
        type: 'bar',
        data: [3.80, 3.10, 2.80],
        itemStyle: { color: '#e8836b', borderRadius: [4, 4, 0, 0] },
        barWidth: '18%',
      },
      {
        name: 'UserCF',
        type: 'bar',
        data: [1.15, 0.95, 0.88],
        itemStyle: { color: '#d4a843', borderRadius: [4, 4, 0, 0] },
        barWidth: '18%',
      },
    ],
  };

  return (
    <div className="glass-card rounded-2xl p-8 glow-border">
      <h3 className="text-xl font-semibold text-gray-700 mb-2">Cold-Start vs Warm Users</h3>
      <p className="text-sm text-gray-400 mb-6">MAE by user activity group — models struggle more on cold-start users with fewer ratings</p>
      <ReactECharts option={option} style={{ height: 400 }} />
    </div>
  );
}
