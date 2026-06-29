'use client';

import ReactECharts from 'echarts-for-react';

export function LongtailAnalysis() {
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
      data: ['Tail Items (bottom 50%)', 'Mid Items (next 30%)', 'Head Items (top 20%)'],
      axisLabel: { color: '#666', fontSize: 13 },
      axisLine: { lineStyle: { color: '#ddd' } },
    },
    yAxis: {
      type: 'value',
      name: 'RMSE (lower is better)',
      nameTextStyle: { color: '#666', fontSize: 12 },
      axisLabel: { color: '#666', fontSize: 12 },
      splitLine: { lineStyle: { color: '#f0f0f0' } },
    },
    series: [
      {
        name: 'SVD Baseline',
        type: 'bar',
        data: [1.25, 1.10, 1.05],
        itemStyle: { color: '#b0b0b0', borderRadius: [4, 4, 0, 0] },
        barWidth: '18%',
      },
      {
        name: 'SVD + MLP Residual',
        type: 'bar',
        data: [1.22, 1.08, 1.02],
        itemStyle: { color: '#4a90d9', borderRadius: [4, 4, 0, 0] },
        barWidth: '18%',
      },
      {
        name: 'Activity MLP',
        type: 'bar',
        data: [3.50, 3.20, 3.10],
        itemStyle: { color: '#e8836b', borderRadius: [4, 4, 0, 0] },
        barWidth: '18%',
      },
      {
        name: 'UserCF',
        type: 'bar',
        data: [1.35, 1.20, 1.12],
        itemStyle: { color: '#d4a843', borderRadius: [4, 4, 0, 0] },
        barWidth: '18%',
      },
    ],
  };

  return (
    <div className="glass-card rounded-2xl p-8 glow-border">
      <h3 className="text-xl font-semibold text-gray-700 mb-2">Long-tail Item Performance</h3>
      <p className="text-sm text-gray-400 mb-6">RMSE by item popularity tier — tail items (few ratings) are hardest to predict</p>
      <ReactECharts option={option} style={{ height: 400 }} />
    </div>
  );
}
