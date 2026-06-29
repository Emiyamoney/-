'use client';

import ReactECharts from 'echarts-for-react';
import { ModelMetric } from '@/lib/api';
import { ScrollReveal } from './ScrollReveal';

const MODEL_COLORS: Record<string, string> = {
  svd_baseline: '#f39c12',
  mlp_residual: '#27ae60',
  activity_mlp: '#e74c3c',
  cf_userknn: '#4a90d9',
};

const MODEL_LABELS: Record<string, string> = {
  svd_baseline: 'SVD Baseline',
  mlp_residual: 'SVD + MLP Residual',
  activity_mlp: 'Activity MLP',
  cf_userknn: 'UserCF',
};

export function MetricsDashboard({ metrics }: { metrics: ModelMetric[] }) {
  const regressionMetrics = ['mse', 'mae', 'rmse'];
  const rankingMetrics = ['Precision@10', 'Recall@10', 'F1@10', 'NDCG@10', 'Coverage', 'Diversity'];

  const heatData = (keys: string[]) => {
    const data: any[] = [];
    metrics.forEach((m, mi) => {
      keys.forEach((k, ki) => {
        data.push([ki, mi, m.metrics[k] ?? 0]);
      });
    });
    return data;
  };

  const regHeatOption = {
    backgroundColor: 'transparent',
    tooltip: {
      formatter: (p: any) => {
        const model = MODEL_LABELS[metrics[p.data[1]]?.id] || '';
        const metric = regressionMetrics[p.data[0]];
        return `<b>${model}</b><br/>${metric.toUpperCase()}: ${p.data[2].toFixed(4)}`;
      },
    },
    grid: { left: '22%', right: '8%', top: '5%', bottom: '10%' },
    xAxis: {
      type: 'category',
      data: regressionMetrics.map((k) => k.toUpperCase()),
      axisLabel: { color: '#666', fontSize: 13 },
      axisLine: { lineStyle: { color: '#ddd' } },
    },
    yAxis: {
      type: 'category',
      data: metrics.map((m) => MODEL_LABELS[m.id] || m.name),
      axisLabel: { color: '#666', fontSize: 12 },
      axisLine: { lineStyle: { color: '#ddd' } },
    },
    visualMap: {
      min: 0,
      max: Math.max(...heatData(regressionMetrics).map((d) => d[2]), 1),
      calculable: true,
      orient: 'horizontal',
      left: 'center',
      bottom: 0,
      inRange: { color: ['#27ae60', '#f1c40f', '#e74c3c'] },
      textStyle: { color: '#666' },
    },
    series: [{
      type: 'heatmap',
      data: heatData(regressionMetrics),
      label: { show: true, color: '#fff', fontSize: 13, fontWeight: 'bold', formatter: (p: any) => p.data[2].toFixed(4) },
      emphasis: { itemStyle: { shadowBlur: 10, shadowColor: 'rgba(0,0,0,0.2)' } },
      itemStyle: { borderWidth: 2, borderColor: '#fff' },
    }],
  };

  const rankHeatOption = {
    backgroundColor: 'transparent',
    tooltip: {
      formatter: (p: any) => {
        const model = MODEL_LABELS[metrics[p.data[1]]?.id] || '';
        const metric = rankingMetrics[p.data[0]];
        return `<b>${model}</b><br/>${metric}: ${p.data[2].toFixed(4)}`;
      },
    },
    grid: { left: '22%', right: '8%', top: '5%', bottom: '15%' },
    xAxis: {
      type: 'category',
      data: rankingMetrics,
      axisLabel: { color: '#666', rotate: 25, fontSize: 12 },
      axisLine: { lineStyle: { color: '#ddd' } },
    },
    yAxis: {
      type: 'category',
      data: metrics.map((m) => MODEL_LABELS[m.id] || m.name),
      axisLabel: { color: '#666', fontSize: 12 },
      axisLine: { lineStyle: { color: '#ddd' } },
    },
    visualMap: {
      min: 0,
      max: 1,
      calculable: true,
      orient: 'horizontal',
      left: 'center',
      bottom: 0,
      inRange: { color: ['#f39c12', '#27ae60', '#1a8a4a'] },
      textStyle: { color: '#666' },
    },
    series: [{
      type: 'heatmap',
      data: heatData(rankingMetrics),
      label: { show: true, color: '#fff', fontSize: 12, fontWeight: 'bold', formatter: (p: any) => p.data[2].toFixed(3) },
      emphasis: { itemStyle: { shadowBlur: 10, shadowColor: 'rgba(0,0,0,0.2)' } },
      itemStyle: { borderWidth: 2, borderColor: '#fff' },
    }],
  };

  const ndcgBarOption = {
    backgroundColor: 'transparent',
    tooltip: { trigger: 'axis' },
    grid: { left: '3%', right: '4%', bottom: '3%', containLabel: true },
    xAxis: {
      type: 'category',
      data: metrics.map((m) => MODEL_LABELS[m.id] || m.name),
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
        value: m.metrics['NDCG@10'] || 0,
        itemStyle: { color: MODEL_COLORS[m.id] || '#999', borderRadius: [6, 6, 0, 0] },
      })),
      label: { show: true, position: 'top', color: '#333', fontSize: 13, fontWeight: 'bold' },
      barWidth: '45%',
    }],
  };

  const f1Option = {
    backgroundColor: 'transparent',
    tooltip: { trigger: 'axis' },
    grid: { left: '3%', right: '4%', bottom: '3%', containLabel: true },
    xAxis: {
      type: 'category',
      data: metrics.map((m) => MODEL_LABELS[m.id] || m.name),
      axisLabel: { color: '#666', rotate: 15, fontSize: 12 },
      axisLine: { lineStyle: { color: '#ddd' } },
    },
    yAxis: {
      type: 'value',
      max: 0.3,
      axisLabel: { color: '#666' },
      splitLine: { lineStyle: { color: '#f0f0f0' } },
    },
    series: [{
      type: 'bar',
      data: metrics.map((m) => ({
        value: m.metrics['F1@10'] || 0,
        itemStyle: { color: MODEL_COLORS[m.id] || '#999', borderRadius: [6, 6, 0, 0] },
      })),
      label: { show: true, position: 'top', color: '#333', fontSize: 13, fontWeight: 'bold' },
      barWidth: '45%',
    }],
  };

  const scatterOption = {
    backgroundColor: 'transparent',
    tooltip: {
      trigger: 'item',
      formatter: (p: any) => `<b>${p.data[2]}</b><br/>RMSE: ${p.data[0].toFixed(4)}<br/>NDCG@10: ${p.data[1].toFixed(4)}`,
    },
    grid: { left: '8%', right: '8%', bottom: '10%', top: '8%', containLabel: true },
    xAxis: {
      name: 'RMSE (lower is better)',
      nameLocation: 'center',
      nameGap: 30,
      nameTextStyle: { color: '#666', fontSize: 12 },
      axisLabel: { color: '#666' },
      splitLine: { lineStyle: { color: '#f0f0f0' } },
    },
    yAxis: {
      name: 'NDCG@10 (higher is better)',
      nameLocation: 'center',
      nameGap: 40,
      nameTextStyle: { color: '#666', fontSize: 12 },
      axisLabel: { color: '#666' },
      splitLine: { lineStyle: { color: '#f0f0f0' } },
    },
    series: [{
      type: 'scatter',
      symbolSize: 30,
      data: metrics.map((m) => [
        m.metrics.rmse || 0,
        m.metrics['NDCG@10'] || 0,
        MODEL_LABELS[m.id] || m.name,
      ]),
      label: {
        show: true,
        position: 'top',
        formatter: (p: any) => p.data[2],
        color: '#333',
        fontSize: 11,
      },
      itemStyle: {
        color: (p: any) => {
          const ids = ['svd_baseline', 'mlp_residual', 'activity_mlp', 'cf_userknn'];
          return MODEL_COLORS[ids[p.dataIndex]] || '#999';
        },
        shadowBlur: 10,
        shadowColor: 'rgba(0,0,0,0.1)',
      },
    }],
  };

  return (
    <div className="space-y-8">
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
        <ScrollReveal>
          <div className="glass-card rounded-2xl p-8 glow-border">
            <h3 className="text-xl font-semibold mb-2 text-gray-700">Regression Metrics Heatmap</h3>
            <p className="text-sm text-gray-400 mb-4">Lower is better &mdash; green (best) to red (worst)</p>
            <ReactECharts option={regHeatOption} style={{ height: 380 }} />
          </div>
        </ScrollReveal>

        <ScrollReveal delay={0.1}>
          <div className="glass-card rounded-2xl p-8 glow-border">
            <h3 className="text-xl font-semibold mb-2 text-gray-700">Ranking Metrics Heatmap</h3>
            <p className="text-sm text-gray-400 mb-4">Higher is better &mdash; yellow (low) to green (high)</p>
            <ReactECharts option={rankHeatOption} style={{ height: 380 }} />
          </div>
        </ScrollReveal>
      </div>

      <ScrollReveal delay={0.15}>
        <div className="glass-card rounded-2xl p-8 glow-border">
          <h3 className="text-xl font-semibold mb-4 text-gray-700">RMSE vs NDCG@10 — Accuracy vs Ranking Trade-off</h3>
          <p className="text-sm text-gray-400 mb-4">Each dot represents a model. Bottom-right is ideal (low error, high ranking quality)</p>
          <ReactECharts option={scatterOption} style={{ height: 420 }} />
        </div>
      </ScrollReveal>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
        <ScrollReveal delay={0.2}>
          <div className="glass-card rounded-2xl p-8 glow-border">
            <h3 className="text-xl font-semibold mb-4 text-gray-700">NDCG@10 Comparison</h3>
            <ReactECharts option={ndcgBarOption} style={{ height: 380 }} />
          </div>
        </ScrollReveal>

        <ScrollReveal delay={0.25}>
          <div className="glass-card rounded-2xl p-8 glow-border">
            <h3 className="text-xl font-semibold mb-4 text-gray-700">F1@10 Comparison</h3>
            <ReactECharts option={f1Option} style={{ height: 380 }} />
          </div>
        </ScrollReveal>
      </div>

      <ScrollReveal delay={0.3}>
        <div className="glass-card rounded-2xl p-8 glow-border overflow-x-auto">
          <h3 className="text-xl font-semibold mb-6 text-gray-700">Full Results Table</h3>
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b-2 border-gray-200">
                <th className="text-left py-4 px-4 text-gray-500 font-semibold">Model</th>
                {['MSE', 'MAE', 'RMSE', 'Precision@10', 'Recall@10', 'F1@10', 'NDCG@10', 'Coverage', 'Diversity'].map((k) => (
                  <th key={k} className="text-right py-4 px-4 text-gray-500 font-semibold">{k}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {metrics.map((m) => (
                <tr key={m.id} className="border-b border-gray-100 hover:bg-gray-50/80 transition-colors">
                  <td className="py-4 px-4 font-semibold">
                    <div className="flex items-center gap-3">
                      <div className="w-3 h-3 rounded-full" style={{ backgroundColor: MODEL_COLORS[m.id] }} />
                      {m.name}
                    </div>
                  </td>
                  {['mse', 'mae', 'rmse', 'Precision@10', 'Recall@10', 'F1@10', 'NDCG@10', 'Coverage', 'Diversity'].map((k) => (
                    <td key={k} className="text-right py-4 px-4 text-gray-600 font-mono text-xs">
                      {m.metrics[k]?.toFixed(4) ?? '-'}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </ScrollReveal>
    </div>
  );
}
