import React from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import AlertBanner from '../components/AlertBanner'
import FigureFrame from '../components/FigureFrame'
import MetricCard from '../components/MetricCard'
import verifiedReports from '../data/verifiedReports.json'
import { formatNumber } from '../utils/sensors'

export default function AnalyticsPage() {
  const { pca, clustering, anomaly_detection: anom } = verifiedReports.analytics_verified

  return (
    <div className="space-y-6">
      <div className="border-b pb-4" style={{ borderColor: 'var(--border-hairline)' }}>
        <h1 className="text-lg font-medium" style={{ color: 'var(--text-ink)' }}>
          Engineering Analytics
        </h1>
        <p className="mt-1 text-xs" style={{ color: 'var(--text-muted)' }}>
          Verified offline findings from PCA, K-Means, Ward Hierarchical Clustering, Isolation Forest, and exploratory EDA.
        </p>
      </div>

      <AlertBanner type="info" title="Verified Offline Stage 2 Studies">
        Clustering, PCA, and Isolation Forest models were fitted and evaluated offline on chronological splits (<code className="font-mono">notebooks/05_clustering_pca.ipynb</code>, <code className="font-mono">06_anomaly_detection.ipynb</code>). They are not serialized for live <code className="font-mono">/api/predict</code> inference; live predictions use XGBoost + DecisionTreeRegressor exclusively.
      </AlertBanner>

      {/* Summary Strip */}
      <div
        className="grid grid-cols-1 divide-y rounded-[3px] border sm:grid-cols-2 sm:divide-y-0 lg:grid-cols-4 lg:divide-x"
        style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-hairline)' }}
      >
        <MetricCard
          label="Train-Fitted PCA"
          value={`${pca.components_90_variance} / ${pca.components_95_variance} PCs`}
          subvalue={`90% / 95% variance on ${pca.train_rows_fitted.toLocaleString()} train rows`}
          className="border-b sm:border-r lg:border-b-0 lg:border-r-0"
        />
        <MetricCard
          label="K-Means (k=2)"
          value={`Sil ${clustering.kmeans_silhouette.toFixed(4)}`}
          subvalue="Best silhouette across k=2..10; Cluster 1 holds 67.07% failure density"
          className="border-b lg:border-b-0"
        />
        <MetricCard
          label="Ward Hierarchical (k=2)"
          value={`Sil ${clustering.ward_silhouette.toFixed(4)}`}
          subvalue="Agglomerative Ward linkage on 3k stratified subset confirms two regimes"
          className="border-b sm:border-b-0 sm:border-r lg:border-r-0"
        />
        <MetricCard
          label="Isolation Forest"
          value={`ROC ${anom.evaluations[3].roc_auc.toFixed(4)}`}
          subvalue="PR-AUC 0.0581 on Test (Recall 97.35%, FPR 12.99% at threshold 0.0)"
        />
      </div>

      {/* PCA Variance & K-Means Sweep */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <section
          className="rounded-[3px] border"
          style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-hairline)' }}
        >
          <div
            className="border-b px-4 py-2.5"
            style={{ backgroundColor: 'var(--bg-subtle)', borderColor: 'var(--border-hairline)' }}
          >
            <h2 className="text-xs font-semibold uppercase tracking-wider" style={{ color: 'var(--text-ink)' }}>
              PCA Explained &amp; Cumulative Variance Ratio
            </h2>
          </div>
          <div className="p-4 h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={pca.top_loadings} margin={{ top: 6, right: 10, left: -12, bottom: 16 }}>
                <CartesianGrid stroke="var(--grid-line)" vertical={false} />
                <XAxis dataKey="feature" stroke="var(--text-muted)" tick={{ fontSize: 10 }} interval={0} angle={-18} textAnchor="end" height={54} />
                <YAxis stroke="var(--text-muted)" tick={{ fontSize: 11 }} domain={[0, 1]} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: 'var(--bg-surface)',
                    borderColor: 'var(--border-hairline)',
                    borderRadius: '2px',
                    fontSize: '12px',
                    color: 'var(--text-ink)',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '11px' }} />
                <Bar dataKey="variance_ratio" name="Component Variance" fill="var(--accent-primary)" isAnimationActive={false} />
                <Bar dataKey="cumulative_variance" name="Cumulative Variance" fill="#4A6B82" isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section
          className="rounded-[3px] border"
          style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-hairline)' }}
        >
          <div
            className="border-b px-4 py-2.5"
            style={{ backgroundColor: 'var(--bg-subtle)', borderColor: 'var(--border-hairline)' }}
          >
            <h2 className="text-xs font-semibold uppercase tracking-wider" style={{ color: 'var(--text-ink)' }}>
              K-Means Silhouette Score vs. k (2–10)
            </h2>
          </div>
          <div className="p-4 h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={clustering.kmeans_sweep} margin={{ top: 8, right: 12, left: -10, bottom: 4 }}>
                <CartesianGrid stroke="var(--grid-line)" vertical={false} />
                <XAxis dataKey="k" stroke="var(--text-muted)" tick={{ fontSize: 11 }} />
                <YAxis stroke="var(--text-muted)" tick={{ fontSize: 11 }} domain={[0.3, 0.65]} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: 'var(--bg-surface)',
                    borderColor: 'var(--border-hairline)',
                    borderRadius: '2px',
                    fontSize: '12px',
                    color: 'var(--text-ink)',
                  }}
                />
                <Line
                  type="monotone"
                  dataKey="silhouette"
                  name="Silhouette Score"
                  stroke="var(--accent-primary)"
                  strokeWidth={1.75}
                  dot={{ r: 3, fill: 'var(--accent-primary)' }}
                  isAnimationActive={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>

      {/* Cluster Profiles Table */}
      <section
        className="rounded-[3px] border"
        style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-hairline)' }}
      >
        <div
          className="border-b px-4 py-2.5"
          style={{ backgroundColor: 'var(--bg-subtle)', borderColor: 'var(--border-hairline)' }}
        >
          <h2 className="text-xs font-semibold uppercase tracking-wider" style={{ color: 'var(--text-ink)' }}>
            K-Means Operating Regime Profiles (15,000 Balanced Train Sample)
          </h2>
        </div>
        <div className="overflow-x-auto">
          <table className="min-w-full divide-y text-left text-xs" style={{ borderColor: 'var(--border-hairline)' }}>
            <thead
              className="uppercase text-[11px]"
              style={{ backgroundColor: 'var(--bg-subtle)', color: 'var(--text-muted)' }}
            >
              <tr>
                <th className="px-3.5 py-2 font-medium">Cluster</th>
                <th className="px-3.5 py-2 font-medium">Rows</th>
                <th className="px-3.5 py-2 font-medium">Failure Rate</th>
                <th className="px-3.5 py-2 font-medium">TP2 (bar)</th>
                <th className="px-3.5 py-2 font-medium">H1 (bar)</th>
                <th className="px-3.5 py-2 font-medium">DV_pressure</th>
                <th className="px-3.5 py-2 font-medium">Oil Temp (°C)</th>
                <th className="px-3.5 py-2 font-medium">Motor Current (A)</th>
                <th className="px-3.5 py-2 font-medium">5m Duty</th>
              </tr>
            </thead>
            <tbody className="divide-y font-mono tabular-nums" style={{ borderColor: 'var(--border-hairline)', color: 'var(--text-ink)' }}>
              {clustering.cluster_profiles.map((c) => (
                <tr key={c.cluster}>
                  <td className="px-3.5 py-2 font-sans font-medium">{c.cluster}</td>
                  <td className="px-3.5 py-2">{c.rows.toLocaleString()}</td>
                  <td className="px-3.5 py-2">{(c.failure_rate * 100).toFixed(2)}%</td>
                  <td className="px-3.5 py-2">{formatNumber(c.TP2_mean, 4)}</td>
                  <td className="px-3.5 py-2">{formatNumber(c.H1_mean, 4)}</td>
                  <td className="px-3.5 py-2">{formatNumber(c.DV_pressure_mean, 4)}</td>
                  <td className="px-3.5 py-2">{formatNumber(c.Oil_temp_mean, 2)}</td>
                  <td className="px-3.5 py-2">{formatNumber(c.Motor_current_mean, 4)}</td>
                  <td className="px-3.5 py-2">{(c.motor_duty_5min_mean * 100).toFixed(2)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Isolation Forest Evaluation Table */}
      <section
        className="rounded-[3px] border"
        style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-hairline)' }}
      >
        <div
          className="flex flex-wrap items-center justify-between gap-2 border-b px-4 py-2.5"
          style={{ backgroundColor: 'var(--bg-subtle)', borderColor: 'var(--border-hairline)' }}
        >
          <h2 className="text-xs font-semibold uppercase tracking-wider" style={{ color: 'var(--text-ink)' }}>
            Isolation Forest Evaluation (Fitted on {anom.normal_train_rows.toLocaleString()} Normal Train Rows)
          </h2>
          <span className="text-[11px] font-mono" style={{ color: 'var(--text-muted)' }}>
            Val Max-F1 Test FP Episodes: 6,987 (137.3/day)
          </span>
        </div>
        <div className="overflow-x-auto">
          <table className="min-w-full divide-y text-left text-xs" style={{ borderColor: 'var(--border-hairline)' }}>
            <thead
              className="uppercase text-[11px]"
              style={{ backgroundColor: 'var(--bg-subtle)', color: 'var(--text-muted)' }}
            >
              <tr>
                <th className="px-3.5 py-2 font-medium">Evaluation Slice</th>
                <th className="px-3.5 py-2 font-medium">Accuracy</th>
                <th className="px-3.5 py-2 font-medium">Precision</th>
                <th className="px-3.5 py-2 font-medium">Recall</th>
                <th className="px-3.5 py-2 font-medium">F1</th>
                <th className="px-3.5 py-2 font-medium">ROC-AUC</th>
                <th className="px-3.5 py-2 font-medium">PR-AUC</th>
                <th className="px-3.5 py-2 font-medium">FPR</th>
                <th className="px-3.5 py-2 font-medium">TP / FP</th>
              </tr>
            </thead>
            <tbody className="divide-y font-mono tabular-nums" style={{ borderColor: 'var(--border-hairline)', color: 'var(--text-ink)' }}>
              {anom.evaluations.map((row) => (
                <tr key={row.split}>
                  <td className="px-3.5 py-2 font-sans">{row.split}</td>
                  <td className="px-3.5 py-2">{row.accuracy.toFixed(4)}</td>
                  <td className="px-3.5 py-2">{row.precision.toFixed(4)}</td>
                  <td className="px-3.5 py-2">{row.recall.toFixed(4)}</td>
                  <td className="px-3.5 py-2">{row.f1.toFixed(4)}</td>
                  <td className="px-3.5 py-2">{row.roc_auc.toFixed(4)}</td>
                  <td className="px-3.5 py-2">{row.pr_auc.toFixed(4)}</td>
                  <td className="px-3.5 py-2">{(row.fpr * 100).toFixed(2)}%</td>
                  <td className="px-3.5 py-2">{row.tp.toLocaleString()} / {row.fp.toLocaleString()}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Saved Clustering, PCA, Anomaly & Sensor Distribution Figures */}
      <section className="space-y-3">
        <h2 className="text-sm font-medium" style={{ color: 'var(--text-ink)' }}>
          Saved Analytics &amp; Sensor Distribution Plots
        </h2>
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
          <FigureFrame
            src="/figures/05_pca_analysis.png"
            title="PCA Variance & Stratified Projection (05_pca_analysis.png)"
            caption="Train-fitted PCA scree curve (9 PCs = 90%, 12 PCs = 95%) and 2D operating regime projection."
          />
          <FigureFrame
            src="/figures/05_clustering_pca.png"
            title="K-Means & Ward Clustering (05_clustering_pca.png)"
            caption="Elbow curve, Silhouette analysis peaking at k=2 (0.6004 K-Means, 0.6048 Ward), and cluster separation."
          />
          <FigureFrame
            src="/figures/06_anomaly_detection.png"
            title="Isolation Forest Anomaly Scores (06_anomaly_detection.png)"
            caption="Score separability across validation and test splits highlighting Test ROC-AUC = 0.9537 and false-positive drift."
          />
          <FigureFrame
            src="/figures/sensor_distributions.png"
            title="Analogue Sensor Distributions (sensor_distributions.png)"
            caption="Empirical MetroPT-3 distributions illustrating zero-inflated pressures (TP2, DV_pressure) and thermal spread."
          />
          <FigureFrame
            src="/figures/correlation_heatmap.png"
            title="Feature Correlation Matrix (correlation_heatmap.png)"
            caption="Pairwise Pearson correlations across MetroPT-3 telemetry and derived physical features."
          />
          <FigureFrame
            src="/figures/05_feature_selection.png"
            title="Train-Only Feature Selection Rankings (05_feature_selection.png)"
            caption="Mutual Information, RFE, LightGBM gain, and Random Forest feature rankings."
          />
        </div>
      </section>
    </div>
  )
}
