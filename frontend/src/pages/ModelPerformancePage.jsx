import React, { useMemo, useState } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import AlertBanner from '../components/AlertBanner'
import FigureFrame from '../components/FigureFrame'
import MetricCard from '../components/MetricCard'
import StatusBadge from '../components/StatusBadge'
import verifiedReports from '../data/verifiedReports.json'

export default function ModelPerformancePage() {
  const [activeTab, setActiveTab] = useState('classification')

  const {
    classification_comparison: clsRows,
    regression_comparison: regRows,
    final_evaluation: finalEval,
  } = verifiedReports

  const clsChartData = useMemo(
    () =>
      clsRows
        .filter((r) => r.model !== 'DummyMostFreq')
        .map((r) => ({
          model: r.model.replace('_Sub', ''),
          valPrAuc: Number(r.val_pr_auc),
          testPrAuc: Number(r.test_pr_auc),
          testRecall: Number(r.test_recall),
        })),
    [clsRows]
  )

  const regChartData = useMemo(
    () =>
      regRows.map((r) => ({
        model: r.model.replace('Regressor', '').replace('Baseline', ''),
        valMAE: Number(r.val_MAE),
        testMAE: Number(r.test_MAE),
      })),
    [regRows]
  )

  return (
    <div className="space-y-6">
      <div
        className="flex flex-wrap items-end justify-between gap-4 border-b pb-4"
        style={{ borderColor: 'var(--border-hairline)' }}
      >
        <div>
          <h1 className="text-lg font-medium" style={{ color: 'var(--text-ink)' }}>
            Model Performance
          </h1>
          <p className="mt-1 text-xs" style={{ color: 'var(--text-muted)' }}>
            Chronological validation vs. untouched test benchmarks for classification and RUL regression.
          </p>
        </div>

        <div
          className="inline-flex rounded-[2px] border"
          style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-hairline)' }}
        >
          <button
            type="button"
            onClick={() => setActiveTab('classification')}
            className="px-3.5 py-1.5 text-xs font-medium transition-colors"
            style={{
              backgroundColor: activeTab === 'classification' ? 'var(--accent-primary)' : 'transparent',
              color: activeTab === 'classification' ? '#FFFFFF' : 'var(--text-muted)',
            }}
          >
            Classification (11 Models)
          </button>
          <button
            type="button"
            onClick={() => setActiveTab('regression')}
            className="border-l px-3.5 py-1.5 text-xs font-medium transition-colors"
            style={{
              borderColor: 'var(--border-hairline)',
              backgroundColor: activeTab === 'regression' ? 'var(--accent-primary)' : 'transparent',
              color: activeTab === 'regression' ? '#FFFFFF' : 'var(--text-muted)',
            }}
          >
            RUL Regression (4 + Baseline)
          </button>
        </div>
      </div>

      {activeTab === 'classification' ? (
        <div className="space-y-6">
          <div
            className="grid grid-cols-1 divide-y rounded-[3px] border sm:grid-cols-2 sm:divide-y-0 lg:grid-cols-4 lg:divide-x"
            style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-hairline)' }}
          >
            <MetricCard
              label="Validation (Failure #3)"
              value={`PR-AUC ${finalEval.validation.pr_auc.toFixed(4)}`}
              subvalue={`F1 ${finalEval.validation.f1_score.toFixed(4)} · Prec 92.35% · Rec 93.28% · ROC 0.9968`}
              className="border-b sm:border-r lg:border-b-0 lg:border-r-0"
            />
            <MetricCard
              label="Test Untouched (Failure #4)"
              value={`Rec ${(finalEval.test_raw.recall * 100).toFixed(1)}%`}
              state="normal"
              subvalue={`PR-AUC ${finalEval.test_raw.pr_auc.toFixed(4)} · ROC-AUC ${finalEval.test_raw.roc_auc.toFixed(4)} · Prec 29.57%`}
              className="border-b lg:border-b-0"
            />
            <MetricCard
              label="6-Step Persistence Filter"
              value={`F1 ${finalEval.test_6step_persistence.f1_score.toFixed(4)}`}
              subvalue={`Prec 32.55% · Cuts FP episodes ${finalEval.test_raw_episodes.false_alarm_episodes} -> ${finalEval.test_6step_persistence_episodes.false_alarm_episodes} (1.38/day)`}
              className="border-b sm:border-b-0 sm:border-r lg:border-r-0"
            />
            <MetricCard
              label="Test Confusion Matrix"
              value={`TP ${finalEval.test_raw.tp.toLocaleString()} / FN 0`}
              subvalue={`TN: ${finalEval.test_raw.tn.toLocaleString()} · FP: ${finalEval.test_raw.fp.toLocaleString()} (0.442% prevalence)`}
            />
          </div>

          <section
            className="rounded-[3px] border"
            style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-hairline)' }}
          >
            <div
              className="border-b px-4 py-2.5"
              style={{ backgroundColor: 'var(--bg-subtle)', borderColor: 'var(--border-hairline)' }}
            >
              <h2 className="text-xs font-semibold uppercase tracking-wider" style={{ color: 'var(--text-ink)' }}>
                Validation vs. Untouched Test PR-AUC &amp; Test Recall
              </h2>
            </div>
            <div className="p-4 h-72">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={clsChartData} margin={{ top: 6, right: 10, left: -10, bottom: 16 }}>
                  <CartesianGrid stroke="var(--grid-line)" vertical={false} />
                  <XAxis dataKey="model" stroke="var(--text-muted)" tick={{ fontSize: 10 }} interval={0} angle={-18} textAnchor="end" height={54} />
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
                  <Bar dataKey="valPrAuc" name="Validation PR-AUC" fill="#4A6B82" isAnimationActive={false} />
                  <Bar dataKey="testPrAuc" name="Test PR-AUC" fill="var(--accent-primary)" isAnimationActive={false} />
                  <Bar dataKey="testRecall" name="Test Recall" fill="#829B8E" isAnimationActive={false} />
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
                Classification Model Comparison (Validation &amp; Test Results)
              </h2>
            </div>
            <div className="overflow-x-auto">
              <table className="min-w-full divide-y text-left text-xs" style={{ borderColor: 'var(--border-hairline)' }}>
                <thead
                  className="uppercase text-[11px]"
                  style={{ backgroundColor: 'var(--bg-subtle)', color: 'var(--text-muted)' }}
                >
                  <tr>
                    <th className="px-3.5 py-2 font-medium">Model</th>
                    <th className="px-3.5 py-2 font-medium">Val PR-AUC</th>
                    <th className="px-3.5 py-2 font-medium">Val F1</th>
                    <th className="px-3.5 py-2 font-medium">Test Acc</th>
                    <th className="px-3.5 py-2 font-medium">Test Prec</th>
                    <th className="px-3.5 py-2 font-medium">Test Rec</th>
                    <th className="px-3.5 py-2 font-medium">Test F1</th>
                    <th className="px-3.5 py-2 font-medium">Test ROC-AUC</th>
                    <th className="px-3.5 py-2 font-medium">Test PR-AUC</th>
                    <th className="px-3.5 py-2 font-medium">TP / FP / FN</th>
                  </tr>
                </thead>
                <tbody className="divide-y font-mono tabular-nums" style={{ borderColor: 'var(--border-hairline)', color: 'var(--text-ink)' }}>
                  {clsRows.map((row) => {
                    const isSelected = row.model === 'XGBoost'
                    return (
                      <tr key={row.model} style={{ backgroundColor: isSelected ? 'var(--accent-tint)' : 'transparent' }}>
                        <td className="px-3.5 py-2 font-sans font-medium whitespace-nowrap">
                          {row.model}{' '}
                          {isSelected && <StatusBadge variant="info" className="ml-1">Selected</StatusBadge>}
                        </td>
                        <td className="px-3.5 py-2">{Number(row.val_pr_auc).toFixed(4)}</td>
                        <td className="px-3.5 py-2">{Number(row.val_f1).toFixed(4)}</td>
                        <td className="px-3.5 py-2">{Number(row.test_accuracy).toFixed(4)}</td>
                        <td className="px-3.5 py-2">{Number(row.test_precision).toFixed(4)}</td>
                        <td className="px-3.5 py-2">{Number(row.test_recall).toFixed(4)}</td>
                        <td className="px-3.5 py-2">{Number(row.test_f1).toFixed(4)}</td>
                        <td className="px-3.5 py-2">{Number(row.test_roc_auc).toFixed(4)}</td>
                        <td className="px-3.5 py-2">{Number(row.test_pr_auc).toFixed(4)}</td>
                        <td className="px-3.5 py-2">
                          {row.test_tp} / {row.test_fp} / {row.test_fn}
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          </section>

          <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
            <FigureFrame
              src="/figures/04_model_comparison_curves.png"
              title="ROC & PR Model Comparison (04_model_comparison_curves.png)"
              caption="Chronological validation and untouched test curves after leakage controls."
            />
            <FigureFrame
              src="/figures/08_final_evaluation.png"
              title="XGBoost Final Evaluation (08_final_evaluation.png)"
              caption="Confusion matrices, Failure #4 timeline probability trace, and 6-step persistence comparison."
            />
          </div>
        </div>
      ) : (
        <div className="space-y-6">
          <div
            className="grid grid-cols-1 divide-y rounded-[3px] border sm:grid-cols-2 sm:divide-y-0 lg:grid-cols-4 lg:divide-x"
            style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-hairline)' }}
          >
            <MetricCard
              label="Selected Model"
              value="DecisionTreeRegressor"
              subvalue="max_depth=6, min_samples_leaf=200 · Target: RUL_capped_12h"
              className="border-b sm:border-r lg:border-b-0 lg:border-r-0"
            />
            <MetricCard
              label="Validation (Cycle 3)"
              value="R² = 0.3133"
              state="normal"
              subvalue="MAE 2.2479 h · RMSE 4.4331 h (best across all 4 regressors)"
              className="border-b lg:border-b-0"
            />
            <MetricCard
              label="Test Error (Cycle 4)"
              value="MAE 0.2623 h"
              subvalue="RMSE 1.2925 h · MSE 1.6706 (30.3% lower MAE than DummyMeanBaseline)"
              className="border-b sm:border-b-0 sm:border-r lg:border-r-0"
            />
            <MetricCard
              label="Test R² (Cycle 4)"
              value="-0.0165"
              state="danger"
              subvalue="Negative R² due to 97.7% healthy 12h plateau and July covariate shift"
            />
          </div>

          <AlertBanner type="warning" title="Cycle 4 RUL Performance Limitation">
            Although DecisionTreeRegressor achieves lower absolute error than the mean baseline on untouched Test Cycle 4 (<code className="font-mono">0.2623 h</code> vs <code className="font-mono">0.3761 h</code>), <code className="font-mono">R²</code> is negative (<code className="font-mono">-0.0165</code>). Over 97.7% of Cycle 4&apos;s 890.7-hour duration sits flat at the <code className="font-mono">12.0 h</code> cap (<code className="font-mono">Var = 1.645</code>), while Failure #4 lasts only 4.5 hours under warmer July conditions and near-zero <code className="font-mono">DV_pressure</code>. Consequently, RUL predictions remain strictly advisory.
          </AlertBanner>

          <section
            className="rounded-[3px] border"
            style={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-hairline)' }}
          >
            <div
              className="border-b px-4 py-2.5"
              style={{ backgroundColor: 'var(--bg-subtle)', borderColor: 'var(--border-hairline)' }}
            >
              <h2 className="text-xs font-semibold uppercase tracking-wider" style={{ color: 'var(--text-ink)' }}>
                Validation (Cycle 3) vs. Test (Cycle 4) MAE Comparison (hours)
              </h2>
            </div>
            <div className="p-4 h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={regChartData} margin={{ top: 6, right: 10, left: -10, bottom: 4 }}>
                  <CartesianGrid stroke="var(--grid-line)" vertical={false} />
                  <XAxis dataKey="model" stroke="var(--text-muted)" tick={{ fontSize: 11 }} />
                  <YAxis stroke="var(--text-muted)" tick={{ fontSize: 11 }} unit=" h" width={48} />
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
                  <Bar dataKey="valMAE" name="Validation Cycle 3 MAE (h)" fill="var(--state-warning)" isAnimationActive={false} />
                  <Bar dataKey="testMAE" name="Test Cycle 4 MAE (h)" fill="var(--accent-primary)" isAnimationActive={false} />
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
                RUL Regression Comparison (Cycle 3 Validation &amp; Cycle 4 Test)
              </h2>
            </div>
            <div className="overflow-x-auto">
              <table className="min-w-full divide-y text-left text-xs" style={{ borderColor: 'var(--border-hairline)' }}>
                <thead
                  className="uppercase text-[11px]"
                  style={{ backgroundColor: 'var(--bg-subtle)', color: 'var(--text-muted)' }}
                >
                  <tr>
                    <th className="px-3.5 py-2 font-medium">Model</th>
                    <th className="px-3.5 py-2 font-medium">Train Rows</th>
                    <th className="px-3.5 py-2 font-medium">Val MAE</th>
                    <th className="px-3.5 py-2 font-medium">Val RMSE</th>
                    <th className="px-3.5 py-2 font-medium">Val R²</th>
                    <th className="px-3.5 py-2 font-medium">Test MAE</th>
                    <th className="px-3.5 py-2 font-medium">Test MSE</th>
                    <th className="px-3.5 py-2 font-medium">Test RMSE</th>
                    <th className="px-3.5 py-2 font-medium">Test R²</th>
                  </tr>
                </thead>
                <tbody className="divide-y font-mono tabular-nums" style={{ borderColor: 'var(--border-hairline)', color: 'var(--text-ink)' }}>
                  {regRows.map((row) => {
                    const isSelected = row.model === 'DecisionTreeRegressor'
                    return (
                      <tr key={row.model} style={{ backgroundColor: isSelected ? 'var(--accent-tint)' : 'transparent' }}>
                        <td className="px-3.5 py-2 font-sans font-medium whitespace-nowrap">
                          {row.model}{' '}
                          {isSelected && <StatusBadge variant="warning" className="ml-1">Selected</StatusBadge>}
                        </td>
                        <td className="px-3.5 py-2">{Number(row.train_rows).toLocaleString()}</td>
                        <td className="px-3.5 py-2">{Number(row.val_MAE).toFixed(4)}</td>
                        <td className="px-3.5 py-2">{Number(row.val_RMSE).toFixed(4)}</td>
                        <td className="px-3.5 py-2">{Number(row.val_R2).toFixed(4)}</td>
                        <td className="px-3.5 py-2">{Number(row.test_MAE).toFixed(4)}</td>
                        <td className="px-3.5 py-2">{Number(row.test_MSE).toFixed(4)}</td>
                        <td className="px-3.5 py-2">{Number(row.test_RMSE).toFixed(4)}</td>
                        <td className="px-3.5 py-2" style={{ color: 'var(--state-failure)' }}>
                          {Number(row.test_R2).toFixed(4)}
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          </section>

          <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
            <FigureFrame
              src="/figures/07_rul_feasibility.png"
              title="RUL Boundary Audit (07_rul_feasibility.png)"
              caption="Compares original corrupted RUL_hours against corrected and 12h-capped formulations."
            />
            <FigureFrame
              src="/figures/09_rul_predicted_vs_actual.png"
              title="Predicted vs. Actual RUL (09_rul_predicted_vs_actual.png)"
              caption="Cycle 3 validation response versus Cycle 4 test shift."
            />
            <FigureFrame
              src="/figures/09_rul_residuals.png"
              title="Regression Residuals (09_rul_residuals.png)"
              caption="Error residuals across Cycle 3 validation and Cycle 4 test windows."
            />
          </div>
        </div>
      )}
    </div>
  )
}
