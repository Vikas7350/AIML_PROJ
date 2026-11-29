import React from 'react'
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom'
import { MetroGuardProvider } from './hooks/useMetroGuard'
import DashboardLayout from './layouts/DashboardLayout'
import AnalyticsPage from './pages/AnalyticsPage'
import FailureDetectionPage from './pages/FailureDetectionPage'
import LiveMonitoringPage from './pages/LiveMonitoringPage'
import ModelPerformancePage from './pages/ModelPerformancePage'
import OverviewPage from './pages/OverviewPage'
import RulEstimationPage from './pages/RulEstimationPage'

export default function App() {
  return (
    <BrowserRouter>
      <MetroGuardProvider>
        <DashboardLayout>
          <Routes>
            <Route path="/" element={<OverviewPage />} />
            <Route path="/monitoring" element={<LiveMonitoringPage />} />
            <Route path="/failure-detection" element={<FailureDetectionPage />} />
            <Route path="/rul-estimation" element={<RulEstimationPage />} />
            <Route path="/analytics" element={<AnalyticsPage />} />
            <Route path="/model-performance" element={<ModelPerformancePage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </DashboardLayout>
      </MetroGuardProvider>
    </BrowserRouter>
  )
}
