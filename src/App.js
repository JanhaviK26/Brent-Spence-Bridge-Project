import React from 'react';
import { BrowserRouter as Router, Routes, Route, Navigate } from 'react-router-dom';
import Dashboard from './components/DashboardLayout';
import DataaaaAnalysis from './components/DataaaaAnalysis';

function App() {
  return (
    <Router>
      <Dashboard />
      <Routes>
        <Route path="/" element={<DataaaaAnalysis />} />
        <Route path="/data-analysis" element={<DataaaaAnalysis />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </Router>
  );
}

export default App;
