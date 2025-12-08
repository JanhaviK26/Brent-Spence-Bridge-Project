// App.js
import React from 'react';
import { BrowserRouter as Router, Routes, Route, Navigate } from 'react-router-dom';
import Dashboard from './components/DashboardLayout';
import Home from './components/Home';
import About from './components/About';
import Resources from './components/Resources';
import Data from './components/Data';
import Other from './components/Other';
import MoreInfo from './components/MoreInfo';
import Contact from './components/Contact';
import FirstPlace from './components/FirstPlace';
import SecondPlace from './components/SecondPlace';
import ThirdPlace from './components/ThirdPlace';

function App() {
  return (
    <Router>
      <Dashboard />
      <Routes>
        <Route path="/" element={<Home />} />
        <Route path="/about" element={<About />} />
        <Route path="/resources" element={<Resources />} />
        <Route path="/other" element={<Other />} />
        <Route path="/moreinfo" element={<MoreInfo />} />
        <Route path="/contact" element={<Contact />} />
        <Route path="/data" element={<Data />}>
          {/* Default redirect to Pier 1 AVW200 */}
          <Route index element={<Navigate to="first-place/avw200" replace />} />
          
          {/* Pier 1 routes */}
          <Route path="first-place" element={<Navigate to="avw200" replace />} />
          <Route path="first-place/avw200" element={<FirstPlace sensorType="AVW200" />} />
          <Route path="first-place/vwire305" element={<FirstPlace sensorType="VWire305" />} />
          
          {/* Pier 2 routes */}
          <Route path="second-place" element={<Navigate to="avw200" replace />} />
          <Route path="second-place/avw200" element={<SecondPlace sensorType="AVW200" />} />
          <Route path="second-place/vwire305" element={<SecondPlace sensorType="VWire305" />} />
          
          {/* Pier 3 routes */}
          <Route path="third-place" element={<Navigate to="avw200" replace />} />
          <Route path="third-place/avw200" element={<ThirdPlace sensorType="AVW200" />} />
          <Route path="third-place/vwire305" element={<ThirdPlace sensorType="VWire305" />} />
        </Route>
      </Routes>
    </Router>
  );
}

export default App;
