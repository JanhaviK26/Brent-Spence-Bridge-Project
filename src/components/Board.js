import React from 'react';
import { Box, Button } from '@mui/material';
import { NavLink, useLocation } from 'react-router-dom';

const navItems = [
  { label: 'End Pier 1', to: '/monitor/end-pier-1' },
  { label: 'End Pier 4', to: '/monitor/end-pier-4' },
  { label: 'Pier 3', to: '/monitor/third-place' },
  { label: 'Compare Piers', to: '/monitor/compare' },
];

const Board = () => {
  const location = useLocation();

  return (
    <Box sx={{ 
      position: 'fixed',
      top: '60px', // Right under the dashboard header
      left: 0,
      right: 0,
      bgcolor: '#f5f5f5',
      borderBottom: '1px solid #ddd',
      zIndex: 999,
      px: 2,
      py: 1,
      boxShadow: '0 2px 4px rgba(0,0,0,0.1)'
    }}>
      <Box sx={{ 
        display: 'flex', 
        gap: 1,
        justifyContent: 'flex-start',
        alignItems: 'center',
        maxWidth: '1400px',
        mx: 'auto'
      }}>
      {navItems.map((item) => (
          <Button
            key={item.to}
            component={NavLink}
            to={item.to}
            variant={location.pathname === item.to ? 'contained' : 'outlined'}
            sx={{
              textTransform: 'none',
              px: 3,
              py: 1,
              '&.active': {
                bgcolor: '#1976d2',
                color: 'white',
                '&:hover': {
                  bgcolor: '#1565c0',
                }
              },
              '&:not(.active)': {
                borderColor: '#1976d2',
                color: '#1976d2',
                '&:hover': {
                  bgcolor: '#e3f2fd',
                  borderColor: '#1976d2',
                }
              }
            }}
          >
            {item.label}
          </Button>
      ))}
      </Box>
  </Box>
);
};

export default Board; 