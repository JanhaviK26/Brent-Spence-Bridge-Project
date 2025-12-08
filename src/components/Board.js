import React, { useState } from 'react';
import { Box, List, ListItem, ListItemButton, ListItemText, Collapse } from '@mui/material';
import { NavLink, useLocation } from 'react-router-dom';
import ExpandLess from '@mui/icons-material/ExpandLess';
import ExpandMore from '@mui/icons-material/ExpandMore';

const pierItems = [
  { 
    label: 'Pier 1', 
    basePath: '/data/first-place',
    subItems: [
      { label: 'AVW200', to: '/data/first-place/avw200' },
      { label: 'VWire305', to: '/data/first-place/vwire305' },
    ]
  },
  { 
    label: 'Pier 2', 
    basePath: '/data/second-place',
    subItems: [
      { label: 'AVW200', to: '/data/second-place/avw200' },
      { label: 'VWire305', to: '/data/second-place/vwire305' },
    ]
  },
  { 
    label: 'Pier 3', 
    basePath: '/data/third-place',
    subItems: [
      { label: 'AVW200', to: '/data/third-place/avw200' },
      { label: 'VWire305', to: '/data/third-place/vwire305' },
    ]
  },
];

const Board = () => {
  const location = useLocation();
  const [openPiers, setOpenPiers] = useState({
    'Pier 1': true, // Default open
    'Pier 2': false,
    'Pier 3': false,
  });

  const handlePierClick = (pierLabel) => {
    setOpenPiers(prev => ({
      ...prev,
      [pierLabel]: !prev[pierLabel]
    }));
  };

  // Check if a pier's section is active based on current path
  const isPierActive = (basePath) => {
    return location.pathname.startsWith(basePath);
  };

  return (
    <Box sx={{ 
      width: 220, 
      bgcolor: '#f5f5f5', 
      height: '100vh', 
      pt: '90px', 
      position: 'fixed', 
      left: 0, 
      top: 0, 
      borderRight: '1px solid #ddd',
      overflowY: 'auto'
    }}>
      <List>
        {pierItems.map((pier) => (
          <React.Fragment key={pier.label}>
            {/* Pier Header (clickable to expand/collapse) */}
            <ListItem disablePadding>
              <ListItemButton 
                onClick={() => handlePierClick(pier.label)}
                sx={{ 
                  bgcolor: isPierActive(pier.basePath) ? '#e0e0e0' : 'transparent',
                  '&:hover': { bgcolor: '#e8e8e8' }
                }}
              >
                <ListItemText 
                  primary={pier.label} 
                  primaryTypographyProps={{ fontWeight: 'bold' }}
                />
                {openPiers[pier.label] ? <ExpandLess /> : <ExpandMore />}
              </ListItemButton>
            </ListItem>
            
            {/* Sub-items (AVW200, VWire305) */}
            <Collapse in={openPiers[pier.label]} timeout="auto" unmountOnExit>
              <List component="div" disablePadding>
                {pier.subItems.map((subItem) => (
                  <ListItem key={subItem.to} disablePadding>
                    <ListItemButton 
                      component={NavLink} 
                      to={subItem.to}
                      sx={{ 
                        pl: 4, // Indent sub-items
                        '&.active': { 
                          bgcolor: '#1976d2', 
                          color: 'white',
                          '&:hover': { bgcolor: '#1565c0' }
                        },
                        '&:hover': { bgcolor: '#e0e0e0' }
                      }}
                    >
                      <ListItemText 
                        primary={subItem.label}
                        primaryTypographyProps={{ fontSize: '0.9rem' }}
                      />
                    </ListItemButton>
                  </ListItem>
                ))}
              </List>
            </Collapse>
          </React.Fragment>
        ))}
      </List>
    </Box>
  );
};

export default Board;
