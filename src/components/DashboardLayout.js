import React, { useState } from 'react';
import { Link } from 'react-router-dom';

const DashboardLayout = () => {
  const [hovered, setHovered] = useState(false);

  return (
    <div style={styles.header}>
      <Link to="/" style={styles.logoLink}>
        <img
          src="/brentspence.png"
          alt="Brent Spence"
          style={{ height: '40px', width: 'auto' }}
        />
      </Link>
      <nav>
        <Link
          to="/data-analysis"
          onMouseEnter={() => setHovered(true)}
          onMouseLeave={() => setHovered(false)}
          style={{
            ...linkStyle,
            color: hovered ? '#FFD700' : 'white',
          }}
        >
          Data Analysis
        </Link>
      </nav>
    </div>
  );
};

const styles = {
  header: {
    height: '60px',
    backgroundColor: '#353849',
    color: 'white',
    display: 'flex',
    alignItems: 'center',
    padding: '0 2rem',
    position: 'fixed',
    top: 0,
    left: 0,
    width: '100%',
    zIndex: 1000,
    boxShadow: '0 2px 5px rgba(0, 0, 0, 1)',
  },
  logoLink: {
    display: 'flex',
    alignItems: 'center',
    marginRight: '2rem',
    textDecoration: 'none',
  },
};

const linkStyle = {
  textDecoration: 'none',
  fontSize: '1rem',
};

export default DashboardLayout;
