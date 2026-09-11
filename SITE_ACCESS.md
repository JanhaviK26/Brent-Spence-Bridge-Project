# Site Access Information

## Current Status

✅ **Port 3000 is WORKING** - The React frontend is accessible at:
- **URL:** http://localhost:3000

❌ **Port 3001 is NOT WORKING** - Do not use this port

## Issue

The Docker containers are running but nginx cannot communicate with the `frontend` and `backend` containers because Docker DNS resolution is not working properly. This is likely due to Docker Desktop API issues.

## What's Working

- ✅ Frontend React app loads on port 3000
- ✅ Backend Flask API is running on port 5001 (direct access)
- ❌ Nginx reverse proxy cannot route `/api/` requests to backend

## Solution

**Option 1: Restart Docker Desktop** (Recommended)
1. Close Docker Desktop completely
2. Wait 10 seconds
3. Reopen Docker Desktop
4. Wait for it to fully start
5. Run: `docker-compose down && docker-compose up --build -d`

**Option 2: Access Backend Directly** (Temporary workaround)
- Frontend: http://localhost:3000
- Backend API: http://localhost:5001 (direct access, bypasses nginx)

## After Restart

Once Docker Desktop is restarted and containers are running properly:
- **Main Site:** http://localhost:3000
- **API Endpoints:** http://localhost:3000/api/...

The site should work completely once Docker networking is restored.
