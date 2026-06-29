#!/bin/bash

# =============================================================================
# AIRA Demo Startup Script
# Builds the frontend, starts the backend, and opens an HTTPS tunnel via ngrok.
# The iPad just needs the printed URL — no hotspot restrictions, mic works.
#
# First-time setup:
#   1. Install ngrok: https://ngrok.com/download
#   2. Sign up at ngrok.com and get your auth token
#   3. Run: ngrok config add-authtoken YOUR_TOKEN
#
# Usage: ./start_demo.sh
# =============================================================================

set -e

# --- Check .env files exist ---
if [ ! -f ".env" ]; then
  echo "ERROR: Backend .env not found in project root."
  exit 1
fi

if [ ! -f "frontend/dashboard/.env" ]; then
  echo "ERROR: Frontend .env not found at frontend/dashboard/.env"
  exit 1
fi

# --- Check ngrok is installed ---
if ! command -v ngrok &> /dev/null; then
  echo "ERROR: ngrok is not installed."
  echo "Download it from https://ngrok.com/download and run: ngrok config add-authtoken YOUR_TOKEN"
  exit 1
fi

echo ""
echo "============================================"
echo "  AIRA Demo"
echo "============================================"

# --- Build frontend with relative API URLs ---
echo "Building frontend..."
cd frontend/dashboard

# Set VITE_COMPANION_API_URL to empty so API calls are relative (served from same server)
grep -v "VITE_COMPANION_API_URL" .env > .env.tmp && mv .env.tmp .env
echo 'VITE_COMPANION_API_URL=""' >> .env

npm install --silent
npm run build

cd ../..
echo "Frontend built."

# --- Activate Python virtual environment ---
if [ -d "venv" ]; then
  source venv/bin/activate
elif [ -d ".venv" ]; then
  source .venv/bin/activate
fi

# --- Start backend (also serves the built frontend) ---
echo "Starting backend..."
python main.py &
BACKEND_PID=$!

# Wait for backend to be ready
echo "Waiting for backend to start..."
for i in $(seq 1 30); do
  if curl -s "http://localhost:8000/docs" > /dev/null 2>&1; then
    echo "Backend is ready."
    break
  fi
  sleep 1
  if [ $i -eq 30 ]; then
    echo "ERROR: Backend did not start in time."
    kill $BACKEND_PID 2>/dev/null
    exit 1
  fi
done

# --- Start ngrok tunnel ---
echo "Starting ngrok tunnel..."
ngrok http 8000 --log=stdout > /tmp/ngrok_demo.log 2>&1 &
NGROK_PID=$!

# Wait for ngrok and fetch the public HTTPS URL
sleep 3
PUBLIC_URL=""
for i in $(seq 1 15); do
  PUBLIC_URL=$(curl -s http://localhost:4040/api/tunnels 2>/dev/null \
    | python3 -c "
import sys, json
try:
    tunnels = json.load(sys.stdin).get('tunnels', [])
    https = [t['public_url'] for t in tunnels if t['proto'] == 'https']
    print(https[0] if https else '')
except:
    print('')
" 2>/dev/null)
  if [ -n "$PUBLIC_URL" ]; then
    break
  fi
  sleep 1
done

if [ -z "$PUBLIC_URL" ]; then
  echo "ERROR: Could not get ngrok URL. Check /tmp/ngrok_demo.log for details."
  kill $BACKEND_PID 2>/dev/null
  kill $NGROK_PID 2>/dev/null
  exit 1
fi

echo ""
echo "============================================"
echo "  Everything is running."
echo ""
echo "  Open this on your iPad:"
echo "  --> $PUBLIC_URL <--"
echo ""
echo "  Press Ctrl+C to stop everything."
echo "============================================"
echo ""

# --- Cleanup on exit ---
cleanup() {
  echo ""
  echo "Shutting down..."
  kill $BACKEND_PID 2>/dev/null
  kill $NGROK_PID 2>/dev/null
  exit 0
}

trap cleanup INT TERM

wait
