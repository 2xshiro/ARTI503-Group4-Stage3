#!/bin/bash
# ARTI 503 Project Stage 3 parallel pipeline test for macOS or Linux. Double-click in Finder.
cd "$(dirname "$0")" || exit 1
echo "ARTI 503 Project Stage 3 parallel pipeline test (Group 4)"
read -r -p "Type your full name and press Enter: " NAME
if ! command -v python3 >/dev/null 2>&1; then
  echo "Python 3 was not found. Install it from https://www.python.org/downloads/ and run this again."
  read -r -p "Press Enter to close."; exit 1
fi
if [ ! -x .venv/bin/python ]; then
  echo "Setting up a private Python environment in this folder (first run only)..."
  python3 -m venv .venv || { echo "Could not create the environment."; read -r -p "Press Enter to close."; exit 1; }
fi
PY=.venv/bin/python
if ! "$PY" -c "import pandas, sklearn, threadpoolctl, psutil" >/dev/null 2>&1; then
  echo "Installing packages (first run only)..."
  "$PY" -m pip install --quiet --upgrade pip
  "$PY" -m pip install --quiet -r requirements.txt || { echo "Package install failed."; read -r -p "Press Enter to close."; exit 1; }
fi
echo "Running the test (about 20 to 60 minutes, it stops by itself after 90 minutes at most)."
echo "Keep the computer plugged in and do not use it until it finishes."
"$PY" run_stage3.py --member "$NAME"
echo
echo "Done. Send the three files in the \"results\" folder to Faris."
read -r -p "Press Enter to close."
