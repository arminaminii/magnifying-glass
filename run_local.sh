#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/backend"
if [ ! -f "../.env" ]; then
  cp "../.env.example" "../.env"
fi
python3 manage.py makemigrations --noinput
python3 manage.py migrate
python3 manage.py seed_demo
python3 manage.py runserver 0.0.0.0:8000
