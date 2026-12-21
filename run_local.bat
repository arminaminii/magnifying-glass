@echo off
cd /d %~dp0backend
if not exist "..\.env" copy "..\.env.example" "..\.env"
python manage.py makemigrations --noinput
python manage.py migrate
python manage.py seed_demo
python manage.py runserver 0.0.0.0:8000
