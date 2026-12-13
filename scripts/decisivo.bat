@echo off
REM Campaña del experimento decisivo (Windows). Desde la raíz del paquete:
REM   scripts\decisivo.bat          todo, en orden
REM   scripts\decisivo.bat D2       sólo las configuraciones que empiezan por D2
REM Cada experimento guarda en results\<nombre>\ y se puede reanudar si se interrumpe.
cd /d "%~dp0\.."
set FILTRO=%1
if "%FILTRO%"=="" set FILTRO=D
python scripts\experimento.py configs\D1_constructores.json --prueba
for %%f in (configs\%FILTRO%*.json) do (
  python scripts\experimento.py "%%f" --reanudar
)
