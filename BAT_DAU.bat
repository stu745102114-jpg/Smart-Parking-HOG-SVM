@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "OPENBLAS_NUM_THREADS=2"
set "OMP_NUM_THREADS=2"
set "PYTHONPATH=%CD%;%CD%\ma_nguon\chuong_trinh"
set "PY=.venv\Scripts\python.exe"
set "CODE=ma_nguon\chuong_trinh"

:menu
cls
echo ===========================================
echo    SMART PARKING V1.2 - HOG + SVM
echo ===========================================
echo  1. Cai dat / cap nhat thu vien
echo  2. Nhap tu ZIP hoac kiem tra bo 1.000 anh
echo  3. Kiem thu 200 anh Test
echo  4. Mo ung dung Streamlit
echo  5. Kiem tra ma nguon
echo  0. Thoat
choice /C 123450 /N /M "Nhap lua chon: "
if errorlevel 255 goto fail
if errorlevel 6 goto quit
if errorlevel 5 goto unit
if errorlevel 4 goto app
if errorlevel 3 goto test
if errorlevel 2 goto nhap
if errorlevel 1 goto setup
goto menu


:setup
if exist "%PY%" goto install
py -3.11 -m venv .venv
if errorlevel 1 goto fail
:install
"%PY%" -m pip install --upgrade pip
if errorlevel 1 goto fail
"%PY%" -m pip install -r "ma_nguon\requirements.txt"
if errorlevel 1 goto fail
"%PY%" -c "import cv2, sklearn, streamlit; print('Installation OK')"
goto done

:nhap
if not exist "%PY%" goto missing
"%PY%" "%CODE%\nhap_1000.py"
goto done

:app
if not exist "%PY%" goto missing
echo Mo http://127.0.0.1:8503 neu trinh duyet chua tu mo.
echo Nhan Ctrl+C de dung Streamlit.
"%PY%" -m streamlit run "%CODE%\app.py" --server.address 127.0.0.1 --server.port 8503
goto done

:test
if not exist "%PY%" goto missing
"%PY%" "%CODE%\kiem_thu.py" --nhan "du_lieu/pklot_1000/nhan.json" --model-dir "mo_hinh/pklot_1000" --split test
goto done

:unit
if not exist "%PY%" goto missing
"%PY%" -m unittest discover -s "ma_nguon\kiem_thu" -v
goto done

:done
if errorlevel 1 goto fail
echo.
echo Hoan thanh. Nhan phim bat ky de quay lai menu.
pause >nul
goto menu

:missing
echo Chua co moi truong Python. Chon 1 de cai dat.
pause
goto menu

:fail
echo Co loi. Doc thong bao ben tren; khong ghi de du lieu hoac mo hinh.
pause
goto menu

:quit
endlocal
exit /b 0
