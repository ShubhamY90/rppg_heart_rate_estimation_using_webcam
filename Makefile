# Run targets work on Windows (with make installed) and macOS/Linux.
# Override the interpreter with:  make run PYTHON=python3
PYTHON ?= python
DATASET ?= $(UBFC_DATASET_PATH)

.PHONY: install install-exp check-paths webcam roi roi-demo inspect run run-sp test-rf restructure

install:
	$(PYTHON) -m pip install -r requirements.txt

install-exp:
	$(PYTHON) -m pip install -r requirements-experiments.txt

check-paths:
	$(PYTHON) src/rppg/rppg_paths.py

webcam:
	$(PYTHON) scripts/webcam_test.py

roi-demo:
	$(PYTHON) scripts/roi_demo.py

roi:
	$(PYTHON) scripts/forehead_and_cheeks.py

inspect:
	$(PYTHON) scripts/inspect_model.py

run:
	$(PYTHON) src/rppg/rppg_main_f.py

run-sp:
	$(PYTHON) src/rppg/rppg_main.py

test-rf:
	$(PYTHON) tests/test_rhythmformer.py --dataset "$(DATASET)"

restructure:
	powershell -NoProfile -ExecutionPolicy Bypass -Command "$$ErrorActionPreference='Stop'; $$dirs=@('src','models/lstm','models/bilstm','models/rhythmformer','experiments/cnn_lstm','experiments/lstm_bilstm','scripts','tests','docs'); foreach($$d in $$dirs){ New-Item -ItemType Directory -Force -Path $$d | Out-Null }; $$moves=@{ 'rppg'='src/rppg'; 'lstm_rppg_model.h5'='models/lstm/lstm_rppg_model.h5'; 'rppg_lstm_model.keras'='models/bilstm/rppg_lstm_model.keras'; 'UBFC-rPPG_RhythmFormer.pth'='models/rhythmformer/UBFC-rPPG_RhythmFormer.pth'; 'rppg-roi-cheeks-forehead-mae-10-28.py'='experiments/cnn_lstm/rppg-roi-cheeks-forehead-mae-10-28.py'; 'ubfc-lstm-mae-and-rmse-10-04-and-10-65-respective.py'='experiments/lstm_bilstm/ubfc-lstm-mae-and-rmse-10-04-and-10-65-respective.py'; 'forehead_and_cheeks.py'='scripts/forehead_and_cheeks.py'; 'inspect_model.py'='scripts/inspect_model.py'; 'roi_demo.py'='scripts/roi_demo.py'; 'webcam_test.py'='scripts/webcam_test.py'; 'test_rhythmformer.py'='tests/test_rhythmformer.py'; 'rppg_heartrate_estimation.pdf'='docs/rppg_heartrate_estimation.pdf' }; foreach($$src in $$moves.Keys){ if(Test-Path $$src){ $$dst=$$moves[$$src]; if(Test-Path $$dst){ throw ('Destination already exists: '+$$dst) }; Move-Item -LiteralPath $$src -Destination $$dst; Write-Host ('Moved '+$$src+' -> '+$$dst) } }; New-Item -ItemType File -Force src/rppg/__init__.py | Out-Null; Write-Host 'Repository restructuring complete.'"
