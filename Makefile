.PHONY: test demo figures statistics data workbooks benchmark

test:
	python -m pytest -q
demo:
	python scripts/demo.py --scene 33
figures:
	python scripts/make_figures.py
statistics:
	python scripts/compute_statistics.py
data:
	python scripts/export_data_pack.py
workbooks:
	python scripts/build_workbooks.py --out reproduced/excel
benchmark:
	python scripts/run_experiments.py --part main
