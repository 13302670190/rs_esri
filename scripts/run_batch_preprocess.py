# -*- coding: utf-8 -*-
import sys, importlib.util
spec = importlib.util.spec_from_file_location('preprocess', r'E:\05paper\04RS\RSEI_project\scripts\01_preprocess.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
for year in ['2010', '2015', '2020', '2023']:
    mod.process_year(year)
print('Batch preprocessing finished.')
