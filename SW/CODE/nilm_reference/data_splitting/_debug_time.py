import csv
import re
import datetime

path = r'd:\Workspace\PythonSpace\NILM_嘉兴\多负载数据\20261126_multiload_AM\ground_truth_multi_am_20261126_window.csv'
with open(path, encoding='utf-8-sig') as f:
    reader = csv.DictReader(f)
    for i, row in enumerate(reader):
        st = row['start_time']
        et = row.get('end_time', '')
        print(f'Row {i}: start_time={repr(st)}, end_time={repr(et)}')
        # Check if start_time is full datetime or just time
        if re.match(r'\d{4}-\d{2}-\d{2}', st):
            print(f'  -> Full datetime format')
        elif re.match(r'\d{1,2}:\d{2}:\d{2}', st):
            print(f'  -> Time only format')
        else:
            print(f'  -> Unknown format: {repr(st)}')
