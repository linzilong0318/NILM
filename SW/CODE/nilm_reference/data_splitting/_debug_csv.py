import csv

# Check AM CSV
path = r'd:\Workspace\PythonSpace\NILM_嘉兴\多负载数据\20261126_multiload_AM\ground_truth_multi_am_20261126_window.csv'
with open(path, encoding='utf-8-sig') as f:
    reader = csv.DictReader(f)
    print('AM Field names:', reader.fieldnames)
    for i, row in enumerate(reader):
        combo = row.get('combo_id', 'NOTFOUND')
        print(f'  Row {i}: combo_id={repr(combo)}, device={row.get("device","")}, channel={row.get("channel","")}')

# Check PM batch1 CSV
path2 = r'd:\Workspace\PythonSpace\NILM_嘉兴\多负载数据\20261126_multiload_PM_two_batch\docs\ground_truth_multi_pm_20261126_window.csv'
with open(path2, encoding='utf-8-sig') as f:
    reader = csv.DictReader(f)
    print('\nPM1 Field names:', reader.fieldnames)
    for i, row in enumerate(reader):
        combo = row.get('combo_id', 'NOTFOUND')
        print(f'  Row {i}: combo_id={repr(combo)}, device={row.get("device","")}, channel={row.get("channel","")}')

# Check raw bytes for BOM
with open(path, 'rb') as f:
    first_bytes = f.read(200)
    print(f'\nAM first bytes: {first_bytes[:50]}')

with open(path2, 'rb') as f:
    first_bytes = f.read(200)
    print(f'PM1 first bytes: {first_bytes[:50]}')
