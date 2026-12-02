"""Data contract shared by the notebooks."""
from pathlib import Path
import pandas as pd

ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / 'project.txt').exists())
OUT = ROOT / 'outputs'
START = pd.Timestamp('2010-12-01')
SPLIT = pd.Timestamp('2011-09-10')
END = pd.Timestamp('2011-12-09')
COLUMNS = ['InvoiceNo', 'StockCode', 'Description', 'Quantity', 'InvoiceDate',
           'UnitPrice', 'CustomerID', 'Country']


def load_sales(path):
    if not path.is_file():
        raise FileNotFoundError(f'Place the UCI workbook at {path}')
    raw = pd.read_excel(path, dtype={'InvoiceNo': 'string', 'StockCode': 'string',
                                    'CustomerID': 'string'}, usecols=COLUMNS)
    frame = raw.copy()
    for column in ('InvoiceNo', 'StockCode', 'CustomerID'):
        frame[column] = frame[column].str.strip().replace('', pd.NA)
    frame['StockCode'] = frame.StockCode.str.upper()
    frame['InvoiceDate'] = pd.to_datetime(frame.InvoiceDate, errors='coerce')
    frame['Country'] = frame.Country.fillna('Unknown').str.strip().replace('', 'Unknown')
    audit = {'Workbook lines': len(frame), 'Missing customer ID (raw)': frame.CustomerID.isna().sum()}
    stages = {
        'Valid keys and dates': frame[['InvoiceNo', 'StockCode', 'InvoiceDate']].notna().all(axis=1),
        'Complete observation days': frame.InvoiceDate.between(START, END, inclusive='left'),
        'Positive sale lines': (~frame.InvoiceNo.str.upper().str.startswith('C', na=False)
                                & frame.Quantity.gt(0) & frame.UnitPrice.gt(0)),
        'Merchandise SKU': frame.StockCode.str.fullmatch(r'[0-9]{5}[A-Z]{0,3}', na=False),
    }
    for name, retain in stages.items():
        frame = frame.loc[retain.reindex(frame.index)].copy()
        audit[name] = len(frame)
    # Identical purchase lines can be legitimate. Track them and use a sensitivity run for RFM.
    audit['Exact duplicate merchandise lines'] = frame.duplicated(subset=COLUMNS).sum()
    frame['GrossGBP'] = frame.Quantity * frame.UnitPrice
    if frame.empty:
        raise ValueError('No valid merchandise sales in the observation window.')
    assert frame.groupby('InvoiceNo').CustomerID.nunique().max() <= 1, 'Invoice customer collision'
    return frame, pd.Series(audit, name='Lines')


def read_sales():
    return pd.read_csv(OUT / 'sales.csv.gz', parse_dates=['InvoiceDate'],
                       dtype={'InvoiceNo': 'string', 'StockCode': 'string', 'CustomerID': 'string'})
