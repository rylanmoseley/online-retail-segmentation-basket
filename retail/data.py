"""Data contract and cleaning pipeline shared across notebooks."""
from pathlib import Path
import pandas as pd

ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / 'project.txt').exists())
OUT = ROOT / 'outputs'
START = pd.Timestamp('2010-12-01')
SPLIT = pd.Timestamp('2011-09-10')
END = pd.Timestamp('2011-12-09')
COLUMNS = ['InvoiceNo', 'StockCode', 'Description', 'Quantity', 'InvoiceDate',
           'UnitPrice', 'CustomerID', 'Country']


def load_workbook_with_audit(path):
    """Load the raw UCI Excel workbook, audit exclusions, and return clean merchandise sales + returns."""
    if not path.is_file():
        raise FileNotFoundError(f'Place the UCI workbook at {path}')
    raw = pd.read_excel(path, dtype={'InvoiceNo': 'string', 'StockCode': 'string',
                                     'CustomerID': 'string'}, usecols=COLUMNS)
    frame = raw.copy()
    for column in ('InvoiceNo', 'StockCode', 'CustomerID'):
        frame[column] = frame[column].str.strip().replace('', pd.NA)
    frame['StockCode'] = frame['StockCode'].str.upper()
    frame['InvoiceDate'] = pd.to_datetime(frame['InvoiceDate'], errors='coerce')
    frame['Country'] = frame['Country'].fillna('Unknown').str.strip().replace('', 'Unknown')
    frame['Description'] = frame['Description'].astype('string').str.strip()

    valid_keys = frame[['InvoiceNo', 'StockCode', 'InvoiceDate']].notna().all(axis=1)
    in_window = frame['InvoiceDate'].between(START, END, inclusive='left')
    is_cancel = frame['InvoiceNo'].str.upper().str.startswith('C', na=False) | frame['Quantity'].le(0)
    non_positive_price = frame['UnitPrice'].le(0)
    is_merch = frame['StockCode'].str.fullmatch(r'[0-9]{5}[A-Z]{0,3}', na=False)

    audit = {
        'Raw workbook rows': len(frame),
        'Missing CustomerID (raw)': int(frame['CustomerID'].isna().sum()),
        'Valid keys and dates': int(valid_keys.sum()),
        'Within complete days (Dec 1, 2010 - Dec 8, 2011)': int((valid_keys & in_window).sum()),
        'Excluded: Cancellations / negative qty': int((valid_keys & in_window & is_cancel).sum()),
        'Excluded: Non-positive unit price (incl. adjustments)': int((valid_keys & in_window & ~is_cancel & non_positive_price).sum()),
        'Excluded: Non-merchandise StockCodes (POST, DOT, fees, etc.)': int((valid_keys & in_window & ~is_cancel & ~non_positive_price & ~is_merch).sum()),
    }

    clean_mask = valid_keys & in_window & ~is_cancel & ~non_positive_price & is_merch
    sales = frame.loc[clean_mask].copy()
    sales['GrossGBP'] = sales['Quantity'] * sales['UnitPrice']

    # Separate cancellations & non-merchandise lines inside window for diagnostic EDA
    returns = frame.loc[valid_keys & in_window & is_cancel & is_merch & frame['UnitPrice'].gt(0)].copy()
    returns['GrossGBP'] = returns['Quantity'] * returns['UnitPrice']

    non_merch = frame.loc[valid_keys & in_window & ~is_cancel & ~non_positive_price & ~is_merch].copy()
    non_merch['GrossGBP'] = non_merch['Quantity'] * non_merch['UnitPrice']

    audit['Clean merchandise sale lines'] = len(sales)
    audit['Exact duplicate merchandise lines'] = int(sales.duplicated(subset=COLUMNS).sum())
    audit['Clean merchandise invoices'] = int(sales['InvoiceNo'].nunique())
    audit['Identified merchandise customers'] = int(sales['CustomerID'].nunique())

    if sales.empty:
        raise ValueError('No valid merchandise sales in the observation window.')
    assert sales.groupby('InvoiceNo')['CustomerID'].nunique().max() <= 1, 'Invoice customer collision'

    return sales, returns, non_merch, pd.Series(audit, name='Count')


def load_sales(path):
    """Backward-compatible helper returning (sales, audit)."""
    sales, _, _, audit = load_workbook_with_audit(path)
    return sales, audit


def read_sales():
    """Read cleaned merchandise sales ledger from outputs/sales.csv.gz."""
    return pd.read_csv(OUT / 'sales.csv.gz', parse_dates=['InvoiceDate'],
                       dtype={'InvoiceNo': 'string', 'StockCode': 'string', 'CustomerID': 'string'})
