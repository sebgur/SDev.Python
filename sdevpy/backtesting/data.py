from pathlib import Path
import pandas as pd


def load_prices(ticker: str, data_dir: str|Path, start: str|None=None, end: str|None=None,
                use_cache: bool=True) -> pd.DataFrame:
    """ Daily OHLCV prices of a ticker, sliced to [start, end].
        use_cache: read data_dir/{ticker}.tsv if True, else download from Yahoo Finance and save it there """
    data_file = Path(data_dir) / f"{ticker}.tsv"
    if use_cache:
        df = pd.read_csv(data_file, sep='\t', index_col='Date', parse_dates=True)
    else:
        import yfinance as yf  # Optional dependency
        df = yf.download(ticker, start=start, end=end, progress=False)
        if isinstance(df.columns, pd.MultiIndex):  # Flatten yfinance's (field, ticker) columns
            df.columns = df.columns.get_level_values(0)
        data_file.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(data_file, sep='\t')

    return df.loc[start:end]
