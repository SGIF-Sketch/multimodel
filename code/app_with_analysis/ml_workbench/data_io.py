"""Bounded CSV / Excel import and JSON-safe data previews."""
from __future__ import annotations

import csv
import io
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_ROWS = 20_000
MAX_COLUMNS = 60
MAX_FEATURES = 30


def _validate_headers(headers):
    names = ["" if value is None else str(value).strip() for value in headers]
    if not names or any(not name for name in names):
        raise ValueError("列名不能为空，请补充第一行的字段名称。")
    if len(names) > MAX_COLUMNS:
        raise ValueError(f"最多支持 {MAX_COLUMNS} 列，请减少字段。")
    if len(set(names)) != len(names):
        raise ValueError("发现重复列名，请为每个字段使用不同名称。")
    return names


def read_table(content: bytes, name: str) -> pd.DataFrame:
    if not content:
        raise ValueError("上传的文件为空。")
    if len(content) > MAX_FILE_BYTES:
        raise ValueError("文件不能超过 10 MB。")
    suffix = Path(name).suffix.lower()
    if suffix == ".csv":
        decoded = None
        for encoding in ("utf-8-sig", "gb18030"):
            try:
                decoded = content.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        if decoded is None:
            raise ValueError("CSV 编码无法识别，请另存为 UTF-8 CSV。")
        try:
            sample = decoded[:8192]
            try:
                dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
                delimiter = dialect.delimiter
            except csv.Error:
                delimiter = ","
            headers = next(csv.reader(io.StringIO(decoded), delimiter=delimiter))
            names = _validate_headers(headers)
            frame = pd.read_csv(io.StringIO(decoded), sep=delimiter, nrows=MAX_ROWS + 1)
            frame.columns = names
        except (StopIteration, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
            raise ValueError("CSV 格式无法读取，请检查分隔符、引号和表头。") from exc
    elif suffix == ".xlsx":
        try:
            from openpyxl import load_workbook
        except ImportError as exc:
            raise ValueError("缺少 Excel 读取依赖 openpyxl，请安装工作台依赖。") from exc
        try:
            book = load_workbook(io.BytesIO(content), read_only=True, data_only=True)
            try:
                sheet = book.worksheets[0]
                if sheet.max_column is not None and sheet.max_column > MAX_COLUMNS:
                    raise ValueError(f"最多支持 {MAX_COLUMNS} 列，请减少字段。")
                raw_headers = next(sheet.iter_rows(min_row=1, max_row=1, max_col=MAX_COLUMNS + 1 if sheet.max_column is None else sheet.max_column, values_only=True))
                names = _validate_headers(raw_headers)
            finally:
                book.close()
            frame = pd.read_excel(io.BytesIO(content), engine="openpyxl", nrows=MAX_ROWS + 1)
            frame.columns = names
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError("Excel 文件无法读取，请确认它是有效的 .xlsx 文件。") from exc
    else:
        raise ValueError("仅支持 .csv 和 .xlsx 文件。")
    if frame.empty:
        raise ValueError("数据表没有样本，请在表头下添加数据。")
    if len(frame) > MAX_ROWS:
        raise ValueError(f"最多支持 {MAX_ROWS:,} 行，请拆分或减少样本。")
    if len(frame.columns) > MAX_COLUMNS:
        raise ValueError(f"最多支持 {MAX_COLUMNS} 列。")
    return frame.reset_index(drop=True)


def json_value(value):
    """Convert dataframe cells to JSON-compatible scalars (never NaN/Infinity)."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, (str, bool, int)):
        return value
    return str(value)


def column_kind(series: pd.Series) -> str:
    return "numeric" if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series) else "categorical"


def profile_frame(frame: pd.DataFrame) -> dict:
    columns = []
    suggestions = []
    excluded_name = re.compile(r"(^|[_\s])(id|name|time|date|timestamp|subject|participant|device|label|target|prediction|score)([_\s]|$)|编号|姓名|时间|日期|标签|目标|预测|受试者", re.I)
    for name in frame.columns:
        series = frame[name]
        kind = column_kind(series)
        unique = int(series.nunique(dropna=True))
        examples = [json_value(value) for value in series.dropna().unique()[:5]]
        columns.append({"name": str(name), "kind": kind, "dtype": str(series.dtype), "missing": int(series.isna().sum()), "unique": unique, "examples": examples})
        if not excluded_name.search(str(name)) and unique > 1 and (kind == "numeric" or unique <= 100):
            suggestions.append(str(name))
    preview = [{str(name): json_value(value) for name, value in row.items()} for row in frame.head(10).to_dict(orient="records")]
    return {"rows": int(len(frame)), "row_count": int(len(frame)), "column_count": int(len(frame.columns)), "columns": columns,
            "missing_cells": int(frame.isna().sum().sum()), "duplicate_rows": int(frame.duplicated().sum()), "preview": preview,
            "suggested_features": suggestions[:MAX_FEATURES]}
