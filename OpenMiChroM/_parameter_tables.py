"""Readers for labeled interaction-parameter tables."""

import csv

import pandas as pd


def read_parameter_table(path):
    """Read comma-, tab-, semicolon- or whitespace-separated parameters.

    Restrict delimiter detection to punctuation so a one-column label such
    as ``A1`` cannot be mistaken for a separator. Whitespace also supports
    single-column files without changing their labels.
    """
    with open(path, encoding="utf-8-sig") as handle:
        header = next((line for line in handle if line.strip()), "")
    try:
        separator = csv.Sniffer().sniff(header, delimiters=",;\t").delimiter
    except csv.Error:
        separator = r"\s+"
    return pd.read_csv(path, sep=separator)
