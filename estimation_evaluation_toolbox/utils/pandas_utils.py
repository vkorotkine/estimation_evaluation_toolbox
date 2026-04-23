import pandas as pd


def fmt_vec(v):
    if hasattr(v, "__iter__") and not isinstance(v, str):
        return "[" + ", ".join(f"{x:.3g}" for x in v) + "]"
    return v


def format_pd_frame_vectors(df: pd.DataFrame):
    df_display = df.copy()
    for col in df_display.select_dtypes(include="object").columns:
        sample = next(iter(df_display[col].dropna()), None)
        if (
            sample is not None
            and hasattr(sample, "__iter__")
            and not isinstance(sample, str)
        ):
            df_display[col] = df_display[col].apply(fmt_vec)
    return df_display


def pandas_print_context():
    display_3sig = pd.option_context("display.float_format", "{:.3g}".format)
    return display_3sig


def df_to_latex(df, float_fmt="{:.3g}".format) -> str:
    # A little bit annoying sicne we have bagpy which requries jinja 3.0.3... but pandas formatter needs 3.1.5.S
    # So we sometimes need this manual thing.
    def escape(v):
        return str(v).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")

    def fmt(v):
        if isinstance(v, float):
            return float_fmt(v)
        return escape(v)

    cols = list(df.columns)
    col_spec = "l" * len(cols)
    header = " & ".join(escape(c) for c in cols) + r" \\"
    rows = [" & ".join(fmt(row[c]) for c in cols) + r" \\" for _, row in df.iterrows()]

    lines = [
        rf"\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        header,
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
    ]
    return "\n".join(lines) + "\n"
