"""Parse moving-average crossover and RSI strategy descriptions into configs."""

from __future__ import annotations

from difflib import get_close_matches
import re


DEFAULT_INITIAL_CAPITAL = 10_000.0
DEFAULT_RSI_PERIOD = 14

_WINDOW_PAIR_RE = re.compile(
    r"\b(\d+)\s*(?:days?\s*)?(?:/|and)\s*(\d+)\s*(?:days?\s*)?"
    r"(?:moving\s+averages?|ma)\b",
    re.IGNORECASE,
)
_WINDOW_PAIR_WINDOW_RE = re.compile(
    r"\b(\d+)\s*(?:days?\s*)?(?:/|and)\s*(\d+)\s*days?\s+windows?\b",
    re.IGNORECASE,
)
_LABELED_WINDOW_RE = re.compile(
    r"\b(?:fast|short)\s*(?:moving\s+averages?|ma)?\s*(\d+)\s*days?\b"
    r"|\b(?:slow|long)\s*(?:moving\s+averages?|ma)?\s*(\d+)\s*days?\b",
    re.IGNORECASE,
)
_NUMBER_FIRST_LABELED_WINDOW_RE = re.compile(
    r"\b(\d+)\s*days?\s*(?:fast|short)\s+windows?\b"
    r"|\b(\d+)\s*days?\s*(?:slow|long)\s+windows?\b",
    re.IGNORECASE,
)
_TICKER_TOKEN_PATTERN = r"(?:[A-Z][A-Z0-9.-]{0,9}|\d+\.[A-Z][A-Z0-9.-]{0,9})"
_TICKER_CUE_RE = re.compile(
    rf"\b(?:ticker|symbol|on|for)\s*(?:is|:|=)?\s*({_TICKER_TOKEN_PATTERN})\b",
    re.IGNORECASE,
)
_UPPERCASE_TICKER_RE = re.compile(rf"\b({_TICKER_TOKEN_PATTERN})\b")
_ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_YEAR_RE = re.compile(r"\b(?:since|from)\s+(\d{4})\b", re.IGNORECASE)
_CAPITAL_RE = re.compile(
    r"\b(?:initial\s+capital|capital)\s*(?:of|=|:)?\s*\$?"
    r"([\d,]+(?:\.\d+)?)\b",
    re.IGNORECASE,
)
_RSI_RE = re.compile(r"\brsi\b", re.IGNORECASE)
_RSI_PERIOD_RE = re.compile(
    r"\b(\d+)\s*(?:-|\s)days?\s+rsi\b"
    r"|\brsi\s+(?:period\s*)?(?:(?:of|is)\s+)?(\d+)\b",
    re.IGNORECASE,
)
_OVERSOLD_RE = re.compile(
    r"\b(?:oversold(?:\s+threshold)?|buy\s+below)\s*"
    r"(?:(?:is|at|below)\s*)?(\d+)\b",
    re.IGNORECASE,
)
_OVERBOUGHT_RE = re.compile(
    r"\b(?:overbought(?:\s+threshold)?|sell\s+above)\s*"
    r"(?:(?:is|at|above)\s*)?(\d+)\b",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"\b[A-Za-z]+\b")
_EXPECTED_KEYWORDS = (
    "moving",
    "average",
    "averages",
    "crossover",
    "since",
    "from",
    "day",
    "days",
    "window",
    "windows",
    "fast",
    "slow",
    "short",
    "long",
    "ticker",
    "symbol",
    "initial",
    "capital",
)


def _normalize_keywords(text: str) -> str:
    """Correct only close, lowercase strategy-keyword misspellings."""

    def replace_word(match: re.Match[str]) -> str:
        word = match.group(0)
        normalized = word.lower()
        if word.isupper() or len(word) < 4 or normalized in _EXPECTED_KEYWORDS:
            return word

        match_candidates = get_close_matches(
            normalized, _EXPECTED_KEYWORDS, n=1, cutoff=0.8
        )
        return match_candidates[0] if match_candidates else word

    return _WORD_RE.sub(replace_word, text)


def _find_windows(text: str) -> tuple[int, int] | None:
    """Return the fast and slow windows found anywhere in *text*."""
    pair_match = _WINDOW_PAIR_RE.search(text)
    if pair_match:
        return tuple(sorted(map(int, pair_match.groups())))

    window_match = _WINDOW_PAIR_WINDOW_RE.search(text)
    if window_match:
        return tuple(sorted(map(int, window_match.groups())))

    fast_window = slow_window = None
    for window_pattern in (_LABELED_WINDOW_RE, _NUMBER_FIRST_LABELED_WINDOW_RE):
        for labeled_match in window_pattern.finditer(text):
            if labeled_match.group(1) is not None:
                fast_window = int(labeled_match.group(1))
            else:
                slow_window = int(labeled_match.group(2))

    if fast_window is not None and slow_window is not None:
        return fast_window, slow_window

    return None


def _find_ticker(text: str) -> str | None:
    """Find a ticker from a cue, or from an unambiguous uppercase token."""
    for cue_match in _TICKER_CUE_RE.finditer(text):
        candidate = cue_match.group(1).upper()
        if candidate not in {"TICKER", "SYMBOL"}:
            return candidate

    uppercase_match = _UPPERCASE_TICKER_RE.search(text)
    return uppercase_match.group(1) if uppercase_match else None


def _find_start_date(text: str) -> str | None:
    """Return an ISO date, using January 1 when only a year is supplied."""
    date_match = _ISO_DATE_RE.search(text)
    if date_match:
        return date_match.group(1)

    year_match = _YEAR_RE.search(text)
    if year_match:
        return f"{year_match.group(1)}-01-01"

    return None


def _find_initial_capital(text: str) -> float:
    capital_match = _CAPITAL_RE.search(text)
    return (
        float(capital_match.group(1).replace(",", ""))
        if capital_match
        else DEFAULT_INITIAL_CAPITAL
    )


def _parse_rsi_strategy(text: str) -> dict:
    ticker = _find_ticker(text)
    if ticker is None:
        raise ValueError(
            "Could not find a ticker. Include it after 'on' or 'for', for example 'on AAPL'."
        )

    start_date = _find_start_date(text)
    if start_date is None:
        raise ValueError(
            "Could not find a start date. Include a YYYY-MM-DD date or a year after 'since' or 'from'."
        )

    period_match = _RSI_PERIOD_RE.search(text)
    rsi_period = (
        int(period_match.group(1) or period_match.group(2))
        if period_match
        else DEFAULT_RSI_PERIOD
    )

    oversold_match = _OVERSOLD_RE.search(text)
    if oversold_match is None:
        raise ValueError("Could not find an oversold threshold for the RSI strategy.")

    overbought_match = _OVERBOUGHT_RE.search(text)
    if overbought_match is None:
        raise ValueError("Could not find an overbought threshold for the RSI strategy.")

    oversold_threshold = int(oversold_match.group(1))
    overbought_threshold = int(overbought_match.group(1))
    if oversold_threshold >= overbought_threshold:
        raise ValueError(
        f"Oversold threshold ({oversold_threshold}) must be less than "
        f"overbought threshold ({overbought_threshold})."
    )
    return {
        "strategy_type": "rsi",
        "ticker": ticker,
        "start_date": start_date,
        "rsi_period": rsi_period,
        "oversold_threshold": oversold_threshold,
        "overbought_threshold": overbought_threshold,
        "initial_capital": _find_initial_capital(text),
    }


def parse_strategy(text: str) -> dict:
    """Extract a moving-average or RSI backtest configuration."""
    if not isinstance(text, str):
        raise ValueError("Strategy description must be a string.")

    text = _normalize_keywords(text)

    if _RSI_RE.search(text):
        return _parse_rsi_strategy(text)

    windows = _find_windows(text)
    if windows is None:
        raise ValueError(
            "Could not find moving-average window sizes. "
            "Use a format such as '10/50 day moving average' or '20 and 100 day MA'."
        )
    fast_window, slow_window = windows

    ticker = _find_ticker(text)
    if ticker is None:
        raise ValueError(
            "Could not find a ticker. Include it after 'on' or 'for', for example 'on AAPL'."
        )

    start_date = _find_start_date(text)
    if start_date is None:
        raise ValueError(
            "Could not find a start date. Include a YYYY-MM-DD date or a year after 'since' or 'from'."
        )

    return {
        "ticker": ticker,
        "start_date": start_date,
        "fast_window": fast_window,
        "slow_window": slow_window,
        "initial_capital": _find_initial_capital(text),
    }