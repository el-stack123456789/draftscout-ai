from __future__ import annotations

import re
from difflib import get_close_matches
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from scouting_knowledge import retrieve_scouting_context

DATA_DIR = Path(__file__).parent / "data"

NUMERIC_COLUMNS = ["Wt", "40yd", "Vertical", "Bench", "Broad Jump", "3Cone", "Shuttle"]
METRIC_COLUMNS = ["40yd", "Vertical", "Bench", "Broad Jump", "3Cone", "Shuttle"]
LOWER_IS_BETTER = {"40yd", "3Cone", "Shuttle"}

POSITION_ALIASES = {
    "wrs": "WR",
    "wide receivers": "WR",
    "receivers": "WR",

    "rbs": "RB",
    "running backs": "RB",

    "tes": "TE",
    "tight ends": "TE",

    "qbs": "QB",
    "quarterbacks": "QB",

    "cbs": "CB",
    "cornerbacks": "CB",
    "corners": "CB",

    "lbs": "LB",
    "linebackers": "LB",

    "safeties": "S",
    "defensive backs": "DB",
    "dbs": "DB",

    "edge rushers": "EDGE",
    "edges": "EDGE",

    "offensive linemen": "OL",
    "offensive linemans": "OL",
    "ots": "OL",
    "guards": "OL",
    "centers": "OL",

    "defensive linemen": "DL",
    "dts": "DL",
    "defensive tackles": "DL",
}

POSITION_GROUPS = {
    "QB": "QB",
    "RB": "RB",
    "WR": "WR",
    "TE": "TE",
    "OL": "OL", "OT": "OL", "G": "OL", "OG": "OL", "C": "OL",
    "DL": "DL", "DT": "DL", "NT": "DL",
    "EDGE": "EDGE", "DE": "EDGE", "OLB": "EDGE",
    "LB": "LB", "ILB": "LB",
    "CB": "CB",
    "S": "S", "SAF": "S", "FS": "S", "SS": "S",
    "DB": "DB",
    "K": "ST", "P": "ST", "LS": "ST",
}


def _height_to_inches(height) -> float:
    if pd.isna(height):
        return np.nan

    text = str(height).strip()
    if not text or text.lower() == "nan":
        return np.nan

    if "-" in text:
        feet, inches = text.split("-", 1)
        try:
            return int(feet) * 12 + int(inches)
        except ValueError:
            return np.nan

    return np.nan


def _position_group(pos) -> str:
    if pd.isna(pos):
        return "UNK"
    return POSITION_GROUPS.get(str(pos).strip().upper(), str(pos).strip().upper())


def _clean_player_name(name: str) -> str:
    return re.sub(r"\s+", " ", str(name).strip())


def _nanmean(values: list[float]) -> float:
    valid = [v for v in values if not pd.isna(v)]
    if not valid:
        return np.nan
    return float(np.mean(valid))


def load_combine_data(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load and clean all yearly Combine CSV text files."""
    files = sorted(data_dir.glob("*Combine*.txt"))

    if not files:
        raise FileNotFoundError(f"No Combine .txt files found in {data_dir.resolve()}")

    frames = []

    for file in files:
        year_match = re.search(r"(20\d{2})", file.name)
        year = int(year_match.group(1)) if year_match else None

        df = cast(
            pd.DataFrame,
            pd.read_csv(
                str(file),
                na_values=["", "-9999", "nan", "None"],
                keep_default_na=True,
            )
        )

        df.columns = [c.strip() for c in df.columns]
        df["Year"] = year
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)

    expected = [
        "Player", "Pos", "School", "College", "Ht", "Wt", "40yd", "Vertical",
        "Bench", "Broad Jump", "3Cone", "Shuttle", "Drafted (tm/rnd/yr)",
        "Player-additional", "Year"
    ]

    for col in expected:
        if col not in data.columns:
            data[col] = np.nan

    data["Player"] = data["Player"].apply(_clean_player_name)
    data["Pos"] = data["Pos"].astype(str).str.strip().str.upper().replace({"NAN": np.nan})
    data["PositionGroup"] = data["Pos"].apply(_position_group)
    data["HtIn"] = data["Ht"].apply(_height_to_inches)

    for col in NUMERIC_COLUMNS:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.dropna(subset=["Player"]).reset_index(drop=True)
    return data


_DF_CACHE: pd.DataFrame | None = None


def get_data() -> pd.DataFrame:
    global _DF_CACHE

    if _DF_CACHE is None:
        _DF_CACHE = load_combine_data()

    assert _DF_CACHE is not None
    return _DF_CACHE.copy()


def get_dataset_summary() -> dict:
    df = get_data()

    return {
        "players": int(len(df)),
        "years": f"{int(df['Year'].min())}-{int(df['Year'].max())}",
        "positions": int(df["PositionGroup"].nunique()),
    }


def get_all_player_names() -> list[str]:
    df = get_data()
    return sorted(df["Player"].dropna().unique().tolist())


def find_players_in_text(text: str, limit: int = 4) -> list[str]:
    df = get_data()
    lower = text.lower()
    matches = []

    for name in sorted(df["Player"].dropna().unique(), key=len, reverse=True):
        pattern = r"\b" + re.escape(name.lower()) + r"\b"
        if re.search(pattern, lower):
            matches.append(name)

        if len(matches) >= limit:
            break

    return matches


def extract_position_from_text(text: str) -> str | None:
    lower = text.lower()

    for alias, pos in sorted(POSITION_ALIASES.items(), key=lambda x: len(x[0]), reverse=True):
        if re.search(r"\b" + re.escape(alias) + r"\b", lower):
            return pos

    return None


def extract_year_from_text(text: str) -> int | None:
    match = re.search(r"\b(20\d{2})\b", text)

    if match:
        return int(match.group(1))

    return None


def lookup_player(player_name: str) -> tuple[pd.Series | None, str | None]:
    """Tool 1: Player lookup tool."""
    df = get_data()
    target = player_name.strip().lower()

    exact = df[df["Player"].str.lower() == target]

    if exact.empty:
        contains = df[df["Player"].str.lower().str.contains(re.escape(target), na=False)]
        if not contains.empty:
            exact = contains

    if exact.empty:
        choices = df["Player"].dropna().unique().tolist()
        close = get_close_matches(player_name, choices, n=1, cutoff=0.65)

        if close:
            exact = df[df["Player"] == close[0]]
            return exact.sort_values("Year", ascending=False).iloc[0], close[0]

        return None, None

    return exact.sort_values("Year", ascending=False).iloc[0], None


def _percentile(value: float, series: pd.Series, higher_is_better: bool) -> float:
    clean = pd.to_numeric(series, errors="coerce").dropna()

    if pd.isna(value) or len(clean) < 5:
        return np.nan

    if higher_is_better:
        return round((clean <= value).mean() * 100, 1)

    return round((clean >= value).mean() * 100, 1)


def _letter_grade(score: float) -> str:
    if pd.isna(score):
        return "N/A"
    if score >= 90:
        return "A"
    if score >= 80:
        return "A-"
    if score >= 70:
        return "B+"
    if score >= 60:
        return "B"
    if score >= 50:
        return "C+"
    if score >= 40:
        return "C"
    if score >= 30:
        return "D+"
    if score >= 20:
        return "D"
    return "F"


def grade_player_traits(row: pd.Series) -> dict:
    """Tool 2: Trait grading tool based on position-specific percentiles."""
    df = get_data()
    group = row.get("PositionGroup", "UNK")

    peers = df[df["PositionGroup"] == group]

    if len(peers) < 20 and group in {"CB", "S", "DB"}:
        peers = df[df["PositionGroup"].isin(["CB", "S", "DB"])]

    if len(peers) < 20:
        peers = df

    percentiles = {}

    for metric in METRIC_COLUMNS:
        higher = metric not in LOWER_IS_BETTER
        percentiles[metric] = _percentile(row.get(metric), peers[metric], higher)

    height_pct = _percentile(row.get("HtIn"), peers["HtIn"], True)
    weight_pct = _percentile(row.get("Wt"), peers["Wt"], True)

    trait_scores = {
        "Speed": percentiles["40yd"],
        "Explosiveness": _nanmean([percentiles["Vertical"], percentiles["Broad Jump"]]),
        "Agility": _nanmean([percentiles["3Cone"], percentiles["Shuttle"]]),
        "Strength": percentiles["Bench"],
        "Size/Frame": _nanmean([height_pct, weight_pct]),
    }

    trait_scores = {
        key: np.nan if pd.isna(value) else round(float(value), 1)
        for key, value in trait_scores.items()
    }

    available = [v for v in trait_scores.values() if not pd.isna(v)]
    overall = round(float(np.mean(available)), 1) if available else np.nan

    testing_metric_count = int(row[METRIC_COLUMNS].notna().sum())

    return {
        "position_group": group,
        "peer_count": int(len(peers)),
        "metric_percentiles": percentiles,
        "trait_scores": trait_scores,
        "trait_grades": {k: _letter_grade(v) for k, v in trait_scores.items()},
        "overall_score": overall,
        "overall_grade": _letter_grade(overall),
        "testing_metric_count": testing_metric_count,
    }


def _fmt(value, digits: int = 2) -> str:
    if pd.isna(value):
        return "Missing"

    if isinstance(value, (float, np.floating)):
        return f"{value:.{digits}f}"

    return str(value)


def _markdown_table(records: list[dict]) -> str:
    if not records:
        return ""

    columns = list(records[0].keys())
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"

    rows = []
    for record in records:
        row_values = []
        for col in columns:
            value = record.get(col)
            row_values.append(_fmt(value, 1) if isinstance(value, float) else _fmt(value))
        rows.append("| " + " | ".join(row_values) + " |")

    return "\n".join([header, separator] + rows)


def _player_metrics_markdown(row: pd.Series) -> str:
    return _markdown_table([{
        "Player": row["Player"],
        "Year": int(row["Year"]),
        "Pos": row["Pos"],
        "School": row["School"],
        "Ht": row["Ht"],
        "Wt": row["Wt"],
        "40yd": row["40yd"],
        "Vertical": row["Vertical"],
        "Bench": row["Bench"],
        "Broad Jump": row["Broad Jump"],
        "3Cone": row["3Cone"],
        "Shuttle": row["Shuttle"],
        "Drafted": row.get("Drafted (tm/rnd/yr)"),
    }])


def player_report_tool(player_name: str) -> str:
    """Tool 3: Generates deterministic evidence for one player."""
    row, corrected = lookup_player(player_name)

    if row is None:
        return (
            f"Player lookup tool: No player found for '{player_name}'. "
            "Ask the user to check spelling or try a different player."
        )

    grades = grade_player_traits(row)
    traits = grades["trait_scores"]
    grade_labels = grades["trait_grades"]
    context = retrieve_scouting_context(player_name, grades["position_group"])

    correction_note = f"\nMatched closest player: {corrected}\n" if corrected else ""

    trait_lines = "\n".join(
        f"- {trait}: {score if not pd.isna(score) else 'N/A'} / 100 ({grade_labels[trait]})"
        for trait, score in traits.items()
    )

    data_quality = (
        "Strong testing sample"
        if grades["testing_metric_count"] >= 4
        else "Limited testing sample; grade should be treated carefully"
    )

    return f"""Player lookup tool result:{correction_note}
{_player_metrics_markdown(row)}

Trait grading tool result:
- Benchmark group: {grades['position_group']} ({grades['peer_count']} peer records)
- Testing data quality: {data_quality}
- Overall athletic score: {_fmt(grades['overall_score'], 1)} / 100 ({grades['overall_grade']})
{trait_lines}

Retrieved RAG/scouting context:
{context}
""".strip()


def compare_players_tool(player_names: list[str]) -> str:
    """Tool 4: Player comparison tool."""
    rows = []
    missing = []

    for name in player_names:
        row, corrected = lookup_player(name)

        if row is None:
            missing.append(name)
        else:
            rows.append(row)

    if not rows:
        return "Comparison tool: None of the requested players were found."

    table_rows = []
    grade_sections = []

    for row in rows:
        grades = grade_player_traits(row)

        table_rows.append({
            "Player": row["Player"],
            "Year": int(row["Year"]),
            "Pos": row["Pos"],
            "School": row["School"],
            "Ht": row["Ht"],
            "Wt": row["Wt"],
            "40yd": row["40yd"],
            "Vertical": row["Vertical"],
            "Broad Jump": row["Broad Jump"],
            "3Cone": row["3Cone"],
            "Shuttle": row["Shuttle"],
            "Overall": grades["overall_score"],
            "Grade": grades["overall_grade"],
        })

        grade_sections.append(
            f"{row['Player']}: overall {_fmt(grades['overall_score'], 1)} "
            f"({grades['overall_grade']}); "
            + ", ".join(
                f"{k} {v if not pd.isna(v) else 'N/A'}"
                for k, v in grades["trait_scores"].items()
            )
        )

    missing_note = f"\nMissing players: {', '.join(missing)}" if missing else ""

    return f"""Player comparison tool result:
{_markdown_table(table_rows)}

Trait grading tool result:
{chr(10).join('- ' + line for line in grade_sections)}{missing_note}

Retrieved RAG/scouting context:
{retrieve_scouting_context('compare speed explosiveness agility size', rows[0].get('PositionGroup'))}
""".strip()


def rank_position_tool(position: str | None, year: int | None = None, top_n: int = 10) -> str:
    """Tool 5: Ranking tool for a position group."""
    if not position:
        return "Ranking tool: Please provide a position to rank."

    df = get_data()

    position_text = str(position)
    group = POSITION_ALIASES.get(position_text.lower(), position_text.upper())
    group = _position_group(group)

    subset = df[df["PositionGroup"] == group].copy()

    if year:
        subset = subset[subset["Year"] == year]

    if subset.empty:
        return f"Ranking tool: No players found for position {position} {year or ''}."

    rows = []

    for _, row in subset.iterrows():
        grades = grade_player_traits(row)

        if grades["testing_metric_count"] < 2:
            continue

        rows.append({
            "Player": row["Player"],
            "Year": int(row["Year"]),
            "Pos": row["Pos"],
            "School": row["School"],
            "40yd": row["40yd"],
            "Vertical": row["Vertical"],
            "Broad Jump": row["Broad Jump"],
            "Overall": grades["overall_score"],
            "Grade": grades["overall_grade"],
        })

    ranked = sorted(
        rows,
        key=lambda r: -1 if pd.isna(r["Overall"]) else r["Overall"],
        reverse=True
    )[:top_n]

    if not ranked:
        return (
            f"Ranking tool: Players found for {position}, but not enough drill data "
            "to calculate reliable rankings."
        )

    return f"""Ranking tool result for {group}{' in ' + str(year) if year else ''}:
{_markdown_table(ranked)}

Retrieved RAG/scouting context:
{retrieve_scouting_context('rank position speed explosiveness agility size', group)}
""".strip()


def build_tool_context(user_input: str) -> str:
    """Routes the user question to the best project tool before the LLM answers."""
    players = find_players_in_text(user_input)
    position = extract_position_from_text(user_input)
    year = extract_year_from_text(user_input)
    lower = user_input.lower()

    if len(players) >= 2:
        return compare_players_tool(players[:4])

    if len(players) == 1:
        return player_report_tool(players[0])

    if position and any(word in lower for word in ["rank", "top", "best", "highest", "class"]):
        return rank_position_tool(position, year=year, top_n=10)

    if position:
        return f"Retrieved RAG/scouting context:\n{retrieve_scouting_context(user_input, _position_group(position))}"

    return f"Retrieved RAG/scouting context:\n{retrieve_scouting_context(user_input)}"