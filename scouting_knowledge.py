POSITION_PROFILES = {
    "QB": "Quarterbacks are usually judged less by raw testing than by size, functional movement, and enough mobility to extend plays. Use combine data as supporting context, not the main evaluation.",
    "RB": "Running backs rely on burst, long speed, contact balance, and compact size. Forty time, broad jump, vertical jump, and weight all help describe the athletic profile.",
    "WR": "Wide receivers need acceleration, long speed, explosion, and body control. Forty time, vertical jump, broad jump, shuttle, and 3-cone help explain separation and contested-catch athleticism.",
    "TE": "Tight ends need size-adjusted speed, explosion, strength, and enough agility to separate from linebackers and safeties.",
    "OL": "Offensive linemen are judged by size, play strength, short-area movement, and explosiveness. Forty time matters less than agility, size, broad jump, and bench press.",
    "DL": "Interior defensive linemen need mass, power, explosion, and short-area movement. Bench, broad jump, vertical jump, and size are more meaningful than pure long speed.",
    "EDGE": "Edge rushers need burst, bend, closing speed, length/size, and agility. Forty time, vertical, broad, shuttle, and 3-cone are useful athletic indicators.",
    "LB": "Linebackers need range, short-area quickness, explosiveness, and enough size to take on blocks. Forty, shuttle, 3-cone, vertical, and broad jump matter.",
    "CB": "Cornerbacks need speed, agility, burst, and enough size/length to match receivers. Forty, shuttle, 3-cone, vertical, and broad jump are high-value metrics.",
    "S": "Safeties need range, explosiveness, change of direction, and enough size for run support. Forty, vertical, broad jump, shuttle, and 3-cone matter.",
}

METRIC_DOCS = {
    "40yd": "The 40-yard dash measures long speed and acceleration. Lower times are better. It matters most for WR, CB, RB, S, LB, and EDGE prospects.",
    "Vertical": "Vertical jump measures lower-body explosiveness. Higher jumps suggest better burst, leaping ability, and power generation.",
    "Broad Jump": "Broad jump measures horizontal explosion. It is useful for burst, lower-body power, and first-step explosiveness.",
    "Bench": "Bench press measures upper-body endurance and play-strength indicators. It is most relevant for OL, DL, EDGE, LB, and TE prospects.",
    "3Cone": "The 3-cone drill measures bend, body control, and change of direction. Lower times are better.",
    "Shuttle": "The short shuttle measures lateral quickness and short-area agility. Lower times are better.",
    "Size": "Height and weight are context metrics. Bigger is not automatically better, but size matters when compared with positional expectations.",
}


def retrieve_scouting_context(query: str, position: str | None = None, max_items: int = 5) -> str:
    """Simple keyword-based RAG retrieval from local scouting notes."""
    query_lower = query.lower()
    selected = []

    if position and position in POSITION_PROFILES:
        selected.append(f"Position context ({position}): {POSITION_PROFILES[position]}")

    keyword_map = {
        "speed": "40yd",
        "forty": "40yd",
        "40": "40yd",
        "explosive": "Vertical",
        "explosiveness": "Vertical",
        "vertical": "Vertical",
        "broad": "Broad Jump",
        "strength": "Bench",
        "bench": "Bench",
        "agility": "Shuttle",
        "shuttle": "Shuttle",
        "3-cone": "3Cone",
        "3cone": "3Cone",
        "cone": "3Cone",
        "size": "Size",
        "height": "Size",
        "weight": "Size",
    }

    for keyword, metric in keyword_map.items():
        if keyword in query_lower and metric in METRIC_DOCS:
            text = f"Metric context ({metric}): {METRIC_DOCS[metric]}"
            if text not in selected:
                selected.append(text)

    if not selected:
        selected.extend([
            "General scouting context: Combine data describes athletic traits, not complete football ability. Film, production, medicals, and role fit still matter.",
            "Trait grading context: Compare players to others at the same or similar position so grades are fair and position-specific.",
        ])

    return "\n".join(selected[:max_items])