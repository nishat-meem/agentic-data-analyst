"""The one chart look: every Plotly figure (dashboard and agent) goes through `apply_theme`.

Series colors are the dark-mode steps of a validated categorical palette (colorblind-safe
in this fixed order; checked against the page background #0B0F1A and card background
#151B2B). Assign them in order, never cycled, and let color follow the entity: revenue is
always slot 1 and profit slot 2, in every chart.
"""

import plotly.graph_objects as go

SERIES_COLORS = [
    "#338ced",  # 1 blue
    "#e76624",  # 2 orange
    "#00a888",  # 3 aqua
    "#d28e05",  # 4 yellow
    "#e24d8b",  # 5 magenta
    "#0aac23",  # 6 green
    "#9887ef",  # 7 violet
    "#eb6263",  # 8 red
]
# Revenue is SUM(sales) (glossary), so "sales" is the same entity and the same color.
ENTITY_COLORS = {"revenue": SERIES_COLORS[0], "sales": SERIES_COLORS[0], "profit": SERIES_COLORS[1]}
MAX_BAR_PX = 24  # bars never fill their band: the rest of the slot stays air

BACKGROUND = "#0B0F1A"  # = backgroundColor; ring around end dots
TEXT = "#E5E7EB"  # matches textColor in .streamlit/config.toml
TEXT_MUTED = "#9CA3AF"  # axis ticks, legend
GRID = "#1F2637"  # hairline gridlines, one step off the background
AXIS = "#3A4255"  # baseline / axis line
HOVER_BG = "#151B2B"  # = secondaryBackgroundColor
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'


def series_color(name: str, index: int = 0) -> str:
    """Color for a named measure (revenue, profit), else the slot at `index`."""
    return ENTITY_COLORS.get(name.lower(), SERIES_COLORS[index % len(SERIES_COLORS)])


def assign_colors(names: list[str]) -> list[str]:
    """One color per series: entity colors for named measures (revenue, sales, profit),
    then the remaining slots in fixed order, never reusing a slot within one chart."""
    entity = [ENTITY_COLORS.get(name.strip().lower()) for name in names]
    free = iter(color for color in SERIES_COLORS if color not in entity)
    return [color or next(free, SERIES_COLORS[-1]) for color in entity]


def color_figure(fig: go.Figure) -> go.Figure:
    """Color an uncolored figure (agent charts come from the backend without colors)."""
    pies = [trace for trace in fig.data if trace.type == "pie"]
    for pie in pies:  # one slot per slice, in order; a background gap between slices
        pie.marker.colors = SERIES_COLORS[: len(pie.labels)]
        pie.marker.line = {"color": BACKGROUND, "width": 2}
        pie.textfont = {"color": TEXT}
        pie.outsidetextfont = {"color": TEXT}
    others = [trace for trace in fig.data if trace.type != "pie"]
    for trace, color in zip(others, assign_colors([t.name or "" for t in others]), strict=True):
        if trace.type == "bar":
            trace.marker.color = color
        else:
            trace.line.color = color
            trace.marker.color = color
    return fig


def fit_bars(fig: go.Figure, height: int, width: int) -> go.Figure:
    """Cap bar thickness at MAX_BAR_PX by widening the gap between categories.

    `width` is an estimate of the plot width (Streamlit sizes it to the column)."""
    bars = [trace for trace in fig.data if trace.type == "bar"]
    if not bars:
        return fig
    horizontal = bars[0].orientation == "h"
    categories = max(len(trace.y if horizontal else trace.x) for trace in bars)
    length = (height if horizontal else width) - 16  # plot length along the category axis
    band = length / max(categories, 1)
    thickness = MAX_BAR_PX * len(bars)  # grouped bars share one band
    fig.update_layout(bargap=min(0.8, max(0.2, 1 - thickness / band)), bargroupgap=0.1)
    return fig


def apply_theme(fig: go.Figure, height: int | None = None) -> go.Figure:
    """Transparent background, recessive hairline grid, compact margins, readable hover."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": FONT, "color": TEXT_MUTED, "size": 12},
        colorway=SERIES_COLORS,
        margin={"l": 8, "r": 8, "t": 8, "b": 8},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0,
            "title_text": "",
            "font": {"color": TEXT},
        },
        hoverlabel={"bgcolor": HOVER_BG, "bordercolor": AXIS, "font": {"color": TEXT}},
        barcornerradius=4,  # rounded data end, square at the baseline
    )
    # automargin grows the small margins just enough to fit tick labels (never clipped).
    fig.update_xaxes(
        automargin=True,
        showgrid=False,
        zeroline=False,
        linecolor=AXIS,
        tickcolor=AXIS,
        title_font_color=TEXT_MUTED,
    )
    fig.update_yaxes(
        automargin=True,
        gridcolor=GRID,
        gridwidth=1,
        zeroline=True,
        zerolinecolor=AXIS,
        zerolinewidth=1,
        linecolor=AXIS,
        title_font_color=TEXT_MUTED,
    )
    if height:
        fig.update_layout(height=height)
    return fig
