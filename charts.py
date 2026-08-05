import plotly.express as px


def build_histogram(df, metric_column, label, color_column=None):
    fig = px.histogram(df, x=metric_column, color=color_column, title=label)
    # Plotly's default barmode is "relative" (stacked), which hides each
    # group's individual shape. The point of "Color by" is to compare
    # per-group distributions against each other, so groups must overlay
    # with partial opacity rather than stack. Harmless (and simpler than
    # conditioning on color_column) to set this even for the single-color
    # case, since there's nothing else to overlay there.
    fig.update_layout(xaxis_title=label, yaxis_title="Count", barmode="overlay")
    fig.update_traces(opacity=0.75)
    return fig
