import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from seismic_mt.mt_inversion import MomentTensorResult, normalize_mt

logger = logging.getLogger(__name__)

HUDSON_PURE_DC = (0.0, 0.0)
HUDSON_PURE_CLVD_POS = (1.0, 0.0)
HUDSON_PURE_CLVD_NEG = (-1.0, 0.0)
HUDSON_PURE_ISO_POS = (0.0, 1.0)
HUDSON_PURE_ISO_NEG = (0.0, -1.0)

SOURCE_TYPE_REGIONS = {
    "Pure DC": {"k_range": (-0.1, 0.1), "T_range": (-0.1, 0.1), "color": "#e74c3c"},
    "Dominant DC": {"k_range": (-0.4, 0.4), "T_range": (-0.3, 0.3), "color": "#e67e22"},
    "CLVD + DC (+)": {"k_range": (0.1, 1.0), "T_range": (-0.5, 0.5), "color": "#3498db"},
    "CLVD + DC (-)": {"k_range": (-1.0, -0.1), "T_range": (-0.5, 0.5), "color": "#2980b9"},
    "ISO Explosion + DC": {"k_range": (-0.5, 0.5), "T_range": (0.1, 1.0), "color": "#2ecc71"},
    "ISO Collapse + DC": {"k_range": (-0.5, 0.5), "T_range": (-1.0, -0.1), "color": "#9b59b6"},
    "ISO Explosion + CLVD": {"k_range": (0.3, 1.0), "T_range": (0.3, 1.0), "color": "#1abc9c"},
    "ISO Collapse + CLVD": {"k_range": (0.3, 1.0), "T_range": (-1.0, -0.3), "color": "#8e44ad"},
}


@dataclass
class HudsonPoint:
    k: float
    T: float
    label: str = ""
    mt_vector: Optional[np.ndarray] = None
    dc_pct: float = 0.0
    clvd_pct: float = 0.0
    iso_pct: float = 0.0
    mw: float = 0.0
    color: str = "#2c3e50"
    marker_size: float = 10.0
    extra: Dict = field(default_factory=dict)


def mt_to_hudson(mt: np.ndarray) -> Tuple[float, float]:
    mt = np.asarray(mt, dtype=np.float64).flatten()
    if mt.shape[0] != 6:
        raise ValueError(f"Moment tensor must have 6 elements, got {mt.shape[0]}")

    M = np.array([
        [mt[0], mt[3], mt[4]],
        [mt[3], mt[1], mt[5]],
        [mt[4], mt[5], mt[2]],
    ], dtype=np.float64)

    eigvals, _ = np.linalg.eigh(M)
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    l1, l2, l3 = eigvals[0], eigvals[1], eigvals[2]

    m0 = np.sqrt(0.5 * np.sum(mt ** 2))

    m_iso = (l1 + l2 + l3) / 3.0
    l1d = l1 - m_iso
    l2d = l2 - m_iso
    l3d = l3 - m_iso

    m0_dev = np.sqrt(0.5 * (l1d ** 2 + l2d ** 2 + l3d ** 2))

    if m0_dev > 1e-30:
        diff = l1d - l3d
        k_dev = 3.0 * (l1d + l3d) / diff
        T = np.sign(m_iso) * np.sqrt(1.5) * np.abs(m_iso) / m0
        k = k_dev * (m0_dev / m0)
        T = float(np.clip(T, -1.0, 1.0))
        k = float(np.clip(k, -1.0, 1.0))

        abs_sum = abs(k) + abs(T)
        if abs_sum > 1.0 + 1e-10:
            k /= abs_sum
            T /= abs_sum
    else:
        if m0 > 1e-30:
            T = np.sign(m_iso) * 1.0
        else:
            T = 0.0
        k = 0.0

    return float(k), float(T)


def hudson_to_source_type(k: float, T: float) -> str:
    if abs(k) < 0.05 and abs(T) < 0.05:
        return "Pure Double-Couple"
    elif abs(T) > 0.9:
        return "Pure Isotropic (Explosion)" if T > 0 else "Pure Isotropic (Collapse)"
    elif abs(k) > 0.9:
        return "Pure CLVD"
    elif abs(k) < 0.2 and abs(T) < 0.2:
        return "DC-Dominant"
    elif abs(T) < abs(k):
        if k > 0:
            return "CLVD(+) + DC"
        else:
            return "CLVD(-) + DC"
    else:
        if T > 0:
            return "ISO (Explosion) + DC"
        else:
            return "ISO (Collapse) + DC"


def classify_hudson_region(k: float, T: float) -> str:
    distances = {}
    for name, spec in SOURCE_TYPE_REGIONS.items():
        k_min, k_max = spec["k_range"]
        T_min, T_max = spec["T_range"]
        if k_min <= k <= k_max and T_min <= T <= T_max:
            kc = 0.5 * (k_min + k_max)
            Tc = 0.5 * (T_min + T_max)
            dist = np.sqrt((k - kc) ** 2 + (T - Tc) ** 2)
            distances[name] = dist

    if distances:
        return min(distances, key=distances.get)

    abs_sum = abs(k) + abs(T)
    if abs_sum > 1.0 + 1e-10:
        return "Outside Physical Region"
    if T > 0:
        return "Mixed Explosive"
    else:
        return "Mixed Collapse"


def result_to_hudson_point(
    result: MomentTensorResult,
    label: str = "",
    color: Optional[str] = None,
    marker_size: float = 10.0,
) -> HudsonPoint:
    k, T = mt_to_hudson(result.mt)

    if color is None:
        if abs(k) < 0.1 and abs(T) < 0.1:
            color = "#e74c3c"
        elif abs(T) > abs(k):
            color = "#2ecc71" if T > 0 else "#9b59b6"
        else:
            color = "#3498db" if k > 0 else "#2980b9"

    return HudsonPoint(
        k=float(k),
        T=float(T),
        label=label,
        mt_vector=result.mt.copy(),
        dc_pct=float(result.dc_percentage),
        clvd_pct=float(result.clvd_percentage),
        iso_pct=float(result.iso_percentage),
        mw=float(result.mw),
        color=color,
        marker_size=marker_size,
    )


def _build_hudson_diamond_vertices() -> Tuple[np.ndarray, np.ndarray]:
    n = 200
    k = np.concatenate([
        np.linspace(0, 1, n),
        np.linspace(1, 0, n),
        np.linspace(0, -1, n),
        np.linspace(-1, 0, n),
    ])
    T = np.concatenate([
        np.linspace(1, 0, n),
        np.linspace(0, -1, n),
        np.linspace(-1, 0, n),
        np.linspace(0, 1, n),
    ])
    return k, T


def plot_hudson(
    points: Union[HudsonPoint, Sequence[HudsonPoint], Sequence[MomentTensorResult]],
    title: str = "Hudson Source Type Diagram",
    show_regions: bool = True,
    show_annotations: bool = True,
    show_reference_mechanisms: bool = True,
    width: int = 700,
    height: int = 700,
    auto_open: bool = False,
    output_path: Optional[str] = None,
    return_fig: bool = False,
):
    try:
        import plotly.graph_objects as go
    except ImportError:
        raise ImportError(
            "Plotly is required for Hudson plots. Install with: pip install plotly"
        )

    if isinstance(points, HudsonPoint):
        points = [points]

    hudson_points = []
    for p in points:
        if isinstance(p, MomentTensorResult):
            hudson_points.append(result_to_hudson_point(p))
        elif isinstance(p, HudsonPoint):
            hudson_points.append(p)
        elif isinstance(p, np.ndarray) and p.flatten().shape[0] == 6:
            k, T = mt_to_hudson(p)
            hudson_points.append(HudsonPoint(k=float(k), T=float(T)))
        else:
            raise TypeError(f"Unsupported point type: {type(p)}")

    fig = go.Figure()

    if show_regions:
        _add_region_traces(fig)

    _add_diamond_boundary(fig)
    _add_axes_lines(fig)

    if show_reference_mechanisms:
        _add_reference_mechanisms(fig)

    _add_data_points(fig, hudson_points)

    if show_annotations:
        _add_text_annotations(fig)

    fig.update_layout(
        title=dict(text=title, x=0.5, font=dict(size=18)),
        width=width,
        height=height,
        xaxis=dict(
            title=dict(text="k (CLVD ↔ DC)", font=dict(size=14)),
            range=[-1.15, 1.15],
            zeroline=False,
            showgrid=False,
            tickvals=[-1.0, -0.5, 0.0, 0.5, 1.0],
            tickfont=dict(size=12),
        ),
        yaxis=dict(
            title=dict(text="T (Isotropic ↔ Deviatoric)", font=dict(size=14)),
            range=[-1.15, 1.15],
            zeroline=False,
            showgrid=False,
            tickvals=[-1.0, -0.5, 0.0, 0.5, 1.0],
            tickfont=dict(size=12),
            scaleanchor="x",
            scaleratio=1,
        ),
        plot_bgcolor="white",
        paper_bgcolor="white",
        showlegend=True,
        legend=dict(
            x=1.02,
            y=1.0,
            xanchor="left",
            font=dict(size=11),
            bgcolor="rgba(255,255,255,0.9)",
        ),
        margin=dict(l=80, r=150, t=80, b=80),
    )

    if output_path is not None:
        if output_path.endswith(".html"):
            fig.write_html(output_path)
        elif output_path.endswith(".png") or output_path.endswith(".jpg") or output_path.endswith(".jpeg"):
            try:
                fig.write_image(output_path)
            except Exception as e:
                logger.warning(f"Could not write static image (kaleido may be missing): {e}")
                fig.write_html(output_path.replace(".png", ".html").replace(".jpg", ".html"))
        else:
            fig.write_html(output_path)

    if auto_open:
        fig.show()

    if return_fig:
        return fig


def _add_region_traces(fig) -> None:
    try:
        import plotly.graph_objects as go
    except ImportError:
        return

    tri_specs = [
        (0, 0, 1, 0, 0, 1, "Explosion + CLVD+", "rgba(46, 204, 113, 0.18)"),
        (0, 0, 0, 1, -1, 0, "Explosion + CLVD-", "rgba(39, 174, 96, 0.18)"),
        (0, 0, -1, 0, 0, -1, "Collapse + CLVD-", "rgba(155, 89, 182, 0.18)"),
        (0, 0, 0, -1, 1, 0, "Collapse + CLVD+", "rgba(142, 68, 173, 0.18)"),
        (0, 0, 1, 0, 0, -1, "CLVD + DC region", "rgba(52, 152, 219, 0.10)"),
        (0, 0, -1, 0, 0, 1, "CLVD + DC region", "rgba(41, 128, 185, 0.10)"),
    ]

    for i, (kx, ky, x2, y2, x3, y3, name, color) in enumerate(tri_specs):
        if i < 4:
            fig.add_trace(go.Scatter(
                x=[kx, x2, x3, kx],
                y=[ky, y2, y3, ky],
                fill="toself",
                fillcolor=color,
                mode="lines",
                line=dict(width=0),
                name=name,
                hoverinfo="skip",
                showlegend=False,
            ))


def _add_diamond_boundary(fig) -> None:
    try:
        import plotly.graph_objects as go
    except ImportError:
        return

    k_dia, T_dia = _build_hudson_diamond_vertices()
    fig.add_trace(go.Scatter(
        x=k_dia,
        y=T_dia,
        mode="lines",
        line=dict(color="#2c3e50", width=2.5),
        name="Physical region boundary |k| + |T| ≤ 1",
        showlegend=True,
    ))


def _add_axes_lines(fig) -> None:
    try:
        import plotly.graph_objects as go
    except ImportError:
        return

    fig.add_hline(y=0.0, line=dict(color="#7f8c8d", width=1.2, dash="dash"),
                  showlegend=False)
    fig.add_vline(x=0.0, line=dict(color="#7f8c8d", width=1.2, dash="dash"),
                  showlegend=False)


def _add_reference_mechanisms(fig) -> None:
    try:
        import plotly.graph_objects as go
    except ImportError:
        return

    refs = [
        (0.0, 0.0, "DC", "#e74c3c", "diamond"),
        (1.0, 0.0, "CLVD+", "#3498db", "square"),
        (-1.0, 0.0, "CLVD-", "#2980b9", "square"),
        (0.0, 1.0, "ISO+", "#2ecc71", "circle"),
        (0.0, -1.0, "ISO-", "#9b59b6", "circle"),
    ]
    for x, y, label, color, sym in refs:
        fig.add_trace(go.Scatter(
            x=[x],
            y=[y],
            mode="markers",
            marker=dict(symbol=sym, size=12, color=color, line=dict(color="black", width=1.5)),
            name=f"Ref: {label}",
            text=[label],
            textposition="top center",
            showlegend=True,
            hovertemplate=f"<b>{label}</b><br>k={x:.2f}, T={y:.2f}<extra></extra>",
        ))


def _add_data_points(fig, hudson_points: List[HudsonPoint]) -> None:
    try:
        import plotly.graph_objects as go
    except ImportError:
        return

    if not hudson_points:
        return

    xs = [p.k for p in hudson_points]
    ys = [p.T for p in hudson_points]
    colors = [p.color for p in hudson_points]
    sizes = [p.marker_size for p in hudson_points]
    labels = [p.label for p in hudson_points]

    hovertexts = []
    for p in hudson_points:
        src_type = hudson_to_source_type(p.k, p.T)
        region = classify_hudson_region(p.k, p.T)
        ht = f"<b>{p.label if p.label else 'Event'}</b><br>"
        ht += f"k = {p.k:+.3f}<br>"
        ht += f"T = {p.T:+.3f}<br>"
        ht += f"Type: {src_type}<br>"
        ht += f"Region: {region}<br>"
        ht += f"DC={p.dc_pct:.1f}%, CLVD={p.clvd_pct:.1f}%, ISO={p.iso_pct:.1f}%"
        if p.mw > -900:
            ht += f"<br>Mw = {p.mw:.2f}"
        hovertexts.append(ht)

    fig.add_trace(go.Scatter(
        x=xs,
        y=ys,
        mode="markers+text",
        marker=dict(
            size=sizes,
            color=colors,
            line=dict(color="black", width=1.0),
            opacity=0.85,
        ),
        text=labels,
        textposition="top right",
        textfont=dict(size=11),
        hovertext=hovertexts,
        hoverinfo="text",
        name="Inversion Results",
        showlegend=True,
    ))


def _add_text_annotations(fig) -> None:
    try:
        import plotly.graph_objects as go
    except ImportError:
        return

    annotations = [
        dict(x=0.0, y=1.07, text="← Explosion (+ISO) →", showarrow=False,
             font=dict(size=12, color="#27ae60")),
        dict(x=0.0, y=-1.07, text="← Collapse (-ISO) →", showarrow=False,
             font=dict(size=12, color="#8e44ad")),
        dict(x=1.08, y=0.0, text="CLVD(+)", showarrow=False,
             font=dict(size=12, color="#2980b9"), textangle=0),
        dict(x=-1.08, y=0.0, text="CLVD(-)", showarrow=False,
             font=dict(size=12, color="#2980b9"), textangle=0),
        dict(x=0.0, y=0.0, text="DC", showarrow=False,
             font=dict(size=13, color="#c0392b")),
    ]
    for ann in annotations:
        fig.add_annotation(ann)


def plot_hudson_from_results(
    results: Union[MomentTensorResult, Sequence[MomentTensorResult]],
    labels: Optional[Sequence[str]] = None,
    title: str = "Hudson Source Type Diagram",
    color_by: str = "auto",
    **kwargs,
):
    if isinstance(results, MomentTensorResult):
        results = [results]

    if labels is None:
        labels = [f"Event {i+1}" for i in range(len(results))]

    points = []
    for i, res in enumerate(results):
        label = labels[i] if i < len(labels) else f"Event {i+1}"

        if color_by == "auto":
            color = None
        elif color_by == "mw" and hasattr(res, "mw"):
            try:
                import plotly.colors as pc
                cmap = pc.sequential.Viridis
                mw_clamped = float(np.clip(res.mw, 0, 8))
                idx = int(mw_clamped / 8.0 * (len(cmap) - 1))
                color = cmap[idx]
            except Exception:
                color = None
        elif color_by == "vr" and hasattr(res, "variance_reduction"):
            try:
                import plotly.colors as pc
                cmap = pc.sequential.RdYlGn
                vr_clamped = float(np.clip(res.variance_reduction, 0, 100))
                idx = int(vr_clamped / 100.0 * (len(cmap) - 1))
                color = cmap[idx]
            except Exception:
                color = None
        else:
            color = None

        pt = result_to_hudson_point(res, label=label, color=color)
        size = 10.0
        if hasattr(res, "variance_reduction") and res.variance_reduction > 0:
            size = 6.0 + 14.0 * float(min(1.0, res.variance_reduction / 100.0))
        pt.marker_size = size
        points.append(pt)

    return plot_hudson(points, title=title, **kwargs)


def hudson_decomposition_summary(k: float, T: float) -> Dict[str, float]:
    abs_sum = abs(k) + abs(T)
    if abs_sum > 1.0 + 1e-10:
        k /= abs_sum
        T /= abs_sum

    T_abs = abs(T)
    k_abs = abs(k)

    iso_frac = T_abs
    deviatoric_frac = 1.0 - T_abs

    clvd_frac_devi = k_abs
    dc_frac_devi = 1.0 - k_abs

    dc_pct = deviatoric_frac * dc_frac_devi * 100.0
    clvd_pct = deviatoric_frac * clvd_frac_devi * 100.0
    iso_pct = iso_frac * 100.0

    total = dc_pct + clvd_pct + iso_pct
    if total > 0:
        dc_pct = dc_pct / total * 100.0
        clvd_pct = clvd_pct / total * 100.0
        iso_pct = iso_pct / total * 100.0

    return {
        "dc_pct": float(dc_pct),
        "clvd_pct": float(clvd_pct),
        "iso_pct": float(iso_pct),
        "iso_sign": 1.0 if T >= 0 else -1.0,
        "clvd_sign": 1.0 if k >= 0 else -1.0,
    }
