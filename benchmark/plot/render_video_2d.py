"""Renders a NeuroMechFly-only comparison video for the 2D-observation
benchmark (`flexik.OrthographicViewXY`, see
`../flexik_rust/src/observations.rs` and `plot_2d_comparison.py`): the same
mocap sequence solved twice with `flexik.SequentialSolver` and the
NeuroMechFly examples' priors, once from the usual 3D keypoint observations and
once from only their x/y coordinates (as if seen by a camera looking straight
down/up the Z axis), overlaid to show how much pose accuracy that missing depth
information costs.

Reuses `render_video.py`'s NeuroMechFly setup (body plan, fixtures, from-JSON
forward-kinematics replica, hidden root-to-coxa bones)
rather than duplicating it - see that module's docstring for those details.

One 3D panel, drawn twice per frame: once at each keypoint's real solved
position, and once flattened onto the axes' own floor grid (z set to
`ax.get_zlim()[0]`, not literally 0) - the actual view the 2D fit was
observed from - faded so it reads as a shadow rather than a second skeleton.
The 3D-observation fit is blue
(`render_video.FIT_COLOR`/`plot_comparison.NEUROMECHFLY_COLOR`, thin bones,
small dots), the 2D-observation fit is green
(`plot_comparison.G1_COLOR`, thick bones) - the same two colors
`plot_2d_comparison.py` uses for "3d" vs. "xyview" - and raw MoCap keypoints
are gray dots.

Writes `results/example_clip_2d_xyview.mp4` (requires ffmpeg on PATH), plus
the frame at `render_video.STILL_TIME_S` into the video as a vector PDF,
`results/example_clip_2d_xyview_still.pdf`.

Usage (same environment as `render_video.py`):

    python render_video_2d.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import flexik
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
from matplotlib.text import TextPath
from mpl_toolkits.mplot3d.art3d import Line3DCollection, pathpatch_2d_to_3d
from plot_comparison import G1_COLOR
from render_video import (
    DPI,
    FIT_COLOR,
    MOCAP_COLOR,
    STILL_TIME_S,
    axis_limits,
    forward_kinematics_full,
    load_body,
    register_fonts,
    save_still,
)

OUT_DIR = Path(__file__).resolve().parent / "results"

FIT_3D_COLOR = FIT_COLOR
FIT_2D_COLOR = G1_COLOR

# Tighter than render_video.BODIES["neuromechfly"]["padding"] (1.02): that
# padding is tuned for the original video's own single skeleton, but here two
# overlaid fits plus the floor projection already fill the box, so a little
# less slack still holds every frame comfortably.
PADDING = 1.01

# Prior weights from the NeuroMechFly examples (`examples/python/from_3d.py`
# and `ortho2d.py`): a neutral and a smoothness prior of `PRIOR_WEIGHT` each,
# except that the 2D fit's neutral prior is twice as strong, since with depth
# unobserved it's the main thing keeping each keypoint at a plausible height.
PRIOR_WEIGHT = 1e-3
NEUTRAL_WEIGHTS = {"3d": PRIOR_WEIGHT, "2d": 2 * PRIOR_WEIGHT}

# The flattened (z=0) copies are a shadow/projection, not a second skeleton -
# faded out relative to the real, z-varying one.
FLAT_ALPHA = 0.35


def solve(tree, fixtures, observation):
    """Warm-started solve over `native_rate_frames` with the examples' priors
    (see `PRIOR_WEIGHT`), from either the 3D targets (`observation="3d"`) or
    their orthographic XY projection (`"2d"`). Returns one solved `State` per
    frame."""
    config = flexik.SolverConfig()
    config.add_dof_neutral_prior(hinge_weight=NEUTRAL_WEIGHTS[observation])
    config.add_dof_smoothness_prior(hinge_weight=PRIOR_WEIGHT)

    targets = np.array(
        [f["target_ego"] for f in fixtures["native_rate_frames"]], dtype=np.float32
    )
    n_frames, n_joints = len(targets), tree.n_joints
    # The root (joint 0) has no keypoint of its own, so it gets weight 0.
    positions = np.zeros((n_frames, n_joints, 3), dtype=np.float32)
    positions[:, 1:] = targets
    weights = np.ones((n_frames, n_joints), dtype=np.float32)
    weights[:, 0] = 0.0
    if observation == "3d":
        sequence = flexik.ObservationSequence.from_arrays(positions, weights)
    else:
        # One view, so the view axis has length 1.
        sequence = flexik.ObservationSequence.from_arrays(
            projections=[flexik.OrthographicViewXY()],
            pos_2d=positions[:, None, :, :2],
            weights_2d=weights[:, None],
        )
    results = flexik.SequentialSolver(tree, config).solve(sequence)
    return [result.state for result in results]


def add_floor_label(ax, x, y, z, s, size, color):
    """Draws `s` as a filled glyph-outline patch embedded in the z=`z` plane
    (via `pathpatch_2d_to_3d`), anchored at `(x, y)`, rather than `ax.text`'s
    single rigid rotation of the whole string. `ax.text`'s `zdir` only
    orients the text block as a flat rotated rectangle - every glyph stays
    undistorted, so it still reads as a sign propped up at an angle. Here
    each glyph outline is its own set of points, which the real 3D-to-2D
    projection then skews individually (the same perspective the floor grid
    itself has), so the string reads as actually painted on the floor."""
    patch = PathPatch(TextPath((x, y), s, size=size), facecolor=color, edgecolor="none")
    ax.add_patch(patch)
    pathpatch_2d_to_3d(patch, z=z, zdir="z")
    return patch


def flatten_z(frames, z_floor):
    """Copies of `frames` (each an (N, 3) array) with z set to `z_floor` -
    the XY-plane projection, drawn in the same 3D axes (on its own floor
    grid) rather than a separate 2D panel."""
    flat = [f.copy() for f in frames]
    for f in flat:
        f[:, 2] = z_floor
    return flat


def flatten_bones_z(bones, z_floor):
    """Same idea as `flatten_z`, for (E, 2, 3) bone-segment arrays."""
    flat = [b.copy() for b in bones]
    for b in flat:
        b[:, :, 2] = z_floor
    return flat


def prepare_neuromechfly():
    """Loads NeuroMechFly once and solves it twice (3D observations, then
    XY view). Also derives each set's counterpart flattened onto the axes' own
    floor - see `flatten_z`/`flatten_bones_z`."""
    cfg, joints, dof_offsets, tree, fixtures, edges = load_body("neuromechfly")
    states_3d = solve(tree, fixtures, "3d")
    states_2d = solve(tree, fixtures, "2d")
    native_frames = fixtures["native_rate_frames"]

    positions_3d = [
        forward_kinematics_full(
            joints, dof_offsets, s.dof_values, s.root_pos, s.root_quat
        )
        for s in states_3d
    ]
    positions_2d = [
        forward_kinematics_full(
            joints, dof_offsets, s.dof_values, s.root_pos, s.root_quat
        )
        for s in states_2d
    ]

    # Plotted in world coordinates, like `examples/plot_results.py`: the
    # recording is already centered on the thorax, and the 2D fit's root height
    # (unobservable from above) is part of what this video shows.
    mocap_frames = [np.array(f["target_ego"]) for f in native_frames]
    fitted_frames_3d = [np.array(list(p.values())) for p in positions_3d]
    fitted_frames_2d = [np.array(list(p.values())) for p in positions_2d]
    fitted_bones_3d = [
        np.array([[pos[parent], pos[child]] for parent, child in edges])
        for pos in positions_3d
    ]
    fitted_bones_2d = [
        np.array([[pos[parent], pos[child]] for parent, child in edges])
        for pos in positions_2d
    ]

    lo, hi = axis_limits(
        mocap_frames, fitted_frames_3d, fitted_frames_2d, padding=PADDING
    )
    # This is exactly the value `ax.set_zlim(lo[2], hi[2])` (see `setup_panel`)
    # gives `ax.get_zlim()[0]` - the floor grid the axes draw at the bottom
    # of the z range, computed here since it's needed before the axes exist.
    z_floor = lo[2]

    display_fps = cfg["fps"] * cfg["playback_speed"]
    return {
        "cfg": cfg,
        "mocap_frames": mocap_frames,
        "fitted_frames_3d": fitted_frames_3d,
        "fitted_frames_2d": fitted_frames_2d,
        "fitted_bones_3d": fitted_bones_3d,
        "fitted_bones_2d": fitted_bones_2d,
        "mocap_frames_flat": flatten_z(mocap_frames, z_floor),
        "fitted_frames_3d_flat": flatten_z(fitted_frames_3d, z_floor),
        "fitted_frames_2d_flat": flatten_z(fitted_frames_2d, z_floor),
        "fitted_bones_3d_flat": flatten_bones_z(fitted_bones_3d, z_floor),
        "fitted_bones_2d_flat": flatten_bones_z(fitted_bones_2d, z_floor),
        "lo": lo,
        "hi": hi,
        "display_fps": display_fps,
        "n_frames": len(states_3d),
    }


def legend_handles():
    return [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            color=MOCAP_COLOR,
            label="MoCap keypoints",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="-",
            color=FIT_3D_COLOR,
            label="3D-observation fit",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="-",
            color=FIT_2D_COLOR,
            label="2D-observation fit",
        ),
    ]


def setup_panel(ax, body):
    cfg = body["cfg"]
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlim(body["lo"][0], body["hi"][0])
    ax.set_ylim(body["lo"][1], body["hi"][1])
    ax.set_zlim(body["lo"][2], body["hi"][2])
    ax.view_init(**cfg["view"])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.set_xlabel("X", labelpad=-10)
    ax.set_ylabel("Y", labelpad=-10)
    ax.set_zlabel("Z", labelpad=-10)
    ax.set_title(cfg["title"], pad=28)

    # edgecolors="none": scatter's default edge otherwise stays fully opaque
    # even when `alpha` fades the face, which on the flattened (FLAT_ALPHA)
    # copies reads as a dark ring around a faint dot instead of one uniformly
    # faded marker.
    def scatter(color, size, alpha):
        return ax.scatter(
            [],
            [],
            [],
            c=color,
            s=size,
            alpha=alpha,
            depthshade=False,
            edgecolors="none",
        )

    # add_collection3d computes its own axis bounds from the initial segments,
    # so every Line3DCollection must be seeded with real data (frame 0), not
    # an empty list.
    def bones(key, color, width, alpha):
        collection = Line3DCollection(
            body[key][0], colors=color, linewidths=width, alpha=alpha
        )
        ax.add_collection3d(collection)
        return collection

    artists = {
        "mocap": scatter(MOCAP_COLOR, 25, 1.0),
        "fit_3d": scatter(FIT_3D_COLOR, 4, 1.0),
        "fit_2d": scatter(FIT_2D_COLOR, 15, 1.0),
        "bones_3d": bones("fitted_bones_3d", FIT_3D_COLOR, 0.8, 1.0),
        "bones_2d": bones("fitted_bones_2d", FIT_2D_COLOR, 2.5, 1.0),
        "mocap_flat": scatter(MOCAP_COLOR, 25, FLAT_ALPHA),
        "fit_3d_flat": scatter(FIT_3D_COLOR, 4, FLAT_ALPHA),
        "fit_2d_flat": scatter(FIT_2D_COLOR, 15, FLAT_ALPHA),
        "bones_3d_flat": bones("fitted_bones_3d_flat", FIT_3D_COLOR, 0.8, FLAT_ALPHA),
        "bones_2d_flat": bones("fitted_bones_2d_flat", FIT_2D_COLOR, 2.5, FLAT_ALPHA),
    }

    ax.legend(
        handles=legend_handles(),
        loc="upper left",
        bbox_to_anchor=(0.0, 1.06),
        frameon=False,
    )
    # text2D pins this to the axes' own 2D display space, unaffected by the 3D
    # view/rotation - unlike ax.text, which would place it at a fixed *data*
    # point instead. Kept in `artists` (as "speed_text", not part of the
    # suffix-indexed set `update` touches) so `render` can hide it just for
    # the static frame export.
    artists["speed_text"] = ax.text2D(
        0.98,
        0.98,
        f"{cfg['playback_speed']:g}x speed",
        transform=ax.transAxes,
        ha="right",
        va="top",
    )
    x_range = body["hi"][0] - body["lo"][0]
    y_range = body["hi"][1] - body["lo"][1]
    add_floor_label(
        ax,
        body["lo"][0] + x_range * 0.05,
        body["lo"][1] + y_range * 0.05,
        body["lo"][2],
        "X-Y projection",
        size=x_range * 0.06,
        color="0.7",
    )
    return artists


def render():
    body = prepare_neuromechfly()
    output_fps = body["display_fps"]
    total_output_frames = body["n_frames"]

    plt.rcParams["font.family"] = register_fonts()

    fig = plt.figure(figsize=(6.4, 5.6), frameon=False)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.02)
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    artists = setup_panel(ax, body)

    def update(idx):
        for suffix in ("", "_flat"):
            artists[f"mocap{suffix}"]._offsets3d = tuple(
                body[f"mocap_frames{suffix}"][idx].T
            )
            artists[f"fit_3d{suffix}"]._offsets3d = tuple(
                body[f"fitted_frames_3d{suffix}"][idx].T
            )
            artists[f"fit_2d{suffix}"]._offsets3d = tuple(
                body[f"fitted_frames_2d{suffix}"][idx].T
            )
            artists[f"bones_3d{suffix}"].set_segments(
                body[f"fitted_bones_3d{suffix}"][idx]
            )
            artists[f"bones_2d{suffix}"].set_segments(
                body[f"fitted_bones_2d{suffix}"][idx]
            )
        return list(artists.values())

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    save_still(
        fig,
        update,
        min(int(STILL_TIME_S * output_fps), total_output_frames - 1),
        [artists["speed_text"]],
        OUT_DIR / "example_clip_2d_xyview_still.pdf",
    )

    anim = animation.FuncAnimation(fig, update, frames=total_output_frames, blit=False)
    out_path = OUT_DIR / "example_clip_2d_xyview.mp4"
    # Same low-CRF encoding as render_video.py's own writer - matplotlib's
    # FFMpegWriter defaults otherwise blur/ring around sharp edges like text.
    writer = animation.FFMpegWriter(
        fps=output_fps, extra_args=["-crf", "18", "-preset", "slow"]
    )
    anim.save(out_path, writer=writer, dpi=DPI)
    plt.close(fig)
    print(
        f"Wrote {total_output_frames} frames ({total_output_frames / output_fps:.2f}s "
        f"@ {output_fps:.1f}fps) to {out_path}"
    )


if __name__ == "__main__":
    render()
