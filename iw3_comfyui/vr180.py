"""VR180 conversion (iw3.vr180): real-distance stereo from Depth Pro 2, rendered as 180x180 equirectangular SBS.

Node inputs are generated from the iw3.vr180 command line parser, so defaults and help texts stay in one place.
`SPECS` only adds what a parser does not have: widget type, range, and which inputs are always visible.
"""

import argparse
from dataclasses import dataclass
from typing import Any

from comfy_api.latest import io
from iw3.vr180.cli import create_parser

# CLI options that the node sets itself or that come from other inputs (VIDEO trim, Load Depth Model)
EXCLUDED_OPTIONS = {
    "help",
    "input",
    "output",
    "yes",
    "gpu",
    "start_time",
    "end_time",
    "depth_model",
    "resolution",
    "disable_scene_cache",
    # The surround panorama comes from ComfyUI nodes (IW3VR180SurroundCanvas + an outpainting model) and is connected
    # as an input, so iw3's own outpainting options and the canvas options do not apply here
    "surround",
    "surround_panorama",
    "surround_prompt",
    "surround_base_model",
    "surround_transformer",
    "surround_steps",
    "surround_guidance",
    "surround_precision",
    "surround_offload",
    "surround_seed",
    "surround_view_size",
    "surround_view_fov",
    "surround_views",
    "surround_mask_grow",
    "surround_cache_dir",
    "no_surround_remove_subject",
    "surround_subject_margin",
    "surround_plate_size",
    # Connected as an IMAGE input of the video node
    "background_picture",
}

# Options that only matter for video; the image node leaves them out
VIDEO_ONLY_OPTIONS = {
    "no_stabilize_depth",
    "background_plate",
    "eye_size_high_fps",
    "high_fps_threshold",
    "max_fps",
    "video_codec",
    "crf",
    "preset",
    "nvenc_tune",
    "pix_fmt",
    "no_bframes",
    "nvenc_zero_delay",
    "inpaint_overlap_frames",
    "no_scene_detect",
    "analysis_fps",
    "smooth_sec",
    "no_surround_track_drift",
    "no_surround_color_match",
    "surround_track_smooth",
    "surround_plate_frames",
}

# Inputs added after workflows with this node were saved. ComfyUI restores saved widget values by position, with the
# required inputs first and then the optional ones, so these are optional (visible unless the spec says otherwise) and
# go after all other inputs, in this order. Append new options here
APPENDED_OPTIONS = (
    "inpaint_model",
    "max_divergence",
    "hole_stretch",
    "soft_edges",
    "no_stabilize_depth",
    "background_plate",
    "no_auto_pitch",
    "pitch",
    "no_fit_pitch",
)

NVENC_PRESETS = [f"p{i}" for i in range(1, 8)]
X265_PRESETS = ["ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow"]


@dataclass(frozen=True)
class Spec:
    kind: str  # float, int, bool, combo, int_pair
    min: float | None = None
    max: float | None = None
    step: float | None = None
    visible: bool = False
    # Node value that stands for the CLI default None (auto / no limit)
    none_value: Any = None
    # The node shows the positive form of a --no-* flag
    invert: bool = False
    name: str | None = None
    tooltip: str | None = None
    options: tuple[str, ...] | None = None


SPECS: dict[str, Spec] = {
    # output (visible first)
    "fov": Spec(
        "float", 0.0, 180.0, 1.0, visible=True, none_value=0.0, tooltip="Fixed display horizontal FOV. 0 = auto."
    ),
    "no_auto_pitch": Spec(
        "bool",
        visible=True,
        invert=True,
        name="auto_pitch",
        tooltip="Measure how far the camera looks down from the depth map (floor, bed, table). Off: use pitch.",
    ),
    "no_fit_pitch": Spec(
        "bool",
        visible=True,
        invert=True,
        name="fit_pitch",
        tooltip="When the camera looks down so far that the bottom of the picture is past straight down, where VR180 "
        "cuts it off, turn the whole scene up until it fits. The room then looks tilted by that much.",
    ),
    "pitch": Spec(
        "float",
        -90.0,
        90.0,
        1.0,
        visible=True,
        tooltip="Camera tilt in degrees with auto_pitch off, > 0 looking down: the picture is shown that far below "
        "eye level, and the eyes stay level. Or connect the pitch output of the Surround Canvas node.",
    ),
    "fov_min": Spec("float", 10.0, 180.0, 1.0),
    "fov_max": Spec("float", 10.0, 180.0, 1.0, visible=True),
    # stereo
    "roundness": Spec("float", 0.0, 5.0, 0.05, visible=True),
    "depth_strength": Spec("float", 0.0, 10.0, 0.05, visible=True),
    "min_distance": Spec("float", 0.1, 10.0, 0.05, visible=True),
    "no_inpaint": Spec(
        "bool", visible=True, invert=True, name="inpaint", tooltip="Fill disoccluded areas with an inpainting model."
    ),
    "inpaint_model": Spec(
        "combo",
        visible=True,
        tooltip="Inpainting model for disoccluded areas. iw3_light: iw3's default. rowan3d_high_depth: larger model "
        "trained for wide disocclusions (Rowan3D/iw3-inpaint). m2svid: Stable Video Diffusion based stereo "
        "inpainting (google-research/m2svid, 5 GB, needs a large GPU); m2svid_no_full_attention uses less memory. "
        "Models are downloaded on first use.",
    ),
    "low_vram": Spec("bool", visible=True),
    "ipd": Spec("float", 0.04, 0.08, 0.001),
    "hard_limit_ratio": Spec("float", 0.1, 1.0, 0.05),
    "bg_compress": Spec("float", 0.0, 2.0, 0.05),
    "bg_knee": Spec("float", 0.01, 5.0, 0.05),
    "min_gamma": Spec("float", 0.0, 10.0, 0.05),
    "max_gamma": Spec("float", 0.0, 10.0, 0.05),
    "max_hyper": Spec("float", 1.0, 10.0, 0.1),
    "far_boost_distance": Spec("float", 0.1, 100.0, 0.1),
    "stereo_model": Spec("combo"),
    "max_divergence": Spec(
        "float",
        1.0,
        50.0,
        0.5,
        tooltip="Upper limit of the stereo model's divergence. iw3's stereo models are trained up to 10 and break up "
        "into vertical streaks far beyond it; nearer content is flattened instead, with a warning on the node.",
    ),
    "edge_dilation": Spec("int_pair", 0, 8, 1),
    # depth and analysis
    "no_autocrop": Spec("bool", invert=True, name="autocrop", tooltip="Remove letterbox/pillarbox bars."),
    "no_scene_detect": Spec(
        "bool", invert=True, name="scene_detect", tooltip="Detect scene cuts and reset stereo parameters at each cut."
    ),
    "analysis_fps": Spec("float", 0.1, 60.0, 0.1),
    "smooth_sec": Spec("float", 0.0, 30.0, 0.1),
    "near_quantile": Spec("float", 0.5, 1.0, 0.001),
    "subject_quantile": Spec("float", 0.0, 1.0, 0.01),
    "subject_center_sigma": Spec("float", 0.01, 2.0, 0.01),
    "saliency_threshold": Spec("float", 0.0, 1.0, 0.01),
    "min_salient_fraction": Spec("float", 0.0, 1.0, 0.001),
    # holes and inpainting
    "hole_span": Spec("float", 1.0, 10.0, 0.1),
    "hole_stretch": Spec("float", 1.0, 100.0, 0.05),
    "no_stabilize_depth": Spec(
        "bool",
        visible=True,
        invert=True,
        name="stabilize_depth",
        tooltip="Smooth the depth over time along the picture's motion, against shimmering edges (hair) in video.",
    ),
    "soft_edges": Spec(
        "bool",
        visible=True,
        tooltip="Render the subject's soft edges (hair, motion blur) as a separate layer over the inpainted "
        "background, from an alpha matte of the subject (MatAnyone 2, downloaded on first use).",
    ),
    "background_plate": Spec(
        "bool",
        visible=True,
        tooltip="Static camera: fill the background uncovered beside the subject from one picture of the shot's "
        "background (what the video shows of it, the rest filled once by LaMa, downloaded on first use) instead of "
        "inpainting it anew in every frame. Against smearing that moves around the subject.",
    ),
    "hole_min_width": Spec("int", 1, 64, 1),
    "hole_threshold": Spec("float", 0.0, 1.0, 0.01),
    "hole_dilation": Spec("int", 0, 32, 1),
    "hole_bg_dilation": Spec("int", 0, 64, 1),
    "inpaint_overlap_frames": Spec("int", 0, 5, 1),
    "inpaint_blend_size": Spec("int", 1, 63, 2),
    # output
    "eye_size": Spec("int", 0, 8192, 2, none_value=0, tooltip="Output size per eye. 0 = automatic."),
    "eye_size_low_fps": Spec("int", 256, 8192, 2),
    "eye_size_high_fps": Spec("int", 256, 8192, 2),
    "high_fps_threshold": Spec("float", 1.0, 240.0, 0.5),
    "supersample": Spec("int", 1, 4, 1),
    "edge_feather": Spec("float", 0.0, 0.5, 0.001),
    "max_fps": Spec("float", 1.0, 240.0, 1.0),
    "video_codec": Spec(
        "combo",
        none_value="auto",
        options=("auto", "hevc_nvenc", "libx265"),
        tooltip="auto: hevc_nvenc if available, else libx265.",
    ),
    "crf": Spec("int", 0, 51, 1),
    "preset": Spec(
        "combo",
        none_value="auto",
        options=("auto", *NVENC_PRESETS, *X265_PRESETS),
        tooltip="Encoder preset. auto: p6 for NVENC, medium for libx265. p* presets are NVENC only.",
    ),
    "nvenc_tune": Spec("combo", options=("hq", "ll", "ull", "lossless")),
    "pix_fmt": Spec("combo"),
    # GPU memory
    "no_bframes": Spec("bool"),
    "nvenc_zero_delay": Spec("bool"),
    "inpaint_offload": Spec("bool"),
    "inpaint_max_pixels": Spec(
        "int",
        0,
        64 * 1024 * 1024,
        1024,
        none_value=0,
        tooltip="Inpaint at reduced resolution above this many pixels per eye. 0 = automatic: no limit "
        "(1280x800 with low_vram), 512x512 for the M2SVid models.",
    ),
    # surround (used when a surround_panorama is connected)
    "surround_blend": Spec("float", 0.0, 0.5, 0.005),
    "no_surround_paste_plate": Spec(
        "bool",
        invert=True,
        name="surround_paste_plate",
        tooltip="Put the original frame back into the panorama under the video window, so the blend band matches the "
        "video even where the outpainting model changed the frame slightly.",
    ),
    "surround_lat_limit": Spec("float", 30.0, 90.0, 1.0),
    "surround_fade": Spec("float", 0.0, 30.0, 0.5),
    "surround_plate_frames": Spec("int", 1, 64, 1),
    "no_surround_track_drift": Spec(
        "bool", invert=True, name="surround_track_drift", tooltip="Move the surround with small camera drift."
    ),
    "no_surround_color_match": Spec(
        "bool", invert=True, name="surround_color_match", tooltip="Match the surround to exposure changes of the video."
    ),
    "surround_track_smooth": Spec("float", 0.0, 0.99, 0.01),
    "surround_supersample": Spec("int", 1, 4, 1),
    "surround_panorama_size": Spec("int", 512, 8192, 64),
}


def cli_actions() -> dict[str, argparse.Action]:
    parser = create_parser()
    return {a.dest: a for a in parser._actions if a.dest not in EXCLUDED_OPTIONS}


def _tooltip(spec: Spec, action: argparse.Action) -> str | None:
    if spec.tooltip is not None:
        return spec.tooltip
    return action.help[0].upper() + action.help[1:] + "." if action.help else None


def vr180_inputs(exclude: set[str] | frozenset[str] = frozenset()) -> list[io.Input]:
    """Node inputs for every iw3.vr180 option (except `exclude`, CLI names): visible ones first, then advanced ones,
    then APPENDED_OPTIONS."""
    actions = cli_actions()
    missing = set(actions) - set(SPECS)
    if missing:
        raise RuntimeError(f"iw3.vr180 options without a node input spec: {sorted(missing)}")
    visible: list[io.Input] = []
    advanced: list[io.Input] = []
    appended: dict[str, list[io.Input]] = {}
    for dest, spec in SPECS.items():
        if dest in exclude:
            continue
        action = actions[dest]
        name = spec.name or dest
        extra: dict[str, Any] = {} if spec.visible else {"advanced": True, "optional": True}
        if dest in APPENDED_OPTIONS:
            extra["optional"] = True
        tooltip = _tooltip(spec, action)
        default = action.default
        if spec.kind == "bool":
            inputs = [io.Boolean.Input(name, default=bool(default) != spec.invert, tooltip=tooltip, **extra)]
        elif spec.kind == "float":
            inputs = [
                io.Float.Input(
                    name,
                    default=spec.none_value if default is None else float(default),
                    min=spec.min,
                    max=spec.max,
                    step=spec.step,
                    tooltip=tooltip,
                    **extra,
                )
            ]
        elif spec.kind == "int":
            inputs = [
                io.Int.Input(
                    name,
                    default=spec.none_value if default is None else int(default),
                    min=int(spec.min or 0),
                    max=int(spec.max or 0),
                    step=int(spec.step or 1),
                    tooltip=tooltip,
                    **extra,
                )
            ]
        elif spec.kind == "combo":
            options = list(spec.options or action.choices or [])
            inputs = [
                io.Combo.Input(
                    name,
                    options=options,
                    default=spec.none_value if default is None else default,
                    tooltip=tooltip,
                    **extra,
                )
            ]
        elif spec.kind == "int_pair":
            x, y = (list(default) + list(default))[:2]
            inputs = [
                io.Int.Input(f"{name}_{axis}", default=int(v), min=int(spec.min or 0), max=int(spec.max or 0), **extra)
                for axis, v in (("x", x), ("y", y))
            ]
        else:
            raise ValueError(spec.kind)
        if dest in APPENDED_OPTIONS:
            appended[dest] = inputs
        else:
            (visible if spec.visible else advanced).extend(inputs)
    return visible + advanced + [i for dest in APPENDED_OPTIONS for i in appended.get(dest, [])]


def build_vr180_args(
    input_path: str, output_path: str, depth_model_type: str, gpu: int, values: dict[str, Any]
) -> argparse.Namespace:
    """iw3.vr180 command line arguments from node input values. Omitted inputs keep the CLI defaults."""
    args = create_parser().parse_args(["-i", input_path, "-o", output_path, "--depth-model", depth_model_type])
    args.gpu = gpu
    args.yes = True
    args.disable_scene_cache = True
    for dest, spec in SPECS.items():
        name = spec.name or dest
        if spec.kind == "int_pair":
            pair = [values.get(f"{name}_x"), values.get(f"{name}_y")]
            if all(v is not None for v in pair):
                setattr(args, dest, [int(v) for v in pair])
            continue
        if name not in values:
            continue
        value = values[name]
        if spec.invert:
            value = not value
        if spec.none_value is not None and value == spec.none_value:
            value = None
        setattr(args, dest, value)
    return args
