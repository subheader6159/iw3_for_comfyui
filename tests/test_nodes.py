import asyncio
import os

import numpy as np
import pytest
import torch
from PIL import Image
from scene import probe_video, read_frame, render_clip, write_video

H, W = 256, 448


def run(node_cls, **kwargs):
    out = node_cls.execute(**kwargs)
    return out.args


@pytest.fixture(scope="module")
def clip():
    return render_clip(12, H, W)


@pytest.fixture(scope="module")
def depth_model(nodes, require_gpu):
    (handle,) = run(nodes.IW3LoadDepthModel, depth_model="Any_V2_S")
    return handle


@pytest.fixture(scope="module")
def video_depth(nodes, depth_model, clip):
    depth, depth_image = run(
        nodes.IW3EstimateDepth, images=clip, depth_model=depth_model, batch_mode="video", flicker_reduction=True
    )
    return depth, depth_image


def test_extension_nodes(custom_node, nodes):
    extension = asyncio.run(custom_node.comfy_entrypoint())
    node_list = asyncio.run(extension.get_node_list())
    ids = [cls.define_schema().node_id for cls in node_list]
    assert ids == [
        "IW3LoadDepthModel",
        "IW3EstimateDepth",
        "IW3DepthFromImage",
        "IW3Stereo",
        "IW3ConvertVideo",
        "IW3ConvertVideoVR180",
        "IW3ConvertImageVR180",
        "IW3VR180SurroundCanvas",
        "IW3StreamDecodeVideo",
        "IW3StreamDecodeVideoRTX",
    ]
    for cls in node_list:
        schema = cls.define_schema()
        schema.validate()
        for item in schema.inputs:
            if getattr(item, "advanced", False):
                assert item.optional, f"{schema.node_id}.{item.id} must be optional"


def test_weights_go_to_comfyui_models_dir(nodes):
    import folder_paths
    from iw3.hub_dir import HUB_MODEL_DIR

    assert HUB_MODEL_DIR.startswith(os.path.join(folder_paths.models_dir, "iw3"))


def test_estimate_depth_video(nodes, clip, video_depth, artifacts_dir):
    depth, depth_image = video_depth
    assert len(depth) == clip.shape[0]
    assert depth.is_video and not depth.is_metric
    assert depth.depth.dtype == torch.float16
    d = depth.depth.float()
    assert 0.0 <= d.min() and d.max() <= 1.0
    # The floor at the bottom of the frame is nearer than the sky at the top.
    h = d.shape[-2]
    assert d[..., -h // 8 :, :].mean() > d[..., : h // 8, :].mean() + 0.3
    assert depth_image.shape == (clip.shape[0], H, W, 3)
    Image.fromarray((depth_image[0].numpy() * 255).astype(np.uint8)).save(os.path.join(artifacts_dir, "depth.png"))
    Image.fromarray((clip[0].numpy() * 255).astype(np.uint8)).save(os.path.join(artifacts_dir, "input.png"))


def test_estimate_depth_images(nodes, depth_model, clip):
    depth, _ = run(
        nodes.IW3EstimateDepth, images=clip[:3], depth_model=depth_model, batch_mode="images", flicker_reduction=True
    )
    assert len(depth) == 3 and not depth.is_video
    # Each frame is normalized on its own.
    for i in range(3):
        assert depth.depth[i].float().max() > 0.99


def _expected_shape(stereo_format: str, b: int) -> tuple[int, ...]:
    from iw3.equirectangular import resolve_equirectangular_size

    if stereo_format in {"Full SBS", "Cross Eyed", "RGB-D"}:
        return (b, H, W * 2, 3)
    if stereo_format == "Full TB":
        return (b, H * 2, W, 3)
    if stereo_format == "VR90":
        eye_h, eye_w = resolve_equirectangular_size(H, W)
        return (b, eye_h, eye_w * 2, 3)
    return (b, H, W, 3)


@pytest.mark.parametrize(
    "stereo_format",
    ["Full SBS", "Half SBS", "Full TB", "Half TB", "VR90", "Cross Eyed", "RGB-D", "Half RGB-D", "Anaglyph"],
)
def test_stereo_formats(nodes, clip, video_depth, stereo_format):
    depth, _ = video_depth
    (out,) = run(
        nodes.IW3Stereo,
        images=clip,
        depth=depth,
        method="mlbw_l2s",
        divergence=2.0,
        convergence=0.25,
        foreground_scale=0.0,
        stereo_format=stereo_format,
    )
    assert tuple(out.shape) == _expected_shape(stereo_format, clip.shape[0])
    assert out.dtype == torch.float32
    assert 0.0 <= out.min() and out.max() <= 1.0


@pytest.mark.parametrize(
    "method",
    ["mlbw_l2s", "mlbw_l2", "row_flow_v3", "forward_fill", "backward", "monobw", "mlbw_l2_inpaint", "forward_inpaint"],
)
def test_stereo_methods(nodes, clip, video_depth, method, artifacts_dir):
    depth, _ = video_depth
    (out,) = run(
        nodes.IW3Stereo,
        images=clip,
        depth=depth,
        method=method,
        divergence=3.0,
        convergence=0.25,
        foreground_scale=0.0,
        stereo_format="Full SBS",
    )
    assert out.shape[0] == clip.shape[0]
    left, right = out[..., :W, :], out[..., W:, :]
    # The two eyes differ (there is parallax) but each still resembles the source frame.
    assert (left - right).abs().mean() > 0.005
    assert (left - clip).abs().mean() < 0.1
    assert (right - clip).abs().mean() < 0.1
    if method == "mlbw_l2s":
        Image.fromarray((out[0].numpy() * 255).astype(np.uint8)).save(os.path.join(artifacts_dir, "sbs.png"))


def test_stereo_options(nodes, clip, video_depth):
    depth, _ = video_depth
    (out,) = run(
        nodes.IW3Stereo,
        images=clip,
        depth=depth,
        method="row_flow_v3_sym",
        divergence=6.0,
        convergence=0.5,
        foreground_scale=1.5,
        stereo_format="Full SBS",
        convergence_mode="sod_v1",
        synthetic_view="right",
        ipd_offset=2.0,
        preserve_screen_border=True,
        pad=0.1,
        max_output_width=640,
        keep_aspect_ratio=True,
        batch_size=3,
    )
    assert out.shape[0] == clip.shape[0]
    assert out.shape[2] == 640


def test_depth_from_image(nodes, clip, video_depth):
    _, depth_image = video_depth
    (depth,) = run(
        nodes.IW3DepthFromImage, depth_image=depth_image, batch_mode="video", invert=False, normalize="per_frame"
    )
    assert depth.depth.shape == (clip.shape[0], 1, H, W)
    (out,) = run(
        nodes.IW3Stereo,
        images=clip,
        depth=depth,
        method="mlbw_l2s",
        divergence=2.0,
        convergence=0.25,
        foreground_scale=0.0,
        stereo_format="Half SBS",
    )
    assert out.shape == (clip.shape[0], H, W, 3)


def test_scene_detect(nodes, depth_model):
    frames = render_clip(40, H, W, scene_cut_at=19)
    depth, _ = run(
        nodes.IW3EstimateDepth,
        images=frames,
        depth_model=depth_model,
        batch_mode="video",
        flicker_reduction=True,
        scene_detect=True,
    )
    assert len(depth) == 40
    assert depth.scene_boundaries & {18, 19, 20}, depth.scene_boundaries


def test_video_depth_anything_streaming(nodes, clip):
    (vda,) = run(nodes.IW3LoadDepthModel, depth_model="VDA_Stream_S")
    depth, _ = run(nodes.IW3EstimateDepth, images=clip, depth_model=vda, batch_mode="video", flicker_reduction=True)
    assert len(depth) == clip.shape[0]
    with pytest.raises(ValueError):
        run(nodes.IW3EstimateDepth, images=clip, depth_model=vda, batch_mode="images", flicker_reduction=True)


@pytest.fixture(scope="module")
def video_file(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("video") / "clip.mp4")
    write_video(path, render_clip(36, H, W), fps=24, with_audio=True)
    return path


def _convert(nodes, video, depth_model, **kwargs):
    params = dict(
        method="mlbw_l2s",
        divergence=2.0,
        convergence=0.25,
        foreground_scale=0.0,
        stereo_format="Full SBS",
        flicker_reduction=True,
    )
    params.update(kwargs)
    (out,) = run(nodes.IW3ConvertVideo, video=video, depth_model=depth_model, **params)
    return out


def test_convert_video(nodes, depth_model, video_file, artifacts_dir):
    from comfy_api.latest import InputImpl

    out = _convert(nodes, InputImpl.VideoFromFile(video_file), depth_model)
    path = out.get_stream_source()
    info = probe_video(path)
    assert (info["width"], info["height"]) == (W * 2, H)
    assert info["frames"] == 36
    assert info["has_audio"]
    Image.fromarray(read_frame(path, 10)).save(os.path.join(artifacts_dir, "convert_video_frame.png"))


def test_convert_video_trimmed_and_scene_detect(nodes, depth_model, video_file):
    from comfy_api.latest import InputImpl

    video = InputImpl.VideoFromFile(video_file).as_trimmed(start_time=0.5, duration=0.5)
    out = _convert(nodes, video, depth_model, stereo_format="Half SBS", scene_detect=True)
    info = probe_video(out.get_stream_source())
    assert (info["width"], info["height"]) == (W, H)
    assert 11 <= info["frames"] <= 13


def test_convert_video_from_frames(nodes, depth_model, clip):
    from fractions import Fraction

    from comfy_api.latest import InputImpl, Types

    video = InputImpl.VideoFromComponents(Types.VideoComponents(images=clip, audio=None, frame_rate=Fraction(16)))
    out = _convert(nodes, video, depth_model, stereo_format="Full TB", method="mlbw_l2_inpaint")
    info = probe_video(out.get_stream_source())
    assert (info["width"], info["height"]) == (W, H * 2)
    assert info["frames"] == clip.shape[0]


def test_model_offload(nodes, depth_model, clip):
    def device_of(handle):
        return next(handle.modules()[0].parameters()).device.type

    assert device_of(depth_model) == "cpu"
    (pinned,) = run(nodes.IW3LoadDepthModel, depth_model="Any_V2_S", keep_in_vram=True)
    run(nodes.IW3EstimateDepth, images=clip[:2], depth_model=pinned, batch_mode="video", flicker_reduction=True)
    assert device_of(pinned) == "cuda"
    assert device_of(depth_model) == "cpu"


def test_interrupt(nodes, depth_model, clip, video_depth, video_file):
    import comfy.model_management as mm
    from comfy_api.latest import InputImpl

    depth, _ = video_depth
    mm.interrupt_current_processing(True)
    try:
        with pytest.raises(mm.InterruptProcessingException):
            run(
                nodes.IW3Stereo,
                images=clip,
                depth=depth,
                method="mlbw_l2s",
                divergence=2.0,
                convergence=0.25,
                foreground_scale=0.0,
                stereo_format="Full SBS",
            )
        mm.interrupt_current_processing(True)
        with pytest.raises(mm.InterruptProcessingException):
            _convert(nodes, InputImpl.VideoFromFile(video_file), depth_model)
    finally:
        mm.interrupt_current_processing(False)


@pytest.fixture(scope="module")
def require_depth_pro2(nodes):
    if "DepthPro2_S" not in nodes.DEPTH_MODEL_TYPES:
        pytest.skip("this nunif checkout has no Depth Pro 2 (iw3/depth_models/depth_pro2_model.py)")


@pytest.fixture(scope="module")
def depth_pro2(nodes, require_gpu, require_depth_pro2):
    (handle,) = run(nodes.IW3LoadDepthModel, depth_model="DepthPro2_S")
    return handle


@pytest.mark.parametrize("low_vram", [False, True])
def test_depth_pro2_video(nodes, depth_pro2, low_vram):
    # 20 frames with a cut after frame 9: covers clip windows (16/4, or 8/2 with low_vram),
    # the flush at the scene cut and the final flush.
    frames = render_clip(20, H, W, scene_cut_at=9)
    depth, _ = run(
        nodes.IW3EstimateDepth,
        images=frames,
        depth_model=depth_pro2,
        batch_mode="video",
        flicker_reduction=True,
        scene_detect=True,
        low_vram=low_vram,
    )
    assert len(depth) == 20
    assert depth.scene_boundaries & {8, 9, 10}, depth.scene_boundaries
    d = depth.depth.float()
    h = d.shape[-2]
    assert d[..., -h // 8 :, :].mean() > d[..., : h // 8, :].mean() + 0.3


def test_depth_pro2_images(nodes, depth_pro2, clip):
    depth, _ = run(
        nodes.IW3EstimateDepth, images=clip[:3], depth_model=depth_pro2, batch_mode="images", flicker_reduction=True
    )
    assert len(depth) == 3 and not depth.is_video


def test_depth_pro2_stream(nodes, clip, require_gpu, require_depth_pro2):
    (stream,) = run(nodes.IW3LoadDepthModel, depth_model="DepthPro2_Stream_S")
    depth, _ = run(nodes.IW3EstimateDepth, images=clip, depth_model=stream, batch_mode="video", flicker_reduction=True)
    assert len(depth) == clip.shape[0]
    with pytest.raises(ValueError):
        run(nodes.IW3EstimateDepth, images=clip, depth_model=stream, batch_mode="images", flicker_reduction=True)


def test_depth_pro2_convert_video(nodes, depth_pro2, video_file):
    from comfy_api.latest import InputImpl

    out = _convert(nodes, InputImpl.VideoFromFile(video_file), depth_pro2, low_vram=True)
    info = probe_video(out.get_stream_source())
    assert (info["width"], info["height"]) == (W * 2, H)
    assert info["frames"] == 36
    assert info["has_audio"]


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float(10 * np.log10(255.0**2 / max(mse, 1e-10)))


def test_frames_are_encoded_at_high_quality(nodes, clip, tmp_path):
    from fractions import Fraction

    from comfy_api.latest import InputImpl, Types

    video_module = __import__(nodes.__name__.rsplit(".", 1)[0] + ".video", fromlist=["resolve_video_source"])
    video = InputImpl.VideoFromComponents(Types.VideoComponents(images=clip, audio=None, frame_rate=Fraction(16)))
    path, is_temporary = video_module.resolve_video_source(video, str(tmp_path))
    assert is_temporary
    default_path = str(tmp_path / "default.mp4")
    with open(default_path, "wb") as f:
        f.write(video.get_stream_source().getbuffer())

    source = (clip[5].numpy() * 255).round().astype(np.uint8)
    ours, default = _psnr(read_frame(path, 5), source), _psnr(read_frame(default_path, 5), source)
    print(f"PSNR intermediate={ours:.2f}dB comfy_default={default:.2f}dB")
    assert ours > 42.0 and ours > default + 5.0


def test_video_without_crop_support(nodes, video_file, tmp_path, monkeypatch):
    # ComfyUI <= v0.46.0 has no get_active_crop_rect on VIDEO inputs.
    from comfy_api.latest import Input, InputImpl

    monkeypatch.delattr(InputImpl.VideoFromFile, "get_active_crop_rect")
    monkeypatch.delattr(Input.Video, "get_active_crop_rect")
    video_module = __import__(nodes.__name__.rsplit(".", 1)[0] + ".video", fromlist=["resolve_video_source"])
    video = InputImpl.VideoFromFile(video_file)
    assert not hasattr(video, "get_active_crop_rect")
    assert video_module.resolve_video_source(video, str(tmp_path)) == (video_file, False)


@pytest.fixture(scope="module")
def vr180(nodes):
    if not nodes.VR180_AVAILABLE:
        pytest.skip("this nunif checkout has no iw3.vr180")
    import sys

    return sys.modules[nodes.__name__.rsplit(".", 1)[0] + ".vr180"]


def test_vr180_inputs_match_cli(nodes, vr180):
    # Every iw3.vr180 option has a node input, and the node's default values reproduce the CLI defaults
    assert set(vr180.cli_actions()) == set(vr180.SPECS)
    schema = nodes.IW3ConvertVideoVR180.define_schema()
    values = {
        item.id: item.default
        for item in schema.inputs
        if item.id not in {"video", "depth_model", "surround_panorama", "background_picture"}
    }
    from_node = vr180.build_vr180_args("in.mp4", "out.mp4", "DepthPro2_S", 0, values)
    from_cli = vr180.build_vr180_args("in.mp4", "out.mp4", "DepthPro2_S", 0, {})
    assert vars(from_node) == vars(from_cli)
    changed = vr180.build_vr180_args(
        "in.mp4", "out.mp4", "DepthPro2_S", 0, {"fov": 0.0, "inpaint": False, "eye_size": 1024, "fov_max": 100.0}
    )
    assert changed.fov is None and changed.no_inpaint and changed.eye_size == 1024 and changed.fov_max == 100.0


def test_vr180_convert_video(nodes, vr180, depth_pro2, video_file, artifacts_dir):
    from comfy_api.latest import InputImpl

    eye = 512
    video = InputImpl.VideoFromFile(video_file)
    (out,) = run(nodes.IW3ConvertVideoVR180, video=video, depth_model=depth_pro2, eye_size=eye)
    path = out.get_stream_source()
    assert path.endswith("_180_LR.mp4")
    info = probe_video(path)
    assert (info["width"], info["height"]) == (eye * 2, eye)
    assert info["frames"] == 36
    assert info["has_audio"]
    frame = read_frame(path, 10)
    # The picture covers part of each 180 degree eye; the rest is black
    assert frame[: eye // 8].max() <= 2
    assert frame[eye // 2 - 8 : eye // 2 + 8, eye // 2 - 8 : eye // 2 + 8].mean() > 10
    Image.fromarray(frame).save(os.path.join(artifacts_dir, "vr180_frame.png"))
    (out,) = run(nodes.IW3ConvertVideoVR180, video=video, depth_model=depth_pro2, eye_size=eye, background_plate=True)
    info = probe_video(out.get_stream_source())
    assert (info["width"], info["height"]) == (eye * 2, eye)
    assert info["frames"] == 36
    # With a picture of the background (here a frame of the video itself)
    picture = torch.from_numpy(read_frame(video_file, 0)).float()[None] / 255
    (out,) = run(
        nodes.IW3ConvertVideoVR180, video=video, depth_model=depth_pro2, eye_size=eye, background_picture=picture
    )
    info = probe_video(out.get_stream_source())
    assert info["frames"] == 36


# Widget order of iw3 Convert Video to VR180 in saved workflows. ComfyUI restores widget values by position (required
# inputs first, then optional ones), so new inputs must come after these
SAVED_VR180_WIDGETS = [
    "fov", "fov_max", "roundness", "depth_strength", "min_distance", "inpaint", "low_vram", "fov_min", "ipd",
    "hard_limit_ratio", "bg_compress", "bg_knee", "min_gamma", "max_gamma", "max_hyper", "far_boost_distance",
    "stereo_model", "edge_dilation_x", "edge_dilation_y", "autocrop", "scene_detect", "analysis_fps", "smooth_sec",
    "near_quantile", "subject_quantile", "subject_center_sigma", "saliency_threshold", "min_salient_fraction",
    "hole_span", "hole_min_width", "hole_threshold", "hole_dilation", "hole_bg_dilation", "inpaint_overlap_frames",
    "inpaint_blend_size", "eye_size", "eye_size_low_fps", "eye_size_high_fps", "high_fps_threshold", "supersample",
    "edge_feather", "max_fps", "video_codec", "crf", "preset", "nvenc_tune", "pix_fmt", "no_bframes",
    "nvenc_zero_delay", "inpaint_offload", "inpaint_max_pixels",
]  # fmt: skip


def test_vr180_widget_order_keeps_saved_workflows(nodes, vr180):
    # The order in which the frontend creates the widgets
    input_types = nodes.IW3ConvertVideoVR180.INPUT_TYPES()
    names = [*input_types["required"], *input_types.get("optional", {})]
    widgets = [
        name for name in names if name not in {"video", "depth_model", "surround_panorama", "background_picture"}
    ]
    assert widgets[: len(SAVED_VR180_WIDGETS)] == SAVED_VR180_WIDGETS
    appended = [vr180.SPECS[dest].name or dest for dest in vr180.APPENDED_OPTIONS]
    assert widgets[-len(appended) :] == appended


def test_vr180_depth_limit_warning(nodes, vr180, caplog):
    from types import SimpleNamespace

    from iw3.vr180.pipeline import DepthLimitReport

    renderer = SimpleNamespace(depth_limit=DepthLimitReport(frames=10, limited_frames=3, distance=0.52))
    with caplog.at_level("WARNING"):
        nodes._report_vr180_depth_limit(renderer, nodes.IW3ConvertVideoVR180)
    assert "in 3 of 10 frames" in caplog.text and "0.52 m" in caplog.text
    caplog.clear()
    unlimited = SimpleNamespace(depth_limit=DepthLimitReport(frames=10))
    nodes._report_vr180_depth_limit(unlimited, nodes.IW3ConvertVideoVR180)
    assert not caplog.text


def test_vr180_needs_depth_pro2(nodes, vr180, depth_model, video_file):
    from comfy_api.latest import InputImpl

    with pytest.raises(ValueError):
        run(nodes.IW3ConvertVideoVR180, video=InputImpl.VideoFromFile(video_file), depth_model=depth_model)


def _surround_canvas(nodes, depth_model, **inputs):
    canvas, fov, _ = run(nodes.IW3VR180SurroundCanvas, depth_model=depth_model, width=1024, **inputs)
    return canvas, fov


def test_vr180_surround_canvas(nodes, vr180, depth_pro2, video_file, clip):
    from comfy_api.latest import InputImpl

    for inputs in ({"video": InputImpl.VideoFromFile(video_file)}, {"image": clip[:1]}):
        canvas, fov = _surround_canvas(nodes, depth_pro2, **inputs)
        assert tuple(canvas.shape) == (1, 512, 1024, 3)
        assert 60.0 <= fov <= 90.0
        # Green outside the frame, picture in the center
        assert torch.allclose(canvas[0, 10, 10], torch.tensor([0.0, 1.0, 0.0]))
        assert canvas[0, 256, 512, 1] < 0.99 or canvas[0, 256, 512, 0] > 0.01


def test_vr180_surround_canvas_background_picture(nodes, vr180, depth_pro2, video_file, clip):
    from comfy_api.latest import InputImpl

    video = InputImpl.VideoFromFile(video_file)
    canvas, fov = _surround_canvas(nodes, depth_pro2, video=video, background_picture=clip[:1])
    assert tuple(canvas.shape) == (1, 512, 1024, 3)
    assert 60.0 <= fov <= 90.0


def test_vr180_surround_canvas_pitch(nodes, vr180, depth_pro2, clip):
    canvas, _, pitch = run(
        nodes.IW3VR180SurroundCanvas, depth_model=depth_pro2, width=1024, image=clip[:1], auto_pitch=False, pitch=45.0
    )
    assert pitch == 45.0
    # The frame is below the horizon: green straight ahead, picture 45 degrees down
    assert torch.allclose(canvas[0, 256, 512], torch.tensor([0.0, 1.0, 0.0]))
    assert canvas[0, 384, 512, 1] < 0.99 or canvas[0, 384, 512, 0] > 0.01


def _fake_panorama(canvas: torch.Tensor) -> torch.Tensor:
    # Stand-in for the outpainting model: replace the green with a gradient
    green = (canvas[..., 1] > 0.99) & (canvas[..., 0] < 0.01) & (canvas[..., 2] < 0.01)
    h, w = canvas.shape[1:3]
    ramp = torch.linspace(0.2, 0.8, w).view(1, 1, w, 1).expand(1, h, w, 3)
    return torch.where(green[..., None], ramp, canvas)


def test_vr180_convert_video_with_surround(nodes, vr180, depth_pro2, video_file):
    from comfy_api.latest import InputImpl

    video = InputImpl.VideoFromFile(video_file)
    canvas, fov = _surround_canvas(nodes, depth_pro2, video=video)
    eye = 512
    (out,) = run(
        nodes.IW3ConvertVideoVR180,
        video=video,
        depth_model=depth_pro2,
        surround_panorama=_fake_panorama(canvas),
        fov=fov,
        eye_size=eye,
    )
    path = out.get_stream_source()
    info = probe_video(path)
    assert (info["width"], info["height"]) == (eye * 2, eye)
    assert info["frames"] == 36
    frame = read_frame(path, 10)
    # The surround fills the view outside the video window
    assert frame[eye // 2, eye // 8].mean() > 20


def test_vr180_convert_video_pitch(nodes, vr180, depth_pro2, video_file):
    from comfy_api.latest import InputImpl

    eye = 512
    video = InputImpl.VideoFromFile(video_file)
    (out,) = run(
        nodes.IW3ConvertVideoVR180, video=video, depth_model=depth_pro2, eye_size=eye, auto_pitch=False, pitch=45.0
    )
    frame = read_frame(out.get_stream_source(), 10)
    # The picture is below eye level: dark straight ahead, picture 45 degrees down
    assert frame[eye // 2 - 4 : eye // 2 + 4, eye // 2 - 4 : eye // 2 + 4].max() <= 2
    assert frame[eye * 3 // 4 - 8 : eye * 3 // 4 + 8, eye // 2 - 8 : eye // 2 + 8].mean() > 10


def test_vr180_convert_image(nodes, vr180, depth_pro2, clip):
    eye = 512
    canvas, fov = _surround_canvas(nodes, depth_pro2, image=clip[:1])
    (out,) = run(nodes.IW3ConvertImageVR180, image=clip[:2], depth_model=depth_pro2, eye_size=eye)
    assert tuple(out.shape) == (2, eye, eye * 2, 3)
    assert out[0, : eye // 8].max() < 0.01
    (rowan,) = run(
        nodes.IW3ConvertImageVR180,
        image=clip[:1],
        depth_model=depth_pro2,
        eye_size=eye,
        inpaint_model="rowan3d_high_depth",
    )
    assert tuple(rowan.shape) == (1, eye, eye * 2, 3)
    (soft,) = run(nodes.IW3ConvertImageVR180, image=clip[:1], depth_model=depth_pro2, eye_size=eye, soft_edges=True)
    assert tuple(soft.shape) == (1, eye, eye * 2, 3)
    (out,) = run(
        nodes.IW3ConvertImageVR180,
        image=clip[:1],
        depth_model=depth_pro2,
        surround_panorama=_fake_panorama(canvas),
        fov=fov,
        eye_size=eye,
    )
    assert out[0, eye // 2, eye // 8].mean() > 0.08
