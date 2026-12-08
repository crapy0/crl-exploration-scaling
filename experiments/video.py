"""Encode one evaluation episode from compact qpos traces."""
from pathlib import Path
import time
import numpy as np


def video_due(evaluation_count, interval):
    return interval > 0 and evaluation_count > 0 and evaluation_count % interval == 0


def first_episode(qpos, active):
    active = np.asarray(active, dtype=bool)
    # EvalWrapper.active_episodes stays false after the first terminal state.
    length = int(active.sum())
    if not length or not np.all(active[:length]) or np.any(active[length:]):
        raise ValueError("Expected a nonempty contiguous first-episode mask")
    return np.asarray(qpos)[:length]


def save_episode_video(system, qpos, path, env_id, dt, width=480, height=320):
    import imageio_ffmpeg
    import mediapy as media
    import mujoco

    media.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    poses = np.asarray(qpos)
    if poses.ndim != 2 or not len(poses) or not np.isfinite(poses).all():
        raise ValueError("Invalid evaluation pose trace")
    model = system.mj_model
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, height)
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    if env_id.startswith("arm_"):
        camera.lookat[:] = [0.15, 0.4, 0.25]
        camera.distance, camera.azimuth, camera.elevation = 1.8, 135, -35
    elif "humanoid" in env_id and "maze" in env_id:
        camera.lookat[:] = [4, 4, 0.8]
        camera.distance, camera.azimuth, camera.elevation = 12, 135, -60
    elif env_id.startswith("ant_u4_maze"):
        camera.lookat[:] = [12, 8, 0.5]
        camera.distance, camera.azimuth, camera.elevation = 34, 90, -70
    else:
        camera.lookat[:] = model.stat.center
        camera.distance, camera.azimuth, camera.elevation = 2 * model.stat.extent, 90, -30
    fps = 1.0 / float(dt)
    start = time.monotonic()
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        with media.VideoWriter(path, shape=(height, width), fps=fps,
                               codec="h264", ffmpeg_args=["-threads", "2"], crf=24) as writer:
            for i, pose in enumerate(poses):
                data.qpos[:] = pose
                data.qvel[:] = 0
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=camera)
                frame = renderer.render()
                if i == 0:
                    media.write_image(path.with_suffix(".png"), frame)
                writer.add_image(frame)
    return {"frames": len(poses), "fps": fps, "simulated_seconds": len(poses) * float(dt),
            "render_seconds": time.monotonic() - start, "path": str(path),
            "width": width, "height": height, "evaluation_env_index": 0}
