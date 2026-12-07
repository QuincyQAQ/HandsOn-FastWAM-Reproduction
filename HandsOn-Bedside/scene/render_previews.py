"""Render both views of the packaged ward with Isaac Sim 5.1 and Isaac Lab."""

import os
from pathlib import Path
import time
import traceback


HERE = Path(__file__).resolve().parent
SCENE = HERE / "bedside-face-to-face.usda"


def rendering_experience():
    kit_file = Path("apps/isaaclab.python.headless.rendering.kit")
    if "ISAACLAB_ROOT" in os.environ:
        return (Path(os.environ["ISAACLAB_ROOT"]) / kit_file).resolve(strict=True)
    for root in (HERE.parent / "HandsOn/third_party/IsaacLab-HandsOn",
                 HERE.parents[1] / "IsaacLab-HandsOn"):
        if (root / kit_file).is_file():
            return root / kit_file
    raise FileNotFoundError("Set ISAACLAB_ROOT to the Isaac Lab 2.3.2 checkout.")


def main():
    os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "create_new_stage": False, "multi_gpu": False,
                         "sync_loads": False, "width": 640, "height": 640},
                        experience=str(rendering_experience()))
    try:
        import carb.settings
        import numpy as np
        import omni.replicator.core as rep
        import omni.usd
        from PIL import Image
        from pxr import UsdGeom

        context = omni.usd.get_context()
        if not context.open_stage(str(SCENE)):
            raise RuntimeError(f"Could not open {SCENE}")
        carb.settings.get_settings().set("/rtx/rendermode", "RayTracedLighting")
        stage = context.get_stage()
        print(f"Opened {stage.GetRootLayer().realPath}", flush=True)
        targets = HERE / "previews"
        targets.mkdir(exist_ok=True)
        views = []
        for name in ("FaceToFace", "LayoutTop"):
            camera = "/World/" + name
            if not UsdGeom.Camera.Get(stage, camera):
                raise RuntimeError(f"Missing camera {camera} in {SCENE}")
            product = rep.create.render_product(camera, (1440, 810))
            reader = rep.AnnotatorRegistry.get_annotator("rgb")
            reader.attach([product])
            views.append((name, reader, product))
        # Allow textures and RTX material compilation to finish for both views.
        started = time.monotonic()
        frames = 0
        while frames < 36 or time.monotonic() - started < 20:
            app.update()
            frames += 1
        for name, reader, product in views:
            data = np.asarray(reader.get_data())
            if data.shape not in ((810, 1440, 3), (810, 1440, 4)) or data[..., :3].std() < 2:
                raise RuntimeError(f"Invalid RGB frame from {name}, shape {data.shape}")
            path = targets / (name + ".png")
            Image.fromarray(data[..., :3]).save(path)
            print(f"Rendered {path}", flush=True)
    except Exception:
        # Kit's fast shutdown exits the interpreter; surface failures before it.
        traceback.print_exc()
        raise
    app.close(wait_for_replicator=False, skip_cleanup=True)


if __name__ == "__main__":
    main()
