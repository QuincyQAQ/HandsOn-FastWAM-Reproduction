"""Mount display-only hospital geometry around the native t25 robot, mug and plate."""
from contextlib import contextmanager, ExitStack
import json
import os
from unittest.mock import patch

WARD = "/World/Hospital"
PATIENT = "/World/Patient"
BASE = "/World/MobileRobot"
BED = WARD + "/Layout/SM_HospitalBed_02d4"
TABLE = WARD + "/Layout/SM_SideTable_02a_73"
SCENERY = (WARD, PATIENT, BASE)
CAMERA = "/World/BedsideView"



def build_visual_layer(scene, destination, paths, exclude, source_camera):
    """Copy selected subtrees as visual geometry without joining native physics."""
    from pxr import Usd, UsdGeom, UsdPhysics, UsdSkel

    source = Usd.Stage.Open(str(scene))
    if not source or not source.GetPrimAtPath(BED) or not source.GetPrimAtPath(source_camera).IsA(UsdGeom.Camera):
        raise ValueError(f"Expected a composed HandsOn bedside USD with bed and {source_camera}")
    if UsdGeom.GetStageUpAxis(source) != UsdGeom.Tokens.z or UsdGeom.GetStageMetersPerUnit(source) != 1:
        raise ValueError("The bedside scene must use metres and a Z-up axis")
    visual = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(visual, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(visual, 1.0)
    for path in paths:
        if not source.GetPrimAtPath(path):
            raise ValueError(f"Missing bedside prim {path}")
        visual.DefinePrim(path).GetReferences().AddReference(str(scene), path)
    for path in exclude:
        visual.OverridePrim(path).SetActive(False)

    # Flatten after deinstancing so authored collision properties can be removed
    # from the visual copy without editing the hospital, mesh, or patient files.
    while instances := [p for p in visual.Traverse() if p.IsInstance()]:
        for prim in instances:
            prim.SetInstanceable(False)
    cleaned = Usd.Stage.Open(visual.Flatten())
    for path in [p.GetPath() for p in cleaned.Traverse() if p.IsA(UsdPhysics.Joint)]:
        cleaned.RemovePrim(path)
    for prim in cleaned.Traverse():
        for api in prim.GetAppliedSchemas():
            if api.startswith(("Physics", "Physx")):
                prim.RemoveAPI(api)
        for prop in prim.GetAuthoredProperties():
            if prop.GetName().startswith(("physics:", "physx", "material:binding:physics")):
                prim.RemoveProperty(prop.GetName())

    patient = cleaned.GetPrimAtPath("/World/Patient")
    if not any(p.IsA(UsdSkel.Skeleton) for p in Usd.PrimRange(patient)):
        raise ValueError("The composed patient is missing its skeleton")
    if not cleaned.GetRootLayer().Export(str(destination)):
        raise OSError(f"Could not export visual layer {destination}")


def add_camera(stage, name, eye, target, focal_length):
    from pxr import Gf, UsdGeom
    camera = UsdGeom.Camera.Define(stage, f"/World/{name}")
    transform = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1))
    camera.AddTransformOp().Set(transform.GetInverse())
    camera.CreateFocalLengthAttr(focal_length)
    camera.CreateHorizontalApertureAttr(36)
    camera.CreateVerticalApertureAttr(20.25)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.05, 120))


def install_face(env, scene, output):
    from handson.evaluation.readback import plain
    from handson.sim.isaaclab.blender_visual_layer import physics_signature
    from handson.sim.isaaclab.default_appearance import physics_material_signature
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

    stage = env._stage
    get = stage.GetPrimAtPath
    if any(get(path) for path in (*SCENERY, "/World/BedsideView", "/World/TaskDetailView")):
        raise ValueError("A ward or observer is already present in the native stage")
    layer = output / "bedside_visual.usdc"
    build_visual_layer(scene, layer, SCENERY, (BASE + "/Chassis/HandsOnPayload", TABLE),
                       source_camera="/World/FaceToFace")
    before = (physics_signature(stage), physics_material_signature(stage))
    for path in SCENERY:
        stage.DefinePrim(path).GetReferences().AddReference(str(layer.resolve()), path)

    def world(prim):
        return UsdGeom.XformCache().GetLocalToWorldTransform(prim)

    def place(prim, transform):
        xform = UsdGeom.Xformable(prim)
        xform.MakeMatrixXform().Set(transform * world(prim.GetParent()).GetInverse())

    def bbox(prim):
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
        return cache.ComputeWorldBound(prim).ComputeAlignedRange()

    def pose(xyz, yaw=0):
        return Gf.Matrix4d().SetTransform(Gf.Rotation(Gf.Vec3d.ZAxis(), yaw), Gf.Vec3d(*xyz))

    def body_xyz(name):
        return plain(env._task_body_views[name].get_transforms())[0][:3]

    tray, mug = body_xyz("tray"), body_xyz("025_mug")
    top = float(env._current_table_top_z())
    if abs(top - tray[2]) > .03:
        raise RuntimeError(f"Native tray at {tray} does not rest on the table at {top}")
    # Dock the entire standalone ward at the native robot base. This preserves
    # the authored spacing of the bed and patient without moving the task.
    ward_transform = world(get(BASE)).GetInverse() * pose((-.75, 0, .008))
    for path in SCENERY:
        place(get(path), world(get(path)) * ward_transform)
    hip = world(get(PATIENT)).ExtractTranslation()

    table = "/World/Task/table/table"
    surface = get(table + "/visuals/table_visual/table_visual")
    collider = get(table + "/collisions/table_collision/table_collision")

    # Physics writes reset poses into PhysX/Fabric. The authored USD transform
    # of the table body can still describe its pre-reset height.
    table_body = get(table)
    body_pose = plain(env._task_body_views["table"].get_transforms())[0]
    body_rotation = Gf.Rotation(Gf.Quatd(body_pose[6], Gf.Vec3d(*body_pose[3:6])))
    body_world = Gf.Matrix4d(body_rotation, Gf.Vec3d(*body_pose[:3]))
    table_xforms = UsdGeom.XformCache()

    def cube_bounds(prim):
        # The MJCF importer bakes its scale into authored 'extent' as well as
        # the parent transform. The actual USD cube uses 'size' and the transform.
        cube = UsdGeom.Cube(prim)
        if not cube:
            raise RuntimeError(f"Expected the native t25 tabletop cube at {prim}")
        half = cube.GetSizeAttr().Get() * .5
        local = Gf.Range3d(Gf.Vec3d(-half), Gf.Vec3d(half))
        local_to_body, resets_stack = table_xforms.ComputeRelativeTransform(prim, table_body)
        if resets_stack:
            raise RuntimeError(f"{prim.GetPath()} does not inherit the native table body pose")
        box = Gf.BBox3d(local, local_to_body * body_world).ComputeAlignedRange()
        return [list(box.GetMin()), list(box.GetMax())]

    surface_bounds, collider_bounds = cube_bounds(surface), cube_bounds(collider)
    dimensions = [hi - lo for lo, hi in zip(*surface_bounds)]
    bounds_delta = max(abs(a - b) for v, c in zip(surface_bounds, collider_bounds)
                       for a, b in zip(v, c))
    mat = UsdShade.MaterialBindingAPI(surface).ComputeBoundMaterial()[0]
    if (bounds_delta > 1e-5 or abs(surface_bounds[1][2] - top) > 1e-5
            or any(abs(a - b) > 1e-5 for a, b in zip(dimensions, (.8, 1.6, .06)))
            or UsdGeom.Imageable(surface).ComputeVisibility() == UsdGeom.Tokens.invisible
            or not UsdPhysics.CollisionAPI(collider).GetCollisionEnabledAttr().Get() or not mat):
        raise RuntimeError(f"Original t25 table mismatch: visible={surface_bounds}, "
                           f"collider={collider_bounds}, task top={top}, material={mat}")

    def hide_native(prim):
        imageable = UsdGeom.Imageable(prim)
        imageable.MakeInvisible()

    floor = get("/World/Task/worldBody/floor/visuals")
    if floor:
        hide_native(floor)
    station = get("/World/HandsOnAppearance/Station")
    for prim in Usd.PrimRange(station):
        if prim.IsA(UsdGeom.Mesh) and bbox(prim).GetMin()[2] < .89:
            hide_native(prim)

    # Preserve the side-on observer composition and add a second view of the live cup and plate.
    add_camera(stage, "BedsideView", (-.63, -2.60, 1.69), (-.08, .09, .80), 23)
    add_camera(stage, "TaskDetailView", (tray[0] + .02, tray[1] + .69, top + .69),
               (tray[0] + .035, tray[1] - .04, top + .055), 32)
    after = (physics_signature(stage), physics_material_signature(stage))
    if before != after:
        raise RuntimeError("The face-to-face overlay changed native physics")
    receipt = dict(source=str(scene), visual_layer=layer.name, prims=SCENERY,
                   physics_signature=after[0], physics_material_signature=after[1],
                   native_physics_unchanged=True, patient="stationary seated patient",
                   patient_hip_xyz_m=list(hip), patient_forward=[-1, 0, 0],
                   robot_forward=[1, 0, 0], mobile_base="parked visual chassis",
                   native_control="t25 articulated arms and rigid mug and plate",
                   navigation=False, agent_scheduler=False, patient_visible_to_policy=True,
                   tray_initial_xyz_m=tray, mug_initial_xyz_m=mug, table_height_m=top,
                   table_source="native t25", table_bounds_m=surface_bounds,
                   table_body_pose_xyzw=body_pose, table_bounds_frame="live PhysX table body",
                   table_dimensions_xyz_m=dimensions, table_material=str(mat.GetPath()),
                   visual_table_path=str(surface.GetPath()), collision_table_path=str(collider.GetPath()),
                   collision_table_bounds_m=collider_bounds, table_bounds_max_delta_m=bounds_delta,
                   observer_camera="/World/BedsideView", closeup_camera="/World/TaskDetailView",
                   policy_cameras=["main", "wrist_left", "wrist_right"])
    (output / "BEDSIDE_SCENE.json").write_text(json.dumps(receipt, indent=2) + "\n")



class BedsideRecorder:
    def __init__(self, camera=CAMERA, name="bedside", receipt="BEDSIDE_RECORDING.json", *,
                 sample_steps=(), verify_fresh=False):
        self.camera = camera
        self.name = name
        self.receipt = receipt
        self.sample_steps = sample_steps
        self.verify_fresh = verify_fresh
        self.completed_frames = []
        self.product = None
        self.rgb = None
        self.video = None
        self.steps = []

    def record(self, env, job, output, phase):
        import numpy as np
        import omni.replicator.core as rep
        from PIL import Image
        from handson.evaluation.cameras import role_render_products
        from handson.evaluation.evidence import Videos
        from handson.evaluation.readback import physics_tick

        tick = physics_tick(env)
        if self.product is None:
            self.product = rep.create.render_product(self.camera, (960, 540), name=self.camera.rsplit("/", 1)[-1] + "Observer")
            self.product.hydra_texture.set_updates_enabled(False)
            self.rgb = rep.AnnotatorRegistry.get_annotator("rgb")
            self.rgb.attach([self.product])
        completed = set()
        subscription = None
        if self.verify_fresh:
            import omni.hydratexture

            observer_texture = self.product.hydra_texture

            def frame_ready(event):
                info = observer_texture.get_frame_info(event.payload["result_handle"])
                completed.add(int(info["frame_number"]))

            subscription = observer_texture.get_event_stream().create_subscription_to_push_by_type(
                omni.hydratexture.EVENT_TYPE_DRAWABLE_CHANGED, frame_ready, name="Fresh " + self.name)
        policy_textures = role_render_products(env._cameras)
        try:
            for texture in policy_textures.values():
                texture.set_updates_enabled(False)
            self.product.hydra_texture.set_updates_enabled(True)
            # Allow RTX to resolve the newly published pose without stepping physics.
            # Original three policy images have already been captured.
            for iteration in range(12):
                if iteration == 6:
                    self.product.hydra_texture.set_updates_enabled(False)
                    self.rgb.detach([self.product])
                    self.rgb.attach([self.product])
                    self.product.hydra_texture.set_updates_enabled(True)
                env._sim.render()
                if iteration >= 3 and (not self.verify_fresh or len(completed) >= 2):
                    frame = np.asarray(self.rgb.get_data())
                    if (frame.dtype == np.uint8 and frame.shape[:2] == (540, 960)
                            and frame.ndim == 3 and frame.shape[2] >= 3 and frame[..., :3].std() >= 2):
                        break
            else:
                raise RuntimeError(f"{self.camera} did not return a fresh RGB image (GPU frames {completed})")
        finally:
            subscription = None
            self.product.hydra_texture.set_updates_enabled(False)
            for texture in policy_textures.values():
                texture.set_updates_enabled(True)
        if physics_tick(env) != tick:
            raise RuntimeError("Bedside observation advanced physics")
        frame = np.ascontiguousarray(frame[..., :3])
        if self.video is None:
            bench = job["benchmark"]
            stride = bench.get("record_stride", bench["render_stride"])
            self.video = Videos(output, {self.name: frame}, 1 / (env._control_dt * stride),
                                job["policy_probe"]["ffmpeg"])
            Image.fromarray(frame).save(output / f"{self.name}-initial.png")
        self.video.write({self.name: frame})
        step = 0 if phase == "initial" else int(phase.removeprefix("frame_"))
        self.steps.append(step)
        if self.verify_fresh:
            self.completed_frames.append(sorted(completed))
        Image.fromarray(frame).save(output / f"{self.name}-latest.jpg", quality=92)
        if step in self.sample_steps:
            folder = output / "observer-samples"
            folder.mkdir(exist_ok=True)
            final = folder / f"{self.name}-{step:03}.jpg"
            temp = final.with_suffix(".tmp")
            Image.fromarray(frame).save(temp, "JPEG", quality=92)
            temp.replace(final)

    def close(self, output):
        try:
            if self.rgb is not None and self.product is not None:
                self.rgb.detach([self.product])
        finally:
            try:
                if self.product is not None:
                    self.product.destroy()
            finally:
                self.product = self.rgb = None
                if self.video is not None:
                    result = self.video.close()[self.name]
                    self.video = None
                    if result["exit_code"]:
                        raise RuntimeError("Bedside video encoding failed")
                    result["frame_steps"] = self.steps
                    result["observer_camera"] = self.camera
                    if self.verify_fresh:
                        result["completed_gpu_frames"] = self.completed_frames
                    (output / self.receipt).write_text(json.dumps(result, indent=2) + "\n")


@contextmanager
def scene_in_native_task(scene, samples_per_pixel=32):
    """Apply the ward at reset, and observe the active arms without a physics step."""
    from handson.evaluation import cameras, task_contracts
    from handson.sim.isaaclab import room_appearance, default_appearance

    room_apply = room_appearance.apply
    initialize = task_contracts.initialize
    render_probe = cameras.render_probe
    install_appearance = default_appearance.install_environment
    observers = [BedsideRecorder(verify_fresh=True, sample_steps=(64, 96, 124, 144)),
                 BedsideRecorder("/World/TaskDetailView", "task-detail", "DETAIL_RECORDING.json",
                                 verify_fresh=True, sample_steps=(64, 96, 124, 144))]

    def room(stage, sensors, profile, assets, **kwargs):
        # Native sensors, robot meshes and physical worktable stay intact. The
        # laboratory's decorative enclosure is replaced by the bedside scenery.
        report = room_apply(stage, sensors, dict(profile, context=False), assets, **kwargs)
        report["room_enclosure"] = {"source": str(scene), "visual_only": True}
        return report

    def appearance(env):
        # Use HandsOn's existing RTX setting only during appearance setup. The
        # PhysX factory and the simulator launcher retain their headless settings.
        with patch.dict(os.environ, HANDSON_LIVE_VIEW="1", HANDSON_LIVE_RENDER_SPP=str(samples_per_pixel)):
            return install_appearance(env)

    def origin(env, wrapped, observation, reset_info, contract, output):
        result = initialize(env, wrapped, observation, reset_info, contract, output)
        install_face(env, scene, output)
        close_original = wrapped.close
        def close():
            try:
                with ExitStack() as resources:
                    for observer in observers:
                        resources.callback(observer.close, output)
            finally:
                wrapped.close = close_original
                close_original()
        wrapped.close = close
        return result

    def probe(env, job, output, number, seed, phase, capture, **kwargs):
        with patch.dict(os.environ, HANDSON_LIVE_FRESH_CAPTURE="1"):
            frames = render_probe(env, job, output, number, seed, phase, capture, **kwargs)
        for observer in observers:
            observer.record(env, job, output, phase)
        return frames

    with ExitStack() as hooks:
        hooks.enter_context(patch.object(room_appearance, "apply", room))
        hooks.enter_context(patch.object(task_contracts, "initialize", origin))
        hooks.enter_context(patch.object(cameras, "render_probe", probe))
        if samples_per_pixel != 32:
            hooks.enter_context(patch.object(default_appearance, "install_environment", appearance))
        yield
