"""Author a compact PhysX differential-drive base and mount the HandsOn visual rig."""
import argparse
import math
from pathlib import Path
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

BASE = Sdf.Path("/World/MobileRobot")
RADIUS = .125
HALF_TRACK = .295
WHEEL_WIDTH = .075
CHASSIS_HEIGHT = .23
ARM_ORIGIN = Gf.Vec3d(-.75, 0, 0)


def box(stage, path, dimensions, position, color):
    shape = UsdGeom.Cube.Define(stage, path)
    shape.CreateSizeAttr(1)
    shape.AddTranslateOp().Set(Gf.Vec3d(*position))
    shape.AddScaleOp().Set(Gf.Vec3d(*dimensions))
    shape.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    return shape.GetPrim()


def contact(stage, prim, name, friction):
    path = BASE.AppendPath(f"Materials/{name}")
    material = UsdShade.Material.Define(stage, path)
    physical = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physical.CreateStaticFrictionAttr(friction)
    physical.CreateDynamicFrictionAttr(friction)
    physical.CreateRestitutionAttr(0)
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")


def rigid_body(prim, mass):
    UsdPhysics.RigidBodyAPI.Apply(prim)
    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass)


def add_base(stage, position):
    base = UsdGeom.Xform.Define(stage, BASE)
    base.AddTranslateOp().Set(Gf.Vec3d(*position))
    UsdPhysics.ArticulationRootAPI.Apply(base.GetPrim())
    chassis = UsdGeom.Xform.Define(stage, BASE.AppendChild("Chassis"))
    chassis.AddTranslateOp().Set(Gf.Vec3d(0, 0, CHASSIS_HEIGHT))
    rigid_body(chassis.GetPrim(), 48)
    body = box(stage, chassis.GetPath().AppendChild("Housing"), (.70, .52, .19), (0, 0, 0), (.18, .24, .30))
    contact(stage, body, "Housing", .4)
    box(stage, chassis.GetPath().AppendChild("Deck"), (.62, .47, .032), (0, 0, .107), (.43, .50, .54))
    box(stage, chassis.GetPath().AppendChild("Mount"), (.22, .19, .66), (0, 0, .43), (.71, .75, .77))
    box(stage, chassis.GetPath().AppendChild("FrontMarker"), (.012, .34, .035), (.354, 0, .038), (.30, .66, .75))

    for side, sign in (("Left", 1), ("Right", -1)):
        wheel = UsdGeom.Xform.Define(stage, BASE.AppendChild(side + "Wheel"))
        center = Gf.Vec3d(0, sign * HALF_TRACK, RADIUS)
        wheel.AddTranslateOp().Set(center)
        rigid_body(wheel.GetPrim(), 2.2)
        tire = UsdGeom.Cylinder.Define(stage, wheel.GetPath().AppendChild("Tire"))
        tire.CreateAxisAttr("Y")
        tire.CreateHeightAttr(WHEEL_WIDTH)
        tire.CreateRadiusAttr(RADIUS)
        tire.CreateDisplayColorAttr([Gf.Vec3f(.055, .06, .065)])
        contact(stage, tire.GetPrim(), "Rubber", 1.25)
        rim = UsdGeom.Cylinder.Define(stage, wheel.GetPath().AppendChild("Hub"))
        rim.CreateAxisAttr("Y")
        rim.CreateHeightAttr(WHEEL_WIDTH + .004)
        rim.CreateRadiusAttr(.078)
        rim.CreateDisplayColorAttr([Gf.Vec3f(.45, .50, .54)])
        axle = UsdPhysics.RevoluteJoint.Define(stage, BASE.AppendChild(side + "Axle"))
        axle.CreateAxisAttr("Y")
        axle.CreateBody0Rel().SetTargets([chassis.GetPath()])
        axle.CreateBody1Rel().SetTargets([wheel.GetPath()])
        axle.CreateLocalPos0Attr(Gf.Vec3f(0, sign * HALF_TRACK, RADIUS - CHASSIS_HEIGHT))
        axle.CreateLocalPos1Attr(Gf.Vec3f(0))
        drive = UsdPhysics.DriveAPI.Apply(axle.GetPrim(), "angular")
        drive.CreateTypeAttr("force")
        drive.CreateTargetVelocityAttr(0)
        drive.CreateStiffnessAttr(0)
        drive.CreateDampingAttr(3)
        drive.CreateMaxForceAttr(26)

    # Two passive ball casters stabilize the base without steering drag.
    for name, x in (("FrontCaster", .265), ("RearCaster", -.265)):
        caster = UsdGeom.Xform.Define(stage, BASE.AppendChild(name))
        radius = .057
        caster.AddTranslateOp().Set(Gf.Vec3d(x, 0, radius))
        rigid_body(caster.GetPrim(), .25)
        ball = UsdGeom.Sphere.Define(stage, caster.GetPath().AppendChild("Ball"))
        ball.CreateRadiusAttr(radius)
        ball.CreateDisplayColorAttr([Gf.Vec3f(.15, .16, .17)])
        contact(stage, ball.GetPrim(), "CasterRubber", .7)
        joint = UsdPhysics.SphericalJoint.Define(stage, BASE.AppendChild(name + "Joint"))
        joint.CreateBody0Rel().SetTargets([chassis.GetPath()])
        joint.CreateBody1Rel().SetTargets([caster.GetPath()])
        joint.CreateLocalPos0Attr(Gf.Vec3f(x, 0, radius - CHASSIS_HEIGHT))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0))
    return chassis


def attach_handson(stage, chassis):
    arm_source = stage.GetPrimAtPath("/World/HandsOnRobots")
    station_source = stage.GetPrimAtPath("/World/HandsOnAppearance/Station")
    if not arm_source or not station_source:
        raise ValueError("The composed HandsOn station is required")
    group = UsdGeom.Xform.Define(stage, chassis.GetPath().AppendChild("HandsOnPayload"))
    materials = group.GetPath().AppendChild("Materials")
    frame = Gf.Matrix4d().SetTranslate(ARM_ORIGIN + Gf.Vec3d(0, 0, CHASSIS_HEIGHT))
    relative = frame.GetInverse()
    cache = UsdGeom.XformCache()
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    adopted = {}
    count = 0
    for source in (arm_source, station_source):
        for prim in list(Usd.PrimRange(source, Usd.TraverseInstanceProxies())):
            if not prim.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(prim).ComputeVisibility() == "invisible":
                continue
            if source == station_source:
                z = bounds.ComputeWorldBound(prim).ComputeAlignedRange().GetMin()[2]
                if z < .89:
                    continue
            original = prim.GetPath()
            target = stage.DefinePrim(group.GetPath().AppendChild(f"{prim.GetName()}_{count:03d}"), "Mesh")
            target.GetReferences().AddInternalReference(original)
            xform = UsdGeom.Xformable(target)
            xform.MakeMatrixXform().Set(cache.GetLocalToWorldTransform(prim) * relative)
            xform.SetResetXformStack(False)
            UsdGeom.Imageable(target).CreateVisibilityAttr("inherited")
            if target.HasAPI(UsdPhysics.CollisionAPI):
                target.RemoveAPI(UsdPhysics.CollisionAPI)
            material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
            if material:
                key = material.GetPath()
                if key not in adopted:
                    replacement = UsdShade.Material.Define(stage, materials.AppendChild(f"Material_{len(adopted)}"))
                    replacement.GetPrim().GetReferences().AddInternalReference(key)
                    adopted[key] = replacement
                UsdShade.MaterialBindingAPI.Apply(target).Bind(adopted[key])
            count += 1
    arm_source.SetActive(False)
    station_source.SetActive(False)
    if count < 30:
        raise ValueError("Expected the HandsOn arms and torso meshes")
    return count


def wheel_targets(linear, angular):
    """Return revolute drive targets in degrees per second, left then right."""
    turn = angular * HALF_TRACK
    return tuple(math.degrees(speed / RADIUS) for speed in (linear - turn, linear + turn))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source, target = args.scene.resolve(), args.output.resolve()
    if source.parent != target.parent or target.exists():
        raise ValueError("Choose a new USD filename next to the original scene")
    stage = Usd.Stage.CreateNew(str(target))
    root = stage.GetRootLayer()
    root.subLayerPaths = [source.name]
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    chassis = add_base(stage, (-1.25, -.35, .008))
    count = attach_handson(stage, chassis)
    original_layer = Sdf.Layer.FindOrOpen(str(source))
    root.customLayerData = original_layer.customLayerData
    if not root.Save():
        raise RuntimeError(f"Failed to save {target}")
    print(f"{target} with {count} mounted HandsOn meshes", flush=True)


if __name__ == "__main__":
    main()
