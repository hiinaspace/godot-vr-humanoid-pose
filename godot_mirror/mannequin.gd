# A plain solid body drawn from the estimator's joints. Every part follows joint positions and
# rotations only, so what you see is what the model said.
extends Node3D

const SKIN = Color(0.80, 0.62, 0.50)
const SHIRT = Color(0.20, 0.38, 0.62)
const TROUSERS = Color(0.22, 0.23, 0.27)
const SHOES = Color(0.75, 0.25, 0.18)
const THIGH_FROM_HIPS = Vector3(0.09, -0.04, 0.0)
const BONE = Color(0.93, 0.90, 0.80)
const ANKLE_FLAT_M = 0.20  # below this the toes stay down, above ANKLE_FREE_M the sole follows the shin
const ANKLE_FREE_M = 0.32
const RIBS = Vector3(0.165, 0.19, 0.12)
const COLLAR_PARTS = 4
const TOE_AHEAD_M = 0.18
const SOLE_BELOW_ANKLE_M = 0.08

var floor_m = 0.0
var _parts = {}


func _init(show_head: bool = true) -> void:
	_add("pelvis", _ball(), TROUSERS)
	_add("belly", _ball(), SHIRT)
	_add("ribs", _ball(), SHIRT)
	# Bones worn outside the shirt: where the shoulders sit against the spine and neck.
	for i in 3:
		_add("spine%d" % i, _tube(0.016, 0.016), BONE)
	if show_head:
		_add("neck", _tube(0.05, 0.05), SKIN)
		_add("skull", _ball(), SKIN)
		_add("nose", _ball(), SKIN)
	for side in ["left_", "right_"]:
		for i in COLLAR_PARTS:
			_add(side + "collarbone%d" % i, _tube(0.013, 0.013), BONE)
		_add(side + "deltoid", _ball(), SHIRT)
		_add(side + "upper_arm", _tube(0.048, 0.038), SHIRT)
		_add(side + "elbow_ball", _ball(), SKIN)
		_add(side + "forearm", _tube(0.038, 0.028), SKIN)
		_add(side + "palm", _box(), SKIN)
		_add(side + "thumb", _box(), SKIN)
		_add(side + "thigh", _tube(0.08, 0.055), TROUSERS)
		_add(side + "knee_ball", _ball(), TROUSERS)
		_add(side + "shin", _tube(0.055, 0.038), TROUSERS)
		_add(side + "shoe", _box(), SHOES)


# joints: name -> Transform3D. hands: "left"/"right" -> Basis measured from the controller.
func set_pose(joints: Dictionary, hands: Dictionary) -> void:
	visible = joints.size() > 0
	if not visible:
		return
	var hips: Transform3D = joints["hips"]
	var chest: Transform3D = joints["chest"]
	var head: Transform3D = joints["head"]
	_blob("pelvis", hips.origin, hips.basis, Vector3(0.165, 0.11, 0.115))
	var trunk = chest.origin - hips.origin
	var tilt = Basis(Quaternion(hips.basis.y.normalized(), trunk.normalized())) * hips.basis
	_blob("belly", hips.origin + trunk * 0.55, tilt, Vector3(0.14, trunk.length() * 0.5 + 0.09, 0.105))
	var shoulders: Vector3 = (joints["left_shoulder"].origin + joints["right_shoulder"].origin) * 0.5
	var ribs = Transform3D(chest.basis.orthonormalized(), chest.origin.lerp(shoulders, 0.45))
	_blob("ribs", ribs.origin, chest.basis, RIBS)
	var neck_base = chest.origin.lerp(head.origin, 0.5)
	var back = -hips.basis.z.normalized()
	var spine: Vector3 = joints["spine"].origin if joints.has("spine") else hips.origin.lerp(chest.origin, 0.5)
	var line = [hips.origin + back * 0.118, spine + back * 0.112, chest.origin - chest.basis.z.normalized() * 0.125, neck_base - chest.basis.z.normalized() * 0.06]
	for i in range(2, 4):
		line[i] = _outside(ribs, line[i], -1.0)
	for i in 3:
		_segment("spine%d" % i, line[i], line[i + 1])
	var throat = neck_base + chest.basis.z.normalized() * 0.07
	if _parts.has("skull"):
		_segment("neck", shoulders, head.origin)
		_blob("skull", head * Vector3(0.0, 0.085, 0.02), head.basis, Vector3(0.078, 0.12, 0.098))
		_blob("nose", head * Vector3(0.0, 0.07, 0.125), head.basis, Vector3(0.014, 0.024, 0.02))
	for side in ["left", "right"]:
		var out = 1.0 if side == "left" else -1.0
		var p = side + "_"
		var shoulder: Vector3 = joints[p + "shoulder"].origin
		var elbow: Vector3 = joints[p + "elbow"].origin
		var wrist: Vector3 = joints[p + "hand"].origin
		var tip = shoulder + chest.basis.z.normalized() * 0.066
		for i in COLLAR_PARTS:
			var a = _outside(ribs, throat.lerp(tip, float(i) / COLLAR_PARTS), 1.0)
			var b = _outside(ribs, throat.lerp(tip, float(i + 1) / COLLAR_PARTS), 1.0)
			_segment(p + "collarbone%d" % i, a, b)
		_blob(p + "deltoid", shoulder, chest.basis, Vector3.ONE * 0.06)
		_segment(p + "upper_arm", shoulder, elbow)
		_blob(p + "elbow_ball", elbow, Basis.IDENTITY, Vector3.ONE * 0.039)
		_segment(p + "forearm", elbow, wrist)
		var hand: Basis = hands.get(side, joints[p + "hand"].basis)
		_blob(p + "palm", wrist + hand * Vector3(out * 0.09, 0.0, 0.0), hand, Vector3(0.18, 0.028, 0.08))
		_blob(p + "thumb", wrist + hand * Vector3(out * 0.06, -0.005, 0.055), hand, Vector3(0.075, 0.022, 0.024))
		var knee: Vector3 = joints[p + "knee"].origin
		var foot: Transform3D = joints[p + "foot"]
		var top = hips * Vector3(out * THIGH_FROM_HIPS.x, THIGH_FROM_HIPS.y, THIGH_FROM_HIPS.z)
		_segment(p + "thigh", top, knee)
		_blob(p + "knee_ball", knee, Basis.IDENTITY, Vector3.ONE * 0.056)
		_segment(p + "shin", knee, foot.origin)
		var sole = _sole(foot, knee)
		# A real ankle stands 6 to 10 cm up. Keep the sole on the floor instead of sinking in.
		var sunk = maxf(0.0, SOLE_BELOW_ANKLE_M - (foot.origin.y - floor_m))
		var shoe = foot.origin + sole * Vector3(0.0, 0.035 - SOLE_BELOW_ANKLE_M, 0.055) + Vector3.UP * sunk
		_blob(p + "shoe", shoe, sole, Vector3(0.085, 0.07, 0.25))


# Moves a point forward (or back) until it lies just outside the ribs, so a bone is never hidden.
func _outside(ribs: Transform3D, at: Vector3, way: float) -> Vector3:
	var q = ribs.affine_inverse() * at
	var room = 1.0 - pow(q.x / RIBS.x, 2) - pow(q.y / RIBS.y, 2)
	if room > 0.0:
		q.z = way * maxf(way * q.z, RIBS.z * sqrt(room) + 0.012)
	return ribs * q


# The model has no toes: the foot joint carries the shin's rotation. Flat near the floor.
func _sole(foot: Transform3D, knee: Vector3) -> Basis:
	var free = foot.basis.z.normalized()
	var flat = Vector3(free.x, 0.0, free.z)
	if flat.length() < 0.35:  # shin lying down: toes point away from the knee
		var away = foot.origin - knee
		flat = Vector3(away.x, 0.0, away.z)
	if flat.length() < 1e-3:
		return foot.basis
	flat = flat.normalized()
	var blend = smoothstep(ANKLE_FLAT_M, ANKLE_FREE_M, foot.origin.y - floor_m)
	# A raised heel turns the foot around its toes; the shoe never floats level.
	var raised = clampf((foot.origin.y - floor_m - SOLE_BELOW_ANKLE_M) / TOE_AHEAD_M, 0.0, 0.75)
	var down = flat * sqrt(1.0 - raised * raised) + Vector3.DOWN * raised
	var toes = down.slerp(free, blend) if down.dot(free) > -0.99 else down
	var up = (Vector3.UP * sqrt(1.0 - raised * raised) + flat * raised).lerp(foot.basis.y.normalized(), blend)
	var side = up.cross(toes)
	if side.length() < 1e-3:
		return foot.basis
	side = side.normalized()
	return Basis(side, toes.cross(side), toes)


func _add(part: String, mesh: Mesh, color: Color) -> void:
	var node = MeshInstance3D.new()
	node.name = part
	node.mesh = mesh
	var material = StandardMaterial3D.new()
	material.albedo_color = color
	material.roughness = 0.8
	node.material_override = material
	add_child(node)
	_parts[part] = node


func _blob(part: String, at: Vector3, basis_: Basis, size: Vector3) -> void:
	_parts[part].transform = Transform3D(basis_.orthonormalized() * Basis.from_scale(size), at)


func _segment(part: String, a: Vector3, b: Vector3) -> void:
	var axis = b - a
	var length = maxf(axis.length(), 1e-4)
	var y = axis / length
	var x = y.cross(Vector3.FORWARD if absf(y.z) < 0.9 else Vector3.RIGHT).normalized()
	_parts[part].transform = Transform3D(Basis(x, -y, x.cross(-y)) * Basis.from_scale(Vector3(1, length, 1)), (a + b) * 0.5)


func _ball() -> Mesh:
	var mesh = SphereMesh.new()
	mesh.radius = 1.0
	mesh.height = 2.0
	mesh.radial_segments = 24
	mesh.rings = 12
	return mesh


# Unit length along y; `top` is the radius at the start of the segment.
func _tube(top: float, bottom: float) -> Mesh:
	var mesh = CylinderMesh.new()
	mesh.top_radius = top
	mesh.bottom_radius = bottom
	mesh.height = 1.0
	mesh.radial_segments = 20
	return mesh


func _box() -> Mesh:
	return BoxMesh.new()
