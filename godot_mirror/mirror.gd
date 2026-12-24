# Stand in front of a mirror in the headset and see the body the model makes from a headset and two
# controllers. Hold a T-pose (arms out, palms down) to be measured. A/X measures again; B/Y with a
# controller lying on the floor sets the floor.
extends Node3D

const StreamClient = preload("res://addons/godot_vr_humanoid_pose/scripts/live_capture_stream_client.gd")
const TrackerCalibration = preload("res://addons/godot_vr_humanoid_pose/scripts/live_tracker_calibration.gd")
const Mannequin = preload("res://mannequin.gd")

const TPOSE_HOLD_S = 1.5
const TPOSE_STILL_M = 0.04
const MIRROR_DISTANCE_M = 1.4
const MIRROR_SIZE = Vector2(1.6, 2.1)
const CONTROLLER_ON_FLOOR_M = 0.03  # grip point of a controller lying on the floor
const ANSWER_TIMEOUT_S = 0.5
const LOST_HIDE_S = 0.4  # a short dropout keeps the last pose, a longer one hides the body
const SAME_FRAME_WAIT_US = 7000  # the model answers in 2-5 ms; waiting keeps the hands on the controllers

var floor_m = 0.0
var body = {}  # result of body_from_tpose, empty until measured
var joints = {}  # last answer: name -> Transform3D
var status = ""
var frames = {"sent": 0, "answered": 0, "late": 0, "next_frame": 0, "errors": 0}
var round_trip_ms = PackedFloat32Array()

var _xr: OpenXRInterface
var _camera = XRCamera3D.new()
var _hands = {"left": XRController3D.new(), "right": XRController3D.new()}
var _client = StreamClient.new()
var _calibrator = TrackerCalibration.new()
var _session_id = "mirror-%d" % int(Time.get_unix_time_from_system())
var _room = Node3D.new()
var _reflected = Node3D.new()
var _bodies = []
var _grips = []
var _sign = Label3D.new()
var _placed = false
var _hold_s = 0.0
var _hold_at = {}
var _request = 0
var _waiting = -1
var _sent_at_s = 0.0
var _was_pressed = {}
var _worn = true
var _shown = true  # the headset is displaying this app
var _lost_s = 0.0


func _ready() -> void:
	var args = OS.get_cmdline_user_args()
	var port = 8765
	for i in args.size() - 1:
		if args[i] == "--port":
			port = int(args[i + 1])
	_client.configure("127.0.0.1", port)
	_xr = XRServer.find_interface("OpenXR")
	if _xr == null or not _xr.is_initialized():
		push_error("OpenXR did not start. Is the headset connected?")
		get_tree().quit(1)
		return
	_xr.pose_recentered.connect(_on_recentered)
	_xr.session_synchronized.connect(func(): _shown = false)
	_xr.session_visible.connect(func(): _shown = true)
	_xr.session_focussed.connect(func(): _shown = true)
	_xr.user_presence_changed.connect(func(present): _worn = present)
	# The headset service went away: end, so tools/mirror.sh stops the pose model too.
	_xr.session_loss_pending.connect(func(): get_tree().quit())
	_xr.instance_exiting.connect(func(): get_tree().quit())
	get_viewport().use_xr = true
	DisplayServer.window_set_vsync_mode(DisplayServer.VSYNC_DISABLED)
	Engine.max_fps = 0
	_build()


func _build() -> void:
	var origin = XROrigin3D.new()
	add_child(origin)
	_camera.near = 0.03
	origin.add_child(_camera)
	for side in _hands:
		_hands[side].tracker = side + "_hand"
		_hands[side].pose = "grip"
		origin.add_child(_hands[side])

	var environment = Environment.new()
	environment.background_mode = Environment.BG_COLOR
	environment.background_color = Color(0.55, 0.60, 0.66)
	environment.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	environment.ambient_light_color = Color(0.85, 0.90, 1.0)
	environment.ambient_light_energy = 0.55
	var world = WorldEnvironment.new()
	world.environment = environment
	add_child(world)
	# Straight down, so the shadows of the room and of its reflection agree.
	var lamp = DirectionalLight3D.new()
	lamp.rotation_degrees = Vector3(-90, 0, 0)
	lamp.light_energy = 0.9
	lamp.shadow_enabled = true
	lamp.directional_shadow_max_distance = 8.0
	add_child(lamp)

	add_child(_room)
	_room.add_child(_reflected)
	_room.visible = false
	# The room's own axes: +Z towards the person, the mirror in the plane z = 0.
	_reflected.scale = Vector3(1, 1, -1)
	_floor(_room)
	_floor(_reflected)
	_wall()
	for copy in 2:
		var mannequin = Mannequin.new(copy == 1)  # your own view has no head in the way
		mannequin.visible = false
		(_reflected if copy == 1 else _room).add_child(mannequin)
		_bodies.append(mannequin)
		var pair = {}
		for side in _hands:
			var mark = MeshInstance3D.new()
			mark.mesh = BoxMesh.new()
			mark.mesh.size = Vector3(0.03, 0.03, 0.12)
			(_reflected if copy == 1 else _room).add_child(mark)
			pair[side] = mark
		_grips.append(pair)
	_sign.position = Vector3(0.0, 1.45, 0.02)
	_sign.pixel_size = 0.0016
	_sign.font_size = 48
	_sign.outline_size = 14
	_sign.no_depth_test = true
	_room.add_child(_sign)


func _floor(parent: Node3D) -> void:
	var material = StandardMaterial3D.new()
	material.roughness = 0.9
	var image = Image.create_empty(2, 2, false, Image.FORMAT_RGB8)
	for i in 4:
		image.set_pixel(i % 2, i / 2, Color(0.62, 0.58, 0.52) if i in [0, 3] else Color(0.52, 0.48, 0.43))
	material.albedo_texture = ImageTexture.create_from_image(image)
	material.texture_filter = BaseMaterial3D.TEXTURE_FILTER_NEAREST
	material.uv1_scale = Vector3(6, 3, 1)  # 0.5 m tiles
	var plane = MeshInstance3D.new()
	plane.mesh = PlaneMesh.new()
	plane.mesh.size = Vector2(6, 3)
	plane.position = Vector3(0, 0, 1.5)
	plane.material_override = material
	parent.add_child(plane)


# A wall with a mirror-sized hole; the reflected room is behind it.
func _wall() -> void:
	var w = MIRROR_SIZE.x
	var h = MIRROR_SIZE.y
	var paint = StandardMaterial3D.new()
	paint.albedo_color = Color(0.80, 0.78, 0.74)
	var side = (6.0 - w) * 0.5
	for part in [
		[Vector3(-(w + side) * 0.5, 1.5, 0), Vector3(side, 3, 0.02)],
		[Vector3((w + side) * 0.5, 1.5, 0), Vector3(side, 3, 0.02)],
		[Vector3(0, (3.0 + h) * 0.5, 0), Vector3(w, 3.0 - h, 0.02)],
	]:
		var slab = MeshInstance3D.new()
		slab.mesh = BoxMesh.new()
		slab.mesh.size = part[1]
		slab.position = part[0]
		slab.material_override = paint
		slab.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		_room.add_child(slab)


func _process(delta: float) -> void:
	if _xr == null:
		return
	_read_answers()
	if not _devices_ready():
		_lost_s += delta
		_hold_s = 0.0
		if _lost_s > LOST_HIDE_S and not joints.is_empty():
			joints = {}
			_draw()
		return
	_lost_s = 0.0
	if not _placed:
		place_room()
	_buttons()
	var sample = _sample()
	if body.is_empty():
		_wait_for_tpose(sample, delta)
	else:
		_ask(sample)
	_draw()


func _devices_ready() -> bool:
	if not (_worn and _shown and _head_tracked()):
		return false
	if not (_hands["left"].get_has_tracking_data() and _hands["right"].get_has_tracking_data()):
		_say("turn on both controllers")
		if not _placed:
			place_room()
		return false
	return true


# Before tracking starts Godot reports a made-up head pose 1.5 m up; only the confidence tells.
func _head_tracked() -> bool:
	var head = XRServer.get_tracker("head") as XRPositionalTracker
	var pose = head.get_pose("default") if head else null
	return pose != null and pose.has_tracking_data and pose.tracking_confidence != XRPose.XR_TRACKING_CONFIDENCE_NONE


# The person's measurements stay; everything placed in the old coordinates is stale.
func _on_recentered() -> void:
	joints = {}
	_waiting = -1
	_placed = false
	_client.send_message(_reset_message())


func _reset_message() -> Dictionary:
	return {
		"format": StreamClient.CAPTURE_FORMAT, "type": "reset_estimator", "session_id": _session_id, "request_id": -1,
	}


# The mirror goes in front of wherever the person is looking.
func place_room() -> void:
	var look = -_camera.global_basis.z
	look.y = 0.0
	if look.length() < 0.2:
		return
	look = look.normalized()
	var at = _camera.global_position + look * MIRROR_DISTANCE_M
	var toward = -look
	_room.global_transform = Transform3D(
		Basis(Vector3.UP.cross(toward), Vector3.UP, toward), Vector3(at.x, floor_m, at.z)
	)
	_room.visible = true
	_placed = true


func _buttons() -> void:
	if _pressed("ax_button"):
		body = {}
		joints = {}
		_hold_s = 0.0
		place_room()
	if _pressed("by_button"):
		set_floor(minf(_hands["left"].global_position.y, _hands["right"].global_position.y) - CONTROLLER_ON_FLOOR_M)


func set_floor(y: float) -> void:
	floor_m = y
	body = {}
	joints = {}
	_hold_s = 0.0
	_room.global_position.y = y


func _pressed(action: String) -> bool:
	var down = _hands["left"].is_button_pressed(action) or _hands["right"].is_button_pressed(action)
	var fresh = down and not _was_pressed.get(action, false)
	_was_pressed[action] = down
	return fresh


func _sample() -> Dictionary:
	# The estimator's head looks along +Z, a Godot camera along -Z.
	var head = Transform3D(_camera.global_basis * Basis(Vector3.UP, PI), _camera.global_position)
	return {
		"timestamp_seconds": Time.get_ticks_usec() / 1e6,
		"hmd": _state("head", head, true),
		"left_hand": _state("left_hand", _hands["left"].global_transform, _hands["left"].get_has_tracking_data()),
		"right_hand": _state("right_hand", _hands["right"].global_transform, _hands["right"].get_has_tracking_data()),
		"optional_trackers": {},
		"character_velocity": [0.0, 0.0, 0.0],
	}


func _state(role: String, at: Transform3D, valid: bool) -> Dictionary:
	var q = at.basis.get_rotation_quaternion()
	return {
		"role": role,
		"device_id": role,
		"valid": valid,
		"confidence": 1.0,
		"transform": {
			"position": [at.origin.x, at.origin.y, at.origin.z],
			"rotation": [q.x, q.y, q.z, q.w],
		},
	}


func _wait_for_tpose(sample: Dictionary, delta: float) -> void:
	var grip = TrackerCalibration.GRIP_TO_WRIST_M
	var found = _calibrator.body_from_tpose(
		sample["hmd"], sample["left_hand"], sample["right_hand"], floor_m, {"left": grip, "right": grip}
	)
	if found.has("error"):
		_hold_s = 0.0
		var hint = "" if found["error"] == "not a T-pose" else "\n(%s)" % found["error"]
		_say("Stand straight, look ahead,\narms out to the sides, palms down" + hint)
		return
	for side in _hands:
		var at = _hands[side].global_position
		if _hold_s == 0.0 or at.distance_to(_hold_at[side]) > TPOSE_STILL_M:
			_hold_at[side] = at
			_hold_s = 0.0
	_hold_s += delta
	_say("hold still %.1f" % maxf(0.0, TPOSE_HOLD_S - _hold_s))
	if _hold_s < TPOSE_HOLD_S:
		return
	body = found
	_hold_s = 0.0
	_waiting = -1
	_client.send_message(_reset_message())
	print("Body calibration: ", JSON.stringify(body))


func _ask(sample: Dictionary) -> void:
	var now = Time.get_ticks_usec() / 1e6
	if _waiting >= 0:
		if now - _sent_at_s < ANSWER_TIMEOUT_S:
			frames["late"] += 1
			return
		_say("no answer from the pose model")
	var calibration = {"avatar_scale": 1.0, "foot_height_m": 0.08, "bone_lengths_m": {}}
	calibration.merge(body, true)
	var grounding = {
		"floor_height_m": floor_m,
		"floor_normal": [0.0, 1.0, 0.0],
		"character_velocity": [0.0, 0.0, 0.0],
		"locomotion_state": "unknown",
	}
	_request += 1
	if _client.send_message(_client.build_estimate_request_message(
		_session_id, _request, _request, sample["timestamp_seconds"], sample, calibration, grounding
	)):
		_waiting = _request
		_sent_at_s = now
		frames["sent"] += 1
		var until = Time.get_ticks_usec() + SAME_FRAME_WAIT_US
		while _waiting >= 0 and Time.get_ticks_usec() < until:
			OS.delay_usec(100)
			_read_answers()
		if _waiting >= 0:
			frames["next_frame"] += 1
	else:
		_say("starting the pose model")


func _read_answers() -> void:
	for message in _client.poll_messages():
		if str(message.get("session_id", "")) != _session_id:
			continue
		if int(message.get("request_id", -2)) != _waiting:
			continue
		if message.get("type") == "estimate_error":
			_waiting = -1
			frames["errors"] += 1
			_say(str(message.get("error", "error")))
			push_warning("estimate_error: %s" % message.get("error", ""))
		elif message.get("type") == "estimate_response":
			_waiting = -1
			frames["answered"] += 1
			round_trip_ms.append((Time.get_ticks_usec() / 1e6 - _sent_at_s) * 1000.0)
			if not body.is_empty():
				_take(message["estimated_frame"]["joints"])


func _take(answer: Dictionary) -> void:
	joints = {}
	for joint in answer:
		var t = answer[joint]["transform"]
		var p = t["position"]
		var q = t["rotation"]
		joints[joint] = Transform3D(Basis(Quaternion(q[0], q[1], q[2], q[3]).normalized()), Vector3(p[0], p[1], p[2]))
	_say("")


func _draw() -> void:
	# Bodies live in room axes, so the same numbers under `_reflected` give the mirror image.
	var to_room = _room.global_transform.affine_inverse()
	var local = {}
	for joint in joints:
		local[joint] = to_room * joints[joint]
	var hands = {}
	for side in _hands:
		if body.has(side + "_controller_to_wrist"):
			var q = body[side + "_controller_to_wrist"]["rotation"]
			hands[side] = to_room.basis * _hands[side].global_basis * Basis(Quaternion(q[0], q[1], q[2], q[3]))
	for i in 2:
		_bodies[i].set_pose(local, hands)
		for side in _hands:
			_grips[i][side].transform = to_room * _hands[side].global_transform
			_grips[i][side].visible = joints.is_empty()


func _say(text: String) -> void:
	if text != status and not text.begins_with("hold still"):
		print("mirror: ", text if text != "" else "tracking")
	status = text
	_sign.text = text


# What a test harness may look at.
func report() -> Dictionary:
	var out = {
		"status": status, "floor": floor_m, "height": body.get("human_height_m", 0.0), "frames": frames,
		"head": _camera.global_transform, "room": _room.global_transform,
		"left": _hands["left"].global_transform, "right": _hands["right"].global_transform,
		"joints": {}, "mirrored": {}, "time_s": Time.get_ticks_usec() / 1e6,
	}
	for joint in joints:
		out["joints"][joint] = joints[joint].origin
	if not joints.is_empty():
		for side in ["left", "right"]:  # how far the shoe reaches below the floor
			var shoe = _room.global_transform.affine_inverse() * _bodies[0].get_node(side + "_shoe").global_transform
			var b = shoe.basis
			out[side + "_sole_m"] = shoe.origin.y - 0.5 * (absf(b.x.y) + absf(b.y.y) + absf(b.z.y))
		for part in ["left_palm", "right_palm", "skull", "left_shoe"]:
			out["mirrored"][part] = _bodies[1].get_node(part).global_position
			if _bodies[0].has_node(part):
				out["first_person_" + part] = _bodies[0].get_node(part).global_position
	return out
