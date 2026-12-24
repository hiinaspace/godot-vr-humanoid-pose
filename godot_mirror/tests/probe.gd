# The real mirror scene plus xrprobe's per-eye probes and state socket. Test only.
extends Node3D

const XRProbeScript = preload("res://addons/xrprobe/xrprobe.gd")

var _probe = XRProbeScript.new()
var _mirror = preload("res://mirror.tscn").instantiate()
var _spectator = SubViewport.new()
var _eye = Camera3D.new()


func _ready() -> void:
	add_child(_probe)
	add_child(_mirror)
	if _probe.state:
		_probe.state.process_priority = 100  # answer after the mirror has drawn this frame
	_spectator.size = Vector2i(1280, 960)
	_spectator.msaa_3d = Viewport.MSAA_4X
	_spectator.render_target_update_mode = SubViewport.UPDATE_DISABLED
	add_child(_spectator)
	_spectator.add_child(_eye)
	# The probe reads depth, which it cannot see through MSAA (it then reports an empty scene).
	get_viewport().msaa_3d = Viewport.MSAA_DISABLED
	_probe.attach(_mirror._camera)
	_probe.probe("report", _mirror.report)
	_probe.probe("round_trip_ms", func(): return _mirror.round_trip_ms)
	_probe.probe("fps", func(): return Engine.get_frames_per_second())
	_probe.action("snapshot", _snapshot)
	_probe.action("recenter", func(): _mirror._xr.pose_recentered.emit())
	_probe.action("worn", func(on): _mirror._xr.user_presence_changed.emit(on))
	_probe.action("quit", _quit)
	_probe.boot_check.call_deferred()


# A picture for people: the person's own view (no from) or a view from room coordinates.
func _snapshot(file: String, from = null, to = null, fov := 80.0) -> bool:
	var room = _mirror._room.global_transform
	_eye.fov = fov
	_eye.near = 0.03
	if from is Array:
		_eye.global_position = room * Vector3(from[0], from[1], from[2])
		_eye.look_at(room * Vector3(to[0], to[1], to[2]))
	else:
		_eye.global_transform = _mirror._camera.global_transform
	_spectator.render_target_update_mode = SubViewport.UPDATE_ONCE
	await RenderingServer.frame_post_draw
	await RenderingServer.frame_post_draw
	return _spectator.get_texture().get_image().save_png(_probe.out_dir.path_join(file)) == OK


func _quit() -> bool:
	_probe.event("end", {"failures": _probe.failures})
	get_tree().quit.call_deferred(0)
	return true
