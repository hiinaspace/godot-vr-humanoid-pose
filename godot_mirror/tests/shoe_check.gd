# headless: a raised heel keeps the toe on the floor; a standing foot lies flat.
extends SceneTree


func _init() -> void:
	var body = load("res://mannequin.gd").new(true)
	var bad = 0
	for ankle in [0.055, 0.08, 0.10, 0.12, 0.16, 0.19]:
		var shoe = _shoe(body, ankle)
		var toe = shoe.origin + shoe.basis.z * 0.5 - shoe.basis.y * 0.5
		var heel = shoe.origin - shoe.basis.z * 0.5 - shoe.basis.y * 0.5
		var good = absf(toe.y) < 0.02 and (ankle <= 0.08) == (absf(heel.y) < 0.005)
		bad += 0 if good else 1
		print("ankle %.3f toe %.3f heel %.3f %s" % [ankle, toe.y, heel.y, "ok" if good else "WRONG"])
	body.free()
	quit(bad)


func _shoe(body, ankle: float) -> Transform3D:
	var at = {
		"hips": Vector3(0, 0.95, 0), "spine": Vector3(0, 1.05, 0), "chest": Vector3(0, 1.25, 0), "head": Vector3(0, 1.55, 0),
		"left_knee": Vector3(0.1, 0.5, 0.05), "left_foot": Vector3(0.1, ankle, 0), "right_knee": Vector3(-0.1, 0.5, 0.05),
		"right_foot": Vector3(-0.1, 0.055, 0), "left_shoulder": Vector3(0.17, 1.38, 0), "right_shoulder": Vector3(-0.17, 1.38, 0),
		"left_elbow": Vector3(0.2, 1.1, 0), "right_elbow": Vector3(-0.2, 1.1, 0), "left_hand": Vector3(0.2, 0.85, 0.05),
		"right_hand": Vector3(-0.2, 0.85, 0.05),
	}
	var joints = {}
	for name in at:
		joints[name] = Transform3D(Basis.IDENTITY, at[name])
	body.set_pose(joints, {})
	return body._parts["left_shoe"].transform
