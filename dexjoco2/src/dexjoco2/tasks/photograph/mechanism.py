"""Physical contact interpretation and mechanism measurements."""



def external_shutter_contact(headers, shutter_ids, camera_ids, lost_type):
    """Use fresh solver samples only; exclude the whole camera, not just its body."""
    for h in headers:
        if h.type == lost_type or h.num_contact_data <= 0:
            continue
        if h.collider0 in shutter_ids and h.collider1 not in camera_ids or (h.collider1 in shutter_ids and h.collider0 not in camera_ids):
            return True
    return False
