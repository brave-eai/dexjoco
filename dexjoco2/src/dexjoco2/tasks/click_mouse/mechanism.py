"""Physical contact interpretation and mechanism measurements."""



def read_contacts(headers, left_ids, own_ids, pad_ids, lost_event):
    """Fresh external contact on left cap; ignore self contacts and the pad."""
    left = supported = False
    for h in headers:
        if h.type == lost_event or h.num_contact_data <= 0:
            continue
        a, b = (h.collider0, h.collider1)
        if a in own_ids and b in pad_ids or (b in own_ids and a in pad_ids):
            supported = True
        for key, other in ((a, b), (b, a)):
            if key in left_ids and other not in own_ids and (other not in pad_ids):
                left = True
    return (left, supported)
