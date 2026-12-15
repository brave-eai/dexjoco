"""Physical contact interpretation and mechanism measurements."""



def read_key_contacts(headers, digit_ids, own_ids, stand_ids, lost_event):
    """Fresh narrow-phase contacts identify each key; self and stand contacts cannot type."""
    digits = set()
    supported = False
    for h in headers:
        if h.type == lost_event or h.num_contact_data <= 0:
            continue
        a, b = (h.collider0, h.collider1)
        if a in own_ids and b in stand_ids or (b in own_ids and a in stand_ids):
            supported = True
        for key, other in ((a, b), (b, a)):
            if key in digit_ids and other not in own_ids and (other not in stand_ids):
                digits.add(digit_ids[key])
    return (digits, supported)
