"""Detect a larger disk landing on a smaller one from native normal impulses."""
import math


def larger_on_smaller(report, disk_ids, poses):
    headers, contacts, _ = report
    for header in headers:
        a, b = disk_ids.get(header.actor0), disk_ids.get(header.actor1)
        if a is None or b is None or not header.num_contact_data:
            continue
        small, large = sorted((a, b))
        lower_z, upper_z = poses[small][2], poses[large][2]
        if lower_z >= upper_z:
            continue
        # PhysX reports the normal impulse on actor0. Require a loaded,
        # predominantly upward contact on the larger disk between their centers.
        sign = 1 if a == large else -1
        start = header.contact_data_offset
        end = start + header.num_contact_data
        if start < 0 or end > len(contacts) or end < start:
            raise ValueError('Invalid disk contact report range')
        for i in range(start, end):
            sample = contacts[i]
            x, y, z = sample.impulse
            height = sample.position[2]
            if not all(math.isfinite(v) for v in (x, y, z, height)):
                raise ValueError('Invalid disk contact sample')
            if lower_z <= height <= upper_z and sign*z > math.hypot(x, y):
                return True
    return False
