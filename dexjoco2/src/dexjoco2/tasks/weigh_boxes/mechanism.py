"""Track hand contact across solver steps, including sleeping pairs."""
def update_hand_contacts(report, box_actors, hand_colliders, lost_event, pairs):
    for event in report[0]:
        if event.actor0 in box_actors and event.collider1 in hand_colliders:
            key = (box_actors[event.actor0], event.collider0, event.collider1)
        elif event.actor1 in box_actors and event.collider0 in hand_colliders:
            key = (box_actors[event.actor1], event.collider1, event.collider0)
        else:
            continue
        if event.type == lost_event:
            pairs.discard(key)
        elif event.num_contact_data:
            pairs.add(key)
    return {box for box, _, _ in pairs}
