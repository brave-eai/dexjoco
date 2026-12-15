"""Shared sampling checks for native episodes, streaming writes and exports."""
import numpy as np


SENSOR_CLOCKS = ('tactile_sim_time', 'contact_sim_time')


def _array(value):
    return np.asarray(value[...] if hasattr(value, 'shape') else value)


def validate_simulation_times(sim_time, final_sim_time, durations):
    """Check every action interval, including the possibly shorter last cycle."""
    times = np.r_[sim_time, float(final_sim_time)]
    # PhysX rounds dt to float32. Compare intervals to avoid accumulating drift.
    if (times.shape != (len(durations) + 1,) or not np.isfinite(times).all()
            or not np.allclose(np.diff(times), durations, atol=1e-7, rtol=0)):
        raise ValueError('Simulation time intervals do not match action durations')
    return times


def validate_sensor_timing(fields, metadata, *, previous_clocks=None):
    """Validate one row or a batch without loading image/tactile arrays.

    Held tactile/contact samples may predate frame zero. They must not travel
    backwards or come from the future. Missing modalities need no clocks.
    RGB frame i shares observation i's time; no separate clock/index is stored.
    """
    sim = _array(fields['sim_time'])
    if sim.ndim > 1 or not sim.size or not np.isfinite(sim).all():
        raise ValueError('Invalid observation simulation clock')
    required = set()
    if isinstance(metadata.get('tactile'), dict):
        required.update(('tactile_sim_time', 'contact_sim_time'))
    missing = required - fields.keys()
    if missing:
        raise ValueError(f'Missing recorded sensor timing: {sorted(missing)}')
    last = {}
    for name in SENSOR_CLOCKS:
        if name not in fields:
            continue
        clock = _array(fields[name])
        flat = clock.reshape(-1)
        if (clock.shape != sim.shape or not np.isfinite(clock).all()
                or np.any(clock > sim + 1e-6) or np.any(np.diff(flat) < -1e-6)):
            raise ValueError(f'Invalid or future sensor clock: {name}')
        if previous_clocks is not None and name in previous_clocks and flat[0] < previous_clocks[name] - 1e-6:
            raise ValueError(f'Sensor clock moved backwards: {name}')
        last[name] = float(flat[-1])
    return last
