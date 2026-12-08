from collections.abc import Sequence
from math import isfinite

import casadi as ca
from more_transformations.casadi import ecef


def _validate_fix_location(
    fix_location: Sequence[float],
) -> tuple[float, float, float]:
    """Validate the geodetic location of the local NED origin."""
    if len(fix_location) != 3:
        raise ValueError(
            "fix_location must contain latitude, longitude, altitude"
        )

    latitude, longitude, altitude = (float(value) for value in fix_location)
    if not all(isfinite(value) for value in (latitude, longitude, altitude)):
        raise ValueError("fix_location values must be finite")
    if not -90.0 <= latitude <= 90.0:
        raise ValueError("fix_location latitude must be in [-90, 90] degrees")
    if not -180.0 <= longitude <= 180.0:
        raise ValueError("fix_location longitude must be in [-180, 180] degrees")
    return latitude, longitude, altitude


def gnss_sensor_casadi(
    fix_location: Sequence[float] = (0.0, 0.0, 0.0),
) -> ca.Function:
    """Convert the NED position of a 12-value vessel state to WGS-84 geodetic coordinates."""
    latitude_deg, longitude_deg, altitude = _validate_fix_location(
        fix_location
    )
    vessel_state = ca.SX.sym("vessel_state", 12)
    # The vessel state is north, east, down, as in more_dynamics; the WGS-84
    # conversion is more_transformations' (Fossen 2011, eqs. 2.84-2.92, p. 37).
    latitude, longitude, height = ecef.ned_to_llh(
        vessel_state[0],
        vessel_state[1],
        vessel_state[2],
        latitude_deg,
        longitude_deg,
        altitude,
        unit="deg",
    )

    return ca.Function(
        "gnss_sensor",
        [vessel_state],
        [
            ca.vertcat(latitude, longitude, height)
        ],
        ["vessel_state"],
        ["fix"],
    )
