import numpy as np
from pyproj import Transformer

# One-time setup: ECEF (EPSG:4978) -> geodetic lat/lon/alt (EPSG:4979).
_ecef_to_lla = Transformer.from_crs("EPSG:4978", "EPSG:4979", always_xy=True)


def C_enu_ecef(x0, y0, z0):
    """
    DCM from ECEF to ENU, anchored at ECEF point (x0, y0, z0).

    Usage: v_enu = C_enu_ecef @ v_ecef
    """
    lon0_deg, lat0_deg, _ = _ecef_to_lla.transform(x0, y0, z0)
    lat0 = np.deg2rad(lat0_deg)
    lon0 = np.deg2rad(lon0_deg)
    sl, cl = np.sin(lon0), np.cos(lon0)
    sp, cp = np.sin(lat0), np.cos(lat0)

    # Each column
    C = np.array(
        [
            [-sl, cl, 0.0],
            [-sp * cl, -sp * sl, cp],
            [cp * cl, cp * sl, sp],
        ]
    )
    return C


def ecef_to_enu(r_ecef, r0_ecef):
    """
    Convert ECEF position(s) to ENU, anchored at r0_ecef.

    Parameters
    ----------
    r_ecef : (3, array)
    r0_ecef : (3,) ECEF origin of the local ENU frame, in meters.

    Returns
    -------
    r_enu
    """
    r_ecef = np.asarray(r_ecef)
    r0 = np.asarray(r0_ecef)
    C = C_enu_ecef(*r0)
    delta_ecef = r_ecef - r0  # displacement in ECEF
    return C @ delta_ecef
