"""test interpolation functions."""

import geopandas
import pytest
from astropy.utils.exceptions import AstropyUserWarning
from numpy.testing import assert_almost_equal
from shapely import box

from tobler.pycno import pycno_interpolate

astropy_warning = pytest.warns(
    AstropyUserWarning,
    match=(
        "nan_treatment='interpolate', however, NaN values detected post "
        "convolution. A contiguous region of NaN values, larger than the kernel "
        "size, are present in the input array."
    ),
)


def test_pycno_interpolate(datasets):
    sac1, sac2 = datasets
    with astropy_warning:
        pyc = pycno_interpolate(
            source_df=sac1, target_df=sac2, variables=["TOT_POP"], cellsize=500
        )
    assert_almost_equal(pyc.TOT_POP.sum(), 1794618.503, decimal=1)


def test_custom_index(datasets):
    sac1, sac2 = datasets
    sac2 = sac2.set_index("ZIP")
    with astropy_warning:
        pyc = pycno_interpolate(
            source_df=sac1, target_df=sac2, variables=["TOT_POP"], cellsize=500
        )
    assert_almost_equal(pyc.TOT_POP.sum(), 1794618.503, decimal=1)


def test_zero_zone_stays_empty():
    zones = geopandas.GeoDataFrame(
        {"pop": [0.0, 10.0, 20.0]},
        geometry=[box(i, 0, i + 1, 1) for i in range(3)],
        crs=3857,
    )
    pyc = pycno_interpolate(zones, zones, ["pop"], cellsize=0.1, handle_null=False)
    assert_almost_equal(pyc["pop"].tolist(), [0, 10, 20])
