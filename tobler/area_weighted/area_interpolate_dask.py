"""Area Weighted Interpolation, out-of-core and parallel through Dask."""

import geopandas
import numpy as np
import pandas

from .area_interpolate import area_interpolate

__all__ = ["area_interpolate_dask"]


def area_interpolate_dask(
    source_dgdf,
    target_dgdf,
    id_col,
    extensive_variables=None,
    intensive_variables=None,
    categorical_variables=None,
    categorical_frequency=True,
):
    """Out-of-core and parallel area interpolation for categorical variables.

    Parameters
    ----------
    source_dgdf : dask_geopandas.GeoDataFrame
        Dask-geopandas GeoDataFrame
        IMPORTANT: the table needs to be spatially shuffled and with spatial partitions.
        This is required so only overlapping partitions are checked for interpolation.
        See more on spatial shuffling at:
        https://dask-geopandas.readthedocs.io/en/stable/guide/spatial-partitioning.html
    target_dgdf : dask_geopandas.GeoDataFrame
        Dask-geopandas GeoDataFrame
        IMPORTANT: the table needs to be spatially shuffled and with spatial partitions.
        This is required so only overlapping partitions are checked for interpolation.
        See more on spatial shuffling at:
        https://dask-geopandas.readthedocs.io/en/stable/guide/spatial-partitioning.html
    id_col : str
        Name of the column in `target_dgdf` with unique IDs to be used in output table
    extensive_variables : list, optional
        Columns in `source_dgdf` for extensive variables.
        IMPORTANT: currently NOT implemented.
    intensive_variables : list, optional
        Columns in `source_dgdf` for intensive variables
        IMPORTANT: currently NOT implemented.
    categorical_variables : list, optional
        Columns in `source_dgdf` for categorical variables.
        Using `'category[known]'` dtype allows Dask to stay completely lazy;
        otherwise unique categories are computed upfront.
    categorical_frequency : bool, default=True
        If True, `estimates` returns the frequency of each
        value in a categorical variable in every polygon of `target_df` (proportion of
        area). If False, `estimates` contains the area in every polygon of `target_df`
        that is occupied by each value of the categorical

    Returns
    -------
    estimates : dask_geopandas.GeoDataFrame
        New dask-geopandas geodataframe with interpolated variables and `id_col` as
        columns and target_df geometry as output geometry
    """
    try:
        import dask
        import dask.dataframe as dd
        import dask_geopandas
    except ImportError:
        raise ImportError(
            "Area interpolation with Dask requires `dask` and "
            "`dask_geopandas` installed to run. Please install them "
            "before importing this functionality."
        ) from None

    if intensive_variables is not None:
        raise NotImplementedError(
            "Dask-based interpolation of intensive variables is "
            "not implemented yet. Please remove intensive variables to "
            "be able to run the rest."
        )
    if extensive_variables is not None:
        raise NotImplementedError(
            "Dask-based interpolation of extensive variables is "
            "not implemented yet. Please remove extensive variables to "
            "be able to run the rest."
        )

    if categorical_variables is not None:
        category_vars = []
        for cat_var in categorical_variables:
            col = source_dgdf[cat_var]
            if isinstance(col.dtype, pandas.CategoricalDtype) and col.cat.known:
                categories = col.cat.categories
            else:
                categories = col.dropna().unique().compute()
            var_names = [f"{cat_var}_{c}" for c in categories]
            category_vars.extend(var_names)
    else:
        category_vars = None

    # Build tasks by joining pairs of chunks from left/right
    parts = geopandas.sjoin(
        source_dgdf.spatial_partitions.to_frame("geometry"),
        target_dgdf.spatial_partitions.to_frame("geometry"),
        how="inner",
        predicate="intersects",
    )
    parts_left = np.asarray(parts.index)
    parts_right = np.asarray(parts["index_right"].values)

    # Get metadata for the outcome table
    meta = id_area_interpolate(
        source_dgdf._meta,
        target_dgdf._meta,
        id_col,
        extensive_variables=extensive_variables,
        intensive_variables=intensive_variables,
        table=None,
        allocate_total=True,
        spatial_index="auto",
        n_jobs=1,
        categorical_variables=categorical_variables,
        category_vars=category_vars,
    )

    out = target_dgdf[[id_col, "geometry"]]
    if len(parts_left) == 0:
        if categorical_variables is not None:
            out = out.assign(**dict.fromkeys(category_vars, np.float64(0.0)))
        return out

    source_delayed = source_dgdf.to_delayed()
    target_delayed = target_dgdf.to_delayed()
    delayed_interpolate = dask.delayed(id_area_interpolate)
    tasks = [
        delayed_interpolate(
            source_delayed[l_],
            target_delayed[r],
            id_col,
            extensive_variables,
            intensive_variables,
            None,
            True,
            "auto",
            1,
            categorical_variables,
            category_vars,
        )
        for l_, r in zip(parts_left, parts_right, strict=True)
    ]
    transferred = dask_geopandas.from_dask_dataframe(
        dd.from_delayed(tasks, meta=meta),
        geometry="geometry",
    )
    # Merge chunks
    ## Extensive --> Not implemented (DAB: the below does not match single-core)
    """
    if extensive_variables is not None:
        out_extensive = (
            transferred
            .groupby(id_col)
            [extensive_variables]
            .agg({v: 'sum' for v in extensive_variables})
        )
        out = out.join(out_extensive, on=id_col)
    """
    ## Intensive --> Weight by area of the chunk (Not implemented)
    ## Categorical --> Add up proportions
    if categorical_variables is not None:
        out_categorical = (
            transferred[category_vars]
            .astype(float)
            .groupby(transferred[id_col])
            .agg(dict.fromkeys(category_vars, "sum"))
        )
        out = out.join(out_categorical, on=id_col)
        cols = out_categorical.columns.tolist()
        out[cols] = out[cols].fillna(0.0)
        if categorical_frequency is True:
            out[cols] = out[cols].div(out.area, axis="index")
    return out


def id_area_interpolate(
    source_df,
    target_df,
    id_col,
    extensive_variables=None,
    intensive_variables=None,
    table=None,
    allocate_total=True,
    spatial_index="auto",
    n_jobs=1,
    categorical_variables=None,
    category_vars=None,
):
    """Light wrapper around single-core area interpolation for distributed workers.


    Parameters
    ----------
    source_df : geopandas.GeoDataFrame
    target_df : geopandas.GeoDataFrame
    id_col : str
        Name of the column in `target_dgdf` with unique IDs to be used in output table
    extensive_variables : list, optional
        Columns in dataframes for extensive variables
    intensive_variables : list, optional
        Columns in dataframes for intensive variables
    table : scipy.sparse.csr_matrix, optional
        Area allocation source-target correspondence
        table. If not provided, it will be built from `source_df` and
        `target_df` using `tobler.area_interpolate._area_tables_binning`
    allocate_total : bool, default=True
        True if total value of source area should be
        allocated. False if denominator is area of i. Note that the two cases
        would be identical when the area of the source polygon is exhausted by
        intersections. See Notes for more details.
    spatial_index : str, default="auto"
        Spatial index to use to build the
        allocation of area from source to target tables. It currently support
        the following values:

        - "source": build the spatial index on `source_df`
            - "target": build the spatial index on `target_df`
            - "auto": attempts to guess the most efficient alternative.
              Currently, this option uses the largest table to build the
              index, and performs a `bulk_query` on the shorter table.
        This argument is ignored if n_jobs>1 (or n_jobs=-1).
    n_jobs : int, default=1
        Number of processes to run in parallel to
        generate the area allocation. If -1, this is set to the number of CPUs
        available. If `table` is passed, this is ignored.
    categorical_variables : list, optional
        Columns in dataframes for categorical variables
    categories : list, optional
        Full list of category names in the format
        `f'{var_name}_{cat_name}'`

    Returns
    -------
    estimates : geopandas.GeoDataFrame
        New geodataframe with interpolated variables as columns and target_df geometry
        as output geometry
    """
    estimates = area_interpolate(
        source_df,
        target_df,
        extensive_variables=extensive_variables,
        intensive_variables=intensive_variables,
        table=table,
        allocate_total=allocate_total,
        spatial_index=spatial_index,
        n_jobs=n_jobs,
        categorical_variables=categorical_variables,
        categorical_frequency=False,
    )
    estimates[id_col] = target_df[id_col].values

    if categorical_variables is not None:
        category_vars_to_add = [
            category_var
            for category_var in category_vars
            if category_var not in estimates.columns
        ]
        if category_vars_to_add:
            estimates = estimates.join(
                pandas.DataFrame(
                    0.0,
                    index=estimates.index,
                    columns=category_vars_to_add,
                    dtype=np.float32,
                )
            )
        estimates[category_vars] = estimates[category_vars].astype(np.float32)
        estimates = estimates[[*category_vars, id_col, "geometry"]]
    return estimates
